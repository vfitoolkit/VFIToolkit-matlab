function StationaryDist=StationaryDist_FHorz_ExpAsset_noz(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,N_j,d_grid,a2_grid,Parameters,simoptions)

%% Setup related to experience asset
if ~isfield(simoptions,'gpusparse')
    simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
end
n_d2=n_d(end-simoptions.l_dexperienceasset+1:end); % the last l_dexperienceasset decision variables control the experience asset(s)
% Split endogenous assets into the standard ones and the experience asset
l_a2=simoptions.experienceasset; % l_a2 = number of a2 (experience-asset) dims
if length(n_a)<=l_a2
    n_a1=0;
    l_a1=0;
    N_a1=0;
else
    n_a1=n_a(1:end-l_a2);
    l_a1=length(n_a1);
    N_a1=prod(n_a1);
end
n_a2=n_a(end-l_a2+1:end); % last l_a2 dims are the experience asset

% aprimeFnParamNames in same fashion
l_d2=length(n_d2);
temp=getAnonymousFnInputNames(simoptions.aprimeFn);
if length(temp)>(l_d2+l_a2+(l_a2>=2))  % the (l_a2>=2) term is the 'whicha' selector slot, which aprimeFn only takes when there are two experience assets
    aprimeFnParamNames={temp{l_d2+l_a2+(l_a2>=2)+1:end}}; % the first inputs are (d2,a2), plus the 'whicha' selector when l_a2>=2
else
    aprimeFnParamNames={};
end

%%
l_d=length(n_d);

N_a=prod(n_a);

jequaloneDistKron=reshape(jequaloneDist,[N_a,1]);
jequaloneDistKron=gpuArray(jequaloneDistKron); % make sure it is on gpu

%%
% Policy is currently about d and a1prime. Convert to aprime (= a1prime kron a2prime corners).
Policy=reshape(Policy,[size(Policy,1),N_a,N_j]);
N_probs=2^l_a2; % 2 points (lower and upper index) per dimension of a2
Policy_aprime=zeros(N_a,N_probs,N_j,'gpuArray');
PolicyProbs=zeros(N_a,N_probs,N_j,'gpuArray');
whichisdforexpasset=length(n_d)-simoptions.l_dexperienceasset+1:length(n_d);  % which decision variables influence the experience asset(s) (the last l_dexperienceasset decision variables)
for jj=1:N_j
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [aprimeIndexes, aprimeProbs]=CreateaprimePolicyExperienceAsset(Policy(:,:,jj),simoptions.aprimeFn, whichisdforexpasset, n_d, n_a1, n_a2, 0, d_grid, a2_grid, aprimeFnParamsVec);
    % l_a2==1: aprimeIndexes/aprimeProbs are [N_a, 1] (legacy lower-corner; upper = lower+1)
    % l_a2>1 : aprimeIndexes/aprimeProbs are [N_a, N_probs] (Kron fold; index in N_a2 product space)

    % Build a1prime joint Kron index in N_a1 space ([N_a, 1])
    if l_a1==0
        a1primeIndexes=[];
    else
        a1primeIndexes=reshape(Policy(l_d+1:l_d+l_a1,:,jj),[l_a1,N_a]);
        strides_a1=cumprod([1,n_a1(1:end-1)]); % [1, l_a1]
        a1primeIndexes=(strides_a1*(a1primeIndexes-1))'+1; % [N_a, 1]
    end

    if l_a2==1
        % upper and lower grid points for a2
        if l_a1==0
            Policy_aprime(:,1,jj)=aprimeIndexes;
            Policy_aprime(:,2,jj)=aprimeIndexes+1;
        else
            Policy_aprime(:,1,jj)=a1primeIndexes+N_a1*(aprimeIndexes-1);
            Policy_aprime(:,2,jj)=Policy_aprime(:,1,jj)+N_a1;
        end
        PolicyProbs(:,1,jj)=aprimeProbs;
        PolicyProbs(:,2,jj)=1-aprimeProbs;
    else
        % aprimeIndexes/aprimeProbs shape [N_a, l_a2=2] per-dim. Kron-fold to N_probs=4 corners.
        n_a2_1=n_a2(1);
        loIdx_1=aprimeIndexes(:,1);
        loIdx_2=aprimeIndexes(:,2);
        prob_1=aprimeProbs(:,1);
        prob_2=aprimeProbs(:,2);
        bits=[0 0; 1 0; 0 1; 1 1];
        for c=1:N_probs
            b1=bits(c,1); b2=bits(c,2);
            a2_kron=(loIdx_1+b1)+n_a2_1*((loIdx_2+b2)-1);
            if l_a1==0
                Policy_aprime(:,c,jj)=a2_kron;
            else
                Policy_aprime(:,c,jj)=a1primeIndexes+N_a1*(a2_kron-1);
            end
            p1=prob_1; if b1==1, p1=1-p1; end
            p2=prob_2; if b2==1, p2=1-p2; end
            PolicyProbs(:,c,jj)=p1.*p2;
        end
    end
end


if simoptions.gridinterplayer==0

    StationaryDist=StationaryDist_FHorz_Iteration_nProbs_noz_raw(jequaloneDistKron,AgeWeightParamNames,Policy_aprime,PolicyProbs,N_probs,N_a,N_j,Parameters,simoptions.gpusparse);

elseif simoptions.gridinterplayer==1
    % The interpolation layer adds the two a1prime grid points: duplicate the a2 corners, the
    % first N_probs keeping the lower a1 point and the next N_probs taking the upper one.
    Policy_aprime=repmat(Policy_aprime,1,2,1);
    PolicyProbs=repmat(PolicyProbs,1,2,1);
    % Policy_aprime(:,1:N_probs,:) lower grid point for a1 is unchanged
    Policy_aprime(:,N_probs+1:2*N_probs,:)=Policy_aprime(:,N_probs+1:2*N_probs,:)+1; % add one to a1, to get upper grid point (a1 is the fastest-varying dim of the aprime index)

    % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
    L2index=Policy(end-1,:,:); % L2 index (end-1 because end is L2flag)
    L2flag=Policy(end,:,:);
    L2index(L2flag==1)=1;                        % force all weight to lower grid point
    L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
    aprimeProbs_upper=reshape(shiftdim((L2index-1)/(simoptions.ngridinterp+1),1),[N_a,1,N_j]); % probability of upper grid point
    PolicyProbs(:,1:N_probs,:)=PolicyProbs(:,1:N_probs,:).*(1-aprimeProbs_upper); % lower a1
    PolicyProbs(:,N_probs+1:2*N_probs,:)=PolicyProbs(:,N_probs+1:2*N_probs,:).*aprimeProbs_upper; % upper a1
    N_probs=2*N_probs;

    StationaryDist=StationaryDist_FHorz_Iteration_nProbs_noz_raw(jequaloneDistKron,AgeWeightParamNames,Policy_aprime,PolicyProbs,N_probs,N_a,N_j,Parameters,simoptions.gpusparse);
end


if simoptions.outputkron==0
    StationaryDist=reshape(StationaryDist,[n_a,N_j]);
else
    % If 1 then leave output in Kron form
    StationaryDist=reshape(StationaryDist,[N_a,N_j]);
end

end
