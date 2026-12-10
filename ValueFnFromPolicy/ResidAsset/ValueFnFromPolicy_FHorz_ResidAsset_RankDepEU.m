function V=ValueFnFromPolicy_FHorz_ResidAsset_RankDepEU(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_gridvals_J,pi_z_J,ReturnFn,Parameters,DiscountFactorParamNames,vfoptions)
% Rank-dependent expected utility (vfoptions.exoticpreferences='RankDependentEUtility') with a residual asset:
% values the given Policy exactly as the value fn iteration (ValueFnIter_FHorz_ResidAsset_RankDepEU_*raw) does.
% a=[a1,r], r is the residual asset (the last endogenous state). z and/or e (at least one), as one joint state
% S=(z,e), z varying fastest. For each state (a1,r,S): next period V is interpolated onto rprime (at the policy's
% d and a1prime, the fine a1prime with grid interpolation layer, and this period's S) for every Sprime, and then the
% Sprime outcomes are ranked best to worst and weighted by differences of w at the decumulative probabilities.
% ValueFnFromPolicy_FHorz already ran ExogShockSetup_FHorz, so z_gridvals_J, pi_z_J and vfoptions.e_gridvals_J/pi_e_J
% are taken as given here.

if ~isfield(vfoptions,'rprimeFn')
    error('To use an residual asset you must define vfoptions.rprimeFn')
end
rprimeFn=vfoptions.rprimeFn;

N_d=prod(n_d);
N_z=prod(n_z);
N_e=prod(vfoptions.n_e);
if N_d==0
    l_d=0;
else
    l_d=length(n_d);
end
if N_z==0
    l_z=0;
else
    l_z=length(n_z);
end
if N_e==0
    l_e=0;
else
    l_e=length(vfoptions.n_e);
end

% Split a into a1 (standard) and r (residual asset). The residual asset is the last endogenous state.
n_a1=n_a(1:end-1);
n_r=n_a(end);
N_a1=prod(n_a1);
N_r=prod(n_r);
N_a=N_a1*N_r;
l_a1=length(n_a1);
a1_grid=gpuArray(a_grid(1:sum(n_a1)));
r_grid=gpuArray(a_grid(sum(n_a1)+1:end));

% rprimeFnParamNames: the first inputs of rprimeFn are (d,a1prime,a1,z,e)
temp=getAnonymousFnInputNames(rprimeFn);
if length(temp)>(l_d+l_a1+l_a1+l_z+l_e)
    rprimeFnParamNames={temp{l_d+l_a1+l_a1+l_z+l_e+1:end}};
else
    rprimeFnParamNames={};
end
% The probability weighting function parameter names
temp=getAnonymousFnInputNames(vfoptions.probweightingFn);
if length(temp)>1
    probweightingFnParamNames={temp{2:end}}; % the first input is always the probability
else
    probweightingFnParamNames={};
end

ReturnFnParamNames=ReturnFnParamNamesFn(ReturnFn,n_d,n_a,n_z,N_j,vfoptions,Parameters);

a_gridvals=CreateGridvals(n_a,a_grid,1);
if N_d==0
    d_gridvals=[];
    N_dfull=1; % the rprime arrays have a singular d dimension
else
    d_gridvals=CreateGridvals(n_d,d_grid,1);
    N_dfull=N_d;
end

%% The joint exogenous state S=(z,e)
N_zz=max(N_z,1);
N_ee=max(N_e,1);
if N_z==0
    n_S=vfoptions.n_e;
elseif N_e==0
    n_S=n_z;
else
    n_S=[n_z,vfoptions.n_e];
end
N_S=N_zz*N_ee;
S_gridvals_J=zeros(N_S,length(n_S),N_j,'gpuArray');
for jj=1:N_j
    if N_z==0
        S_gridvals_J(:,:,jj)=vfoptions.e_gridvals_J(:,:,jj);
    elseif N_e==0
        S_gridvals_J(:,:,jj)=z_gridvals_J(:,:,jj);
    else
        S_gridvals_J(:,:,jj)=[repmat(z_gridvals_J(:,:,jj),N_e,1),repelem(vfoptions.e_gridvals_J(:,:,jj),N_z,1)];
    end
end
Srow=repelem((1:1:N_S)',N_a,1); % the S of each row of the (a,S) arrays

%% PolicyValues (PolicyInd2Val_FHorz handles residualasset internally, there is no rprime in Policy; it adds e)
PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1);
l_daprime=size(PolicyValues,1); % = l_d + l_a1
PolicyValuesPermute=permute(reshape(PolicyValues,[l_daprime,N_a,N_S,N_j]),[2,3,1,4]); % [N_a, N_S, l_daprime, N_j]

%% Indexes from Policy
if vfoptions.gridinterplayer==1
    Policy_k=reshape(Policy,[l_d+l_a1+2, N_a, N_S, N_j]); % L2flag is the last row, and is not needed here
else
    Policy_k=reshape(Policy,[l_d+l_a1, N_a, N_S, N_j]);
end
dfull_idx=ones(N_a,N_S,N_j,'gpuArray');
if l_d>0
    cumprods_d=[1, cumprod(n_d(1:end-1))];
    for ii=1:l_d
        dfull_idx=dfull_idx+cumprods_d(ii)*(reshape(Policy_k(ii,:,:,:),[N_a,N_S,N_j])-1);
    end
end
if vfoptions.gridinterplayer==1
    n2short=vfoptions.ngridinterp;
    aprime_grid=interp1(1:1:n_a1(1),a1_grid,linspace(1,n_a1(1),n_a1(1)+(n_a1(1)-1)*n2short));
    N_aprime=length(aprime_grid);
    a1prime_idx=(reshape(Policy_k(l_d+1,:,:,:),[N_a,N_S,N_j])-1)*(n2short+1)+reshape(Policy_k(l_d+2,:,:,:),[N_a,N_S,N_j]); % fine index
else
    aprime_grid=a1_grid';
    N_aprime=N_a1;
    a1prime_idx=reshape(Policy_k(l_d+1,:,:,:),[N_a,N_S,N_j]);
end
pickdoffset=N_dfull*((0:1:N_a-1)'+N_a*(0:1:N_S-1)); % [N_a,N_S]; (a,S) part of the linear index into the [N_dfull,1,N_a1,N_r,N_S] rprime arrays

%% Backward iteration
V=zeros(N_a, N_S, N_j, 'gpuArray');
for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % ReturnFn at policy
    FnToEvaluateParamsCell=CreateCellFromParams(Parameters,ReturnFnParamNames,jj);
    F_jj=reshape(EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell, PolicyValuesPermute(:,:,:,jj), l_daprime, n_a, n_S, a_gridvals, S_gridvals_J(:,:,jj)),[N_a,N_S]);

    if jj==N_j && ~isfield(vfoptions,'V_Jplus1')
        V(:,:,jj)=F_jj;
    else
        beta=prod(gpuArray(CreateVectorFromParams(Parameters,DiscountFactorParamNames,jj)));
        ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,probweightingFnParamNames,jj);
        if jj==N_j
            Vnext=reshape(vfoptions.V_Jplus1,[N_a,N_S]);
        else
            Vnext=V(:,:,jj+1);
        end
        % The objective probabilities of Sprime given S
        if N_z==0
            pi_S=repmat(vfoptions.pi_e_J(:,jj+1)',N_S,1);
        elseif N_e==0
            pi_S=pi_z_J(:,:,jj);
        else
            pi_S=repmat(kron(vfoptions.pi_e_J(:,jj+1)',pi_z_J(:,:,jj)),N_e,1);
        end
        % next period V, onto the fine a1prime grid when using grid interpolation layer
        if vfoptions.gridinterplayer==1
            Vsrc=interp1(a1_grid,reshape(Vnext,[N_a1,N_r*N_S]),aprime_grid); % [N_aprime,N_r*N_S]
            Vsrc(isnan(Vsrc))=-Inf; % interp1 between a -Inf node and its neighbour gives NaN
        else
            Vsrc=reshape(Vnext,[N_a1,N_r*N_S]);
        end

        % rprime at the policy, for every d (then pick out the d of the policy)
        rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
        a1prime_jj=reshape(a1prime_idx(:,:,jj),[1,1,N_a1,N_r,N_S]);
        [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_GI(rprimeFn, n_d, d_gridvals, reshape(aprime_grid(a1prime_jj),size(a1prime_jj)), a1_grid, S_gridvals_J(:,:,jj), r_grid, rprimeFnParamsCell); % [N_dfull,1,N_a1,N_r,N_S]
        pickd=dfull_idx(:,:,jj)+pickdoffset; % [N_a,N_S]
        rlow=reshape(rprimeIndexes(pickd),[N_a*N_S,1]);
        plow=reshape(rprimeProbs(pickd),[N_a*N_S,1]);

        % the outcome in each Sprime
        baseindex=reshape(a1prime_idx(:,:,jj),[N_a*N_S,1])+N_aprime*(rlow-1)+N_aprime*N_r*(0:1:N_S-1); % [N_a*N_S,N_S]
        Vindex1=Vsrc(baseindex).*plow;
        Vindex1(repmat(plow==0,1,N_S))=0; % zero weight on lower point: stop -Inf*0 -> NaN
        Vindex2=Vsrc(baseindex+N_aprime).*(1-plow);
        Vindex2(repmat(plow==1,1,N_S))=0; % zero weight on upper point: stop -Inf*0 -> NaN
        U=Vindex1+Vindex2; % [N_a*N_S,N_S]

        % Rank-dependent expected utility: rank the outcomes of each row from best to worst, and weight them by the
        % differences of the probability weighting function at the decumulative probabilities (pi given this row's S)
        Mrows=N_a*N_S;
        Uinf=(U==-Inf);
        Ufin=U;
        Ufin(Uinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        [Usort,rankindex]=sort(Ufin,2,'descend'); % best to worst
        piRows=pi_S(Srow,:); % [rows,N_S], the objective probabilities of Sprime given this row's S
        pi_sort=piRows((1:1:Mrows)'+Mrows*(rankindex-1));
        pi_decum=cumsum(pi_sort,2); % probability of an outcome at least this good
        pi_decum(pi_decum>1)=1; % round-off in the cumulative sum
        pi_decum(cumsum(pi_sort,2,'reverse')==pi_sort)=1; % nothing of positive probability is worse than this outcome, so exactly one
        W_decum=vfoptions.probweightingFn(pi_decum,ProbWeightingFnParamsCell{:});
        decisionweights=diff([zeros(Mrows,1,'gpuArray'),W_decum],1,2);
        decisionweights(pi_sort==0)=0; % zero probability outcomes get exactly zero weight
        EVnextOfPolicy=sum(decisionweights.*Usort,2);
        EVnextOfPolicy(any(Uinf & piRows>0,2))=-Inf; % exact -Inf restoration (by objective probability)

        V(:,:,jj)=F_jj+beta*reshape(EVnextOfPolicy,[N_a,N_S]);
    end
end

%% Transforming Value Fn out of Kronecker Form
V=reshape(V,[n_a,n_S,N_j]);

end
