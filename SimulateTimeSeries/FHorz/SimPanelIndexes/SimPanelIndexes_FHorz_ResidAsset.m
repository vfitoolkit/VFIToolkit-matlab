function SimPanel=SimPanelIndexes_FHorz_ResidAsset(InitialDist,Policy,n_d,n_a,n_z,N_j,z_gridvals_J,pi_z_J, Parameters, simoptions)
% InitialDist should be on cpu, output is on cpu
% The simulation is done on the gpu: loop over ages, vectorised over the simoptions.numbersims simulations
%
% Intended to be called from SimPanelValues_FHorz_Case1()
%
% Residual asset: a=(a1,r), r is the last endogenous state. Policy is about d and a1prime; rprime=rprimeFn(d,a1prime,a1,z)
% is linearly interpolated onto r_grid, exactly as in StationaryDist_FHorz_ResidAsset (so the two put probability on
% the same points). Implemented: every combination of with/without z, e and semiz, with and without grid interpolation
% layer (with an e or a semiz, only one standard endogenous state).

if n_d(1)==0
    l_d=0;
else
    l_d=length(n_d);
end

N_z=prod(n_z);
if N_z==0
    l_z=0;
else
    l_z=length(n_z);
    cumsumpi_z_J=cumsum(gpuArray(pi_z_J),2);
end
N_e=prod(simoptions.n_e);
if N_e==0
    l_e=0;
else
    l_e=length(simoptions.n_e);
end
N_semiz=prod(simoptions.n_semiz);
if N_semiz==0
    l_semiz=0;
else
    l_semiz=length(simoptions.n_semiz);
end

cumsumInitialDistVec=cumsum(InitialDist(:))/sum(InitialDist(:)); % Note: by using (:) I can ignore what the original dimensions were

%% Setup related to residual asset
if isfield(simoptions,'rprimeFn')
    rprimeFn=simoptions.rprimeFn;
else
    error('To use an residual asset you must define simoptions.rprimeFn')
end
if ~isfield(simoptions,'a_grid')
    error('To use an residual asset you must define simoptions.a_grid')
end
if l_d>0 && ~isfield(simoptions,'d_grid')
    error('To use a residualasset with a decision variable you must define simoptions.d_grid, as rprimeFn is evaluated on the d grid')
elseif ~isfield(simoptions,'d_grid')
    simoptions.d_grid=[]; % n_d=0: the field is still dereferenced below, so it has to exist
end

% Split endogenous assets into the standard ones (a1) and the residual asset (r)
n_r=n_a(end);
n_a1=n_a(1:end-1);
l_a1=length(n_a1);
l_a=length(n_a);
N_a1=prod(n_a1);
N_r=prod(n_r);
N_a=N_a1*N_r;
a1_grid=gpuArray(simoptions.a_grid(1:sum(n_a1)));
r_grid=gpuArray(simoptions.a_grid(sum(n_a1)+1:end));

% rprimeFnParamNames: the first inputs of rprimeFn are (d,a1prime,a1,semiz,z,e)
temp=getAnonymousFnInputNames(rprimeFn);
if length(temp)>(l_d+l_a1+l_a1+l_semiz+l_z+l_e)
    rprimeFnParamNames={temp{l_d+l_a1+l_a1+l_semiz+l_z+l_e+1:end}};
else
    rprimeFnParamNames={};
end

%% With an e and/or a semiz (with or without z; with or without grid interpolation layer)
% The exogenous states are one joint state S=(semiz,z,e) [semiz fastest; any can be absent], and the transition
% probabilities are computed exactly as in StationaryDist_FHorz_ResidAsset.
if N_e>0 || N_semiz>0
    if l_a1>1
        error('residual assets with an e or a semiz only allow one standard endogenous state')
    end
    N_semizz=max(N_semiz,1);
    N_zz=max(N_z,1);
    N_ee=max(N_e,1);
    N_S=N_semizz*N_zz*N_ee;
    n_S=[];
    if N_semiz>0
        simoptions=SemiExogShockSetup_FHorz(n_d,N_j,simoptions.d_grid,Parameters,simoptions,3);
        % output: simoptions.semiz_gridvals_J, simoptions.pi_semiz_J
        cumsumpi_semiz_J=cumsum(gpuArray(simoptions.pi_semiz_J),2);
        n_S=[n_S,simoptions.n_semiz];
    end
    if N_z>0
        n_S=[n_S,n_z];
    end
    if N_e>0
        cumsumpi_e_J=cumsum(gpuArray(simoptions.pi_e_J),1);
        n_S=[n_S,simoptions.n_e];
    end
    S_gridvals_J=zeros(N_S,length(n_S),N_j,'gpuArray');
    for jj=1:N_j
        S_vals=[];
        N_sofar=1;
        if N_semiz>0
            S_vals=simoptions.semiz_gridvals_J(:,:,jj);
            N_sofar=N_semiz;
        end
        if N_z>0
            S_vals=[repmat(S_vals,N_z,1),repelem(z_gridvals_J(:,:,jj),N_sofar,1)];
            N_sofar=N_sofar*N_z;
        end
        if N_e>0
            S_vals=[repmat(S_vals,N_e,1),repelem(simoptions.e_gridvals_J(:,:,jj),N_sofar,1)];
        end
        S_gridvals_J(:,:,jj)=S_vals;
    end

    Policy=reshape(Policy,[size(Policy,1),N_a,N_S,N_j]);

    % the joint index of all of d (for the rprime arrays), and of dsemiz (for the transitions of semiz)
    if l_d==0
        N_dfull=1; % singular first dimension of the rprime arrays
        d_gridvals=[];
    else
        N_dfull=prod(n_d);
        d_gridvals=CreateGridvals(n_d,gpuArray(simoptions.d_grid),1);
    end
    dfull_idx=ones(N_a,N_S,N_j,'gpuArray');
    if l_d>0
        cumprods_d=[1, cumprod(n_d(1:end-1))];
        for ii=1:l_d
            dfull_idx=dfull_idx+cumprods_d(ii)*(reshape(Policy(ii,:,:,:),[N_a,N_S,N_j])-1);
        end
    end
    if N_semiz>0
        if ~isfield(simoptions,'l_dsemiz')
            simoptions.l_dsemiz=1; % by default, only one decision variable influences the semi-exogenous state
        end
        n_dsemiz=n_d(end-simoptions.l_dsemiz+1:end);
        Policy_dsemiexo=ones(N_a,N_S,N_j,'gpuArray');
        cumprods_dsemiz=[1, cumprod(n_dsemiz(1:end-1))];
        for ii=1:simoptions.l_dsemiz
            Policy_dsemiexo=Policy_dsemiexo+cumprods_dsemiz(ii)*(reshape(Policy(l_d-simoptions.l_dsemiz+ii,:,:,:),[N_a,N_S,N_j])-1);
        end
    end
    % Policy for a1prime (the lower grid point, if using grid interpolation layer), and the a1prime at which rprime is evaluated
    Policy_a1prime=reshape(Policy(l_d+1,:,:,:),[N_a,N_S,1,N_j]);
    if simoptions.gridinterplayer==1
        n2short=simoptions.ngridinterp;
        a1prime_grid=interp1(1:1:n_a1(1),a1_grid,linspace(1,n_a1(1),n_a1(1)+(n_a1(1)-1)*n2short));
        a1primeval_idx=(reshape(Policy(l_d+1,:,:,:),[N_a,N_S,N_j])-1)*(n2short+1)+reshape(Policy(l_d+2,:,:,:),[N_a,N_S,N_j]); % fine index
    else
        a1prime_grid=a1_grid';
        a1primeval_idx=reshape(Policy(l_d+1,:,:,:),[N_a,N_S,N_j]);
    end
    pickdoffset=N_dfull*((0:1:N_a-1)'+N_a*(0:1:N_S-1)); % [N_a,N_S]

    % Policy for rprime: lower grid point, and probability of the lower grid point
    Policy_rprime=zeros(N_a,N_S,1,N_j,'gpuArray');
    rprimeProbs_J=zeros(N_a,N_S,1,N_j,'gpuArray');
    for jj=1:N_j
        rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
        a1primeval_jj=reshape(a1primeval_idx(:,:,jj),[1,1,N_a1,N_r,N_S]);
        [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_GI(rprimeFn, n_d, d_gridvals, reshape(a1prime_grid(a1primeval_jj),size(a1primeval_jj)), a1_grid, S_gridvals_J(:,:,jj), r_grid, rprimeFnParamsCell); % [N_dfull,1,N_a1,N_r,N_S]
        pickd=dfull_idx(:,:,jj)+pickdoffset; % [N_a,N_S]
        Policy_rprime(:,:,1,jj)=reshape(rprimeIndexes(pickd),[N_a,N_S]);
        rprimeProbs_J(:,:,1,jj)=reshape(rprimeProbs(pickd),[N_a,N_S]);
    end

    if simoptions.gridinterplayer==0
        % Two points: (a1prime, lower rprime) and (a1prime, upper rprime)
        N_probs=2;
        Policy_aprime=zeros(N_a,N_S,N_probs,N_j,'gpuArray');
        Policy_aprime(:,:,1,:)=Policy_a1prime+N_a1*(Policy_rprime-1);
        Policy_aprime(:,:,2,:)=Policy_a1prime+N_a1*Policy_rprime;
        PolicyProbs=zeros(N_a,N_S,N_probs,N_j,'gpuArray');
        PolicyProbs(:,:,1,:)=rprimeProbs_J;
        PolicyProbs(:,:,2,:)=1-rprimeProbs_J;
    else
        % Probability of the upper a1prime grid point, with the L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
        L2index=Policy(l_d+2,:,:,:);
        L2flag=Policy(end,:,:,:);
        L2index(L2flag==1)=1;                        % force all weight to lower grid point
        L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
        aprimeProbs_upper=reshape(shiftdim((L2index-1)/(simoptions.ngridinterp+1),1),[N_a,N_S,1,N_j]); % probability of upper grid point
        % Four points: (lower a1prime, lower rprime), (lower a1prime, upper rprime), (upper a1prime, lower rprime), (upper a1prime, upper rprime)
        N_probs=4;
        Policy_aprime=zeros(N_a,N_S,N_probs,N_j,'gpuArray');
        Policy_aprime(:,:,1,:)=Policy_a1prime+N_a1*(Policy_rprime-1);
        Policy_aprime(:,:,2,:)=Policy_a1prime+N_a1*Policy_rprime;
        Policy_aprime(:,:,3,:)=Policy_a1prime+1+N_a1*(Policy_rprime-1);
        Policy_aprime(:,:,4,:)=Policy_a1prime+1+N_a1*Policy_rprime;
        PolicyProbs=zeros(N_a,N_S,N_probs,N_j,'gpuArray');
        PolicyProbs(:,:,1,:)=(1-aprimeProbs_upper).*rprimeProbs_J;
        PolicyProbs(:,:,2,:)=(1-aprimeProbs_upper).*(1-rprimeProbs_J);
        PolicyProbs(:,:,3,:)=aprimeProbs_upper.*rprimeProbs_J;
        PolicyProbs(:,:,4,:)=aprimeProbs_upper.*(1-rprimeProbs_J);
    end
    CumPolicyProbs=cumsum(PolicyProbs,3);

    %% Simulate: loop over ages, vectorised over the simulations
    % Get seedpoints from InitialDist
    if simoptions.lowmemory==0
        seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
    else % simoptions.lowmemory==1
        seedpointind=zeros(1,simoptions.numbersims);
        parfor ii=1:simoptions.numbersims
            [~,ind_ii]=max(cumsumInitialDistVec>rand(1,1));
            seedpointind(ii)=ind_ii;
        end
    end
    if numel(InitialDist)==N_a*N_S % Has just been given for age j=1
        seedpoints=[ind2sub_vec_homemade([N_a,N_S],seedpointind'),ones(simoptions.numbersims,1)];
    else  % Distribution across ages as well
        seedpoints=[ind2sub_vec_homemade([N_a,N_S,N_j],seedpointind')];
    end
    seedpoints=gather(floor(seedpoints)); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.

    % Each simulation is recorded from its initial age for simoptions.simperiods periods (or to N_j); before its
    % initial age it just holds its seedpoint.
    initialage=seedpoints(:,3); % j in (a,S,j)
    lastage=min(initialage+simoptions.simperiods,N_j);
    jjstart=min(initialage);
    jjend=max(lastage);
    initialage=gpuArray(initialage);
    lastage=gpuArray(lastage);
    currstate_a=gpuArray(seedpoints(:,1));
    currstate_S=gpuArray(seedpoints(:,2));
    SimPanel=nan(simoptions.numbersims,N_j,3,'gpuArray'); % (ii,j,[a,S,j])
    for jj=jjstart:jjend
        SimPanel(:,jj,1)=currstate_a;
        SimPanel(:,jj,2)=currstate_S;
        if jj<jjend
            started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
            currstate_ind=currstate_a+N_a*(currstate_S-1); % index of the current (a,S) on [N_a,N_S]
            probindex=min(1+sum(CumPolicyProbs(currstate_ind+N_a*N_S*(0:1:N_probs-1)+N_a*N_S*N_probs*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs); % CumPolicyProbs is [N_a,N_S,N_probs,N_j]
            aprime=Policy_aprime(currstate_ind+N_a*N_S*(probindex-1)+N_a*N_S*N_probs*(jj-1));
            % split S into (semiz,z,e), draw each of their next period values, and put them back together
            currstate_semiz=rem(currstate_S-1,N_semizz)+1;
            currstate_z=rem(floor((currstate_S-1)/N_semizz),N_zz)+1;
            Sprime=ones(simoptions.numbersims,1,'gpuArray');
            if N_semiz>0
                dsemizind=Policy_dsemiexo(currstate_ind+N_a*N_S*(jj-1));
                semizprime=min(1+sum(cumsumpi_semiz_J(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(dsemizind-1)+N_semiz*N_semiz*size(cumsumpi_semiz_J,3)*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz_J is [N_semiz,N_semizprime,N_dsemiz,N_j]
                Sprime=semizprime;
            end
            if N_z>0
                zprime=min(1+sum(cumsumpi_z_J(currstate_z,:,jj)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                Sprime=Sprime+N_semizz*(zprime-1);
            end
            if N_e>0
                eprime=min(1+sum(cumsumpi_e_J(:,jj+1)'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e); % the e realized in period jj+1
                Sprime=Sprime+N_semizz*N_zz*(eprime-1);
            end
            currstate_a(started)=aprime(started);
            currstate_S(started)=Sprime(started);
        end
    end
    SimPanel(:,:,3)=repmat(1:N_j,simoptions.numbersims,1); % j
    SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,3))=NaN; % only ages initialage to lastage are recorded
    SimPanel=gather(permute(SimPanel,[3,2,1])); % [3,N_j,numbersims]

    if simoptions.simpanelindexkron==0 % Convert results out of kron
        l_S=length(n_S);
        SimPanelKron=reshape(SimPanel,[3,N_j*simoptions.numbersims]);
        SimPanel=nan(l_a+l_S+1,N_j*simoptions.numbersims); % (a,S,j)
        SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
        SimPanel(l_a+1:l_a+l_S,:)=ind2sub_vec_homemade(n_S,SimPanelKron(2,:)')'; % semiz,z,e
        SimPanel(end,:)=SimPanelKron(3,:); % j
        SimPanel=reshape(SimPanel,[l_a+l_S+1,N_j,simoptions.numbersims]);
    end
    return
end

%%
if N_z==0
    Policy=reshape(Policy,[size(Policy,1),N_a,1,N_j]);
    N_zz=1; % singular z dimension
else
    Policy=reshape(Policy,[size(Policy,1),N_a,N_z,N_j]);
    N_zz=N_z;
end

%% Residual asset transitions
% Policy for a1prime (the lower grid point, if using grid interpolation layer)
if l_a1==1
    Policy_a1prime=shiftdim(Policy(l_d+1,:,:,:),1);
elseif l_a1==2
    Policy_a1prime=shiftdim(Policy(l_d+1,:,:,:)+n_a1(1)*(Policy(l_d+2,:,:,:)-1),1);
elseif l_a1==3
    Policy_a1prime=shiftdim(Policy(l_d+1,:,:,:)+n_a1(1)*(Policy(l_d+2,:,:,:)-1)+n_a1(1)*n_a1(2)*(Policy(l_d+3,:,:,:)-1),1);
elseif l_a1==4
    Policy_a1prime=shiftdim(Policy(l_d+1,:,:,:)+n_a1(1)*(Policy(l_d+2,:,:,:)-1)+n_a1(1)*n_a1(2)*(Policy(l_d+3,:,:,:)-1)+n_a1(1)*n_a1(2)*n_a1(3)*(Policy(l_d+4,:,:,:)-1),1);
end
Policy_a1prime=reshape(Policy_a1prime,[N_a,N_zz,1,N_j]);

% Policy for rprime: lower grid point, and probability of the lower grid point
Policy_rprime=zeros(N_a,N_zz,1,N_j,'gpuArray');
rprimeProbs_J=zeros(N_a,N_zz,1,N_j,'gpuArray');
if simoptions.gridinterplayer==0
    for jj=1:N_j
        rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
        if N_z==0
            [rprimeIndexes, rprimeProbs]=CreaterprimePolicyResidualAsset_Case1(Policy(:,:,:,jj),rprimeFn, n_d, n_a1, n_r, 0, gpuArray(simoptions.d_grid), a1_grid, r_grid, [], rprimeFnParamsCell);
        else
            [rprimeIndexes, rprimeProbs]=CreaterprimePolicyResidualAsset_Case1(Policy(:,:,:,jj),rprimeFn, n_d, n_a1, n_r, n_z, gpuArray(simoptions.d_grid), a1_grid, r_grid, z_gridvals_J(:,:,jj), rprimeFnParamsCell);
        end
        % rprimeIndexes is [N_a,N_zz], rprimeProbs is [N_a,N_zz]
        Policy_rprime(:,:,1,jj)=rprimeIndexes;
        rprimeProbs_J(:,:,1,jj)=rprimeProbs;
    end

    % Two points: (a1prime, lower rprime) and (a1prime, upper rprime)
    N_probs=2;
    Policy_aprime=zeros(N_a,N_zz,N_probs,N_j,'gpuArray');
    Policy_aprime(:,:,1,:)=Policy_a1prime+N_a1*(Policy_rprime-1);
    Policy_aprime(:,:,2,:)=Policy_a1prime+N_a1*Policy_rprime;
    PolicyProbs=zeros(N_a,N_zz,N_probs,N_j,'gpuArray');
    PolicyProbs(:,:,1,:)=rprimeProbs_J;
    PolicyProbs(:,:,2,:)=1-rprimeProbs_J;

elseif simoptions.gridinterplayer==1
    if l_a1>1
        error('grid interpolation layer with residual assets only allows one standard endogenous state')
    end
    % Policy is (d, a1prime lower grid point, L2 index from 1 to ngridinterp+2, L2flag)
    % rprime is evaluated at the fine a1prime (the one that was chosen) and this period's z, exactly as in StationaryDist_FHorz_ResidAsset
    n2short=simoptions.ngridinterp;
    a1prime_grid=interp1(1:1:n_a1(1),a1_grid,linspace(1,n_a1(1),n_a1(1)+(n_a1(1)-1)*n2short));
    if l_d==0
        N_d=1; % singular first dimension of the rprime arrays
        d_gridvals=[];
        d_idx=ones(N_a,N_zz,N_j,'gpuArray');
    else
        N_d=prod(n_d);
        d_gridvals=CreateGridvals(n_d,gpuArray(simoptions.d_grid),1);
        d_idx=ones(N_a,N_zz,N_j,'gpuArray');
        cumprods_d=[1, cumprod(n_d(1:end-1))];
        for ii=1:l_d
            d_idx=d_idx+cumprods_d(ii)*(reshape(Policy(ii,:,:,:),[N_a,N_zz,N_j])-1);
        end
    end
    a1primefine_idx=(reshape(Policy(l_d+1,:,:,:),[N_a,N_zz,N_j])-1)*(n2short+1)+reshape(Policy(l_d+2,:,:,:),[N_a,N_zz,N_j]); % [N_a,N_zz,N_j]
    pickdoffset=N_d*((0:1:N_a-1)'+N_a*(0:1:N_zz-1)); % [N_a,N_zz]

    for jj=1:N_j
        rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
        a1primefine=reshape(a1primefine_idx(:,:,jj),[1,1,N_a1,N_r,N_zz]);
        if N_z==0
            [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_GI_noz(rprimeFn, n_d, d_gridvals, a1prime_grid(a1primefine), a1_grid, r_grid, rprimeFnParamsCell); % [N_d,1,N_a1,N_r]
        else
            [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_GI(rprimeFn, n_d, d_gridvals, a1prime_grid(a1primefine), a1_grid, z_gridvals_J(:,:,jj), r_grid, rprimeFnParamsCell); % [N_d,1,N_a1,N_r,N_z]
        end
        pickd=d_idx(:,:,jj)+pickdoffset; % [N_a,N_zz]
        Policy_rprime(:,:,1,jj)=reshape(rprimeIndexes(pickd),[N_a,N_zz]);
        rprimeProbs_J(:,:,1,jj)=reshape(rprimeProbs(pickd),[N_a,N_zz]);
    end

    % Probability of the upper a1prime grid point, with the L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
    L2index=Policy(l_d+2,:,:,:);
    L2flag=Policy(end,:,:,:);
    L2index(L2flag==1)=1;                        % force all weight to lower grid point
    L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
    aprimeProbs_upper=reshape(shiftdim((L2index-1)/(simoptions.ngridinterp+1),1),[N_a,N_zz,1,N_j]); % probability of upper grid point

    % Four points: (lower a1prime, lower rprime), (lower a1prime, upper rprime), (upper a1prime, lower rprime), (upper a1prime, upper rprime)
    N_probs=4;
    Policy_aprime=zeros(N_a,N_zz,N_probs,N_j,'gpuArray');
    Policy_aprime(:,:,1,:)=Policy_a1prime+N_a1*(Policy_rprime-1);
    Policy_aprime(:,:,2,:)=Policy_a1prime+N_a1*Policy_rprime;
    Policy_aprime(:,:,3,:)=Policy_a1prime+1+N_a1*(Policy_rprime-1);
    Policy_aprime(:,:,4,:)=Policy_a1prime+1+N_a1*Policy_rprime;
    PolicyProbs=zeros(N_a,N_zz,N_probs,N_j,'gpuArray');
    PolicyProbs(:,:,1,:)=(1-aprimeProbs_upper).*rprimeProbs_J;
    PolicyProbs(:,:,2,:)=(1-aprimeProbs_upper).*(1-rprimeProbs_J);
    PolicyProbs(:,:,3,:)=aprimeProbs_upper.*rprimeProbs_J;
    PolicyProbs(:,:,4,:)=aprimeProbs_upper.*(1-rprimeProbs_J);
end
CumPolicyProbs=cumsum(PolicyProbs,3);

%% Simulations are done on gpu (loop over ages, vectorised over the simulations)
Policy_aprime=gpuArray(Policy_aprime);
CumPolicyProbs=gpuArray(CumPolicyProbs);

if N_z==0 % No z, No e
    Policy_aprime=reshape(Policy_aprime,[N_a,N_probs,N_j]);
    CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_probs,N_j]);

    % Get seedpoints from InitialDist
    if simoptions.lowmemory==0
        seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
    else % simoptions.lowmemory==1
        seedpointind=zeros(1,simoptions.numbersims);
        parfor ii=1:simoptions.numbersims
            [~,ind_ii]=max(cumsumInitialDistVec>rand(1,1));
            seedpointind(ii)=ind_ii;
        end
    end
    if numel(InitialDist)==N_a % Has just been given for age j=1
        seedpoints=[ind2sub_vec_homemade(N_a,seedpointind'),ones(simoptions.numbersims,1)];
    else  % Distribution across ages as well
        seedpoints=[ind2sub_vec_homemade([N_a,N_j],seedpointind')]; %,ones(simoptions.numbersims,1)];
    end
    seedpoints=gather(floor(seedpoints)); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.

    % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
    % Simulate: loop over ages, vectorised over the simulations. Each simulation is recorded from its initial age for
    % simoptions.simperiods periods (or to N_j); before its initial age it just holds its seedpoint.
    initialage=seedpoints(:,2); % j in (a,j)
    lastage=min(initialage+simoptions.simperiods,N_j);
    jjstart=min(initialage);
    jjend=max(lastage);
    initialage=gpuArray(initialage);
    lastage=gpuArray(lastage);
    currstate_a=gpuArray(seedpoints(:,1));
    SimPanel=nan(simoptions.numbersims,N_j,2,'gpuArray'); % (ii,j,[a,j])
    N_probs_sim=size(CumPolicyProbs,2); % number of points the policy puts probability on
    for jj=jjstart:jjend
        SimPanel(:,jj,1)=currstate_a;
        if jj<jjend
            started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
            currstate_ind=currstate_a;
            probindex=min(1+sum(CumPolicyProbs(currstate_ind+N_a*(0:1:N_probs_sim-1)+N_a*N_probs_sim*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_probs,N_j]
            aprime=Policy_aprime(currstate_ind+N_a*(probindex-1)+N_a*N_probs_sim*(jj-1));
            currstate_a(started)=aprime(started);
        end
    end
    SimPanel(:,:,2)=repmat(1:N_j,simoptions.numbersims,1); % j
    SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,2))=NaN; % only ages initialage to lastage are recorded
    SimPanel=gather(permute(SimPanel,[3,2,1])); % [2,N_j,numbersims]

    if simoptions.simpanelindexkron==0 % Convert results out of kron
        SimPanelKron=reshape(SimPanel,[2,N_j*simoptions.numbersims]);
        SimPanel=nan(l_a+1,N_j*simoptions.numbersims); % (a,j)

        SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
        SimPanel(end,:)=SimPanelKron(2,:); % j

        SimPanel=reshape(SimPanel,[l_a+1,N_j,simoptions.numbersims]);
    end

else % z, no e
    Policy_aprime=reshape(Policy_aprime,[N_a,N_z,N_probs,N_j]);
    CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_z,N_probs,N_j]);

    % Get seedpoints from InitialDist
    if simoptions.lowmemory==0
        seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
    else % simoptions.lowmemory==1
        seedpointind=zeros(1,simoptions.numbersims);
        parfor ii=1:simoptions.numbersims
            [~,ind_ii]=max(cumsumInitialDistVec>rand(1,1));
            seedpointind(ii)=ind_ii;
        end
    end
    if numel(InitialDist)==N_a*N_z % Has just been given for age j=1
        seedpoints=[ind2sub_vec_homemade([N_a,N_z],seedpointind'),ones(simoptions.numbersims,1)];
    else  % Distribution across ages as well
        seedpoints=[ind2sub_vec_homemade([N_a,N_z,N_j],seedpointind')]; %,ones(simoptions.numbersims,1)];
    end
    seedpoints=gather(floor(seedpoints)); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.

    % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
    % Simulate: loop over ages, vectorised over the simulations. Each simulation is recorded from its initial age for
    % simoptions.simperiods periods (or to N_j); before its initial age it just holds its seedpoint.
    initialage=seedpoints(:,3); % j in (a,z,j)
    lastage=min(initialage+simoptions.simperiods,N_j);
    jjstart=min(initialage);
    jjend=max(lastage);
    initialage=gpuArray(initialage);
    lastage=gpuArray(lastage);
    currstate_a=gpuArray(seedpoints(:,1));
    currstate_z=gpuArray(seedpoints(:,2));
    SimPanel=nan(simoptions.numbersims,N_j,3,'gpuArray'); % (ii,j,[a,z,j])
    N_probs_sim=size(CumPolicyProbs,3); % number of points the policy puts probability on
    for jj=jjstart:jjend
        SimPanel(:,jj,1)=currstate_a;
        SimPanel(:,jj,2)=currstate_z;
        if jj<jjend
            started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
            currstate_ind=currstate_a+N_a*(currstate_z-1); % index of the current (a,z) on [N_a,N_z]
            probindex=min(1+sum(CumPolicyProbs(currstate_ind+N_a*N_z*(0:1:N_probs_sim-1)+N_a*N_z*N_probs_sim*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_z,N_probs,N_j]
            aprime=Policy_aprime(currstate_ind+N_a*N_z*(probindex-1)+N_a*N_z*N_probs_sim*(jj-1));
            zprime=min(1+sum(cumsumpi_z_J(currstate_z,:,jj)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
            currstate_a(started)=aprime(started);
            currstate_z(started)=zprime(started);
        end
    end
    SimPanel(:,:,3)=repmat(1:N_j,simoptions.numbersims,1); % j
    SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,3))=NaN; % only ages initialage to lastage are recorded
    SimPanel=gather(permute(SimPanel,[3,2,1])); % [3,N_j,numbersims]

    if simoptions.simpanelindexkron==0 % Convert results out of kron
        SimPanelKron=reshape(SimPanel,[3,N_j*simoptions.numbersims]);
        SimPanel=nan(l_a+l_z+1,N_j*simoptions.numbersims); % (a,z,j)

        SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
        SimPanel(l_a+1:l_a+l_z,:)=ind2sub_vec_homemade(n_z,SimPanelKron(2,:)')'; % z
        SimPanel(end,:)=SimPanelKron(3,:); % j

        SimPanel=reshape(SimPanel,[l_a+l_z+1,N_j,simoptions.numbersims]);
    end
end


end
