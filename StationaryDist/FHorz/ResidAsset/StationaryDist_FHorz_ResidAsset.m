function StationaryDist=StationaryDist_FHorz_ResidAsset(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,z_gridvals_J,pi_z_J,Parameters,simoptions)


%% Setup related to experience asset
if ~isfield(simoptions,'gpusparse')
    simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
end
if isfield(simoptions,'rprimeFn')
    rprimeFn=simoptions.rprimeFn;
else
    error('To use an residual asset you must define simoptions.rprimeFn')
end
if ~isfield(simoptions,'a_grid')
    error('To use an residual asset you must define simoptions.a_grid')
end

n_r=n_a(end);
n_a=n_a(1:end-1);

a_grid=gpuArray(simoptions.a_grid(1:sum(n_a)));
r_grid=gpuArray(simoptions.a_grid(sum(n_a)+1:end));

% rprimeFnParamNames in same fashion
if n_d(1)==0
    l_d=0;
else
    l_d=length(n_d);
end
l_a=length(n_a);
if prod(n_z)==0
    l_z=0;
else
    l_z=length(n_z);
end
if prod(simoptions.n_semiz)==0
    l_semiz=0;
else
    l_semiz=length(simoptions.n_semiz);
end
if prod(simoptions.n_e)==0
    l_e=0;
else
    l_e=length(simoptions.n_e);
end
% Note: rprimeFn takes (d,a1prime,a1,semiz,z,e) -- the same states as the ReturnFn MINUS the
% residual asset itself. This must stay in step with the copy in ValueFnIter_FHorz_ResidAsset.
temp=getAnonymousFnInputNames(rprimeFn);
if length(temp)>(l_d+l_a+l_a+l_semiz+l_z+l_e)
    rprimeFnParamNames={temp{l_d+l_a+l_a+l_semiz+l_z+l_e+1:end}}; % the first inputs will always be (d,a1prime,a1,semiz,z,e)
else
    rprimeFnParamNames={};
end

N_e=prod(simoptions.n_e);
N_z=prod(n_z);

% simoptions.z_grid and simoptions.d_grid are needed to evaluate rprimeFn. Checked here rather
% than at the top of the file because both checks have to be conditional on the model actually
% having the state/decision, and n_z/n_d are not reduced to counts until this point.
if N_z>0 && ~isfield(simoptions,'z_grid')
    % StationaryDist_FHorz_Case1 only builds z_gridvals_J when simoptions.z_grid is set, so
    % without it z_gridvals_J arrives empty and rprimeFn cannot be evaluated.
    error('To use a residualasset with N_z>0 you must define simoptions.z_grid, as rprimeFn is evaluated on the z grid. Note the value function side does not need this (it builds its own gridvals from the z_grid passed as an argument), so a model that solves fine will still fail here.')
end
if l_d>0 && ~isfield(simoptions,'d_grid')
    error('To use a residualasset with a decision variable you must define simoptions.d_grid, as rprimeFn is evaluated on the d grid')
elseif ~isfield(simoptions,'d_grid')
    simoptions.d_grid=[]; % n_d=0: the field is still dereferenced below, so it has to exist
end

%% With an e and/or a semiz (with or without z; with or without grid interpolation layer)
% The exogenous states are one joint state S=(bz,e), where bz is the markov part (semiz,z) [semiz fastest; either can
% be absent]. rprime is evaluated at the policy (the fine aprime, with grid interpolation layer) and this period's S,
% exactly as in ValueFnIter_FHorz_ResidAsset_*e_raw and ValueFnIter_FHorz_ResidAssetSemiExo_*ze_raw.
N_semiz=prod(simoptions.n_semiz);
if N_e>0 || N_semiz>0
    if l_a>1
        error('residual assets with an e or a semiz only allow one standard endogenous state')
    end
    N_a=prod(n_a);
    N_r=prod(n_r);

    if N_semiz==0
        if N_z==0
            N_bz=1; % no markov part
            n_bz=[];
        else
            N_bz=N_z;
            n_bz=n_z;
        end
    else
        if N_z==0
            N_bz=N_semiz;
            n_bz=simoptions.n_semiz;
        else
            N_bz=N_semiz*N_z;
            n_bz=[simoptions.n_semiz,n_z];
        end
    end
    if N_e==0
        N_ee=1;
        n_S=n_bz;
    else
        N_ee=N_e;
        n_S=[n_bz,simoptions.n_e];
    end
    N_S=N_bz*N_ee;
    S_gridvals_J=zeros(N_S,length(n_S),N_j,'gpuArray');
    for jj=1:N_j
        if N_semiz==0 && N_z==0
            bz_gridvals=[]; % no markov part
        elseif N_semiz==0
            bz_gridvals=z_gridvals_J(:,:,jj);
        elseif N_z==0
            bz_gridvals=simoptions.semiz_gridvals_J(:,:,jj);
        else
            bz_gridvals=[repmat(simoptions.semiz_gridvals_J(:,:,jj),N_z,1),repelem(z_gridvals_J(:,:,jj),N_semiz,1)];
        end
        if N_e==0
            S_gridvals_J(:,:,jj)=bz_gridvals;
        elseif N_semiz==0 && N_z==0
            S_gridvals_J(:,:,jj)=simoptions.e_gridvals_J(:,:,jj);
        else
            S_gridvals_J(:,:,jj)=[repmat(bz_gridvals,N_e,1),repelem(simoptions.e_gridvals_J(:,:,jj),N_bz,1)];
        end
    end

    jequaloneDist=gpuArray(jequaloneDist); % make sure it is on gpu
    jequaloneDist=reshape(jequaloneDist,[N_a*N_r*N_S,1]);
    Policy=reshape(Policy,[size(Policy,1),N_a*N_r,N_S,N_j]);

    % the joint index of all of d (for the rprime arrays), and of dsemiz (for the transitions of semiz)
    if l_d==0
        N_dfull=1; % singular first dimension of the rprime arrays
        d_gridvals=[];
    else
        N_dfull=prod(n_d);
        d_gridvals=CreateGridvals(n_d,gpuArray(simoptions.d_grid),1);
    end
    dfull_idx=ones(N_a*N_r,N_S,N_j,'gpuArray');
    if l_d>0
        cumprods_d=[1, cumprod(n_d(1:end-1))];
        for ii=1:l_d
            dfull_idx=dfull_idx+cumprods_d(ii)*(reshape(Policy(ii,:,:,:),[N_a*N_r,N_S,N_j])-1);
        end
    end
    if N_semiz>0
        if ~isfield(simoptions,'l_dsemiz')
            simoptions.l_dsemiz=1; % by default, only one decision variable influences the semi-exogenous state
        end
        n_dsemiz=n_d(end-simoptions.l_dsemiz+1:end);
        N_dsemiz=prod(n_dsemiz);
        Policy_dsemiexo=ones(N_a*N_r,N_S,N_j,'gpuArray');
        cumprods_dsemiz=[1, cumprod(n_dsemiz(1:end-1))];
        for ii=1:simoptions.l_dsemiz
            Policy_dsemiexo=Policy_dsemiexo+cumprods_dsemiz(ii)*(reshape(Policy(l_d-simoptions.l_dsemiz+ii,:,:,:),[N_a*N_r,N_S,N_j])-1);
        end
    end
    % Policy for aprime (the lower grid point, if using grid interpolation layer), and the aprime at which rprime is evaluated
    Policy_aprime=reshape(Policy(l_d+1,:,:,:),[N_a*N_r,N_S,1,N_j]);
    if simoptions.gridinterplayer==1
        n2short=simoptions.ngridinterp;
        aprime_grid=interp1(1:1:n_a(1),a_grid,linspace(1,n_a(1),n_a(1)+(n_a(1)-1)*n2short));
        aprimeval_idx=(reshape(Policy(l_d+1,:,:,:),[N_a*N_r,N_S,N_j])-1)*(n2short+1)+reshape(Policy(l_d+2,:,:,:),[N_a*N_r,N_S,N_j]); % fine index
    else
        aprime_grid=a_grid';
        aprimeval_idx=reshape(Policy(l_d+1,:,:,:),[N_a*N_r,N_S,N_j]);
    end
    pickdoffset=N_dfull*((0:1:N_a*N_r-1)'+N_a*N_r*(0:1:N_S-1)); % [N_a*N_r,N_S]

    % Policy for rprime: lower grid point, and probability of the lower grid point
    Policy_rprime=zeros(N_a*N_r,N_S,1,N_j,'gpuArray');
    rprimeProbs_J=zeros(N_a*N_r,N_S,1,N_j,'gpuArray');
    for jj=1:N_j
        rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
        aprimeval_jj=reshape(aprimeval_idx(:,:,jj),[1,1,N_a,N_r,N_S]);
        [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_GI(rprimeFn, n_d, d_gridvals, reshape(aprime_grid(aprimeval_jj),size(aprimeval_jj)), a_grid, S_gridvals_J(:,:,jj), r_grid, rprimeFnParamsCell); % [N_dfull,1,N_a,N_r,N_S]
        pickd=dfull_idx(:,:,jj)+pickdoffset; % [N_a*N_r,N_S]
        Policy_rprime(:,:,1,jj)=reshape(rprimeIndexes(pickd),[N_a*N_r,N_S]);
        rprimeProbs_J(:,:,1,jj)=reshape(rprimeProbs(pickd),[N_a*N_r,N_S]);
    end

    if simoptions.gridinterplayer==0
        % Two points: (aprime, lower rprime) and (aprime, upper rprime)
        N_probs=2;
        Policy_arprime=zeros(N_a*N_r,N_S,N_probs,N_j,'gpuArray');
        Policy_arprime(:,:,1,:)=Policy_aprime+N_a*(Policy_rprime-1);
        Policy_arprime(:,:,2,:)=Policy_aprime+N_a*Policy_rprime;
        PolicyProbs=zeros(N_a*N_r,N_S,N_probs,N_j,'gpuArray');
        PolicyProbs(:,:,1,:)=rprimeProbs_J;
        PolicyProbs(:,:,2,:)=1-rprimeProbs_J;
    else
        % Probability of the upper aprime grid point, with the L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
        L2index=Policy(l_d+2,:,:,:);
        L2flag=Policy(end,:,:,:);
        L2index(L2flag==1)=1;                        % force all weight to lower grid point
        L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
        aprimeProbs_upper=reshape(shiftdim((L2index-1)/(simoptions.ngridinterp+1),1),[N_a*N_r,N_S,1,N_j]); % probability of upper grid point
        % Four points: (lower aprime, lower rprime), (lower aprime, upper rprime), (upper aprime, lower rprime), (upper aprime, upper rprime)
        N_probs=4;
        Policy_arprime=zeros(N_a*N_r,N_S,N_probs,N_j,'gpuArray');
        Policy_arprime(:,:,1,:)=Policy_aprime+N_a*(Policy_rprime-1);
        Policy_arprime(:,:,2,:)=Policy_aprime+N_a*Policy_rprime;
        Policy_arprime(:,:,3,:)=Policy_aprime+1+N_a*(Policy_rprime-1);
        Policy_arprime(:,:,4,:)=Policy_aprime+1+N_a*Policy_rprime;
        PolicyProbs=zeros(N_a*N_r,N_S,N_probs,N_j,'gpuArray');
        PolicyProbs(:,:,1,:)=(1-aprimeProbs_upper).*rprimeProbs_J;
        PolicyProbs(:,:,2,:)=(1-aprimeProbs_upper).*(1-rprimeProbs_J);
        PolicyProbs(:,:,3,:)=aprimeProbs_upper.*rprimeProbs_J;
        PolicyProbs(:,:,4,:)=aprimeProbs_upper.*(1-rprimeProbs_J);
    end

    if N_semiz==0
        if N_z==0 % just e
            StationaryDist=StationaryDist_FHorz_Iteration_nProbs_noz_e_raw(jequaloneDist,AgeWeightParamNames,Policy_arprime,PolicyProbs,N_probs,N_a*N_r,N_e,N_j,simoptions.pi_e_J,Parameters,simoptions.gpusparse);
        else % both z and e
            StationaryDist=StationaryDist_FHorz_Iteration_nProbs_e_raw(jequaloneDist,AgeWeightParamNames,Policy_arprime,PolicyProbs,N_probs,N_a*N_r,N_z,N_e,N_j,pi_z_J,simoptions.pi_e_J,Parameters,simoptions.gpusparse);
        end
    else
        if N_z==0 && N_e==0
            StationaryDist=StationaryDist_FHorz_Iteration_SemiExo_nProbs_noz_raw(jequaloneDist,AgeWeightParamNames,Policy_dsemiexo,Policy_arprime,PolicyProbs,N_probs,N_dsemiz,N_a*N_r,N_semiz,N_j,simoptions.pi_semiz_J,Parameters,simoptions.gpusparse);
        elseif N_e==0
            StationaryDist=StationaryDist_FHorz_Iteration_SemiExo_nProbs_raw(jequaloneDist,AgeWeightParamNames,Policy_dsemiexo,Policy_arprime,PolicyProbs,N_probs,N_dsemiz,N_a*N_r,N_semiz,N_z,N_j,simoptions.pi_semiz_J,pi_z_J,Parameters,simoptions.gpusparse);
        elseif N_z==0
            StationaryDist=StationaryDist_FHorz_Iteration_SemiExo_nProbs_noz_e_raw(jequaloneDist,AgeWeightParamNames,Policy_dsemiexo,Policy_arprime,PolicyProbs,N_probs,N_dsemiz,N_a*N_r,N_semiz,N_e,N_j,simoptions.pi_semiz_J,simoptions.pi_e_J,Parameters,simoptions.gpusparse);
        else
            StationaryDist=StationaryDist_FHorz_Iteration_SemiExo_nProbs_e_raw(jequaloneDist,AgeWeightParamNames,Policy_dsemiexo,Policy_arprime,PolicyProbs,N_probs,N_dsemiz,N_a*N_r,N_semiz,N_z,N_e,N_j,simoptions.pi_semiz_J,pi_z_J,simoptions.pi_e_J,Parameters,simoptions.gpusparse);
        end
    end

    if simoptions.parallel==2
        StationaryDist=gpuArray(StationaryDist); % move output to gpu
    end
    if simoptions.outputkron==0
        StationaryDist=reshape(StationaryDist,[n_a,n_r,n_S,N_j]);
    else
        % If 1 then leave output in Kron form
        StationaryDist=reshape(StationaryDist,[N_a,N_r,N_S,N_j]);
    end
    return
end

%% No exogenous state (no z, no e, no semiz)
if N_z==0 && N_e==0 && N_semiz==0
    N_a=prod(n_a);
    N_r=prod(n_r);

    jequaloneDist=gpuArray(jequaloneDist); % make sure it is on gpu
    jequaloneDist=reshape(jequaloneDist,[N_a*N_r,1]);
    Policy=reshape(Policy,[size(Policy,1),N_a*N_r,N_j]);

    % Policy for aprime (the lower grid point, if using grid interpolation layer)
    if l_a==1
        Policy_aprime=shiftdim(Policy(l_d+1,:,:),1);
    elseif l_a==2
        Policy_aprime=shiftdim(Policy(l_d+1,:,:)+n_a(1)*(Policy(l_d+2,:,:)-1),1);
    elseif l_a==3
        Policy_aprime=shiftdim(Policy(l_d+1,:,:)+n_a(1)*(Policy(l_d+2,:,:)-1)+n_a(1)*n_a(2)*(Policy(l_d+3,:,:)-1),1);
    elseif l_a==4
        Policy_aprime=shiftdim(Policy(l_d+1,:,:)+n_a(1)*(Policy(l_d+2,:,:)-1)+n_a(1)*n_a(2)*(Policy(l_d+3,:,:)-1)+n_a(1)*n_a(2)*n_a(3)*(Policy(l_d+4,:,:)-1),1);
    end
    Policy_aprime=reshape(Policy_aprime,[N_a*N_r,1,N_j]);

    if simoptions.gridinterplayer==0
        % Policy for rprime: lower grid point, and probability of the lower grid point
        Policy_rprime=zeros(N_a*N_r,1,N_j,'gpuArray');
        rprimeProbs_J=zeros(N_a*N_r,1,N_j,'gpuArray');
        for jj=1:N_j
            rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
            [rprimeIndexes, rprimeProbs]=CreaterprimePolicyResidualAsset_Case1(Policy(:,:,jj),rprimeFn, n_d, n_a, n_r, 0, gpuArray(simoptions.d_grid), a_grid, r_grid, [], rprimeFnParamsCell);
            % rprimeIndexes is [N_a*N_r,1], rprimeProbs is [N_a*N_r,1]
            Policy_rprime(:,1,jj)=rprimeIndexes;
            rprimeProbs_J(:,1,jj)=rprimeProbs;
        end

        % Two points: (aprime, lower rprime) and (aprime, upper rprime)
        N_probs=2;
        Policy_arprime=zeros(N_a*N_r,N_probs,N_j,'gpuArray');
        Policy_arprime(:,1,:)=Policy_aprime+N_a*(Policy_rprime-1);
        Policy_arprime(:,2,:)=Policy_aprime+N_a*Policy_rprime;
        PolicyProbs=zeros(N_a*N_r,N_probs,N_j,'gpuArray');
        PolicyProbs(:,1,:)=rprimeProbs_J;
        PolicyProbs(:,2,:)=1-rprimeProbs_J;

    elseif simoptions.gridinterplayer==1
        if l_a>1
            error('grid interpolation layer with residual assets only allows one standard endogenous state')
        end
        % Policy is (d, aprime lower grid point, L2 index from 1 to ngridinterp+2, L2flag)
        % rprime is evaluated at the fine aprime (the one that was chosen), exactly as in ValueFnIter_FHorz_ResidAsset_GI1_noz_raw
        n2short=simoptions.ngridinterp;
        aprime_grid=interp1(1:1:n_a(1),a_grid,linspace(1,n_a(1),n_a(1)+(n_a(1)-1)*n2short));
        if l_d==0
            N_d=1; % singular first dimension of the rprime arrays
            d_gridvals=[];
            d_idx=ones(N_a*N_r,N_j,'gpuArray');
        else
            N_d=prod(n_d);
            d_gridvals=CreateGridvals(n_d,gpuArray(simoptions.d_grid),1);
            d_idx=ones(N_a*N_r,N_j,'gpuArray');
            cumprods_d=[1, cumprod(n_d(1:end-1))];
            for ii=1:l_d
                d_idx=d_idx+cumprods_d(ii)*(shiftdim(Policy(ii,:,:),1)-1);
            end
        end
        aprimefine_idx=(shiftdim(Policy(l_d+1,:,:),1)-1)*(n2short+1)+shiftdim(Policy(l_d+2,:,:),1); % [N_a*N_r,N_j]

        Policy_rprime=zeros(N_a*N_r,1,N_j,'gpuArray');
        rprimeProbs_J=zeros(N_a*N_r,1,N_j,'gpuArray');
        for jj=1:N_j
            rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
            aprimefine=reshape(aprimefine_idx(:,jj),[1,1,N_a,N_r]);
            [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_GI_noz(rprimeFn, n_d, d_gridvals, aprime_grid(aprimefine), a_grid, r_grid, rprimeFnParamsCell); % [N_d,1,N_a,N_r]
            pickd=d_idx(:,jj)+N_d*(0:1:N_a*N_r-1)'; % [N_a*N_r,1]
            Policy_rprime(:,1,jj)=rprimeIndexes(pickd);
            rprimeProbs_J(:,1,jj)=rprimeProbs(pickd);
        end

        % Probability of the upper aprime grid point, with the L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
        L2index=Policy(l_d+2,:,:);
        L2flag=Policy(end,:,:);
        L2index(L2flag==1)=1;                        % force all weight to lower grid point
        L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
        aprimeProbs_upper=reshape(shiftdim((L2index-1)/(simoptions.ngridinterp+1),1),[N_a*N_r,1,N_j]); % probability of upper grid point

        % Four points: (lower aprime, lower rprime), (lower aprime, upper rprime), (upper aprime, lower rprime), (upper aprime, upper rprime)
        N_probs=4;
        Policy_arprime=zeros(N_a*N_r,N_probs,N_j,'gpuArray');
        Policy_arprime(:,1,:)=Policy_aprime+N_a*(Policy_rprime-1);
        Policy_arprime(:,2,:)=Policy_aprime+N_a*Policy_rprime;
        Policy_arprime(:,3,:)=Policy_aprime+1+N_a*(Policy_rprime-1);
        Policy_arprime(:,4,:)=Policy_aprime+1+N_a*Policy_rprime;
        PolicyProbs=zeros(N_a*N_r,N_probs,N_j,'gpuArray');
        PolicyProbs(:,1,:)=(1-aprimeProbs_upper).*rprimeProbs_J;
        PolicyProbs(:,2,:)=(1-aprimeProbs_upper).*(1-rprimeProbs_J);
        PolicyProbs(:,3,:)=aprimeProbs_upper.*rprimeProbs_J;
        PolicyProbs(:,4,:)=aprimeProbs_upper.*(1-rprimeProbs_J);
    end

    StationaryDist=StationaryDist_FHorz_Iteration_nProbs_noz_raw(jequaloneDist,AgeWeightParamNames,Policy_arprime,PolicyProbs,N_probs,N_a*N_r,N_j,Parameters,simoptions.gpusparse);

    if simoptions.parallel==2
        StationaryDist=gpuArray(StationaryDist); % move output to gpu
    end
    if simoptions.outputkron==0
        StationaryDist=reshape(StationaryDist,[n_a,n_r,N_j]);
    else
        % If 1 then leave output in Kron form
        StationaryDist=reshape(StationaryDist,[N_a,N_r,N_j]);
    end
    return
end

%%
if N_z==0
    error('Not yet implemented n_z=0 with residualasset when there is an e or semiz')
end

%%
N_a=prod(n_a);
N_r=prod(n_r);

%%
if N_z==0
    % Note: N_z==0 && N_e==0 already got sent elsewhere
    n_ze=simoptions.n_e;
    N_ze=N_e;
else
    if N_e==0
        n_ze=n_z;
        N_ze=N_z;
    else
        n_ze=[n_z,simoptions.n_e];
        N_ze=N_z*N_e;
    end
end

% Joint (z,e) gridvals for rprimeFn: one row per joint state, one column per shock variable, z
% varying fastest. CreaterprimePolicyResidualAsset_Case1 is given n_ze, so it has to be given the
% matching gridvals -- passing a z-only grid alongside n_ze (which is what used to happen) makes it
% index past the end of the grid as soon as the model has an e.
if N_z==0
    ze_gridvals_J=simoptions.e_gridvals_J;
elseif N_e==0
    ze_gridvals_J=z_gridvals_J;
else
    ze_gridvals_J=zeros(N_ze,length(n_ze),N_j,'gpuArray');
    for jj=1:N_j
        ze_gridvals_J(:,:,jj)=[repmat(z_gridvals_J(:,:,jj),N_e,1), repelem(simoptions.e_gridvals_J(:,:,jj),N_z,1)];
    end
end

jequaloneDist=gpuArray(jequaloneDist); % make sure it is on gpu
jequaloneDist=reshape(jequaloneDist,[N_a*N_r*N_ze,1]);
Policy=reshape(Policy,[size(Policy,1),N_a*N_r,N_ze,N_j]);


%% Residual asset
% Get policy for aprime, then get policy for rprime, then combine (all just in terms of current state)
if l_a==1
    Policy_aprime=shiftdim(Policy(l_d+1,:,:,:),1);
elseif l_a==2
    Policy_aprime=shiftdim(Policy(l_d+1,:,:,:)+n_a(1)*(Policy(l_d+2,:,:,:)-1),1);
elseif l_a==3
    Policy_aprime=shiftdim(Policy(l_d+1,:,:,:)+n_a(1)*(Policy(l_d+2,:,:,:)-1)+n_a(1)*n_a(2)*(Policy(l_d+3,:,:,:)-1),1);
elseif l_a==4
    Policy_aprime=shiftdim(Policy(l_d+1,:,:,:)+n_a(1)*(Policy(l_d+2,:,:,:)-1)+n_a(1)*n_a(2)*(Policy(l_d+3,:,:,:)-1)+n_a(1)*n_a(2)*n_a(3)*(Policy(l_d+4,:,:,:)-1),1);
end
Policy_aprime=reshape(Policy_aprime,[N_a*N_r,N_ze,1,N_j]);

if simoptions.gridinterplayer==0
    Policy_rprime=zeros(N_a*N_r,N_ze,1,N_j,'gpuArray'); % the lower grid points
    PolicyProbs=zeros(N_a*N_r,N_ze,2,N_j,'gpuArray'); % The fourth dimension is lower/upper grid point
    for jj=1:N_j
        rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
        [rprimeIndexes, rprimeProbs]=CreaterprimePolicyResidualAsset_Case1(Policy(:,:,:,jj),rprimeFn, n_d, n_a, n_r, n_ze, gpuArray(simoptions.d_grid), a_grid, r_grid, ze_gridvals_J(:,:,jj), rprimeFnParamsCell);
        % rprimeIndexes is [N_a*N_r,N_ze], rprimeProbs is [N_a*N_r,N_ze]
        Policy_rprime(:,:,1,jj)=rprimeIndexes;
        PolicyProbs(:,:,1,jj)=rprimeProbs;
        PolicyProbs(:,:,2,jj)=1-rprimeProbs;
    end

    Policy_arprime=zeros(N_a*N_r,N_ze,2,N_j,'gpuArray');
    Policy_arprime(:,:,1,:)=Policy_aprime+N_a*(Policy_rprime-1);
    Policy_arprime(:,:,2,:)=Policy_aprime+N_a*(Policy_rprime+1-1);

    % Note: N_z=0 && N_e=0 is a different code
    if N_e==0 % just z
        StationaryDist=StationaryDist_FHorz_Iteration_nProbs_raw(jequaloneDist,AgeWeightParamNames,Policy_arprime,PolicyProbs,2,N_a*N_r,N_z,N_j,pi_z_J,Parameters,simoptions.gpusparse);
    elseif N_z==0 % just e
        StationaryDist=StationaryDist_FHorz_Iteration_nProbs_noz_e_raw(jequaloneDist,AgeWeightParamNames,Policy_arprime,PolicyProbs,2,N_a*N_r,N_e,N_j,simoptions.pi_e_J,Parameters,simoptions.gpusparse);
    else % both z and e
        StationaryDist=StationaryDist_FHorz_Iteration_nProbs_e_raw(jequaloneDist,AgeWeightParamNames,Policy_arprime,PolicyProbs,2,N_a*N_r,N_z,N_e,N_j,pi_z_J,simoptions.pi_e_J,Parameters,simoptions.gpusparse);
    end
elseif simoptions.gridinterplayer==1
    if N_e>0
        error('grid interpolation layer not yet implemented for residual assets with an iid e shock')
    end
    if l_a>1
        error('grid interpolation layer with residual assets only allows one standard endogenous state')
    end
    % Policy is (d, aprime lower grid point, L2 index from 1 to ngridinterp+2, L2flag)
    % rprime is evaluated at the fine aprime (the one that was chosen) and this period's z, exactly as in ValueFnIter_FHorz_ResidAsset_GI1_raw
    n2short=simoptions.ngridinterp;
    aprime_grid=interp1(1:1:n_a(1),a_grid,linspace(1,n_a(1),n_a(1)+(n_a(1)-1)*n2short));
    if l_d==0
        N_d=1; % singular first dimension of the rprime arrays
        d_gridvals=[];
        d_idx=ones(N_a*N_r,N_z,N_j,'gpuArray');
    else
        N_d=prod(n_d);
        d_gridvals=CreateGridvals(n_d,gpuArray(simoptions.d_grid),1);
        d_idx=ones(N_a*N_r,N_z,N_j,'gpuArray');
        cumprods_d=[1, cumprod(n_d(1:end-1))];
        for ii=1:l_d
            d_idx=d_idx+cumprods_d(ii)*(reshape(Policy(ii,:,:,:),[N_a*N_r,N_z,N_j])-1);
        end
    end
    aprimefine_idx=(reshape(Policy(l_d+1,:,:,:),[N_a*N_r,N_z,N_j])-1)*(n2short+1)+reshape(Policy(l_d+2,:,:,:),[N_a*N_r,N_z,N_j]); % [N_a*N_r,N_z,N_j]
    pickdoffset=N_d*((0:1:N_a*N_r-1)'+N_a*N_r*(0:1:N_z-1)); % [N_a*N_r,N_z]

    Policy_rprime=zeros(N_a*N_r,N_z,1,N_j,'gpuArray');
    rprimeProbs_J=zeros(N_a*N_r,N_z,1,N_j,'gpuArray');
    for jj=1:N_j
        rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
        aprimefine=reshape(aprimefine_idx(:,:,jj),[1,1,N_a,N_r,N_z]);
        [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_GI(rprimeFn, n_d, d_gridvals, aprime_grid(aprimefine), a_grid, z_gridvals_J(:,:,jj), r_grid, rprimeFnParamsCell); % [N_d,1,N_a,N_r,N_z]
        pickd=d_idx(:,:,jj)+pickdoffset; % [N_a*N_r,N_z]
        Policy_rprime(:,:,1,jj)=reshape(rprimeIndexes(pickd),[N_a*N_r,N_z]);
        rprimeProbs_J(:,:,1,jj)=reshape(rprimeProbs(pickd),[N_a*N_r,N_z]);
    end

    % Probability of the upper aprime grid point, with the L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
    L2index=Policy(l_d+2,:,:,:);
    L2flag=Policy(end,:,:,:);
    L2index(L2flag==1)=1;                        % force all weight to lower grid point
    L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
    aprimeProbs_upper=reshape(shiftdim((L2index-1)/(simoptions.ngridinterp+1),1),[N_a*N_r,N_z,1,N_j]); % probability of upper grid point

    % Four points: (lower aprime, lower rprime), (lower aprime, upper rprime), (upper aprime, lower rprime), (upper aprime, upper rprime)
    Policy_arprime=zeros(N_a*N_r,N_z,4,N_j,'gpuArray');
    Policy_arprime(:,:,1,:)=Policy_aprime+N_a*(Policy_rprime-1);
    Policy_arprime(:,:,2,:)=Policy_aprime+N_a*Policy_rprime;
    Policy_arprime(:,:,3,:)=Policy_aprime+1+N_a*(Policy_rprime-1);
    Policy_arprime(:,:,4,:)=Policy_aprime+1+N_a*Policy_rprime;
    PolicyProbs=zeros(N_a*N_r,N_z,4,N_j,'gpuArray');
    PolicyProbs(:,:,1,:)=(1-aprimeProbs_upper).*rprimeProbs_J;
    PolicyProbs(:,:,2,:)=(1-aprimeProbs_upper).*(1-rprimeProbs_J);
    PolicyProbs(:,:,3,:)=aprimeProbs_upper.*rprimeProbs_J;
    PolicyProbs(:,:,4,:)=aprimeProbs_upper.*(1-rprimeProbs_J);

    StationaryDist=StationaryDist_FHorz_Iteration_nProbs_raw(jequaloneDist,AgeWeightParamNames,Policy_arprime,PolicyProbs,4,N_a*N_r,N_z,N_j,pi_z_J,Parameters,simoptions.gpusparse);
end

if simoptions.parallel==2
    StationaryDist=gpuArray(StationaryDist); % move output to gpu
end
if simoptions.outputkron==0
    StationaryDist=reshape(StationaryDist,[n_a,n_r,n_ze,N_j]);
else
    % If 1 then leave output in Kron form
    StationaryDist=reshape(StationaryDist,[N_a,N_r,N_ze,N_j]);
end

end
