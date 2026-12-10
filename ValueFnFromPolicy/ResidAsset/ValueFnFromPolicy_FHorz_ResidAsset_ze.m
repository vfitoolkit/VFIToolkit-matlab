function V=ValueFnFromPolicy_FHorz_ResidAsset_ze(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions)
% Compute V from a given Policy when the model has a residual asset (vfoptions.residualasset==1) and an iid e
% and/or a semi-exogenous state (with or without z; with or without grid interpolation layer).
% a = [a1, r]: r is the residual asset (the last endogenous state); rprime=rprimeFn(d,a1prime,a1,semiz,z,e).
% The exogenous states are one joint state S=(bz,e), where bz is the markov part (semiz,z) [semiz fastest; either
% can be absent]. Everything is done exactly as in the value fn iteration (ValueFnIter_FHorz_ResidAsset_*e_raw and
% ValueFnIter_FHorz_ResidAssetSemiExo_*ze_raw): the expectation over eprime and then over bzprime (the transitions
% of semiz depend on dsemiz) gives EVpre over (a1prime,r,bz); then EVpre is interpolated onto rprime, evaluated at
% the policy and this period's S (and with grid interpolation layer, EVpre is first interpolated onto the fine a1prime grid).

%% Setup
[z_gridvals_J, pi_z_J, vfoptions]=ExogShockSetup_FHorz(n_z,z_grid,pi_z,N_j,Parameters,vfoptions,3,0);
% output: z_gridvals_J, pi_z_J, vfoptions.e_gridvals_J, vfoptions.pi_e_J

if ~isfield(vfoptions,'rprimeFn')
    error('To use an residual asset you must define vfoptions.rprimeFn')
end
rprimeFn=vfoptions.rprimeFn;

N_d=prod(n_d);
N_z=prod(n_z);
N_e=prod(vfoptions.n_e);
N_semiz=prod(vfoptions.n_semiz);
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
if N_semiz==0
    l_semiz=0;
else
    l_semiz=length(vfoptions.n_semiz);
    if ~isfield(vfoptions,'l_dsemiz')
        vfoptions.l_dsemiz=1; % by default, only one decision variable influences the semi-exogenous state
    end
    vfoptions=SemiExogShockSetup_FHorz(n_d,N_j,d_grid,Parameters,vfoptions,3);
    % output: vfoptions.semiz_gridvals_J, vfoptions.pi_semiz_J
end

% Split a into a1 (standard) and r (residual asset). The residual asset is the last endogenous state.
if isscalar(n_a)
    error('ValueFnFromPolicy_FHorz: residual asset requires at least one standard endogenous state as well as the residual asset')
end
n_a1=n_a(1:end-1);
n_r=n_a(end);
N_a1=prod(n_a1);
N_r=prod(n_r);
N_a=N_a1*N_r;
l_a1=length(n_a1);
if l_a1>1
    error('ValueFnFromPolicy_FHorz: residual assets with an e or a semiz only allow one standard endogenous state')
end
a1_grid=gpuArray(a_grid(1:sum(n_a1)));
r_grid=gpuArray(a_grid(sum(n_a1)+1:end));

% rprimeFnParamNames: the first inputs of rprimeFn are (d,a1prime,a1,semiz,z,e)
temp=getAnonymousFnInputNames(rprimeFn);
if length(temp)>(l_d+l_a1+l_a1+l_semiz+l_z+l_e)
    rprimeFnParamNames={temp{l_d+l_a1+l_a1+l_semiz+l_z+l_e+1:end}};
else
    rprimeFnParamNames={};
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

%% The markov part of the exogenous state, bz, and the joint exogenous state S=(bz,e)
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
        n_bz=vfoptions.n_semiz;
    else
        N_bz=N_semiz*N_z;
        n_bz=[vfoptions.n_semiz,n_z];
    end
end
if N_e==0
    N_ee=1;
    n_S=n_bz;
else
    N_ee=N_e;
    n_S=[n_bz,vfoptions.n_e];
end
N_S=N_bz*N_ee;
S_gridvals_J=zeros(N_S,length(n_S),N_j,'gpuArray');
for jj=1:N_j
    if N_semiz==0 && N_z==0
        bz_gridvals=[]; % no markov part
    elseif N_semiz==0
        bz_gridvals=z_gridvals_J(:,:,jj);
    elseif N_z==0
        bz_gridvals=vfoptions.semiz_gridvals_J(:,:,jj);
    else
        bz_gridvals=[repmat(vfoptions.semiz_gridvals_J(:,:,jj),N_z,1),repelem(z_gridvals_J(:,:,jj),N_semiz,1)];
    end
    if N_e==0
        S_gridvals_J(:,:,jj)=bz_gridvals;
    elseif N_semiz==0 && N_z==0
        S_gridvals_J(:,:,jj)=vfoptions.e_gridvals_J(:,:,jj);
    else
        S_gridvals_J(:,:,jj)=[repmat(bz_gridvals,N_e,1),repelem(vfoptions.e_gridvals_J(:,:,jj),N_bz,1)];
    end
end
bzS=mod((0:1:N_S-1),N_bz)+1; % [1,N_S], the markov part of each S

%% PolicyValues (PolicyInd2Val_FHorz handles residualasset internally, there is no rprime in Policy; it adds semiz and e)
PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1);
l_daprime=size(PolicyValues,1); % = l_d + l_a1
PolicyValuesPermute=permute(reshape(PolicyValues,[l_daprime,N_a,N_S,N_j]),[2,3,1,4]); % [N_a, N_S, l_daprime, N_j]

%% Indexes from Policy
if vfoptions.gridinterplayer==1
    Policy_k=reshape(Policy,[l_d+l_a1+2, N_a, N_S, N_j]); % L2flag is the last row, and is not needed here
else
    Policy_k=reshape(Policy,[l_d+l_a1, N_a, N_S, N_j]);
end
% the joint index of all of d (for the rprime arrays), and of dsemiz (for the transitions of semiz)
dfull_idx=ones(N_a,N_S,N_j,'gpuArray');
if l_d>0
    cumprods_d=[1, cumprod(n_d(1:end-1))];
    for ii=1:l_d
        dfull_idx=dfull_idx+cumprods_d(ii)*(reshape(Policy_k(ii,:,:,:),[N_a,N_S,N_j])-1);
    end
end
if N_semiz>0
    n_dsemiz=n_d(end-vfoptions.l_dsemiz+1:end);
    N_dsemiz=prod(n_dsemiz);
    dsemiz_idx=ones(N_a,N_S,N_j,'gpuArray');
    cumprods_dsemiz=[1, cumprod(n_dsemiz(1:end-1))];
    for ii=1:vfoptions.l_dsemiz
        dsemiz_idx=dsemiz_idx+cumprods_dsemiz(ii)*(reshape(Policy_k(l_d-vfoptions.l_dsemiz+ii,:,:,:),[N_a,N_S,N_j])-1);
    end
else
    N_dsemiz=1;
    dsemiz_idx=ones(N_a,N_S,N_j,'gpuArray');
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
        if jj==N_j
            Vnext=reshape(vfoptions.V_Jplus1,[N_a*N_bz,N_ee]);
        else
            Vnext=reshape(V(:,:,jj+1),[N_a*N_bz,N_ee]);
        end
        % Expectation over eprime (iid): Vbar is over (a1prime,r,bzprime)
        if N_e>0
            EVinf=(Vnext==-Inf);
            Vnext(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            Vbar=Vnext*vfoptions.pi_e_J(:,jj+1);
            Vbar(EVinf*(vfoptions.pi_e_J(:,jj+1)>0)>0)=-Inf; % exact -Inf restoration
        else
            Vbar=Vnext;
        end
        Vbar=reshape(Vbar,[N_a,N_bz]);
        VbarInf=(Vbar==-Inf);
        Vbar(VbarInf)=-1e250; % stop -Inf*0 -> NaN inside the product
        % Expectation over bzprime, given bz (and dsemiz): EVpre is over (a1prime,r,bz,dsemiz), and then onto the (fine) a1prime grid
        EVpreinterp=zeros(N_aprime,N_r*N_bz,N_dsemiz,'gpuArray');
        for dsemiz_c=1:N_dsemiz
            if N_semiz==0
                if N_z==0
                    pi_bz=1;
                else
                    pi_bz=pi_z_J(:,:,jj);
                end
            else
                if N_z==0
                    pi_bz=vfoptions.pi_semiz_J(:,:,dsemiz_c,jj);
                else
                    pi_bz=kron(pi_z_J(:,:,jj),vfoptions.pi_semiz_J(:,:,dsemiz_c,jj));
                end
            end
            EVpre=Vbar*pi_bz';
            EVpre(VbarInf*(pi_bz'>0)>0)=-Inf; % exact -Inf restoration
            if vfoptions.gridinterplayer==1
                EVpreinterp(:,:,dsemiz_c)=interp1(a1_grid,reshape(EVpre,[N_a1,N_r*N_bz]),aprime_grid); % [N_aprime,N_r*N_bz]
            else
                EVpreinterp(:,:,dsemiz_c)=reshape(EVpre,[N_a1,N_r*N_bz]);
            end
        end

        % rprime at the policy (the fine a1prime, when grid interpolation layer), for every d (then pick out the d of the policy)
        rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
        a1prime_jj=reshape(a1prime_idx(:,:,jj),[1,1,N_a1,N_r,N_S]);
        [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_GI(rprimeFn, n_d, d_gridvals, reshape(aprime_grid(a1prime_jj),size(a1prime_jj)), a1_grid, S_gridvals_J(:,:,jj), r_grid, rprimeFnParamsCell); % [N_dfull,1,N_a1,N_r,N_S]
        pickd=dfull_idx(:,:,jj)+pickdoffset; % [N_a,N_S]
        rprimeIndexes_pol=reshape(rprimeIndexes(pickd),[N_a,N_S]);
        rprimeProbs_pol=reshape(rprimeProbs(pickd),[N_a,N_S]);

        baseindex=a1prime_idx(:,:,jj)+N_aprime*N_r*(bzS-1)+N_aprime*N_r*N_bz*(dsemiz_idx(:,:,jj)-1); % [N_a,N_S]
        Vindex1=reshape(EVpreinterp(baseindex+N_aprime*(rprimeIndexes_pol-1)),[N_a,N_S]);
        Vindex2=reshape(EVpreinterp(baseindex+N_aprime*rprimeIndexes_pol),[N_a,N_S]);
        Vindex1=Vindex1.*rprimeProbs_pol;
        Vindex1(rprimeProbs_pol==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
        Vindex2=Vindex2.*(1-rprimeProbs_pol);
        Vindex2(rprimeProbs_pol==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
        EVnextOfPolicy=Vindex1+Vindex2; % [N_a,N_S]

        V(:,:,jj)=F_jj+beta*EVnextOfPolicy;
    end
end

%% Transforming Value Fn out of Kronecker Form
V=reshape(V,[n_a,n_S,N_j]);

end
