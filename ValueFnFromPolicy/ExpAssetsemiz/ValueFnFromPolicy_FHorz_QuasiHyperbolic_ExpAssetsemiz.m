function [V,Valt]=ValueFnFromPolicy_FHorz_QuasiHyperbolic_ExpAssetsemiz(Policy,Policyalt,isNaive,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions, beta0)
% Compute V from a given Policy when the model has experienceassetsemiz (vfoptions.experienceassetsemiz>=1)
% and quasi-hyperbolic discounting.
% The experience asset a2 is driven by the semi-exogenous state: a2prime=aprimeFn(d_expasset,a2,semiz,...).
% semiz is always present; z is an OPTIONAL ordinary Markov shock.
% Convention on d ordering: d = [...other d..., d_expasset, d_semiz]. d_semiz is the last l_dsemiz
% components; d_expasset is the l_d2 components immediately before them.
% Joint shock = [semiz, z] (semiz fastest), matches ValueFnIter_FHorz_ExpAssetsemiz.
%
%   Naive:         V=Vtilde (beta0*beta at Policy);  Valt = exponential value (beta at Policyalt, drives recursion).
%   Sophisticated: V=Vhat   (beta0*beta at Policy);  Valt = Vunderbar (beta at Policy, drives recursion).
% The continuation (EVnext_byd2) is ALWAYS built from the recursion-driver value (Vdrive).
%
% Structural base: ValueFnFromPolicy_FHorz_ExpAssetsemiz (the semiz-driven a2prime interpolation and
% the d_semiz indirection are carried over untouched). QH bookkeeping mirrors
% ValueFnFromPolicy_FHorz_QuasiHyperbolic_ExpAsset_SemiExo.
%
% The per-state lookup is written once and run over a pass loop ({Policy} or {Policy,Policyalt}),
% so there is a single copy of it to check against the exponential source.

%% Dispatch to GI subfn if gridinterplayer==1
if vfoptions.gridinterplayer==1
    [V,Valt]=ValueFnFromPolicy_FHorz_QuasiHyperbolic_ExpAssetsemiz_GI(Policy,Policyalt,isNaive,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions, beta0);
    return
end

%% Setup (mirrors ValueFnFromPolicy_FHorz_ExpAssetsemiz)
% Semiz gridvals + pi_semiz_J
if ~isfield(vfoptions,'pi_semiz_J')
    vfoptions=SemiExogShockSetup_FHorz(n_d,N_j,d_grid,Parameters,vfoptions,3);
end

if ~isfield(vfoptions,'aprimeFn')
    error('To use experienceassetsemiz you must define vfoptions.aprimeFn')
end
aprimeFn=vfoptions.aprimeFn;

n_semiz=vfoptions.n_semiz;
N_semiz=prod(n_semiz);

if isfield(vfoptions,'l_dsemiz')
    l_dsemiz=vfoptions.l_dsemiz;
else
    l_dsemiz=1;
end
n_dsemiz=n_d(end-l_dsemiz+1:end);
N_dsemiz=prod(n_dsemiz);

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(vfoptions.n_e);
if N_d==0
    error('ValueFnFromPolicy_FHorz_QuasiHyperbolic_ExpAssetsemiz: experienceassetsemiz requires at least one decision variable')
end
l_d=length(n_d);
l_semiz=length(n_semiz);

% z is optional. Use N_zloc (=1 when no z) for the reshapes; build a trivial pi_z when there is no z.
N_zloc=max(N_z,1);
if N_z==0
    z_gridvals_J=[];
    pi_z_J=ones(1,1,N_j,'gpuArray'); % single 'z' that transitions to itself (integration over z' is a no-op)
else
    [z_gridvals_J, pi_z_J, vfoptions]=ExogShockSetup_FHorz(n_z,z_grid,pi_z,N_j,Parameters,vfoptions,3,0);
end

% Split a into a1 (standard) and a2 (experience asset)
if isscalar(n_a)
    % noa1: the experience asset is the only endogenous state.
    % n_a1=0 is the convention CreateaprimePolicyExperienceAssetsemiz tests for (prod(n_a1)==0),
    % but the aprime index arithmetic further below needs an a1 stride of one, so they differ here.
    n_a1=0;
    N_a1=1;
    l_a1=0;
    n_a2=n_a;
    a2_grid=a_grid;
else
    n_a1=n_a(1:end-1);
    N_a1=prod(n_a1);
    l_a1=length(n_a1);
    n_a2=n_a(end);
    a2_grid=a_grid(sum(n_a1)+1:end);
end
l_a2=length(n_a2);

% Which d drives the experience asset. d ordering is [...other, d_expasset, d_semiz];
% the last l_dsemiz are for semiz, the l_d2 immediately before them drive the expasset.
if isfield(vfoptions,'l_dexperienceassetsemiz')
    l_d2=vfoptions.l_dexperienceassetsemiz;
else
    l_d2=1;
end
whichisdforexpasset=(l_d-l_dsemiz-l_d2+1):(l_d-l_dsemiz);

% aprimeFnParamNames: leading inputs are (d_expasset..., a2, semiz...)
temp=getAnonymousFnInputNames(aprimeFn);
if length(temp)>(l_d2+l_a2+l_semiz)
    aprimeFnParamNames={temp{l_d2+l_a2+l_semiz+1:end}};
else
    aprimeFnParamNames={};
end

% Joint shock = [semiz, z] (semiz fastest); when no z it is just semiz
if N_z==0
    n_shocks=n_semiz;
else
    n_shocks=[n_semiz,n_z];
end
N_shocks=N_semiz*N_zloc;

ReturnFnParamNames=ReturnFnParamNamesFn(ReturnFn,n_d,n_a,n_z,N_j,vfoptions,Parameters);

a_gridvals=CreateGridvals(n_a,a_grid,1);
semiz_gridvals_J=vfoptions.semiz_gridvals_J;
pi_semiz_J=vfoptions.pi_semiz_J;

%% PolicyValues, Policy in Kron form, d_semiz index and a1prime index -- for Policy, and Policyalt if Naive
PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1);
l_daprime=size(PolicyValues,1); % = l_d + l_a1
PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]);
if N_e==0
    Policy_k=reshape(Policy,[l_d+l_a1, N_a, N_shocks, N_j]);
    d_semiz_idx=ones(N_a,N_shocks,N_j,'gpuArray');
    a1prime_idx=ones(N_a,N_shocks,N_j,'gpuArray');
else
    Policy_k=reshape(Policy,[l_d+l_a1, N_a, N_shocks, N_e, N_j]);
    d_semiz_idx=ones(N_a,N_shocks,N_e,N_j,'gpuArray');
    a1prime_idx=ones(N_a,N_shocks,N_e,N_j,'gpuArray');
end
cumprods_dsemiz=[1, cumprod(n_dsemiz(1:end-1))];
for ii=1:l_dsemiz
    comp=shiftdim(Policy_k(l_d-l_dsemiz+ii, :, :, :, :),1);
    d_semiz_idx=d_semiz_idx+cumprods_dsemiz(ii)*(comp-1);
end
cumprods_a1=[1, cumprod(n_a1(1:end-1))];
for ii=1:l_a1
    comp=shiftdim(Policy_k(l_d+ii, :, :, :, :),1);
    a1prime_idx=a1prime_idx+cumprods_a1(ii)*(comp-1);
end

if isNaive
    PolicyaltValues=PolicyInd2Val_FHorz(Policyalt,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1);
    PolicyaltValuesPermute=permute(PolicyaltValues,[2,3,1,4]);
    if N_e==0
        Policyalt_k=reshape(Policyalt,[l_d+l_a1, N_a, N_shocks, N_j]);
        d_semiz_idx_alt=ones(N_a,N_shocks,N_j,'gpuArray');
        a1prime_idx_alt=ones(N_a,N_shocks,N_j,'gpuArray');
    else
        Policyalt_k=reshape(Policyalt,[l_d+l_a1, N_a, N_shocks, N_e, N_j]);
        d_semiz_idx_alt=ones(N_a,N_shocks,N_e,N_j,'gpuArray');
        a1prime_idx_alt=ones(N_a,N_shocks,N_e,N_j,'gpuArray');
    end
    for ii=1:l_dsemiz
        comp=shiftdim(Policyalt_k(l_d-l_dsemiz+ii, :, :, :, :),1);
        d_semiz_idx_alt=d_semiz_idx_alt+cumprods_dsemiz(ii)*(comp-1);
    end
    for ii=1:l_a1
        comp=shiftdim(Policyalt_k(l_d+ii, :, :, :, :),1);
        a1prime_idx_alt=a1prime_idx_alt+cumprods_a1(ii)*(comp-1);
    end
end

%% Joint shock gridvals for ReturnFn
if N_z==0
    joint_gridvals_J=semiz_gridvals_J; % bothz = semiz
else
    joint_gridvals_J=zeros(N_shocks, length(n_semiz)+length(n_z), N_j, 'gpuArray');
    for jj=1:N_j
        joint_gridvals_J(:,:,jj)=[repmat(semiz_gridvals_J(:,:,jj),N_z,1), repelem(z_gridvals_J(:,:,jj),N_semiz,1)];
    end
end

%% Two value functions (Vdrive uses beta and drives the recursion; Vrep uses beta0*beta and is reported as V)
if N_e==0
    Vdrive=zeros(N_a, N_shocks, N_j, 'gpuArray');      Vrep=zeros(N_a, N_shocks, N_j, 'gpuArray');
else
    Vdrive=zeros(N_a, N_shocks, N_e, N_j, 'gpuArray'); Vrep=zeros(N_a, N_shocks, N_e, N_j, 'gpuArray');
end

[~, SZ_grid, Z_grid]=ndgrid(1:N_a, 1:N_semiz, 1:N_zloc);

for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Step 1: a2primeIndex, a2primeProbs at Policy (and at Policyalt if Naive). aprime driven by semiz.
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames, jj);
    if N_e==0
        Policy_slice=Policy_k(:,:,:,jj); % [l_d+l_a1, N_a, N_shocks]
    else
        Policy_slice=reshape(Policy_k(:,:,:,:,jj), [l_d+l_a1, N_a, N_shocks*N_e]);
    end
    [a2primeIndex, a2primeProbs]=CreateaprimePolicyExperienceAssetsemiz(Policy_slice, aprimeFn, whichisdforexpasset, n_d, n_a1, n_a2, n_semiz, N_semiz, N_zloc, N_e, d_grid, a2_grid, semiz_gridvals_J(:,:,jj), aprimeFnParamsVec);
    % Shapes:
    %   N_e==0: [N_a, N_shocks]            (where N_shocks = N_semiz*N_zloc)
    %   N_e>0:  [N_a, N_shocks*N_e]
    if isNaive
        if N_e==0
            Policyalt_slice=Policyalt_k(:,:,:,jj);
        else
            Policyalt_slice=reshape(Policyalt_k(:,:,:,:,jj), [l_d+l_a1, N_a, N_shocks*N_e]);
        end
        [a2primeIndex_alt, a2primeProbs_alt]=CreateaprimePolicyExperienceAssetsemiz(Policyalt_slice, aprimeFn, whichisdforexpasset, n_d, n_a1, n_a2, n_semiz, N_semiz, N_zloc, N_e, d_grid, a2_grid, semiz_gridvals_J(:,:,jj), aprimeFnParamsVec);
    end

    % Step 2: ReturnFn at policy (and at Policyalt if Naive)
    FnToEvaluateParamsCell=CreateCellFromParams(Parameters,ReturnFnParamNames,jj);
    if N_e==0
        F_jj=EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell, PolicyValuesPermute(:,:,:,jj), l_daprime, n_a, n_shocks, a_gridvals, joint_gridvals_J(:,:,jj));
    else
        F_jj=reshape(EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell, PolicyValuesPermute(:,:,:,jj), l_daprime, n_a, [n_shocks,vfoptions.n_e], a_gridvals, [repmat(joint_gridvals_J(:,:,jj),N_e,1), repelem(vfoptions.e_gridvals_J(:,:,jj),N_shocks,1)]), [N_a, N_shocks, N_e]);
    end
    if isNaive
        if N_e==0
            F_alt_jj=EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell, PolicyaltValuesPermute(:,:,:,jj), l_daprime, n_a, n_shocks, a_gridvals, joint_gridvals_J(:,:,jj));
        else
            F_alt_jj=reshape(EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell, PolicyaltValuesPermute(:,:,:,jj), l_daprime, n_a, [n_shocks,vfoptions.n_e], a_gridvals, [repmat(joint_gridvals_J(:,:,jj),N_e,1), repelem(vfoptions.e_gridvals_J(:,:,jj),N_shocks,1)]), [N_a, N_shocks, N_e]);
        end
    end

    if jj==N_j
        % Terminal period: no continuation, so each value is just the return at its own policy
        if N_e==0
            if isNaive, Vdrive(:,:,jj)=F_alt_jj; else, Vdrive(:,:,jj)=F_jj; end
            Vrep(:,:,jj)=F_jj;
        else
            if isNaive, Vdrive(:,:,:,jj)=F_alt_jj; else, Vdrive(:,:,:,jj)=F_jj; end
            Vrep(:,:,:,jj)=F_jj;
        end
    else
        beta=prod(gpuArray(CreateVectorFromParams(Parameters,DiscountFactorParamNames,jj)));
        beta0beta=beta0*beta;

        % Step 3a: integrate the recursion-driver value over e' (if any)
        if N_e==0
            V_next=Vdrive(:,:,jj+1);
        else
            V_next=Vdrive(:,:,:,jj+1);
            V_next=sum(V_next .* shiftdim(vfoptions.pi_e_J(:,jj+1), -2), 3);
            V_next=reshape(V_next, [N_a, N_shocks]);
        end

        % Step 3b: integrate over z' (markov, does not depend on d_semiz). Trivial when no z.
        V_next_r=reshape(V_next, [N_a, N_semiz, N_zloc]);
        EVw=V_next_r;
        EVinf=(EVw==-Inf);
        EVw(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EVw=reshape(EVw,[],size(pi_z_J(:,:,jj)',1))*pi_z_J(:,:,jj)'; % expectation over zprime as a matrix product, leading dims folded
        EVw(reshape(EVinf,[],size(pi_z_J(:,:,jj)',1))*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
        EV_after_z=reshape(EVw,[size(V_next_r,1),size(V_next_r,2),1,size(pi_z_J(:,:,jj)',2)]);
        EV_after_z=reshape(EV_after_z, [N_a, N_semiz, N_zloc]);

        % Step 3c: for each d_semiz, integrate over semiz' -> EVnext_byd2(a, semiz_from, z_from, d_semiz)
        EVnext_byd2=zeros(N_a, N_semiz, N_zloc, N_dsemiz, 'gpuArray');
        for d2_c=1:N_dsemiz
            pi_d2c=pi_semiz_J(:,:,d2_c,jj)';
            pi_reshape=reshape(pi_d2c, [1, N_semiz, 1, N_semiz]);
            EVw=EV_after_z .* pi_reshape; EVw(isnan(EVw))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so zero the terms BEFORE summing
            EVd2c=sum(EVw,2);
            EVnext_byd2(:,:,:,d2_c)=reshape(permute(EVd2c, [1,4,3,2]), [N_a, N_semiz, N_zloc]);
        end

        % Step 4: per-state lookup -- combine d_semiz indirection and a2 interpolation. Pass 1 is
        % Policy (giving the reported value's continuation); pass 2, when Naive, is Policyalt.
        for pass=1:(1+isNaive)
            if pass==1
                a2pi=a2primeIndex; a2pp=a2primeProbs; a1pi=a1prime_idx; d2i=d_semiz_idx;
            else
                a2pi=a2primeIndex_alt; a2pp=a2primeProbs_alt; a1pi=a1prime_idx_alt; d2i=d_semiz_idx_alt;
            end

            if N_e==0
                a1p=a1pi(:,:,jj);  % [N_a, N_shocks]
                d2_jj=d2i(:,:,jj); % [N_a, N_shocks]
                a1p_r=reshape(a1p,[N_a, N_semiz, N_zloc]);
                d2_r =reshape(d2_jj,[N_a, N_semiz, N_zloc]);
                a2pIdx=reshape(a2pi,[N_a, N_semiz, N_zloc]);
                a2pPrb=reshape(a2pp,[N_a, N_semiz, N_zloc]);
                aprime_low=a1p_r+N_a1*(a2pIdx-1);
                aprime_up =a1p_r+N_a1*(a2pIdx);
                base_off=reshape(N_a*(SZ_grid(:)-1)+N_a*N_semiz*(Z_grid(:)-1)+N_a*N_semiz*N_zloc*(d2_r(:)-1), [N_a, N_semiz, N_zloc]);
                lo_idx=aprime_low+base_off;
                up_idx=aprime_up +base_off;
                EV_lo=reshape(EVnext_byd2(lo_idx(:)),[N_a, N_semiz, N_zloc]);
                EV_up=reshape(EVnext_byd2(up_idx(:)),[N_a, N_semiz, N_zloc]);
                EVnext_pass=a2pPrb.*EV_lo+(1-a2pPrb).*EV_up; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so read the weighted node directly
                EVnext_pass(a2pPrb==1)=EV_lo(a2pPrb==1);
                EVnext_pass(a2pPrb==0)=EV_up(a2pPrb==0);
            else
                EVnext_pass=zeros(N_a, N_semiz, N_zloc, N_e, 'gpuArray');
                for e_c=1:N_e
                    block=(e_c-1)*N_shocks + (1:N_shocks);
                    a1p_e=reshape(a1pi(:,:,e_c,jj),[N_a, N_semiz, N_zloc]);
                    d2_e =reshape(d2i(:,:,e_c,jj),[N_a, N_semiz, N_zloc]);
                    a2pIdx_e=reshape(a2pi(:,block),[N_a, N_semiz, N_zloc]);
                    a2pPrb_e=reshape(a2pp(:,block),[N_a, N_semiz, N_zloc]);
                    aprime_low_e=a1p_e+N_a1*(a2pIdx_e-1);
                    aprime_up_e =a1p_e+N_a1*(a2pIdx_e);
                    base_off=reshape(N_a*(SZ_grid(:)-1)+N_a*N_semiz*(Z_grid(:)-1)+N_a*N_semiz*N_zloc*(d2_e(:)-1), [N_a, N_semiz, N_zloc]);
                    lo_idx=aprime_low_e+base_off;
                    up_idx=aprime_up_e +base_off;
                    EV_lo=reshape(EVnext_byd2(lo_idx(:)),[N_a, N_semiz, N_zloc]);
                    EV_up=reshape(EVnext_byd2(up_idx(:)),[N_a, N_semiz, N_zloc]);
                    EVnext_pass_e=a2pPrb_e.*EV_lo+(1-a2pPrb_e).*EV_up; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so read the weighted node directly
                    EVnext_pass_e(a2pPrb_e==1)=EV_lo(a2pPrb_e==1);
                    EVnext_pass_e(a2pPrb_e==0)=EV_up(a2pPrb_e==0);
                    EVnext_pass(:,:,:,e_c)=EVnext_pass_e;
                end
            end

            if pass==1
                EVnext_atP=EVnext_pass;
            else
                EVnext_atPa=EVnext_pass;
            end
        end

        % Step 5: Vdrive carries beta (and, when Naive, Policyalt's return and continuation);
        % Vrep carries beta0*beta at Policy and is what gets reported as V.
        if N_e==0
            if isNaive
                Vdrive(:,:,jj)=F_alt_jj+beta*reshape(EVnext_atPa, [N_a, N_shocks]);
            else
                Vdrive(:,:,jj)=F_jj+beta*reshape(EVnext_atP, [N_a, N_shocks]);
            end
            Vrep(:,:,jj)=F_jj+beta0beta*reshape(EVnext_atP, [N_a, N_shocks]);
        else
            if isNaive
                Vdrive(:,:,:,jj)=F_alt_jj+beta*reshape(EVnext_atPa, [N_a, N_shocks, N_e]);
            else
                Vdrive(:,:,:,jj)=F_jj+beta*reshape(EVnext_atP, [N_a, N_shocks, N_e]);
            end
            Vrep(:,:,:,jj)=F_jj+beta0beta*reshape(EVnext_atP, [N_a, N_shocks, N_e]);
        end
    end
end

%% Output: V is the reported (beta0*beta) value; Valt is the recursion-driver (beta) value
if N_z==0
    if N_e==0
        V   =reshape(Vrep,   [n_a, n_semiz, N_j]);
        Valt=reshape(Vdrive, [n_a, n_semiz, N_j]);
    else
        V   =reshape(Vrep,   [n_a, n_semiz, vfoptions.n_e, N_j]);
        Valt=reshape(Vdrive, [n_a, n_semiz, vfoptions.n_e, N_j]);
    end
else
    if N_e==0
        V   =reshape(Vrep,   [n_a, n_semiz, n_z, N_j]);
        Valt=reshape(Vdrive, [n_a, n_semiz, n_z, N_j]);
    else
        V   =reshape(Vrep,   [n_a, n_semiz, n_z, vfoptions.n_e, N_j]);
        Valt=reshape(Vdrive, [n_a, n_semiz, n_z, vfoptions.n_e, N_j]);
    end
end


end
