function varargout=ValueFnFromPolicy_FHorz_ExpAssete_SemiExo(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions)
% Compute V from a given Policy when the model has experienceassete (vfoptions.experienceassete>=1)
% AND semi-exogenous shocks (n_semiz>0).
%
% Combines:
%   - ExpAssete: a2 is the experience asset; a2prime is determined by aprimeFn(d_expasset,a2,e,...) where
%     e is the iid start-of-period shock (REQUIRED). aprimeFn does not depend on semiz or z.
%   - SemiExo: a semi-exogenous state semiz whose transition pi_semiz depends on the policy's d_semiz
%     choice (the last l_dsemiz components of d).
%
% Convention on d ordering with semiz: d = [...other d..., d_expasset, d_semiz]. d_semiz is the
% last l_dsemiz components; d_expasset is the l_d2 components immediately before them.

%% Dispatch to GI subfn if gridinterplayer==1
if vfoptions.gridinterplayer==1
    V=ValueFnFromPolicy_FHorz_ExpAssete_SemiExo_GI(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions);
    varargout={V};
    return
end

%% Setup
% Semiz gridvals + pi_semiz_J
if ~isfield(vfoptions,'pi_semiz_J')
    vfoptions=SemiExogShockSetup_FHorz(n_d,N_j,d_grid,Parameters,vfoptions,3);
end
% z gridvals
[z_gridvals_J, pi_z_J, vfoptions]=ExogShockSetup_FHorz(n_z,z_grid,pi_z,N_j,Parameters,vfoptions,3,0);

if ~isfield(vfoptions,'aprimeFn')
    error('To use experienceassete you must define vfoptions.aprimeFn')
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
if N_e==0
    error('ValueFnFromPolicy_FHorz_ExpAssete_SemiExo: experienceassete requires N_e>0 (aprimeFn depends on e)')
end
if N_d==0
    error('ValueFnFromPolicy_FHorz_ExpAssete_SemiExo: experienceassete+semiz requires at least one decision variable')
end
l_d=length(n_d);
l_e=length(vfoptions.n_e);

% Split a into a1 (standard) and a2 (experience asset).
% noa1 case (n_a is scalar): use n_a1=0, N_a1=0 (toolkit convention). Override l_a1=0 explicitly
% since length(0)=1. Downstream lookup has explicit `if N_a1==0` branches.
% vfoptions.experienceassete is the *count* of EAE dims (1 or 2).
l_a2=vfoptions.experienceassete;
if length(n_a)<=l_a2
    n_a1=0;
    N_a1=0;
    l_a1=0;
else
    n_a1=n_a(1:end-l_a2);
    N_a1=prod(n_a1);
    l_a1=length(n_a1);
end
n_a2=n_a(end-l_a2+1:end); % last l_a2 dims are the experience asset(s)
a2_grid=a_grid(sum(n_a1)+1:end);

% Which d drives the experience asset. With semiz, d ordering is [...other, d_expasset, d_semiz];
% the last l_dsemiz are for semiz, the l_d2 immediately before them drive the expasset.
if isfield(vfoptions,'l_dexperienceassete')
    l_d2=vfoptions.l_dexperienceassete;
else
    l_d2=1;
end
whichisdforexpasset=(l_d-l_dsemiz-l_d2+1):(l_d-l_dsemiz);

% aprimeFnParamNames: leading inputs are (d_expasset..., a2, e...)
temp=getAnonymousFnInputNames(aprimeFn);
if length(temp)>(l_d2+l_a2+l_e+(l_a2>=2))  % the (l_a2>=2) term is the 'whicha' selector slot, which aprimeFn only takes when there are two experience assets
    aprimeFnParamNames={temp{l_d2+l_a2+l_e+(l_a2>=2)+1:end}};
else
    aprimeFnParamNames={};
end

% Joint Markov-like shock dim = [semiz, z] (z may be empty); e is a separate axis
if N_z==0
    n_shocks=n_semiz;
else
    n_shocks=[n_semiz,n_z];
end
N_shocks=N_semiz*max(N_z,1);

ReturnFnParamNames=ReturnFnParamNamesFn(ReturnFn,n_d,n_a,n_z,N_j,vfoptions,Parameters);

a_gridvals=CreateGridvals(n_a,a_grid,1);
semiz_gridvals_J=vfoptions.semiz_gridvals_J;
pi_semiz_J=vfoptions.pi_semiz_J;

%% PolicyValues (PolicyInd2Val_FHorz handles experienceassete internally; auto-adds n_semiz and n_e)
PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1);
l_daprime=size(PolicyValues,1); % = l_d + l_a1
% PolicyValues shape: [l_daprime, N_a, N_shocks*N_e, N_j]
PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]);

%% Reshape Policy to canonical Kron form
Policy_k=reshape(Policy,[l_d+l_a1, N_a, N_shocks, N_e, N_j]);

%% d_semiz_idx: last l_dsemiz components of d
d_semiz_idx=ones(N_a,N_shocks,N_e,N_j,'gpuArray');
cumprods_dsemiz=[1, cumprod(n_dsemiz(1:end-1))];
for ii=1:l_dsemiz
    comp=shiftdim(Policy_k(l_d-l_dsemiz+ii, :, :, :, :),1);
    d_semiz_idx=d_semiz_idx+cumprods_dsemiz(ii)*(comp-1);
end

%% a1prime joint index across N_a1 dims (positions l_d+1 .. l_d+l_a1)
a1prime_idx=ones(N_a,N_shocks,N_e,N_j,'gpuArray');
cumprods_a1=[1, cumprod(n_a1(1:end-1))];
for ii=1:l_a1
    comp=shiftdim(Policy_k(l_d+ii, :, :, :, :),1);
    a1prime_idx=a1prime_idx+cumprods_a1(ii)*(comp-1);
end

%% Joint Markov-like shock gridvals for ReturnFn (semiz, then z if present)
if N_z==0
    joint_gridvals_J=semiz_gridvals_J;
else
    joint_gridvals_J=zeros(N_shocks, length(n_semiz)+length(n_z), N_j, 'gpuArray');
    for jj=1:N_j
        joint_gridvals_J(:,:,jj)=[repmat(semiz_gridvals_J(:,:,jj),N_z,1), repelem(z_gridvals_J(:,:,jj),N_semiz,1)];
    end
end

%% Backward iteration
V=zeros(N_a, N_shocks, N_e, N_j, 'gpuArray');

[~, SZ_grid_noz]=ndgrid(1:N_a, 1:N_semiz);
if N_z>0
    [~, SZ_grid, Z_grid]=ndgrid(1:N_a, 1:N_semiz, 1:N_z);
end

for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Step 1: a2primeIndex, a2primeProbs at this age
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames, jj);
    Policy_slice=reshape(Policy_k(:,:,:,:,jj), [l_d+l_a1, N_a, N_shocks*N_e]);
    [a2primeIndex, a2primeProbs]=CreateaprimePolicyExperienceAssete(Policy_slice, aprimeFn, whichisdforexpasset, n_d, n_a1, n_a2, vfoptions.n_e, N_semiz, N_z, N_e, d_grid, a2_grid, vfoptions.e_gridvals_J(:,:,jj), aprimeFnParamsVec);
    % Shapes:
    %   N_z==0: [N_a, N_semiz*N_e]
    %   N_z>0:  [N_a, N_semiz*N_z*N_e]

    % Step 2: ReturnFn at policy
    FnToEvaluateParamsCell=CreateCellFromParams(Parameters,ReturnFnParamNames,jj);
    F_jj=reshape(EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell, PolicyValuesPermute(:,:,:,jj), l_daprime, n_a, [n_shocks,vfoptions.n_e], a_gridvals, [repmat(joint_gridvals_J(:,:,jj),N_e,1), repelem(vfoptions.e_gridvals_J(:,:,jj),N_shocks,1)]), [N_a, N_shocks, N_e]);

    if jj==N_j
        V(:,:,:,jj)=F_jj;
    else
        beta=prod(gpuArray(CreateVectorFromParams(Parameters,DiscountFactorParamNames,jj)));

        % Step 3a: integrate next-period V over e' (iid)
        V_next=V(:,:,:,jj+1);
        V_next=sum(V_next .* shiftdim(vfoptions.pi_e_J(:,jj+1), -2), 3); % [N_a, N_shocks]
        V_next=reshape(V_next, [N_a, N_shocks]);

        % Step 3b: integrate over z' (markov, does not depend on d_semiz) if N_z>0
        if N_z==0
            EV_after_z=V_next;
        else
            V_next_r=reshape(V_next, [N_a, N_semiz, N_z]);
            EVw=V_next_r;
            EVinf=(EVw==-Inf);
            EVw(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EVw=reshape(EVw,[],size(pi_z_J(:,:,jj)',1))*pi_z_J(:,:,jj)'; % expectation over zprime as a matrix product, leading dims folded
            EVw(reshape(EVinf,[],size(pi_z_J(:,:,jj)',1))*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
            EV_after_z=reshape(EVw,[size(V_next_r,1),size(V_next_r,2),1,size(pi_z_J(:,:,jj)',2)]);
            EV_after_z=reshape(EV_after_z, [N_a, N_semiz, N_z]);
        end

        % Step 3c: for each d_semiz, integrate over semiz' -> EVnext_byd2
        if N_z==0
            EVnext_byd2=zeros(N_a, N_semiz, N_dsemiz, 'gpuArray');
            for d2_c=1:N_dsemiz
                pi_d2c=pi_semiz_J(:,:,d2_c,jj)';
                EVw=EV_after_z .* shiftdim(pi_d2c, -1); EVw(isnan(EVw))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so zero the terms BEFORE summing
                EVd2c=sum(EVw,2);
                EVnext_byd2(:,:,d2_c)=reshape(EVd2c, [N_a, N_semiz]);
            end
        else
            EVnext_byd2=zeros(N_a, N_semiz, N_z, N_dsemiz, 'gpuArray');
            for d2_c=1:N_dsemiz
                pi_d2c=pi_semiz_J(:,:,d2_c,jj)';
                pi_reshape=reshape(pi_d2c, [1, N_semiz, 1, N_semiz]);
                EVw=EV_after_z .* pi_reshape; EVw(isnan(EVw))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so zero the terms BEFORE summing
                EVd2c=sum(EVw,2);
                EVnext_byd2(:,:,:,d2_c)=reshape(permute(EVd2c, [1,4,3,2]), [N_a, N_semiz, N_z]);
            end
        end

        % Step 4: per-state lookup -- per-e iteration since a2primeIndex/Policy all depend on e
        if N_z==0
            EVnext_atpolicy=zeros(N_a, N_semiz, N_e, 'gpuArray');
            for e_c=1:N_e
                block=(e_c-1)*N_shocks + (1:N_shocks);
                d2_e =reshape(d_semiz_idx(:,:,e_c,jj),[N_a, N_semiz]);
                base_off=reshape(N_a*(SZ_grid_noz(:)-1)+N_a*N_semiz*(d2_e(:)-1), [N_a, N_semiz]);
                if l_a2==1
                    a2pIdx_e=reshape(a2primeIndex(:,block),[N_a, N_semiz]);
                    a2pPrb_e=reshape(a2primeProbs(:,block),[N_a, N_semiz]);
                    if N_a1==0
                        aprime_low_e=a2pIdx_e;
                        aprime_up_e =a2pIdx_e+1;
                    else
                        a1p_e=reshape(a1prime_idx(:,:,e_c,jj),[N_a, N_semiz]);
                        aprime_low_e=a1p_e+N_a1*(a2pIdx_e-1);
                        aprime_up_e =a1p_e+N_a1*(a2pIdx_e);
                    end
                    lo_idx=aprime_low_e+base_off;
                    up_idx=aprime_up_e +base_off;
                    EV_lo=reshape(EVnext_byd2(lo_idx(:)),[N_a, N_semiz]);
                    EV_up=reshape(EVnext_byd2(up_idx(:)),[N_a, N_semiz]);
                    EVnext_atpolicy(:,:,e_c)=a2pPrb_e.*EV_lo+(1-a2pPrb_e).*EV_up;
                else
                    % l_a2==2: a2primeIndex/a2primeProbs carry a per-dim factored second dimension.
                    % Nested 2-corner interpolation with skipinterp at each level and per-contribution
                    % NaN cleanup, so a zero weight against an infinite node (0*(-Inf)=NaN) does not
                    % poison the sum.
                    n_a2_1=n_a2(1);
                    loIdx_1=reshape(a2primeIndex(:,1,block),[N_a, N_semiz]);
                    loIdx_2=reshape(a2primeIndex(:,2,block),[N_a, N_semiz]);
                    prob_1 =reshape(a2primeProbs(:,1,block),[N_a, N_semiz]);
                    prob_2 =reshape(a2primeProbs(:,2,block),[N_a, N_semiz]);
                    if N_a1==0
                        aprime_ll=loIdx_1+n_a2_1*(loIdx_2-1);
                        aprime_hl=(loIdx_1+1)+n_a2_1*(loIdx_2-1);
                        aprime_lh=loIdx_1+n_a2_1*loIdx_2;
                        aprime_hh=(loIdx_1+1)+n_a2_1*loIdx_2;
                    else
                        a1p_e=reshape(a1prime_idx(:,:,e_c,jj),[N_a, N_semiz]);
                        aprime_ll=a1p_e+N_a1*(loIdx_1+n_a2_1*(loIdx_2-1)-1);
                        aprime_hl=a1p_e+N_a1*((loIdx_1+1)+n_a2_1*(loIdx_2-1)-1);
                        aprime_lh=a1p_e+N_a1*(loIdx_1+n_a2_1*loIdx_2-1);
                        aprime_hh=a1p_e+N_a1*((loIdx_1+1)+n_a2_1*loIdx_2-1);
                    end
                    ll_idx=aprime_ll+base_off; hl_idx=aprime_hl+base_off;
                    lh_idx=aprime_lh+base_off; hh_idx=aprime_hh+base_off;
                    V_ll=reshape(EVnext_byd2(ll_idx(:)),[N_a, N_semiz]);
                    V_hl=reshape(EVnext_byd2(hl_idx(:)),[N_a, N_semiz]);
                    V_lh=reshape(EVnext_byd2(lh_idx(:)),[N_a, N_semiz]);
                    V_hh=reshape(EVnext_byd2(hh_idx(:)),[N_a, N_semiz]);
                    p1_loy=prob_1; p1_loy(V_ll==V_hl)=0;
                    c_ll=p1_loy.*V_ll; c_ll(isnan(c_ll))=0;
                    c_hl=(1-p1_loy).*V_hl; c_hl(isnan(c_hl))=0;
                    EV_loy=c_ll+c_hl;
                    p1_hiy=prob_1; p1_hiy(V_lh==V_hh)=0;
                    c_lh=p1_hiy.*V_lh; c_lh(isnan(c_lh))=0;
                    c_hh=(1-p1_hiy).*V_hh; c_hh(isnan(c_hh))=0;
                    EV_hiy=c_lh+c_hh;
                    p2=prob_2; p2(EV_loy==EV_hiy)=0;
                    c_loy=p2.*EV_loy; c_loy(isnan(c_loy))=0;
                    c_hiy=(1-p2).*EV_hiy; c_hiy(isnan(c_hiy))=0;
                    EVnext_atpolicy(:,:,e_c)=c_loy+c_hiy;
                end
            end
            V(:,:,:,jj)=F_jj+beta*EVnext_atpolicy;
        else
            EVnext_atpolicy=zeros(N_a, N_semiz, N_z, N_e, 'gpuArray');
            for e_c=1:N_e
                block=(e_c-1)*N_shocks + (1:N_shocks);
                d2_e =reshape(d_semiz_idx(:,:,e_c,jj),[N_a, N_semiz, N_z]);
                base_off=reshape(N_a*(SZ_grid(:)-1)+N_a*N_semiz*(Z_grid(:)-1)+N_a*N_semiz*N_z*(d2_e(:)-1), [N_a, N_semiz, N_z]);
                if l_a2==1
                    a2pIdx_e=reshape(a2primeIndex(:,block),[N_a, N_semiz, N_z]);
                    a2pPrb_e=reshape(a2primeProbs(:,block),[N_a, N_semiz, N_z]);
                    if N_a1==0
                        aprime_low_e=a2pIdx_e;
                        aprime_up_e =a2pIdx_e+1;
                    else
                        a1p_e=reshape(a1prime_idx(:,:,e_c,jj),[N_a, N_semiz, N_z]);
                        aprime_low_e=a1p_e+N_a1*(a2pIdx_e-1);
                        aprime_up_e =a1p_e+N_a1*(a2pIdx_e);
                    end
                    lo_idx=aprime_low_e+base_off;
                    up_idx=aprime_up_e +base_off;
                    EV_lo=reshape(EVnext_byd2(lo_idx(:)),[N_a, N_semiz, N_z]);
                    EV_up=reshape(EVnext_byd2(up_idx(:)),[N_a, N_semiz, N_z]);
                    EVnext_atpolicy(:,:,:,e_c)=a2pPrb_e.*EV_lo+(1-a2pPrb_e).*EV_up;
                else
                    % l_a2==2: a2primeIndex/a2primeProbs carry a per-dim factored second dimension.
                    % Nested 2-corner interpolation with skipinterp at each level and per-contribution
                    % NaN cleanup, so a zero weight against an infinite node (0*(-Inf)=NaN) does not
                    % poison the sum.
                    n_a2_1=n_a2(1);
                    loIdx_1=reshape(a2primeIndex(:,1,block),[N_a, N_semiz, N_z]);
                    loIdx_2=reshape(a2primeIndex(:,2,block),[N_a, N_semiz, N_z]);
                    prob_1 =reshape(a2primeProbs(:,1,block),[N_a, N_semiz, N_z]);
                    prob_2 =reshape(a2primeProbs(:,2,block),[N_a, N_semiz, N_z]);
                    if N_a1==0
                        aprime_ll=loIdx_1+n_a2_1*(loIdx_2-1);
                        aprime_hl=(loIdx_1+1)+n_a2_1*(loIdx_2-1);
                        aprime_lh=loIdx_1+n_a2_1*loIdx_2;
                        aprime_hh=(loIdx_1+1)+n_a2_1*loIdx_2;
                    else
                        a1p_e=reshape(a1prime_idx(:,:,e_c,jj),[N_a, N_semiz, N_z]);
                        aprime_ll=a1p_e+N_a1*(loIdx_1+n_a2_1*(loIdx_2-1)-1);
                        aprime_hl=a1p_e+N_a1*((loIdx_1+1)+n_a2_1*(loIdx_2-1)-1);
                        aprime_lh=a1p_e+N_a1*(loIdx_1+n_a2_1*loIdx_2-1);
                        aprime_hh=a1p_e+N_a1*((loIdx_1+1)+n_a2_1*loIdx_2-1);
                    end
                    ll_idx=aprime_ll+base_off; hl_idx=aprime_hl+base_off;
                    lh_idx=aprime_lh+base_off; hh_idx=aprime_hh+base_off;
                    V_ll=reshape(EVnext_byd2(ll_idx(:)),[N_a, N_semiz, N_z]);
                    V_hl=reshape(EVnext_byd2(hl_idx(:)),[N_a, N_semiz, N_z]);
                    V_lh=reshape(EVnext_byd2(lh_idx(:)),[N_a, N_semiz, N_z]);
                    V_hh=reshape(EVnext_byd2(hh_idx(:)),[N_a, N_semiz, N_z]);
                    p1_loy=prob_1; p1_loy(V_ll==V_hl)=0;
                    c_ll=p1_loy.*V_ll; c_ll(isnan(c_ll))=0;
                    c_hl=(1-p1_loy).*V_hl; c_hl(isnan(c_hl))=0;
                    EV_loy=c_ll+c_hl;
                    p1_hiy=prob_1; p1_hiy(V_lh==V_hh)=0;
                    c_lh=p1_hiy.*V_lh; c_lh(isnan(c_lh))=0;
                    c_hh=(1-p1_hiy).*V_hh; c_hh(isnan(c_hh))=0;
                    EV_hiy=c_lh+c_hh;
                    p2=prob_2; p2(EV_loy==EV_hiy)=0;
                    c_loy=p2.*EV_loy; c_loy(isnan(c_loy))=0;
                    c_hiy=(1-p2).*EV_hiy; c_hiy(isnan(c_hiy))=0;
                    EVnext_atpolicy(:,:,:,e_c)=c_loy+c_hiy;
                end
            end
            V(:,:,:,jj)=F_jj+beta*reshape(EVnext_atpolicy, [N_a, N_shocks, N_e]);
        end
    end
end

%% Reshape V out of Kron form
if N_z==0
    V=reshape(V, [n_a, n_semiz, vfoptions.n_e, N_j]);
else
    V=reshape(V, [n_a, n_semiz, n_z, vfoptions.n_e, N_j]);
end



varargout={V};

end
