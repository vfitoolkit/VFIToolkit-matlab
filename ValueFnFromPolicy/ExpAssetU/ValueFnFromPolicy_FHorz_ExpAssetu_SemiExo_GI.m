function varargout=ValueFnFromPolicy_FHorz_ExpAssetu_SemiExo_GI(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions)
% Compute V from a given Policy when the model has experienceassetu (vfoptions.experienceassetu>=1),
% semi-exogenous shocks (n_semiz>0), AND uses the grid interpolation layer (vfoptions.gridinterplayer==1).
%
% Per-state EVnext lookup combines four pieces:
%   - a1 fine-grid interpolation (lower/upper a1 grid point + L2 weight)
%   - a2 interpolation via a2primeIndex/a2primeProbs (from CreateaprimePolicyExperienceAssetu)
%   - d_semiz indirection: pick the d2-slice of EVnext_byd2 via d_semiz_idx
%   - sum over the iid u shock with pi_u (u does NOT enter Policy)

%% Setup
% Semiz gridvals + pi_semiz_J
if ~isfield(vfoptions,'pi_semiz_J')
    vfoptions=SemiExogShockSetup_FHorz(n_d,N_j,d_grid,Parameters,vfoptions,3);
end
% z gridvals
[z_gridvals_J, pi_z_J, vfoptions]=ExogShockSetup_FHorz(n_z,z_grid,pi_z,N_j,Parameters,vfoptions,3,0);

if ~isfield(vfoptions,'aprimeFn')
    error('To use experienceassetu you must define vfoptions.aprimeFn')
end
aprimeFn=vfoptions.aprimeFn;
if ~isfield(vfoptions,'n_u'),    error('To use experienceassetu you must define vfoptions.n_u'),    end
if ~isfield(vfoptions,'u_grid'), error('To use experienceassetu you must define vfoptions.u_grid'), end
if ~isfield(vfoptions,'pi_u'),   error('To use experienceassetu you must define vfoptions.pi_u'),   end
n_u=vfoptions.n_u;
u_grid=gpuArray(vfoptions.u_grid);
pi_u=gpuArray(vfoptions.pi_u);
N_u=prod(n_u);
l_u=length(n_u);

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
    error('ValueFnFromPolicy_FHorz_ExpAssetu_SemiExo_GI: experienceassetu+semiz requires at least one decision variable')
end
l_d=length(n_d);
l_a=length(n_a);

% noa1 case (n_a is scalar -- experience asset is the only endogenous state): GI refines a1, which
% doesn't apply when there's no a1. Fall back to non-GI SemiExo version (which handles noa1 correctly).
% Matches the upstream VFI convention (noa1 has no GI/DC/DC+GI raw files).
% vfoptions.experienceassetu is the *count* of EAU dims (1 or 2).
l_a2=vfoptions.experienceassetu;
if length(n_a)<=l_a2
    vfoptions.gridinterplayer=0;
    V=ValueFnFromPolicy_FHorz_ExpAssetu_SemiExo(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions);
    varargout={V};
    return
end
n_a1=n_a(1:end-l_a2);
N_a1=prod(n_a1);
n_a2=n_a(end-l_a2+1:end); % last l_a2 dims are the experience asset(s)
N_a2=prod(n_a2);
a1_grid=a_grid(1:sum(n_a1));
a2_grid=a_grid(sum(n_a1)+1:end);
l_a1=length(n_a1);
% l_a2 already set from vfoptions.experienceassetu above
l_aprime=l_a1; % Policy stores a1prime only (plus L2 in GI); a2prime implicit

if isfield(vfoptions,'l_dexperienceassetu')
    l_d2=vfoptions.l_dexperienceassetu;
else
    l_d2=1;
end
whichisdforexpasset=(l_d-l_dsemiz-l_d2+1):(l_d-l_dsemiz);
n_d2=n_d(whichisdforexpasset);

temp=getAnonymousFnInputNames(aprimeFn);
if length(temp)>(l_d2+l_a2+l_u+(l_a2>=2))  % the (l_a2>=2) term is the 'whicha' selector slot, which aprimeFn only takes when there are two experience assets
    aprimeFnParamNames={temp{l_d2+l_a2+l_u+(l_a2>=2)+1:end}};
else
    aprimeFnParamNames={};
end

if N_z==0
    n_shocks=n_semiz;
else
    n_shocks=[n_semiz,n_z];
end
N_shocks=N_semiz*max(N_z,1);

n2short=vfoptions.ngridinterp;

ReturnFnParamNames=ReturnFnParamNamesFn(ReturnFn,n_d,n_a,n_z,N_j,vfoptions,Parameters);

a_gridvals=CreateGridvals(n_a,a_grid,1);
semiz_gridvals_J=vfoptions.semiz_gridvals_J;
pi_semiz_J=vfoptions.pi_semiz_J;

%% PolicyValues (PolicyInd2Val_FHorz handles experienceassetu+GI internally)
PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1);
l_daprime=size(PolicyValues,1); % = l_d + l_a1
if N_e==0
    PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]);
else
    PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]);
end

%% Strip trailing L2flag channel from Policy if present
size_first=l_d+l_a1+1; % under GI: d, a1mid, L2 -> l_d + l_a1 + 1 channels
if size(Policy,1) > size_first
    tempsize=size(Policy);
    Policy=reshape(Policy,[tempsize(1), prod(tempsize)/tempsize(1)]);
    Policy=reshape(Policy(1:size_first,:), [size_first, tempsize(2:end)]);
end

%% Reshape Policy to canonical Kron form
if N_e==0
    Policy_k=reshape(Policy,[size_first, N_a, N_shocks, N_j]);
else
    Policy_k=reshape(Policy,[size_first, N_a, N_shocks, N_e, N_j]);
end

%% d_semiz_idx: last l_dsemiz components of d
if N_e==0
    d_semiz_idx=ones(N_a,N_shocks,N_j,'gpuArray');
else
    d_semiz_idx=ones(N_a,N_shocks,N_e,N_j,'gpuArray');
end
cumprods_dsemiz=[1, cumprod(n_dsemiz(1:end-1))];
for ii=1:l_dsemiz
    comp=shiftdim(Policy_k(l_d-l_dsemiz+ii, :, :, :, :),1);
    d_semiz_idx=d_semiz_idx+cumprods_dsemiz(ii)*(comp-1);
end

%% a1prime: lower grid index (position l_d+1) + L2 (last). Other a1 components at l_d+2..l_d+l_a1.
% ValueFnIter converts the midpoint to the lower grid index before returning Policy (the adjust
% block at the end of the GI raws), so this row is the lower index and not the midpoint.
a1_lowerind=shiftdim(Policy_k(l_d+1,:,:,:,:),1);
L2    =shiftdim(Policy_k(l_d+l_a1+1,:,:,:,:),1);
w_a1_upper=(L2-1)/(n2short+1);
w_a1_lower=1-w_a1_upper;
cumprods_a1=[1, cumprod(n_a1(1:end-1))];
a1_lower=a1_lowerind;
for ii=2:l_a1
    comp=shiftdim(Policy_k(l_d+ii,:,:,:,:),1);
    a1_lower=a1_lower+cumprods_a1(ii)*(comp-1);
end
a1_upper=a1_lower+1;
a1_top_clamp=(a1_lowerind>=n_a1(1));
a1_upper(a1_top_clamp)=a1_lower(a1_top_clamp);

%% Joint shock gridvals for ReturnFn
if N_z==0
    joint_gridvals_J=semiz_gridvals_J;
else
    joint_gridvals_J=zeros(N_shocks, length(n_semiz)+length(n_z), N_j, 'gpuArray');
    for jj=1:N_j
        joint_gridvals_J(:,:,jj)=[repmat(semiz_gridvals_J(:,:,jj),N_z,1), repelem(z_gridvals_J(:,:,jj),N_semiz,1)];
    end
end

%% Backward iteration
if N_e==0
    V=zeros(N_a, N_shocks, N_j, 'gpuArray');
else
    V=zeros(N_a, N_shocks, N_e, N_j, 'gpuArray');
end

[~, SZ_grid_noz]=ndgrid(1:N_a, 1:N_semiz);
if N_z>0
    [~, SZ_grid, Z_grid]=ndgrid(1:N_a, 1:N_semiz, 1:N_z);
end

for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Step 1: a2primeIndex, a2primeProbs at this age -- helper adds the u dim
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames, jj);
    if N_e==0
        Policy_slice=Policy_k(:,:,:,jj); % [size_first, N_a, N_shocks]
    else
        Policy_slice=reshape(Policy_k(:,:,:,:,jj), [size_first, N_a, N_shocks*N_e]);
    end
    [a2primeIndex, a2primeProbs]=CreateaprimePolicyExperienceAssetu(Policy_slice, aprimeFn, whichisdforexpasset, n_d, n_a1, n_a2, N_shocks*max(N_e,1), n_u, d_grid, a2_grid, u_grid, aprimeFnParamsVec);
    if length(n_a2)==2
        % l_a2==2: per-dim factored output; pull out the two lower indexes and their probs, shaped
        % exactly as the l_a2==1 a2primeIndex/a2primeProbs, then each branch folds the a2 lattice.
        loIdx_1=reshape(a2primeIndex(:,1,:,:),[N_a,N_shocks*max(N_e,1),N_u]);
        loIdx_2=reshape(a2primeIndex(:,2,:,:),[N_a,N_shocks*max(N_e,1),N_u]);
        pr_1=reshape(a2primeProbs(:,1,:,:),[N_a,N_shocks*max(N_e,1),N_u]);
        pr_2=reshape(a2primeProbs(:,2,:,:),[N_a,N_shocks*max(N_e,1),N_u]);
    end
    % Shapes:
    %   N_e==0: [N_a, N_shocks,    N_u]
    %   N_e>0:  [N_a, N_shocks*N_e, N_u]

    % Step 2: ReturnFn at policy
    FnToEvaluateParamsCell=CreateCellFromParams(Parameters,ReturnFnParamNames,jj);
    if N_e==0
        F_jj=EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell, PolicyValuesPermute(:,:,:,jj), l_daprime, n_a, n_shocks, a_gridvals, joint_gridvals_J(:,:,jj));
    else
        F_jj=reshape(EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell, PolicyValuesPermute(:,:,:,jj), l_daprime, n_a, [n_shocks,vfoptions.n_e], a_gridvals, [repmat(joint_gridvals_J(:,:,jj),N_e,1), repelem(vfoptions.e_gridvals_J(:,:,jj),N_shocks,1)]), [N_a, N_shocks, N_e]);
    end

    if jj==N_j
        if N_e==0
            V(:,:,jj)=F_jj;
        else
            V(:,:,:,jj)=F_jj;
        end
    else
        beta=prod(gpuArray(CreateVectorFromParams(Parameters,DiscountFactorParamNames,jj)));

        % Step 3a: integrate over e' (if any)
        if N_e==0
            V_next=V(:,:,jj+1);
        else
            V_next=V(:,:,:,jj+1);
            V_next=sum(V_next .* shiftdim(vfoptions.pi_e_J(:,jj+1), -2), 3);
            V_next=reshape(V_next, [N_a, N_shocks]);
        end

        % Step 3b: integrate over z' (markov)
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
                EVw=EV_after_z .* shiftdim(pi_d2c, -1); EVw(isnan(EVw))=0; % zero the zero-weight terms BEFORE summing (after the sum would destroy it)
                EVd2c=sum(EVw,2);
                EVnext_byd2(:,:,d2_c)=reshape(EVd2c, [N_a, N_semiz]);
            end
        else
            EVnext_byd2=zeros(N_a, N_semiz, N_z, N_dsemiz, 'gpuArray');
            for d2_c=1:N_dsemiz
                pi_d2c=pi_semiz_J(:,:,d2_c,jj)';
                pi_reshape=reshape(pi_d2c, [1, N_semiz, 1, N_semiz]);
                EVw=EV_after_z .* pi_reshape; EVw(isnan(EVw))=0; % zero the zero-weight terms BEFORE summing (after the sum would destroy it)
                EVd2c=sum(EVw,2);
                EVnext_byd2(:,:,:,d2_c)=reshape(permute(EVd2c, [1,4,3,2]), [N_a, N_semiz, N_z]);
            end
        end

        % Step 4: per-state 2x2 corner interpolation on EVnext_byd2 at d_semiz-selected slice, summed over u with pi_u.
        % Corners: (a1_low, a2_low), (a1_low, a2_up), (a1_up, a2_low), (a1_up, a2_up)
        if N_e==0
            a1l=a1_lower(:,:,jj); a1u=a1_upper(:,:,jj);
            wa1l=w_a1_lower(:,:,jj); wa1u=w_a1_upper(:,:,jj);
            d2_jj=d_semiz_idx(:,:,jj);
            if N_z==0
                a1l_r=reshape(a1l,[N_a, N_semiz]); a1u_r=reshape(a1u,[N_a, N_semiz]);
                wa1l_r=reshape(wa1l,[N_a, N_semiz]); wa1u_r=reshape(wa1u,[N_a, N_semiz]);
                if length(n_a2)==1
                    a2l=a2primeIndex;       a2u=a2primeIndex+1;    % [N_a, N_semiz, N_u]
                    wa2l=a2primeProbs;      wa2u=1-a2primeProbs;
                    d2_r=reshape(d2_jj,[N_a, N_semiz]);
                    base_off=reshape(N_a*(SZ_grid_noz(:)-1)+N_a*N_semiz*(d2_r(:)-1), [N_a, N_semiz]);
                    lin_LL=a1l_r+N_a1*(a2l-1)+base_off; % broadcasts over u -> [N_a, N_semiz, N_u]
                    lin_LU=a1l_r+N_a1*(a2u-1)+base_off;
                    lin_UL=a1u_r+N_a1*(a2l-1)+base_off;
                    lin_UU=a1u_r+N_a1*(a2u-1)+base_off;
                    EV_LL=reshape(EVnext_byd2(lin_LL(:)),[N_a, N_semiz, N_u]);
                    EV_LU=reshape(EVnext_byd2(lin_LU(:)),[N_a, N_semiz, N_u]);
                    EV_UL=reshape(EVnext_byd2(lin_UL(:)),[N_a, N_semiz, N_u]);
                    EV_UU=reshape(EVnext_byd2(lin_UU(:)),[N_a, N_semiz, N_u]);
                    % a zero weight against an infinite node gives 0*(-Inf)=NaN, so zero each term BEFORE summing
                    per_u=wa1l_r.*wa2l.*EV_LL; per_u(isnan(per_u))=0;
                    EVterm=wa1l_r.*wa2u.*EV_LU; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                    EVterm=wa1u_r.*wa2l.*EV_UL; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                    EVterm=wa1u_r.*wa2u.*EV_UU; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                else
                    % l_a2==2: a2primeIndex/a2primeProbs are per-dim factored, so the corner count doubles:
                    % 2 (a1) x 2 (a2_1) x 2 (a2_2) = 8. Same FLAT weight product as the l_a2==1 arm above
                    % (this file class's convention), each term NaN-zeroed before it is added. d2_r/base_off
                    % are recomputed here: they depend only on names outside this guard.
                    n_a2_1=n_a2(1);
                    lo1=loIdx_1; lo2=loIdx_2;
                    pq_1=pr_1; pq_2=pr_2;
                    d2_r=reshape(d2_jj,[N_a, N_semiz]);
                    base_off=reshape(N_a*(SZ_grid_noz(:)-1)+N_a*N_semiz*(d2_r(:)-1), [N_a, N_semiz]);
                    per_u=zeros([N_a, N_semiz, N_u],'like',EVnext_byd2);
                    bits=[0 0; 1 0; 0 1; 1 1];
                    for c=1:4
                        b1=bits(c,1); b2=bits(c,2);
                        a2k=(lo1+b1)+n_a2_1*((lo2+b2)-1);
                        w2=pq_1; if b1==1, w2=1-w2; end
                        q2=pq_2; if b2==1, q2=1-q2; end
                        linl=a1l_r+N_a1*(a2k-1)+base_off;
                        linu=a1u_r+N_a1*(a2k-1)+base_off;
                        EV_L=reshape(EVnext_byd2(linl(:)),[N_a, N_semiz, N_u]);
                        EV_U=reshape(EVnext_byd2(linu(:)),[N_a, N_semiz, N_u]);
                        EVterm=wa1l_r.*w2.*q2.*EV_L; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                        EVterm=wa1u_r.*w2.*q2.*EV_U; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                    end
                end
                EVw=per_u .* shiftdim(pi_u,-2); EVw(isnan(EVw))=0; % zero the zero-weight terms BEFORE summing (after the sum would destroy it)
                EVnext_atpolicy=sum(EVw,3); % [N_a, N_semiz]
                V(:,:,jj)=F_jj+beta*EVnext_atpolicy;
            else
                a1l_r=reshape(a1l,[N_a, N_semiz, N_z]); a1u_r=reshape(a1u,[N_a, N_semiz, N_z]);
                wa1l_r=reshape(wa1l,[N_a, N_semiz, N_z]); wa1u_r=reshape(wa1u,[N_a, N_semiz, N_z]);
                if length(n_a2)==1
                    a2l=reshape(a2primeIndex,[N_a, N_semiz, N_z, N_u]); a2u=a2l+1;
                    wa2l=reshape(a2primeProbs,[N_a, N_semiz, N_z, N_u]); wa2u=1-wa2l;
                    d2_r=reshape(d2_jj,[N_a, N_semiz, N_z]);
                    base_off=reshape(N_a*(SZ_grid(:)-1)+N_a*N_semiz*(Z_grid(:)-1)+N_a*N_semiz*N_z*(d2_r(:)-1), [N_a, N_semiz, N_z]);
                    lin_LL=a1l_r+N_a1*(a2l-1)+base_off;
                    lin_LU=a1l_r+N_a1*(a2u-1)+base_off;
                    lin_UL=a1u_r+N_a1*(a2l-1)+base_off;
                    lin_UU=a1u_r+N_a1*(a2u-1)+base_off;
                    EV_LL=reshape(EVnext_byd2(lin_LL(:)),[N_a, N_semiz, N_z, N_u]);
                    EV_LU=reshape(EVnext_byd2(lin_LU(:)),[N_a, N_semiz, N_z, N_u]);
                    EV_UL=reshape(EVnext_byd2(lin_UL(:)),[N_a, N_semiz, N_z, N_u]);
                    EV_UU=reshape(EVnext_byd2(lin_UU(:)),[N_a, N_semiz, N_z, N_u]);
                    % a zero weight against an infinite node gives 0*(-Inf)=NaN, so zero each term BEFORE summing
                    per_u=wa1l_r.*wa2l.*EV_LL; per_u(isnan(per_u))=0;
                    EVterm=wa1l_r.*wa2u.*EV_LU; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                    EVterm=wa1u_r.*wa2l.*EV_UL; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                    EVterm=wa1u_r.*wa2u.*EV_UU; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                else
                    % l_a2==2: a2primeIndex/a2primeProbs are per-dim factored, so the corner count doubles:
                    % 2 (a1) x 2 (a2_1) x 2 (a2_2) = 8. Same FLAT weight product as the l_a2==1 arm above
                    % (this file class's convention), each term NaN-zeroed before it is added. d2_r/base_off
                    % are recomputed here: they depend only on names outside this guard.
                    n_a2_1=n_a2(1);
                    lo1=reshape(loIdx_1,[N_a, N_semiz, N_z, N_u]); lo2=reshape(loIdx_2,[N_a, N_semiz, N_z, N_u]);
                    pq_1=reshape(pr_1,[N_a, N_semiz, N_z, N_u]); pq_2=reshape(pr_2,[N_a, N_semiz, N_z, N_u]);
                    d2_r=reshape(d2_jj,[N_a, N_semiz, N_z]);
                    base_off=reshape(N_a*(SZ_grid(:)-1)+N_a*N_semiz*(Z_grid(:)-1)+N_a*N_semiz*N_z*(d2_r(:)-1), [N_a, N_semiz, N_z]);
                    per_u=zeros([N_a, N_semiz, N_z, N_u],'like',EVnext_byd2);
                    bits=[0 0; 1 0; 0 1; 1 1];
                    for c=1:4
                        b1=bits(c,1); b2=bits(c,2);
                        a2k=(lo1+b1)+n_a2_1*((lo2+b2)-1);
                        w2=pq_1; if b1==1, w2=1-w2; end
                        q2=pq_2; if b2==1, q2=1-q2; end
                        linl=a1l_r+N_a1*(a2k-1)+base_off;
                        linu=a1u_r+N_a1*(a2k-1)+base_off;
                        EV_L=reshape(EVnext_byd2(linl(:)),[N_a, N_semiz, N_z, N_u]);
                        EV_U=reshape(EVnext_byd2(linu(:)),[N_a, N_semiz, N_z, N_u]);
                        EVterm=wa1l_r.*w2.*q2.*EV_L; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                        EVterm=wa1u_r.*w2.*q2.*EV_U; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                    end
                end
                EVw=per_u .* shiftdim(pi_u,-3); EVw(isnan(EVw))=0; % zero the zero-weight terms BEFORE summing (after the sum would destroy it)
                EVnext_atpolicy=sum(EVw,4); % [N_a, N_semiz, N_z]
                V(:,:,jj)=F_jj+beta*reshape(EVnext_atpolicy, [N_a, N_shocks]);
            end
        else
            if N_z==0
                EVnext_atpolicy=zeros(N_a, N_semiz, N_e, 'gpuArray');
                for e_c=1:N_e
                    block=(e_c-1)*N_shocks + (1:N_shocks);
                    a1l_e=reshape(a1_lower(:,:,e_c,jj),[N_a, N_semiz]);
                    a1u_e=reshape(a1_upper(:,:,e_c,jj),[N_a, N_semiz]);
                    wa1l_e=reshape(w_a1_lower(:,:,e_c,jj),[N_a, N_semiz]);
                    wa1u_e=reshape(w_a1_upper(:,:,e_c,jj),[N_a, N_semiz]);
                    % Hoisted above the l_a2 guard: both arms build base_off from it.
                    d2_e=reshape(d_semiz_idx(:,:,e_c,jj),[N_a, N_semiz]);
                    if length(n_a2)==1
                        a2l_e=reshape(a2primeIndex(:,block,:),[N_a, N_semiz, N_u]);
                        a2u_e=a2l_e+1;
                        wa2l_e=reshape(a2primeProbs(:,block,:),[N_a, N_semiz, N_u]);
                        wa2u_e=1-wa2l_e;
                        base_off=reshape(N_a*(SZ_grid_noz(:)-1)+N_a*N_semiz*(d2_e(:)-1), [N_a, N_semiz]);
                        lin_LL=a1l_e+N_a1*(a2l_e-1)+base_off;
                        lin_LU=a1l_e+N_a1*(a2u_e-1)+base_off;
                        lin_UL=a1u_e+N_a1*(a2l_e-1)+base_off;
                        lin_UU=a1u_e+N_a1*(a2u_e-1)+base_off;
                        EV_LL=reshape(EVnext_byd2(lin_LL(:)),[N_a, N_semiz, N_u]);
                        EV_LU=reshape(EVnext_byd2(lin_LU(:)),[N_a, N_semiz, N_u]);
                        EV_UL=reshape(EVnext_byd2(lin_UL(:)),[N_a, N_semiz, N_u]);
                        EV_UU=reshape(EVnext_byd2(lin_UU(:)),[N_a, N_semiz, N_u]);
                        % a zero weight against an infinite node gives 0*(-Inf)=NaN, so zero each term BEFORE summing
                        per_u=wa1l_e.*wa2l_e.*EV_LL; per_u(isnan(per_u))=0;
                        EVterm=wa1l_e.*wa2u_e.*EV_LU; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                        EVterm=wa1u_e.*wa2l_e.*EV_UL; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                        EVterm=wa1u_e.*wa2u_e.*EV_UU; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                    else
                        % l_a2==2: a2primeIndex/a2primeProbs are per-dim factored, so the corner count doubles:
                        % 2 (a1) x 2 (a2_1) x 2 (a2_2) = 8. Same FLAT weight product as the l_a2==1 arm above
                        % (this file class's convention), each term NaN-zeroed before it is added. base_off is
                        % recomputed here from d2_e, which is hoisted above the guard.
                        n_a2_1=n_a2(1);
                        lo1=reshape(loIdx_1(:,block,:),[N_a, N_semiz, N_u]); lo2=reshape(loIdx_2(:,block,:),[N_a, N_semiz, N_u]);
                        pq_1=reshape(pr_1(:,block,:),[N_a, N_semiz, N_u]); pq_2=reshape(pr_2(:,block,:),[N_a, N_semiz, N_u]);
                        base_off=reshape(N_a*(SZ_grid_noz(:)-1)+N_a*N_semiz*(d2_e(:)-1), [N_a, N_semiz]);
                        per_u=zeros([N_a, N_semiz, N_u],'like',EVnext_byd2);
                        bits=[0 0; 1 0; 0 1; 1 1];
                        for c=1:4
                            b1=bits(c,1); b2=bits(c,2);
                            a2k=(lo1+b1)+n_a2_1*((lo2+b2)-1);
                            w2=pq_1; if b1==1, w2=1-w2; end
                            q2=pq_2; if b2==1, q2=1-q2; end
                            linl=a1l_e+N_a1*(a2k-1)+base_off;
                            linu=a1u_e+N_a1*(a2k-1)+base_off;
                            EV_L=reshape(EVnext_byd2(linl(:)),[N_a, N_semiz, N_u]);
                            EV_U=reshape(EVnext_byd2(linu(:)),[N_a, N_semiz, N_u]);
                            EVterm=wa1l_e.*w2.*q2.*EV_L; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                            EVterm=wa1u_e.*w2.*q2.*EV_U; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                        end
                    end
                    EVnext_atpolicy(:,:,e_c)=sum(per_u .* shiftdim(pi_u,-2), 3);
                end
                EVnext_atpolicy(isnan(EVnext_atpolicy))=0; % zero corner weights times -Inf next-states give NaN
                V(:,:,:,jj)=F_jj+beta*EVnext_atpolicy;
            else
                EVnext_atpolicy=zeros(N_a, N_semiz, N_z, N_e, 'gpuArray');
                for e_c=1:N_e
                    block=(e_c-1)*N_shocks + (1:N_shocks);
                    a1l_e=reshape(a1_lower(:,:,e_c,jj),[N_a, N_semiz, N_z]);
                    a1u_e=reshape(a1_upper(:,:,e_c,jj),[N_a, N_semiz, N_z]);
                    wa1l_e=reshape(w_a1_lower(:,:,e_c,jj),[N_a, N_semiz, N_z]);
                    wa1u_e=reshape(w_a1_upper(:,:,e_c,jj),[N_a, N_semiz, N_z]);
                    % Hoisted above the l_a2 guard: both arms build base_off from it.
                    d2_e=reshape(d_semiz_idx(:,:,e_c,jj),[N_a, N_semiz, N_z]);
                    if length(n_a2)==1
                        a2l_e=reshape(a2primeIndex(:,block,:),[N_a, N_semiz, N_z, N_u]);
                        a2u_e=a2l_e+1;
                        wa2l_e=reshape(a2primeProbs(:,block,:),[N_a, N_semiz, N_z, N_u]);
                        wa2u_e=1-wa2l_e;
                        base_off=reshape(N_a*(SZ_grid(:)-1)+N_a*N_semiz*(Z_grid(:)-1)+N_a*N_semiz*N_z*(d2_e(:)-1), [N_a, N_semiz, N_z]);
                        lin_LL=a1l_e+N_a1*(a2l_e-1)+base_off;
                        lin_LU=a1l_e+N_a1*(a2u_e-1)+base_off;
                        lin_UL=a1u_e+N_a1*(a2l_e-1)+base_off;
                        lin_UU=a1u_e+N_a1*(a2u_e-1)+base_off;
                        EV_LL=reshape(EVnext_byd2(lin_LL(:)),[N_a, N_semiz, N_z, N_u]);
                        EV_LU=reshape(EVnext_byd2(lin_LU(:)),[N_a, N_semiz, N_z, N_u]);
                        EV_UL=reshape(EVnext_byd2(lin_UL(:)),[N_a, N_semiz, N_z, N_u]);
                        EV_UU=reshape(EVnext_byd2(lin_UU(:)),[N_a, N_semiz, N_z, N_u]);
                        % a zero weight against an infinite node gives 0*(-Inf)=NaN, so zero each term BEFORE summing
                        per_u=wa1l_e.*wa2l_e.*EV_LL; per_u(isnan(per_u))=0;
                        EVterm=wa1l_e.*wa2u_e.*EV_LU; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                        EVterm=wa1u_e.*wa2l_e.*EV_UL; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                        EVterm=wa1u_e.*wa2u_e.*EV_UU; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                    else
                        % l_a2==2: a2primeIndex/a2primeProbs are per-dim factored, so the corner count doubles:
                        % 2 (a1) x 2 (a2_1) x 2 (a2_2) = 8. Same FLAT weight product as the l_a2==1 arm above
                        % (this file class's convention), each term NaN-zeroed before it is added. base_off is
                        % recomputed here from d2_e, which is hoisted above the guard.
                        n_a2_1=n_a2(1);
                        lo1=reshape(loIdx_1(:,block,:),[N_a, N_semiz, N_z, N_u]); lo2=reshape(loIdx_2(:,block,:),[N_a, N_semiz, N_z, N_u]);
                        pq_1=reshape(pr_1(:,block,:),[N_a, N_semiz, N_z, N_u]); pq_2=reshape(pr_2(:,block,:),[N_a, N_semiz, N_z, N_u]);
                        base_off=reshape(N_a*(SZ_grid(:)-1)+N_a*N_semiz*(Z_grid(:)-1)+N_a*N_semiz*N_z*(d2_e(:)-1), [N_a, N_semiz, N_z]);
                        per_u=zeros([N_a, N_semiz, N_z, N_u],'like',EVnext_byd2);
                        bits=[0 0; 1 0; 0 1; 1 1];
                        for c=1:4
                            b1=bits(c,1); b2=bits(c,2);
                            a2k=(lo1+b1)+n_a2_1*((lo2+b2)-1);
                            w2=pq_1; if b1==1, w2=1-w2; end
                            q2=pq_2; if b2==1, q2=1-q2; end
                            linl=a1l_e+N_a1*(a2k-1)+base_off;
                            linu=a1u_e+N_a1*(a2k-1)+base_off;
                            EV_L=reshape(EVnext_byd2(linl(:)),[N_a, N_semiz, N_z, N_u]);
                            EV_U=reshape(EVnext_byd2(linu(:)),[N_a, N_semiz, N_z, N_u]);
                            EVterm=wa1l_e.*w2.*q2.*EV_L; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                            EVterm=wa1u_e.*w2.*q2.*EV_U; EVterm(isnan(EVterm))=0; per_u=per_u+EVterm;
                        end
                    end
                    EVnext_atpolicy(:,:,:,e_c)=sum(per_u .* shiftdim(pi_u,-3), 4);
                end
                EVnext_atpolicy(isnan(EVnext_atpolicy))=0; % zero corner weights times -Inf next-states give NaN
                V(:,:,:,jj)=F_jj+beta*reshape(EVnext_atpolicy, [N_a, N_shocks, N_e]);
            end
        end
    end
end

%% Reshape V out of Kron form
if N_z==0 && N_e==0
    V=reshape(V, [n_a, n_semiz, N_j]);
elseif N_z==0 && N_e>0
    V=reshape(V, [n_a, n_semiz, vfoptions.n_e, N_j]);
elseif N_z>0 && N_e==0
    V=reshape(V, [n_a, n_semiz, n_z, N_j]);
else
    V=reshape(V, [n_a, n_semiz, n_z, vfoptions.n_e, N_j]);
end



varargout={V};

end
