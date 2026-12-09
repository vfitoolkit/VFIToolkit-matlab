function varargout=ValueFnFromPolicy_FHorz_ExpAssetsemiz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions)
% Compute V from a given Policy when the model has experienceassetsemiz (vfoptions.experienceassetsemiz>=1).
% The experience asset a2 is driven by the semi-exogenous state: a2prime=aprimeFn(d_expasset,a2,semiz,...).
% semiz is always present; z is an OPTIONAL ordinary Markov shock.
% Convention on d ordering: d = [...other d..., d_expasset, d_semiz]. d_semiz is the last l_dsemiz
% components; d_expasset is the l_d2 components immediately before them.
% Joint shock = [semiz, z] (semiz fastest), matches ValueFnIter_FHorz_ExpAssetsemiz.

%% Dispatch to GI subfn if gridinterplayer==1
if vfoptions.gridinterplayer==1
    V=ValueFnFromPolicy_FHorz_ExpAssetsemiz_GI(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions);
    varargout={V};
    return
end

%% Setup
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
    error('ValueFnFromPolicy_FHorz_ExpAssetsemiz: experienceassetsemiz requires at least one decision variable')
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
% The a1/a2 split must be driven by the COUNT of experience-asset dims, not by assuming one:
% at l_a2==2 the last TWO dims of n_a are the experience assets.
l_a2=vfoptions.experienceassetsemiz; % the integer COUNT of experience-asset dims (1 or 2)
if length(n_a)<=l_a2
    % noa1: the experience asset(s) are the only endogenous states.
    % n_a1=0 is the convention CreateaprimePolicyExperienceAssetsemiz tests for (prod(n_a1)==0),
    % but the aprime index arithmetic further below needs an a1 stride of one, so they differ here.
    n_a1=0;
    N_a1=1;
    l_a1=0;
    n_a2=n_a;
    a2_grid=a_grid;
else
    n_a1=n_a(1:end-l_a2);
    N_a1=prod(n_a1);
    l_a1=length(n_a1);
    n_a2=n_a(end-l_a2+1:end);
    a2_grid=a_grid(sum(n_a1)+1:end);
end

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
if length(temp)>(l_d2+l_a2+l_semiz+(l_a2>=2))  % the (l_a2>=2) term is the 'whicha' selector slot, which aprimeFn only takes when there are two experience assets
    aprimeFnParamNames={temp{l_d2+l_a2+l_semiz+(l_a2>=2)+1:end}}; % the first inputs are (d2,a2,semiz), plus the 'whicha' selector when l_a2>=2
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

%% PolicyValues (PolicyInd2Val_FHorz handles experienceassetsemiz internally; auto-adds n_semiz and n_e)
PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1);
l_daprime=size(PolicyValues,1); % = l_d + l_a1
PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]);

%% Reshape Policy to canonical Kron form
if N_e==0
    Policy_k=reshape(Policy,[l_d+l_a1, N_a, N_shocks, N_j]);
else
    Policy_k=reshape(Policy,[l_d+l_a1, N_a, N_shocks, N_e, N_j]);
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

%% a1prime joint index across N_a1 dims (positions l_d+1 .. l_d+l_a1)
if N_e==0
    a1prime_idx=ones(N_a,N_shocks,N_j,'gpuArray');
else
    a1prime_idx=ones(N_a,N_shocks,N_e,N_j,'gpuArray');
end
cumprods_a1=[1, cumprod(n_a1(1:end-1))];
for ii=1:l_a1
    comp=shiftdim(Policy_k(l_d+ii, :, :, :, :),1);
    a1prime_idx=a1prime_idx+cumprods_a1(ii)*(comp-1);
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

%% Backward iteration
if N_e==0
    V=zeros(N_a, N_shocks, N_j, 'gpuArray');
else
    V=zeros(N_a, N_shocks, N_e, N_j, 'gpuArray');
end

[~, SZ_grid, Z_grid]=ndgrid(1:N_a, 1:N_semiz, 1:N_zloc);

for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Step 1: a2primeIndex, a2primeProbs at this age (aprime driven by semiz)
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames, jj);
    if N_e==0
        Policy_slice=Policy_k(:,:,:,jj); % [l_d+l_a1, N_a, N_shocks]
    else
        Policy_slice=reshape(Policy_k(:,:,:,:,jj), [l_d+l_a1, N_a, N_shocks*N_e]);
    end
    [a2primeIndex, a2primeProbs]=CreateaprimePolicyExperienceAssetsemiz(Policy_slice, aprimeFn, whichisdforexpasset, n_d, n_a1, n_a2, n_semiz, N_semiz, N_zloc, N_e, d_grid, a2_grid, semiz_gridvals_J(:,:,jj), aprimeFnParamsVec);
    if length(n_a2)==2
        % l_a2==2: the builder returns [N_a,l_a2,N_semizze] per-dim factored. Pull the two lower
        % indexes and their probabilities out into exactly the [N_a,N_semizze] shape that the
        % l_a2==1 a2primeIndex/a2primeProbs have, so each branch below can slice them identically.
        loIdx_1=reshape(a2primeIndex(:,1,:),size(a2primeProbs,1),[]);
        loIdx_2=reshape(a2primeIndex(:,2,:),size(a2primeProbs,1),[]);
        pr_1=reshape(a2primeProbs(:,1,:),size(a2primeProbs,1),[]);
        pr_2=reshape(a2primeProbs(:,2,:),size(a2primeProbs,1),[]);
    end
    % Shapes:
    %   N_e==0: [N_a, N_shocks]            (where N_shocks = N_semiz*N_zloc)
    %   N_e>0:  [N_a, N_shocks*N_e]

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

        % Step 3a: integrate next-period V over e' (if any)
        if N_e==0
            V_next=V(:,:,jj+1);
        else
            V_next=V(:,:,:,jj+1);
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

        % Step 4: per-state lookup -- combine d_semiz indirection and a2 interpolation
        if N_e==0
            a1p=a1prime_idx(:,:,jj);   % [N_a, N_shocks]
            d2_jj=d_semiz_idx(:,:,jj); % [N_a, N_shocks]
            a1p_r=reshape(a1p,[N_a, N_semiz, N_zloc]);
            d2_r =reshape(d2_jj,[N_a, N_semiz, N_zloc]);
            base_off=reshape(N_a*(SZ_grid(:)-1)+N_a*N_semiz*(Z_grid(:)-1)+N_a*N_semiz*N_zloc*(d2_r(:)-1), [N_a, N_semiz, N_zloc]);
            if length(n_a2)==1
                a2pIdx=reshape(a2primeIndex,[N_a, N_semiz, N_zloc]);
                a2pPrb=reshape(a2primeProbs,[N_a, N_semiz, N_zloc]);
                aprime_low=a1p_r+N_a1*(a2pIdx-1);
                aprime_up =a1p_r+N_a1*(a2pIdx);
                lo_idx=aprime_low+base_off;
                up_idx=aprime_up +base_off;
                EV_lo=reshape(EVnext_byd2(lo_idx(:)),[N_a, N_semiz, N_zloc]);
                EV_up=reshape(EVnext_byd2(up_idx(:)),[N_a, N_semiz, N_zloc]);
                EVnext_atpolicy=a2pPrb.*EV_lo+(1-a2pPrb).*EV_up; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so read the weighted node directly
                EVnext_atpolicy(a2pPrb==1)=EV_lo(a2pPrb==1);
                EVnext_atpolicy(a2pPrb==0)=EV_up(a2pPrb==0);
            else
                lo1=reshape(loIdx_1,[N_a, N_semiz, N_zloc]); lo2=reshape(loIdx_2,[N_a, N_semiz, N_zloc]);
                pq_1=reshape(pr_1,[N_a, N_semiz, N_zloc]); pq_2=reshape(pr_2,[N_a, N_semiz, N_zloc]);
            n_a2_1=n_a2(1);
            a2c_ll=lo1+n_a2_1*(lo2-1);
            a2c_hl=(lo1+1)+n_a2_1*(lo2-1);
            a2c_lh=lo1+n_a2_1*lo2;
            a2c_hh=(lo1+1)+n_a2_1*lo2;
            ll_idx=a1p_r+N_a1*(a2c_ll-1)+base_off;
            hl_idx=a1p_r+N_a1*(a2c_hl-1)+base_off;
            lh_idx=a1p_r+N_a1*(a2c_lh-1)+base_off;
            hh_idx=a1p_r+N_a1*(a2c_hh-1)+base_off;
            V_ll=reshape(EVnext_byd2(ll_idx(:)),[N_a, N_semiz, N_zloc]);
            V_hl=reshape(EVnext_byd2(hl_idx(:)),[N_a, N_semiz, N_zloc]);
            V_lh=reshape(EVnext_byd2(lh_idx(:)),[N_a, N_semiz, N_zloc]);
            V_hh=reshape(EVnext_byd2(hh_idx(:)),[N_a, N_semiz, N_zloc]);
            % nested two-corner interp: a2 dim 1 inner, dim 2 outer, with skipinterp at each
            % level and per-contribution NaN cleanup so a zero weight against an infinite
            % node (0*(-Inf)=NaN) does not poison the sum
            p1_lo=pq_1; p1_lo(V_ll==V_hl)=0;
            c_ll=p1_lo.*V_ll; c_ll(isnan(c_ll))=0;
            c_hl=(1-p1_lo).*V_hl; c_hl(isnan(c_hl))=0;
            EV_lo2=c_ll+c_hl;
            p1_hi=pq_1; p1_hi(V_lh==V_hh)=0;
            c_lh=p1_hi.*V_lh; c_lh(isnan(c_lh))=0;
            c_hh=(1-p1_hi).*V_hh; c_hh(isnan(c_hh))=0;
            EV_hi2=c_lh+c_hh;
            p2=pq_2; p2(EV_lo2==EV_hi2)=0;
            c_lo=p2.*EV_lo2; c_lo(isnan(c_lo))=0;
            c_hi=(1-p2).*EV_hi2; c_hi(isnan(c_hi))=0;
            EVnext_atpolicy=c_lo+c_hi;
            end
            V(:,:,jj)=F_jj+beta*reshape(EVnext_atpolicy, [N_a, N_shocks]);
        else
            EVnext_atpolicy=zeros(N_a, N_semiz, N_zloc, N_e, 'gpuArray');
            for e_c=1:N_e
                block=(e_c-1)*N_shocks + (1:N_shocks);
                a1p_e=reshape(a1prime_idx(:,:,e_c,jj),[N_a, N_semiz, N_zloc]);
                d2_e =reshape(d_semiz_idx(:,:,e_c,jj),[N_a, N_semiz, N_zloc]);
                base_off=reshape(N_a*(SZ_grid(:)-1)+N_a*N_semiz*(Z_grid(:)-1)+N_a*N_semiz*N_zloc*(d2_e(:)-1), [N_a, N_semiz, N_zloc]);
                if length(n_a2)==1
                    a2pIdx_e=reshape(a2primeIndex(:,block),[N_a, N_semiz, N_zloc]);
                    a2pPrb_e=reshape(a2primeProbs(:,block),[N_a, N_semiz, N_zloc]);
                    aprime_low_e=a1p_e+N_a1*(a2pIdx_e-1);
                    aprime_up_e =a1p_e+N_a1*(a2pIdx_e);
                    lo_idx=aprime_low_e+base_off;
                    up_idx=aprime_up_e +base_off;
                    EV_lo=reshape(EVnext_byd2(lo_idx(:)),[N_a, N_semiz, N_zloc]);
                    EV_up=reshape(EVnext_byd2(up_idx(:)),[N_a, N_semiz, N_zloc]);
                    EVnext_atpolicy_e=a2pPrb_e.*EV_lo+(1-a2pPrb_e).*EV_up; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so read the weighted node directly
                    EVnext_atpolicy_e(a2pPrb_e==1)=EV_lo(a2pPrb_e==1);
                    EVnext_atpolicy_e(a2pPrb_e==0)=EV_up(a2pPrb_e==0);
                else
                    lo1=reshape(loIdx_1(:,block),[N_a, N_semiz, N_zloc]); lo2=reshape(loIdx_2(:,block),[N_a, N_semiz, N_zloc]);
                    pq_1=reshape(pr_1(:,block),[N_a, N_semiz, N_zloc]); pq_2=reshape(pr_2(:,block),[N_a, N_semiz, N_zloc]);
                n_a2_1=n_a2(1);
                a2c_ll=lo1+n_a2_1*(lo2-1);
                a2c_hl=(lo1+1)+n_a2_1*(lo2-1);
                a2c_lh=lo1+n_a2_1*lo2;
                a2c_hh=(lo1+1)+n_a2_1*lo2;
                ll_idx=a1p_e+N_a1*(a2c_ll-1)+base_off;
                hl_idx=a1p_e+N_a1*(a2c_hl-1)+base_off;
                lh_idx=a1p_e+N_a1*(a2c_lh-1)+base_off;
                hh_idx=a1p_e+N_a1*(a2c_hh-1)+base_off;
                V_ll=reshape(EVnext_byd2(ll_idx(:)),[N_a, N_semiz, N_zloc]);
                V_hl=reshape(EVnext_byd2(hl_idx(:)),[N_a, N_semiz, N_zloc]);
                V_lh=reshape(EVnext_byd2(lh_idx(:)),[N_a, N_semiz, N_zloc]);
                V_hh=reshape(EVnext_byd2(hh_idx(:)),[N_a, N_semiz, N_zloc]);
                % nested two-corner interp: a2 dim 1 inner, dim 2 outer, with skipinterp at each
                % level and per-contribution NaN cleanup so a zero weight against an infinite
                % node (0*(-Inf)=NaN) does not poison the sum
                p1_lo=pq_1; p1_lo(V_ll==V_hl)=0;
                c_ll=p1_lo.*V_ll; c_ll(isnan(c_ll))=0;
                c_hl=(1-p1_lo).*V_hl; c_hl(isnan(c_hl))=0;
                EV_lo2=c_ll+c_hl;
                p1_hi=pq_1; p1_hi(V_lh==V_hh)=0;
                c_lh=p1_hi.*V_lh; c_lh(isnan(c_lh))=0;
                c_hh=(1-p1_hi).*V_hh; c_hh(isnan(c_hh))=0;
                EV_hi2=c_lh+c_hh;
                p2=pq_2; p2(EV_lo2==EV_hi2)=0;
                c_lo=p2.*EV_lo2; c_lo(isnan(c_lo))=0;
                c_hi=(1-p2).*EV_hi2; c_hi(isnan(c_hi))=0;
                EVnext_atpolicy_e=c_lo+c_hi;
                end
                EVnext_atpolicy(:,:,:,e_c)=EVnext_atpolicy_e;
            end
            V(:,:,:,jj)=F_jj+beta*reshape(EVnext_atpolicy, [N_a, N_shocks, N_e]);
        end
    end
end

%% Reshape V out of Kron form
if N_z==0
    if N_e==0
        V=reshape(V, [n_a, n_semiz, N_j]);
    else
        V=reshape(V, [n_a, n_semiz, vfoptions.n_e, N_j]);
    end
else
    if N_e==0
        V=reshape(V, [n_a, n_semiz, n_z, N_j]);
    else
        V=reshape(V, [n_a, n_semiz, n_z, vfoptions.n_e, N_j]);
    end
end


varargout={V};

end
