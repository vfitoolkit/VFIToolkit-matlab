function varargout=ValueFnFromPolicy_FHorz_RiskyAsset_SemiExo(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions)
% Compute V from a given Policy when the model has riskyasset (vfoptions.riskyasset==1)
% AND semi-exogenous shocks (n_semiz>0).
%
% Structural cousin of ValueFnFromPolicy_FHorz_ExpAssetu_SemiExo (same u-shock structure). The only
% substantive differences are: (i) the aprime-from-policy helper is CreateaprimePolicyRiskyAsset
% (riskyasset's aprimeFn ignores current a2); (ii) the d split is set by vfoptions.refine_d, the
% 'refine' split the VFI codes use ([d1,d2,d3,d4]): d1 ReturnFn only, d2 aprimeFn only, d3 both,
% d4 the semiz decision. aprimeFn takes (d2,d3,u); ReturnFn takes (d1,d3,d4,a1prime,a1,a2,semiz,...).

%% Dispatch to GI subfn if gridinterplayer==1
if vfoptions.gridinterplayer==1
    V=ValueFnFromPolicy_FHorz_RiskyAsset_SemiExo_GI(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions);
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
    error('To use riskyasset you must define vfoptions.aprimeFn')
end
aprimeFn=vfoptions.aprimeFn;
if ~isfield(vfoptions,'n_u'),    error('To use riskyasset you must define vfoptions.n_u'),    end
if ~isfield(vfoptions,'u_grid'), error('To use riskyasset you must define vfoptions.u_grid'), end
if ~isfield(vfoptions,'pi_u'),   error('To use riskyasset you must define vfoptions.pi_u'),   end
n_u=vfoptions.n_u;
u_grid=gpuArray(vfoptions.u_grid);
pi_u=gpuArray(vfoptions.pi_u);
N_u=prod(n_u);
l_u=length(n_u);

n_semiz=vfoptions.n_semiz;
N_semiz=prod(n_semiz);

if ~isfield(vfoptions,'refine_d')
    error('ValueFnFromPolicy_FHorz_RiskyAsset_SemiExo requires vfoptions.refine_d (with a 4th entry for the semiz decision)')
end
refine_d=vfoptions.refine_d;
l_dsemiz=refine_d(4); % the semiz decision (d4) is the last refine_d(4) components of d
n_dsemiz=n_d(end-l_dsemiz+1:end);
N_dsemiz=prod(n_dsemiz);

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(vfoptions.n_e);
if N_d==0
    error('ValueFnFromPolicy_FHorz_RiskyAsset_SemiExo: riskyasset+semiz requires at least one decision variable')
end
l_d=length(n_d);

% Split a into a1 (standard) and a2 (risky asset).
% noa1 case (n_a is scalar): use n_a1=0, N_a1=0 (toolkit convention). Override l_a1=0 explicitly
% since length(0)=1. Downstream lookup has explicit `if N_a1==0` branches.
if isscalar(n_a)
    n_a1=0;
    N_a1=0;
    l_a1=0;
else
    n_a1=n_a(1:end-1);
    N_a1=prod(n_a1);
    l_a1=length(n_a1);
end
n_a2=n_a(end);
a2_grid=a_grid(sum(n_a1)+1:end);

% Which d feed the aprimeFn (d2,d3), under the 'refine' split:
whichisdforriskyasset=(refine_d(1)+1):sum(refine_d(1:3));
l_drisky=length(whichisdforriskyasset);
% Which d feed the ReturnFn (d1,d3,d4) -- exclude d2 (aprimeFn-only). Order matches the VFI's
% ReturnMatrix ([n_d1,n_d3,n_d4] and a1).
d1rows=1:refine_d(1);
d3rows=(refine_d(1)+refine_d(2)+1):sum(refine_d(1:3));
d4rows=(sum(refine_d(1:3))+1):sum(refine_d(1:4));

% aprimeFnParamNames: riskyasset aprimeFn is (d2,d3, u) -- NO current a2
temp=getAnonymousFnInputNames(aprimeFn);
if length(temp)>(l_drisky+l_u)
    aprimeFnParamNames={temp{l_drisky+l_u+1:end}};
else
    aprimeFnParamNames={};
end

% Treat (semiz, z) as joint shock for PolicyInd2Val and ReturnFn evaluation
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

%% PolicyValues (PolicyInd2Val_FHorz handles riskyasset internally -- drops a2prime, auto-adds n_semiz and n_e)
% ReturnFn takes (d1,d3,d4,a1prime,...): d2 (aprimeFn-only) is NOT an input, so keep only those rows.
returnrows=[d1rows, d3rows, d4rows, (l_d+1):(l_d+l_a1)];
PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1);
PolicyValues=PolicyValues(returnrows,:,:,:,:); % drop d2 (not in the ReturnFn)
l_daprime=size(PolicyValues,1); % = n_d1 + n_d3 + n_d4 + l_a1
% PolicyValues shape:
% - N_e==0: [l_daprime, N_a, N_shocks, N_j]
% - N_e>0:  [l_daprime, N_a, N_shocks*N_e, N_j]
PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]); % same permute with or without e (shock dims kept combined)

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
        Policy_slice=Policy_k(:,:,:,jj); % [l_d+l_a1, N_a, N_shocks]
    else
        Policy_slice=reshape(Policy_k(:,:,:,:,jj), [l_d+l_a1, N_a, N_shocks*N_e]);
    end
    [a2primeIndex, a2primeProbs]=CreateaprimePolicyRiskyAsset(Policy_slice, aprimeFn, whichisdforriskyasset, n_d, n_a1, n_a2, N_shocks*max(N_e,1), n_u, d_grid, a2_grid, u_grid, aprimeFnParamsVec);
    % Shapes (helper passes N_z arg=N_shocks*max(N_e,1)>0 so the N_z>0 branch is always taken):
    %   N_e==0: [N_a, N_shocks,    N_u]
    %   N_e>0:  [N_a, N_shocks*N_e, N_u]

    % Step 2: ReturnFn at policy (u does not enter Return)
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
            EVw=V_next .* shiftdim(vfoptions.pi_e_J(:,jj+1), -2); EVw(isnan(EVw))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so zero the terms BEFORE summing
            V_next=sum(EVw,3);
            V_next=reshape(V_next, [N_a, N_shocks]);
        end

        % Step 3b: integrate over z' (markov, does not depend on d_semiz)
        if N_z==0
            EV_after_z=V_next;
        else
            V_next_r=reshape(V_next, [N_a, N_semiz, N_z]);
            EVw=V_next_r;
            EVinf=(EVw==-Inf);
            EVw(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EVw=reshape(EVw,[],size(pi_z_J(:,:,jj)',1))*pi_z_J(:,:,jj)'; % expectation over zprime as a matrix product, leading dims folded
            EVw(reshape(EVinf,[],size(pi_z_J(:,:,jj)',1))*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
            EV_after_z=reshape(EVw,[size(V_next_r,1),size(V_next_r,2),1,size(pi_z_J(:,:,jj)',2)]); % [N_a, N_semiz_to, 1, N_z_from]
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

        % Step 4: per-state lookup. Mirrors standard SemiExo VFI's skipinterp+isnan
        % so policies landing on infeasible-on-both-sides next-states give the same
        % finite V as the argmax V. EVnext_byd2 is already pre-collapsed over (z', semiz')
        % per d_semiz choice; skipinterp triggers when EV_lo == EV_up at policy state.
        % Order: skipinterp -> interpolate -> sum over u -> isnan clear.
        if N_e==0
            a1p=a1prime_idx(:,:,jj);   % [N_a, N_shocks]
            d2_jj=d_semiz_idx(:,:,jj); % [N_a, N_shocks]
            if N_z==0
                d2_r =reshape(d2_jj,[N_a, N_semiz]);
                a2pIdx=a2primeIndex; a2pPrb=a2primeProbs;        % [N_a, N_semiz, N_u]
                if N_a1==0
                    aprime_low=a2pIdx;                            % [N_a, N_semiz, N_u]
                    aprime_up =a2pIdx+1;
                else
                    a1p_r=reshape(a1p,[N_a, N_semiz]);
                    aprime_low=a1p_r+N_a1*(a2pIdx-1);             % [N_a, N_semiz, N_u]
                    aprime_up =a1p_r+N_a1*(a2pIdx);
                end
                base_off=reshape(N_a*(SZ_grid_noz(:)-1)+N_a*N_semiz*(d2_r(:)-1), [N_a, N_semiz]);
                lo_idx=aprime_low+base_off; % broadcast over u
                up_idx=aprime_up +base_off;
                EV_lo=reshape(EVnext_byd2(lo_idx(:)),[N_a, N_semiz, N_u]);
                EV_up=reshape(EVnext_byd2(up_idx(:)),[N_a, N_semiz, N_u]);
                a2pPrb(EV_lo==EV_up)=0; % skipinterp
                per_u=a2pPrb.*EV_lo+(1-a2pPrb).*EV_up;
                EVw=per_u .* shiftdim(pi_u,-2); EVw(isnan(EVw))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so zero the terms BEFORE summing
                EVnext_atpolicy=sum(EVw,3); % [N_a, N_semiz]
                V(:,:,jj)=F_jj+beta*EVnext_atpolicy;
            else
                d2_r =reshape(d2_jj,[N_a, N_semiz, N_z]);
                a2pIdx=reshape(a2primeIndex,[N_a, N_semiz, N_z, N_u]);
                a2pPrb=reshape(a2primeProbs,[N_a, N_semiz, N_z, N_u]);
                if N_a1==0
                    aprime_low=a2pIdx;
                    aprime_up =a2pIdx+1;
                else
                    a1p_r=reshape(a1p,[N_a, N_semiz, N_z]);
                    aprime_low=a1p_r+N_a1*(a2pIdx-1);
                    aprime_up =a1p_r+N_a1*(a2pIdx);
                end
                base_off=reshape(N_a*(SZ_grid(:)-1)+N_a*N_semiz*(Z_grid(:)-1)+N_a*N_semiz*N_z*(d2_r(:)-1), [N_a, N_semiz, N_z]);
                lo_idx=aprime_low+base_off;
                up_idx=aprime_up +base_off;
                EV_lo=reshape(EVnext_byd2(lo_idx(:)),[N_a, N_semiz, N_z, N_u]);
                EV_up=reshape(EVnext_byd2(up_idx(:)),[N_a, N_semiz, N_z, N_u]);
                a2pPrb(EV_lo==EV_up)=0; % skipinterp
                per_u=a2pPrb.*EV_lo+(1-a2pPrb).*EV_up;
                EVw=per_u .* shiftdim(pi_u,-3); EVw(isnan(EVw))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so zero the terms BEFORE summing
                EVnext_atpolicy=sum(EVw,4); % [N_a, N_semiz, N_z]
                V(:,:,jj)=F_jj+beta*reshape(EVnext_atpolicy, [N_a, N_shocks]);
            end
        else
            if N_z==0
                EVnext_atpolicy=zeros(N_a, N_semiz, N_e, 'gpuArray');
                for e_c=1:N_e
                    block=(e_c-1)*N_shocks + (1:N_shocks);
                    d2_e =reshape(d_semiz_idx(:,:,e_c,jj),[N_a, N_semiz]);
                    a2pIdx_e=reshape(a2primeIndex(:,block,:),[N_a, N_semiz, N_u]);
                    a2pPrb_e=reshape(a2primeProbs(:,block,:),[N_a, N_semiz, N_u]);
                    if N_a1==0
                        aprime_low_e=a2pIdx_e;
                        aprime_up_e =a2pIdx_e+1;
                    else
                        a1p_e=reshape(a1prime_idx(:,:,e_c,jj),[N_a, N_semiz]);
                        aprime_low_e=a1p_e+N_a1*(a2pIdx_e-1);
                        aprime_up_e =a1p_e+N_a1*(a2pIdx_e);
                    end
                    base_off=reshape(N_a*(SZ_grid_noz(:)-1)+N_a*N_semiz*(d2_e(:)-1), [N_a, N_semiz]);
                    lo_idx=aprime_low_e+base_off;
                    up_idx=aprime_up_e +base_off;
                    EV_lo=reshape(EVnext_byd2(lo_idx(:)),[N_a, N_semiz, N_u]);
                    EV_up=reshape(EVnext_byd2(up_idx(:)),[N_a, N_semiz, N_u]);
                    a2pPrb_e(EV_lo==EV_up)=0; % skipinterp
                    per_u=a2pPrb_e.*EV_lo+(1-a2pPrb_e).*EV_up;
                    EVw=per_u .* shiftdim(pi_u,-2); EVw(isnan(EVw))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so zero the terms BEFORE summing
                    EV_summed=sum(EVw,3);
                    EVnext_atpolicy(:,:,e_c)=EV_summed;
                end
                V(:,:,:,jj)=F_jj+beta*EVnext_atpolicy;
            else
                EVnext_atpolicy=zeros(N_a, N_semiz, N_z, N_e, 'gpuArray');
                for e_c=1:N_e
                    block=(e_c-1)*N_shocks + (1:N_shocks);
                    d2_e =reshape(d_semiz_idx(:,:,e_c,jj),[N_a, N_semiz, N_z]);
                    a2pIdx_e=reshape(a2primeIndex(:,block,:),[N_a, N_semiz, N_z, N_u]);
                    a2pPrb_e=reshape(a2primeProbs(:,block,:),[N_a, N_semiz, N_z, N_u]);
                    if N_a1==0
                        aprime_low_e=a2pIdx_e;
                        aprime_up_e =a2pIdx_e+1;
                    else
                        a1p_e=reshape(a1prime_idx(:,:,e_c,jj),[N_a, N_semiz, N_z]);
                        aprime_low_e=a1p_e+N_a1*(a2pIdx_e-1);
                        aprime_up_e =a1p_e+N_a1*(a2pIdx_e);
                    end
                    base_off=reshape(N_a*(SZ_grid(:)-1)+N_a*N_semiz*(Z_grid(:)-1)+N_a*N_semiz*N_z*(d2_e(:)-1), [N_a, N_semiz, N_z]);
                    lo_idx=aprime_low_e+base_off;
                    up_idx=aprime_up_e +base_off;
                    EV_lo=reshape(EVnext_byd2(lo_idx(:)),[N_a, N_semiz, N_z, N_u]);
                    EV_up=reshape(EVnext_byd2(up_idx(:)),[N_a, N_semiz, N_z, N_u]);
                    a2pPrb_e(EV_lo==EV_up)=0; % skipinterp
                    per_u=a2pPrb_e.*EV_lo+(1-a2pPrb_e).*EV_up;
                    EVw=per_u .* shiftdim(pi_u,-3); EVw(isnan(EVw))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so zero the terms BEFORE summing
                    EV_summed=sum(EVw,4);
                    EVnext_atpolicy(:,:,:,e_c)=EV_summed;
                end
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
