function varargout=ValueFnFromPolicy_FHorz_ResidAsset(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions)
% Compute V from a given Policy when the model has a residual asset (vfoptions.residualasset==1).
% a = [a1, r]: r is the residual asset (the last endogenous state); rprime is determined by rprimeFn(d,a1prime,a1,z).
% Policy stores d and a1prime only (rprime is implicit). For lookup of V at next period, rprime is
% (in general) fractional and is linearly interpolated onto the r_grid via rprimeIndexes/rprimeProbs.
% These come from CreateResidualAssetFnMatrix_Case1, the same as in the value fn iteration, so that
% the interpolation weights are exactly those that the value fn iteration used.

%% With an e or a semiz, use the version for those
if prod(vfoptions.n_semiz)>0 || prod(vfoptions.n_e)>0
    V=ValueFnFromPolicy_FHorz_ResidAsset_ze(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, vfoptions);
    varargout={V};
    return
end

%% Setup
[z_gridvals_J, pi_z_J, vfoptions]=ExogShockSetup_FHorz(n_z,z_grid,pi_z,N_j,Parameters,vfoptions,3,0);

if ~isfield(vfoptions,'rprimeFn')
    error('To use an residual asset you must define vfoptions.rprimeFn')
end
rprimeFn=vfoptions.rprimeFn;

N_d=prod(n_d);
N_z=prod(n_z);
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
a1_grid=gpuArray(a_grid(1:sum(n_a1)));
r_grid=gpuArray(a_grid(sum(n_a1)+1:end));

% rprimeFnParamNames: the first inputs of rprimeFn are (d,a1prime,a1,z) [no semiz, no e here]
temp=getAnonymousFnInputNames(rprimeFn);
if length(temp)>(l_d+l_a1+l_a1+l_z)
    rprimeFnParamNames={temp{l_d+l_a1+l_a1+l_z+1:end}};
else
    rprimeFnParamNames={};
end

ReturnFnParamNames=ReturnFnParamNamesFn(ReturnFn,n_d,n_a,n_z,N_j,vfoptions,Parameters);

a_gridvals=CreateGridvals(n_a,a_grid,1);
if N_d==0
    d_gridvals=0; % same as the _nod1_raw passes
    N_d_eff=1; % the (d,a1prime,a1,z) arrays from CreateResidualAssetFnMatrix_Case1 have a singular d
else
    d_gridvals=CreateGridvals(n_d,d_grid,1);
    N_d_eff=N_d;
end

%% PolicyValues (PolicyInd2Val_FHorz handles residualasset internally, there is no rprime in Policy)
PolicyValues=PolicyInd2Val_FHorz(Policy,n_d,n_a,n_z,N_j,d_grid,a_grid,vfoptions,1);
l_daprime=size(PolicyValues,1); % = l_d + l_a1
if N_z==0
    PolicyValuesPermute=permute(PolicyValues,[2,1,3]); % [N_a, l_daprime, N_j]
else
    PolicyValuesPermute=permute(PolicyValues,[2,3,1,4]); % [N_a, N_z, l_daprime, N_j]
end

%% Grid interpolation layer
% Policy is (d, a1prime lower grid point, L2 index from 1 to ngridinterp+2, L2flag); the fine a1prime index is
% (lower-1)*(ngridinterp+1)+L2. At the fine a1prime, rprime is evaluated at that fine a1prime (and this period's z),
% and the expectation over zprime of next period V is interpolated linearly in a1prime (onto the fine grid) and then
% linearly in r (onto rprime), exactly as in ValueFnIter_FHorz_ResidAsset_GI1_noz_raw and ValueFnIter_FHorz_ResidAsset_GI1_raw.
if vfoptions.gridinterplayer==1
    if l_a1>1
        error('ValueFnFromPolicy_FHorz: grid interpolation layer for residual assets only allows one standard endogenous state')
    end
    n2short=vfoptions.ngridinterp;
    aprime_grid=interp1(1:1:n_a1(1),a1_grid,linspace(1,n_a1(1),n_a1(1)+(n_a1(1)-1)*n2short));
    N_aprime=length(aprime_grid);

    N_zz=max(N_z,1); % singular z dimension when no z
    Policy_k=reshape(Policy,[l_d+l_a1+2, N_a, N_zz, N_j]); % L2flag is the last row, and is not needed here
    d_idx=ones(N_a,N_zz,N_j,'gpuArray');
    if l_d>0
        cumprods_d=[1, cumprod(n_d(1:end-1))];
        for ii=1:l_d
            d_idx=d_idx+cumprods_d(ii)*(reshape(Policy_k(ii,:,:,:),[N_a,N_zz,N_j])-1);
        end
    end
    aprimefine_idx=(reshape(Policy_k(l_d+1,:,:,:),[N_a,N_zz,N_j])-1)*(n2short+1)+reshape(Policy_k(l_d+2,:,:,:),[N_a,N_zz,N_j]); % [N_a,N_zz,N_j]
    pickdoffset=N_d_eff*((0:1:N_a-1)'+N_a*(0:1:N_zz-1)); % [N_a,N_zz]; (a,z) part of the linear index into the [N_d,1,N_a1,N_r,N_z] rprime arrays
    zoffset=N_aprime*N_r*(0:1:N_zz-1); % [1,N_zz]; z part of the linear index into EVpreinterp

    V=zeros(N_a, N_zz, N_j, 'gpuArray');
    for reverse_j=0:N_j-1
        jj=N_j-reverse_j;

        % ReturnFn at policy
        FnToEvaluateParamsCell=CreateCellFromParams(Parameters,ReturnFnParamNames,jj);
        if N_z==0
            F_jj=EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell, PolicyValuesPermute(:,:,jj), l_daprime, n_a, 0, a_gridvals, []);
        else
            F_jj=EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell, PolicyValuesPermute(:,:,:,jj), l_daprime, n_a, n_z, a_gridvals, z_gridvals_J(:,:,jj));
        end
        F_jj=reshape(F_jj,[N_a,N_zz]);

        if jj==N_j && ~isfield(vfoptions,'V_Jplus1')
            V(:,:,jj)=F_jj;
        else
            beta=prod(gpuArray(CreateVectorFromParams(Parameters,DiscountFactorParamNames,jj)));
            if jj==N_j
                Vnext=reshape(vfoptions.V_Jplus1,[N_a1*N_r,N_zz]);
            else
                Vnext=V(:,:,jj+1); % [N_a1*N_r,N_zz]
            end
            if N_z>0
                % Expectation over zprime, given z (same as the value fn iteration)
                EVinf=(Vnext==-Inf);
                Vnext(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                Vnext=Vnext*pi_z_J(:,:,jj)';
                Vnext(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
            end
            EVpreinterp=interp1(a1_grid,reshape(Vnext,[N_a1,N_r*N_zz]),aprime_grid); % [N_aprime,N_r*N_zz]

            % rprime at the fine a1prime, for every d (then pick out the d of the policy)
            rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
            aprimefine=reshape(aprimefine_idx(:,:,jj),[1,1,N_a1,N_r,N_zz]);
            if N_z==0
                [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_GI_noz(rprimeFn, n_d, d_gridvals, aprime_grid(aprimefine), a1_grid, r_grid, rprimeFnParamsCell); % [N_d,1,N_a1,N_r]
            else
                [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_GI(rprimeFn, n_d, d_gridvals, aprime_grid(aprimefine), a1_grid, z_gridvals_J(:,:,jj), r_grid, rprimeFnParamsCell); % [N_d,1,N_a1,N_r,N_z]
            end
            pickd=d_idx(:,:,jj)+pickdoffset; % [N_a,N_zz]
            rprimeIndexes_pol=reshape(rprimeIndexes(pickd),[N_a,N_zz]);
            rprimeProbs_pol=reshape(rprimeProbs(pickd),[N_a,N_zz]);

            Vindex1=EVpreinterp(aprimefine_idx(:,:,jj)+N_aprime*(rprimeIndexes_pol-1)+zoffset);
            Vindex2=EVpreinterp(aprimefine_idx(:,:,jj)+N_aprime*rprimeIndexes_pol+zoffset);
            Vindex1=reshape(Vindex1,[N_a,N_zz]).*rprimeProbs_pol;
            Vindex1(rprimeProbs_pol==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
            Vindex2=reshape(Vindex2,[N_a,N_zz]).*(1-rprimeProbs_pol);
            Vindex2(rprimeProbs_pol==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
            EVnextOfPolicy=Vindex1+Vindex2; % [N_a,N_zz]

            V(:,:,jj)=F_jj+beta*EVnextOfPolicy;
        end
    end

    if N_z==0
        V=reshape(V,[n_a,N_j]);
    else
        V=reshape(V,[n_a,n_z,N_j]);
    end
    varargout={V};
    return
end

%% Joint indexes for d and a1prime (from Policy)
if N_z==0
    Policy_k=reshape(Policy,[l_d+l_a1, N_a, N_j]);
    d_idx=ones(N_a,N_j,'gpuArray');
    a1prime_idx=ones(N_a,N_j,'gpuArray');
else
    Policy_k=reshape(Policy,[l_d+l_a1, N_a, N_z, N_j]);
    d_idx=ones(N_a,N_z,N_j,'gpuArray');
    a1prime_idx=ones(N_a,N_z,N_j,'gpuArray');
end
if l_d>0
    cumprods_d=[1, cumprod(n_d(1:end-1))];
    for ii=1:l_d
        d_idx=d_idx+cumprods_d(ii)*(shiftdim(Policy_k(ii,:,:,:),1)-1);
    end
end
cumprods_a1=[1, cumprod(n_a1(1:end-1))];
for ii=1:l_a1
    a1prime_idx=a1prime_idx+cumprods_a1(ii)*(shiftdim(Policy_k(l_d+ii,:,:,:),1)-1);
end

% The current a1 (and z) of each state, as indexes
a1_idx=repmat((1:1:N_a1)',N_r,1); % [N_a,1], a=(a1,r)
if N_z>0
    z_idx=(1:1:N_z); % [1,N_z]
end

%% Backward iteration
if N_z==0
    V=zeros(N_a, N_j, 'gpuArray');
else
    V=zeros(N_a, N_z, N_j, 'gpuArray');
end

for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % ReturnFn at policy
    FnToEvaluateParamsCell=CreateCellFromParams(Parameters,ReturnFnParamNames,jj);
    if N_z==0
        F_jj=EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell, PolicyValuesPermute(:,:,jj), l_daprime, n_a, 0, a_gridvals, []);
        % F_jj shape: [N_a, 1]
    else
        F_jj=EvalFnOnAgentDist_Grid(ReturnFn, FnToEvaluateParamsCell, PolicyValuesPermute(:,:,:,jj), l_daprime, n_a, n_z, a_gridvals, z_gridvals_J(:,:,jj));
        % F_jj shape: [N_a, N_z]
    end

    if jj==N_j && ~isfield(vfoptions,'V_Jplus1')
        if N_z==0
            V(:,jj)=F_jj;
        else
            V(:,:,jj)=F_jj;
        end
    else
        beta=prod(gpuArray(CreateVectorFromParams(Parameters,DiscountFactorParamNames,jj)));

        if jj==N_j
            Vnext=reshape(vfoptions.V_Jplus1,[N_a1*N_r,max(N_z,1)]);
        elseif N_z==0
            Vnext=V(:,jj+1); % [N_a1*N_r,1]
        else
            Vnext=V(:,:,jj+1); % [N_a1*N_r,N_z]
        end

        % rprime, as the lower grid index and the probability of the lower grid point, over (d,a1prime,a1,z)
        rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
        if N_z==0
            [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_Case1(rprimeFn, n_d, n_a1, n_r, 0, d_gridvals, a1_grid, r_grid, [], rprimeFnParamsCell);
            % Pick out the (d,a1prime,a1) of the policy at each state (a1,r)
            policyindex=d_idx(:,jj)+N_d_eff*(a1prime_idx(:,jj)-1)+N_d_eff*N_a1*(a1_idx-1); % [N_a,1]
        else
            [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_Case1(rprimeFn, n_d, n_a1, n_r, n_z, d_gridvals, a1_grid, r_grid, z_gridvals_J(:,:,jj), rprimeFnParamsCell);
            % Pick out the (d,a1prime,a1,z) of the policy at each state (a1,r,z)
            policyindex=d_idx(:,:,jj)+N_d_eff*(a1prime_idx(:,:,jj)-1)+N_d_eff*N_a1*(a1_idx-1)+N_d_eff*N_a1*N_a1*(z_idx-1); % [N_a,N_z]
        end
        rprimeIndexes_pol=rprimeIndexes(policyindex);
        rprimeProbs_pol=rprimeProbs(policyindex);

        if N_z==0
            a1primeind=a1prime_idx(:,jj);
            % lower and upper r index
            Vindex1=Vnext(a1primeind+N_a1*(rprimeIndexes_pol-1));
            Vindex2=Vnext(a1primeind+N_a1*rprimeIndexes_pol);
            Vindex1=Vindex1.*rprimeProbs_pol;
            Vindex1(rprimeProbs_pol==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
            Vindex2=Vindex2.*(1-rprimeProbs_pol);
            Vindex2(rprimeProbs_pol==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
            EVnextOfPolicy=Vindex1+Vindex2; % [N_a,1]
        else
            % Expectation over z' first, giving EVpre over (a1prime,r,z) with z this period's; then
            % interpolate onto rprime, which is evaluated at this period's z (same order as the value fn iteration)
            EVinf=(Vnext==-Inf);
            EVpre=Vnext;
            EVpre(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EVpre=EVpre*pi_z_J(:,:,jj)';
            EVpre(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
            zshift=N_a1*N_r*((1:1:N_z)-1); % [1,N_z], this period's z
            a1primeind=a1prime_idx(:,:,jj); % [N_a,N_z]
            Vindex1=EVpre(a1primeind+N_a1*(rprimeIndexes_pol-1)+zshift);
            Vindex2=EVpre(a1primeind+N_a1*rprimeIndexes_pol+zshift);
            Vindex1=Vindex1.*rprimeProbs_pol;
            Vindex1(rprimeProbs_pol==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
            Vindex2=Vindex2.*(1-rprimeProbs_pol);
            Vindex2(rprimeProbs_pol==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
            EVnextOfPolicy=Vindex1+Vindex2; % [N_a,N_z]
        end

        if N_z==0
            V(:,jj)=F_jj+beta*EVnextOfPolicy;
        else
            V(:,:,jj)=F_jj+beta*EVnextOfPolicy;
        end
    end
end

%% Transforming Value Fn out of Kronecker Form
if N_z==0
    V=reshape(V,[n_a,N_j]);
else
    V=reshape(V,[n_a,n_z,N_j]);
end

varargout={V};

end
