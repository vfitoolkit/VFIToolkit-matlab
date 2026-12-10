function [V,Policy]=ValueFnIter_FHorz_ResidAssetSemiExo(n_d,n_a1,n_r,n_z,n_semiz, N_j, d_grid, a1_grid, r_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions)
% The residual asset has no decision variable of its own, so the decision variables are just d1
% (any other decision) and dsemiz (which determines the semi-exogenous state).
% dsemiz is the LAST d, per the toolkit convention (vfoptions.l_dsemiz, default 1).
% a1 is the standard endogenous state, r is the residual asset.

% vfoptions are already set by ValueFnIter_Case1_FHorz()
if vfoptions.parallel~=2
    error('Can only use residual asset with parallel=2 (gpu)')
end

if ~isfield(vfoptions,'l_dsemiz')
    vfoptions.l_dsemiz=1; % by default, only one decision variable influences the semi-exogenous state
end

% Split d into d1 (everything else) and dsemiz (the last l_dsemiz of them)
l_d=length(n_d);
if l_d==vfoptions.l_dsemiz
    n_d1=0;
    d1_grid=[];
else
    n_d1=n_d(1:end-vfoptions.l_dsemiz);
    d1_grid=d_grid(1:sum(n_d1));
end
n_dsemiz=n_d(end-vfoptions.l_dsemiz+1:end);
dsemiz_grid=d_grid(sum(n_d)-sum(n_dsemiz)+1:end);

N_d1=prod(n_d1);
N_z=prod(n_z);
N_e=prod(vfoptions.n_e);

if N_z==0
    n_bothz=n_semiz;
else
    n_bothz=[n_semiz,n_z];
end
n_a=[n_a1,n_r];

if N_e>0
    n_e=vfoptions.n_e;
    e_gridvals_J=vfoptions.e_gridvals_J;
    pi_e_J=vfoptions.pi_e_J;
else
    n_e=0;
    e_gridvals_J=[];
    pi_e_J=[];
end

%% The _ze raws handle every combination of with/without z and with/without e
if N_d1==0
    if vfoptions.divideandconquer==1 && vfoptions.gridinterplayer==1
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAssetSemiExo_DC1_GI1_nod1_ze_raw(n_dsemiz,n_a1,n_r,n_z,n_semiz,n_e,N_j, dsemiz_grid, a1_grid, r_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    elseif vfoptions.divideandconquer==1
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAssetSemiExo_DC1_nod1_ze_raw(n_dsemiz,n_a1,n_r,n_z,n_semiz,n_e,N_j, dsemiz_grid, a1_grid, r_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    elseif vfoptions.gridinterplayer==1
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAssetSemiExo_GI1_nod1_ze_raw(n_dsemiz,n_a1,n_r,n_z,n_semiz,n_e,N_j, dsemiz_grid, a1_grid, r_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    else
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAssetSemiExo_nod1_ze_raw(n_dsemiz,n_a1,n_r,n_z,n_semiz,n_e,N_j, dsemiz_grid, a1_grid, r_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    end
else
    if vfoptions.divideandconquer==1 && vfoptions.gridinterplayer==1
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAssetSemiExo_DC1_GI1_ze_raw(n_d1,n_dsemiz,n_a1,n_r,n_z,n_semiz,n_e,N_j, d1_grid, dsemiz_grid, a1_grid, r_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    elseif vfoptions.divideandconquer==1
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAssetSemiExo_DC1_ze_raw(n_d1,n_dsemiz,n_a1,n_r,n_z,n_semiz,n_e,N_j, d1_grid, dsemiz_grid, a1_grid, r_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    elseif vfoptions.gridinterplayer==1
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAssetSemiExo_GI1_ze_raw(n_d1,n_dsemiz,n_a1,n_r,n_z,n_semiz,n_e,N_j, d1_grid, dsemiz_grid, a1_grid, r_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    else
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAssetSemiExo_ze_raw(n_d1,n_dsemiz,n_a1,n_r,n_z,n_semiz,n_e,N_j, d1_grid, dsemiz_grid, a1_grid, r_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    end
end

%%
if vfoptions.outputkron==1
    V=VKron;
    Policy=PolicyKron;
    return
end

% Transforming Value Fn and Optimal Policy Indexes matrices back out of Kronecker Form
if N_e==0
    V=reshape(VKron,[n_a,n_bothz,N_j]);
    if N_d1==0
        % Policy channels are (dsemiz, a1prime)
        Policy=UnKronPolicyIndexes2_FHorz_z(PolicyKron, n_dsemiz, n_a1, n_a, n_bothz, N_j, vfoptions);
    else
        % Policy channels are (d1, dsemiz, a1prime)
        Policy=UnKronPolicyIndexes3_FHorz_z(PolicyKron, n_d1, n_dsemiz, n_a1, n_a, n_bothz, N_j, vfoptions);
    end
else
    V=reshape(VKron,[n_a,n_bothz,n_e,N_j]);
    if N_d1==0
        % Policy channels are (dsemiz, a1prime)
        Policy=UnKronPolicyIndexes2_FHorz_z_e(PolicyKron, n_dsemiz, n_a1, n_a, n_bothz, n_e, N_j, vfoptions);
    else
        % Policy channels are (d1, dsemiz, a1prime)
        Policy=UnKronPolicyIndexes3_FHorz_z_e(PolicyKron, n_d1, n_dsemiz, n_a1, n_a, n_bothz, n_e, N_j, vfoptions);
    end
end


end
