function [V,Policy]=ValueFnIter_FHorz_ResidAsset_RankDepEU(n_d,n_a,n_z,N_j,d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% Rank-dependent expected utility (vfoptions.exoticpreferences='RankDependentEUtility') with a residual asset.
% Called from ValueFnIter_FHorz_RankDependentEUtility, which has already checked the probability weighting function
% and set vfoptions.probweightingFnParamNames, and refused semiz and more than one standard endogenous state.
% a=[a1,r], r is the residual asset (the last endogenous state). z and/or e (at least one).

if isfield(vfoptions,'rprimeFn')
    rprimeFn=vfoptions.rprimeFn;
else
    error('To use an residual asset you must define vfoptions.rprimeFn')
end

n_a1=n_a(1:end-1);
n_r=n_a(end);
a1_grid=a_grid(1:sum(n_a1));
r_grid=a_grid(sum(n_a1)+1:end);

N_d=prod(n_d);
N_z=prod(n_z);
N_e=prod(vfoptions.n_e);
if N_d==0
    l_d=0;
else
    l_d=length(n_d);
end
l_a1=length(n_a1);
if N_z==0
    l_z=0;
else
    l_z=length(n_z);
end
if N_e==0
    l_e=0;
    n_e=0;
    e_gridvals_J=[];
    pi_e_J=[];
else
    l_e=length(vfoptions.n_e);
    n_e=vfoptions.n_e;
    e_gridvals_J=vfoptions.e_gridvals_J;
    pi_e_J=vfoptions.pi_e_J;
end

% rprimeFnParamNames: the first inputs of rprimeFn are (d,a1prime,a1,z,e) [no semiz here]
temp=getAnonymousFnInputNames(rprimeFn);
if length(temp)>(l_d+l_a1+l_a1+l_z+l_e)
    rprimeFnParamNames={temp{l_d+l_a1+l_a1+l_z+l_e+1:end}};
else
    rprimeFnParamNames={};
end

%% Divide-and-conquer level1n setup (divide-and-conquer is on the standard endogenous state)
if vfoptions.divideandconquer==1
    if ~isfield(vfoptions,'level1n')
        vfoptions.level1n=floor(sqrt(n_a1(1)));
        if n_a1(1)<5
            error('cannot use vfoptions.divideandconquer=1 with less than 5 points in the a variable (you need to turn off divide-and-conquer, or put more points into the a variable)')
        end
        if vfoptions.verbose==1
            fprintf('Suggestion: When using vfoptions.divideandconquer it will be faster or slower if you set different values of vfoptions.level1n (for smaller models 7 or 9 is good, but for larger models something 15 or 21 can be better) \n')
        end
    end
    vfoptions.level1n=min(vfoptions.level1n,n_a1);
end

%% The raws handle every combination of with/without z and with/without e
if N_d==0
    if vfoptions.divideandconquer==1 && vfoptions.gridinterplayer==1
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAsset_RankDepEU_DC1_GI1_nod1_raw(n_a1,n_r,n_z,n_e,N_j, a1_grid, r_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    elseif vfoptions.divideandconquer==1
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAsset_RankDepEU_DC1_nod1_raw(n_a1,n_r,n_z,n_e,N_j, a1_grid, r_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    elseif vfoptions.gridinterplayer==1
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAsset_RankDepEU_GI1_nod1_raw(n_a1,n_r,n_z,n_e,N_j, a1_grid, r_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    else
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAsset_RankDepEU_nod1_raw(n_a1,n_r,n_z,n_e,N_j, a1_grid, r_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    end
else
    if vfoptions.divideandconquer==1 && vfoptions.gridinterplayer==1
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAsset_RankDepEU_DC1_GI1_raw(n_d,n_a1,n_r,n_z,n_e,N_j, d_gridvals, a1_grid, r_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    elseif vfoptions.divideandconquer==1
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAsset_RankDepEU_DC1_raw(n_d,n_a1,n_r,n_z,n_e,N_j, d_gridvals, a1_grid, r_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    elseif vfoptions.gridinterplayer==1
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAsset_RankDepEU_GI1_raw(n_d,n_a1,n_r,n_z,n_e,N_j, d_gridvals, a1_grid, r_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    else
        [VKron,PolicyKron]=ValueFnIter_FHorz_ResidAsset_RankDepEU_raw(n_d,n_a1,n_r,n_z,n_e,N_j, d_gridvals, a1_grid, r_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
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
    V=reshape(VKron,[n_a,n_z,N_j]);
    if N_d==0
        Policy=UnKronPolicyIndexes1_FHorz_z(PolicyKron, n_a1, n_a, n_z, N_j, vfoptions);
    else
        Policy=UnKronPolicyIndexes2_FHorz_z(PolicyKron, n_d, n_a1, n_a, n_z, N_j, vfoptions);
    end
elseif N_z==0
    V=reshape(VKron,[n_a,n_e,N_j]);
    if N_d==0
        Policy=UnKronPolicyIndexes1_FHorz_z(PolicyKron, n_a1, n_a, n_e, N_j, vfoptions); % Treat e as z (because no z)
    else
        Policy=UnKronPolicyIndexes2_FHorz_z(PolicyKron, n_d, n_a1, n_a, n_e, N_j, vfoptions); % Treat e as z (because no z)
    end
else
    V=reshape(VKron,[n_a,n_z,n_e,N_j]);
    if N_d==0
        Policy=UnKronPolicyIndexes1_FHorz_z_e(PolicyKron, n_a1, n_a, n_z, n_e, N_j, vfoptions);
    else
        Policy=UnKronPolicyIndexes2_FHorz_z_e(PolicyKron, n_d, n_a1, n_a, n_z, n_e, N_j, vfoptions);
    end
end

end
