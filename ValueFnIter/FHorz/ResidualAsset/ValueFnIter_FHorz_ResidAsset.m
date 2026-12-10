function [V,Policy]=ValueFnIter_FHorz_ResidAsset(n_d,n_a1,n_r,n_z, N_j, d_grid, a1_grid, r_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% vfoptions are already set by ValueFnIter_Case1_FHorz()
if vfoptions.parallel~=2
    error('Can only use experience asset with parallel=2 (gpu)')
end

if isfield(vfoptions,'rprimeFn')
    rprimeFn=vfoptions.rprimeFn;
else
    error('To use an residual asset you must define vfoptions.rprimeFn')
end

if prod(n_d)==0
    l_d=0;
else
    l_d=length(n_d);
end
l_a1=length(n_a1);
if prod(n_z)==0
    l_z=0;
else
    l_z=length(n_z);
end
if prod(vfoptions.n_semiz)==0
    l_semiz=0;
else
    l_semiz=length(vfoptions.n_semiz);
end
if prod(vfoptions.n_e)==0
    l_e=0;
else
    l_e=length(vfoptions.n_e);
end
% rprimeFnParamNames in same fashion
% Note: rprimeFn takes (d,a1prime,a1,semiz,z,e) -- the same states as the ReturnFn MINUS the
% residual asset itself, which it cannot depend on. semiz and e are in there because the
% residual asset is a budget residual and both of them shift the budget.
temp=getAnonymousFnInputNames(rprimeFn);
if length(temp)>(l_d+l_a1+l_a1+l_semiz+l_z+l_e)
    rprimeFnParamNames={temp{l_d+l_a1+l_a1+l_semiz+l_z+l_e+1:end}}; % the first inputs will always be (d,a1prime,a1,semiz,z,e)
else
    rprimeFnParamNames={};
end

N_d=prod(n_d);
N_z=prod(n_z);
N_e=prod(vfoptions.n_e);
N_semiz=prod(vfoptions.n_semiz);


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

%% Semi-exogenous state: the SemiExo dispatcher does its own UnKron, so return straight out
if N_semiz>0
    [V,Policy]=ValueFnIter_FHorz_ResidAssetSemiExo(n_d,n_a1,n_r,n_z,vfoptions.n_semiz, N_j, d_grid, a1_grid, r_grid, z_gridvals_J, vfoptions.semiz_gridvals_J, pi_z_J, vfoptions.pi_semiz_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
    return
end


%%
if N_e==0
    if N_z==0
        if N_d==0
            if vfoptions.divideandconquer==1 && vfoptions.gridinterplayer==1
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_DC1_GI1_nod1_noz_raw(n_a1,n_r, N_j, a1_grid, r_grid, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            elseif vfoptions.divideandconquer==1
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_DC1_nod1_noz_raw(n_a1,n_r, N_j, a1_grid, r_grid, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            elseif vfoptions.gridinterplayer==1
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_GI1_nod1_noz_raw(n_a1,n_r, N_j, a1_grid, r_grid, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            else
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_nod1_noz_raw(n_a1,n_r, N_j, a1_grid, r_grid, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            end
        else
            if vfoptions.divideandconquer==1 && vfoptions.gridinterplayer==1
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_DC1_GI1_noz_raw(n_d,n_a1,n_r, N_j, d_grid, a1_grid, r_grid, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            elseif vfoptions.divideandconquer==1
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_DC1_noz_raw(n_d,n_a1,n_r, N_j, d_grid, a1_grid, r_grid, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            elseif vfoptions.gridinterplayer==1
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_GI1_noz_raw(n_d,n_a1,n_r, N_j, d_grid, a1_grid, r_grid, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            else
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_noz_raw(n_d,n_a1,n_r, N_j, d_grid, a1_grid, r_grid, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            end
        end
    else
        if N_d==0
            if vfoptions.divideandconquer==1 && vfoptions.gridinterplayer==1
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_DC1_GI1_nod1_raw(n_a1,n_r,n_z, N_j, a1_grid, r_grid, z_gridvals_J, pi_z_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            elseif vfoptions.divideandconquer==1
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_DC1_nod1_raw(n_a1,n_r,n_z, N_j, a1_grid, r_grid, z_gridvals_J, pi_z_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            elseif vfoptions.gridinterplayer==1
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_GI1_nod1_raw(n_a1,n_r,n_z, N_j, a1_grid, r_grid, z_gridvals_J, pi_z_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            else
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_nod1_raw(n_a1,n_r,n_z, N_j, a1_grid, r_grid, z_gridvals_J, pi_z_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            end
        else
            if vfoptions.divideandconquer==1 && vfoptions.gridinterplayer==1
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_DC1_GI1_raw(n_d,n_a1,n_r,n_z, N_j, d_grid, a1_grid, r_grid, z_gridvals_J, pi_z_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            elseif vfoptions.divideandconquer==1
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_DC1_raw(n_d,n_a1,n_r,n_z, N_j, d_grid, a1_grid, r_grid, z_gridvals_J, pi_z_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            elseif vfoptions.gridinterplayer==1
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_GI1_raw(n_d,n_a1,n_r,n_z, N_j, d_grid, a1_grid, r_grid, z_gridvals_J, pi_z_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            else
                [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_raw(n_d,n_a1,n_r,n_z, N_j, d_grid, a1_grid, r_grid, z_gridvals_J, pi_z_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
            end
        end
    end
else
    % The _e raws handle both with and without z
    if N_d==0
        if vfoptions.divideandconquer==1 && vfoptions.gridinterplayer==1
            [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_DC1_GI1_nod1_e_raw(n_a1,n_r,n_z,vfoptions.n_e, N_j, a1_grid, r_grid, z_gridvals_J, vfoptions.e_gridvals_J, pi_z_J, vfoptions.pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
        elseif vfoptions.divideandconquer==1
            [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_DC1_nod1_e_raw(n_a1,n_r,n_z,vfoptions.n_e, N_j, a1_grid, r_grid, z_gridvals_J, vfoptions.e_gridvals_J, pi_z_J, vfoptions.pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
        elseif vfoptions.gridinterplayer==1
            [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_GI1_nod1_e_raw(n_a1,n_r,n_z,vfoptions.n_e, N_j, a1_grid, r_grid, z_gridvals_J, vfoptions.e_gridvals_J, pi_z_J, vfoptions.pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
        else
            [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_nod1_e_raw(n_a1,n_r,n_z,vfoptions.n_e, N_j, a1_grid, r_grid, z_gridvals_J, vfoptions.e_gridvals_J, pi_z_J, vfoptions.pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
        end
    else
        if vfoptions.divideandconquer==1 && vfoptions.gridinterplayer==1
            [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_DC1_GI1_e_raw(n_d,n_a1,n_r,n_z,vfoptions.n_e, N_j, d_grid, a1_grid, r_grid, z_gridvals_J, vfoptions.e_gridvals_J, pi_z_J, vfoptions.pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
        elseif vfoptions.divideandconquer==1
            [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_DC1_e_raw(n_d,n_a1,n_r,n_z,vfoptions.n_e, N_j, d_grid, a1_grid, r_grid, z_gridvals_J, vfoptions.e_gridvals_J, pi_z_J, vfoptions.pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
        elseif vfoptions.gridinterplayer==1
            [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_GI1_e_raw(n_d,n_a1,n_r,n_z,vfoptions.n_e, N_j, d_grid, a1_grid, r_grid, z_gridvals_J, vfoptions.e_gridvals_J, pi_z_J, vfoptions.pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
        else
            [VKron, PolicyKron]=ValueFnIter_FHorz_ResidAsset_e_raw(n_d,n_a1,n_r,n_z,vfoptions.n_e, N_j, d_grid, a1_grid, r_grid, z_gridvals_J, vfoptions.e_gridvals_J, pi_z_J, vfoptions.pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions);
        end
    end
end


%%
if vfoptions.outputkron==1
    V=VKron;
    Policy=PolicyKron;
    return
end

n_a=[n_a1,n_r];

% Transforming Value Fn and Optimal Policy Indexes matrices back out of Kronecker Form
if N_d==0
    if N_e==0
        if N_z==0
            V=reshape(VKron,[n_a,N_j]);
            Policy=UnKronPolicyIndexes1_FHorz_noz(PolicyKron, n_a1, n_a, N_j, vfoptions);
        else
            V=reshape(VKron,[n_a,n_z,N_j]);
            Policy=UnKronPolicyIndexes1_FHorz_z(PolicyKron, n_a1, n_a, n_z, N_j, vfoptions);
        end
    else
        if N_z==0
            V=reshape(VKron,[n_a,vfoptions.n_e,N_j]);
            Policy=UnKronPolicyIndexes1_FHorz_z(PolicyKron, n_a1, n_a, vfoptions.n_e, N_j, vfoptions); % Treat e as z (because no z)
        else
            V=reshape(VKron,[n_a,n_z,vfoptions.n_e,N_j]);
            Policy=UnKronPolicyIndexes1_FHorz_z_e(PolicyKron, n_a1, n_a, n_z, vfoptions.n_e, N_j, vfoptions);
        end
    end
else
    if N_e==0
        if N_z==0
            V=reshape(VKron,[n_a,N_j]);
            Policy=UnKronPolicyIndexes2_FHorz_noz(PolicyKron, n_d,n_a1, n_a, N_j, vfoptions);
        else
            V=reshape(VKron,[n_a,n_z,N_j]);
            Policy=UnKronPolicyIndexes2_FHorz_z(PolicyKron, n_d,n_a1, n_a, n_z, N_j, vfoptions);
        end
    else
        if N_z==0
            V=reshape(VKron,[n_a,vfoptions.n_e,N_j]);
            Policy=UnKronPolicyIndexes2_FHorz_z(PolicyKron, n_d,n_a1, n_a, vfoptions.n_e, N_j, vfoptions); % Treat e as z (because no z)
        else
            V=reshape(VKron,[n_a,n_z,vfoptions.n_e,N_j]);
            Policy=UnKronPolicyIndexes2_FHorz_z_e(PolicyKron, n_d,n_a1, n_a, n_z, vfoptions.n_e, N_j, vfoptions);
        end
    end
end


end


