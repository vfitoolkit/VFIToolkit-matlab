function [V, Policy]=ValueFnIter_FHorz_RankDependentEUtility(n_d,n_a,n_z,N_j,d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% Rank-Dependent Expected Utility (Quiggin, 1982): the expectation of next period value uses
% decision weights instead of probabilities. For each aprime the next period outcomes are ranked
% from best to worst, and the decision weight of the i-th best is w(P_i)-w(P_{i-1}), where P_i is
% the probability of an outcome at least as good as the i-th best (the decumulative probability)
% and w is the probability weighting function vfoptions.probweightingFn.
% See appendix to the 'Intro to Life-Cycle models' for an explanation.
%
% vfoptions.probweightingFn: first input is the probability, all remaining inputs are parameter
% names (so they can depend on age). It must be elementwise, with w(0)=0, w(1)=1, nondecreasing.
% With an iid e, the next period outcomes are the joint (zprime,eprime), ranked jointly.
% The agent distribution etc. use the objective pi_z and pi_e (these are not changed).

N_d=prod(n_d);
N_z=prod(n_z);
N_e=prod(vfoptions.n_e);

%% Option checks
if N_z==0 && N_e==0
    error('Cannot use RankDependentEUtility without any shocks (there is no lottery to weight); you have n_z=0 and no e variables')
end
if ~isfield(vfoptions,'probweightingFn')
    error('When using vfoptions.exoticpreferences=RankDependentEUtility you must declare the probability weighting function vfoptions.probweightingFn')
end
if vfoptions.residualasset==1
    if length(n_a)>2
        error('RankDependentEUtility with a residual asset is not yet implemented for more than one standard endogenous state (you have length(n_a)>2, the last being the residual asset)')
    end
elseif ~isscalar(n_a)
    error('RankDependentEUtility is not yet implemented for more than one endogenous state (you have length(n_a)>1)')
end
if isfield(vfoptions,'n_semiz')
    if prod(vfoptions.n_semiz)>0
        error('RankDependentEUtility is not implemented for semi-exogenous states (vfoptions.n_semiz)')
    end
end
if vfoptions.riskyasset==1
    error('RankDependentEUtility is not implemented for riskyasset')
end
if vfoptions.experienceasset>=1 || vfoptions.experienceassetu>=1 || vfoptions.experienceassetz>=1 || vfoptions.experienceassete>=1 || vfoptions.experienceassetze>=1 || vfoptions.experienceassetsemiz>=1
    error('RankDependentEUtility is not implemented for the experience assets (only for the standard endogenous states)')
end
if vfoptions.dynasty==1
    error('RankDependentEUtility is not implemented for dynasty')
end

%% The probability weighting function: its parameter names, and check it is a probability weighting function at every age
temp=getAnonymousFnInputNames(vfoptions.probweightingFn);
if length(temp)>1
    vfoptions.probweightingFnParamNames={temp{2:end}}; % the first input is always the probability
else
    vfoptions.probweightingFnParamNames={};
end
p_check=linspace(0,1,1001)';
for jj=1:N_j
    ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,vfoptions.probweightingFnParamNames,jj);
    w_check=gather(vfoptions.probweightingFn(p_check,ProbWeightingFnParamsCell{:}));
    if ~isequal(size(w_check),size(p_check))
        error(['vfoptions.probweightingFn must be elementwise (it returned an output of a different size to its input), at age j=',num2str(jj)])
    end
    if ~isreal(w_check) || any(isnan(w_check))
        error(['vfoptions.probweightingFn returned a complex or NaN value for a probability in [0,1], at age j=',num2str(jj)])
    end
    if abs(w_check(1))>1e-12
        error(['vfoptions.probweightingFn must satisfy w(0)=0, but w(0)=',num2str(w_check(1)),' at age j=',num2str(jj)])
    end
    if abs(w_check(end)-1)>1e-12
        error(['vfoptions.probweightingFn must satisfy w(1)=1, but w(1)=',num2str(w_check(end)),' at age j=',num2str(jj)])
    end
    if any(diff(w_check)<-1e-12)
        error(['vfoptions.probweightingFn must be nondecreasing on [0,1], at age j=',num2str(jj)])
    end
end

%% Residual asset: its own raws (they handle divide-and-conquer and grid interpolation layer themselves)
if vfoptions.residualasset==1
    [V,Policy]=ValueFnIter_FHorz_ResidAsset_RankDepEU(n_d,n_a,n_z,N_j,d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
    return
end

%% Dispatch on divide-and-conquer/grid-interpolation-layer
if vfoptions.divideandconquer==1 && vfoptions.gridinterplayer==1
    [V,Policy]=ValueFnIter_FHorz_RankDepEU_DC_GI(n_d, n_a, n_z, N_j, d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
    return
elseif vfoptions.divideandconquer==1
    [V,Policy]=ValueFnIter_FHorz_RankDepEU_DC(n_d, n_a, n_z, N_j, d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
    return
elseif vfoptions.gridinterplayer==1
    [V,Policy]=ValueFnIter_FHorz_RankDepEU_GI(n_d, n_a, n_z, N_j, d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
    return
end

%% Plain (no divide-and-conquer, no grid interpolation)
if N_d==0
    if N_e==0
        [VKron,PolicyKron]=ValueFnIter_FHorz_RankDepEU_nod_raw(n_a, n_z, N_j, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
    else
        if N_z==0
            [VKron,PolicyKron]=ValueFnIter_FHorz_RankDepEU_nod_noz_e_raw(n_a, vfoptions.n_e, N_j, a_grid, vfoptions.e_gridvals_J, vfoptions.pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        else
            [VKron,PolicyKron]=ValueFnIter_FHorz_RankDepEU_nod_e_raw(n_a, n_z, vfoptions.n_e, N_j, a_grid, z_gridvals_J, vfoptions.e_gridvals_J, pi_z_J, vfoptions.pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        end
    end
else
    if N_e==0
        [VKron, PolicyKron]=ValueFnIter_FHorz_RankDepEU_raw(n_d,n_a,n_z, N_j, d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
    else
        if N_z==0
            [VKron,PolicyKron]=ValueFnIter_FHorz_RankDepEU_noz_e_raw(n_d, n_a, vfoptions.n_e, N_j, d_gridvals, a_grid, vfoptions.e_gridvals_J, vfoptions.pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        else
            [VKron,PolicyKron]=ValueFnIter_FHorz_RankDepEU_e_raw(n_d, n_a, n_z, vfoptions.n_e, N_j, d_gridvals, a_grid, z_gridvals_J, vfoptions.e_gridvals_J, pi_z_J, vfoptions.pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        end
    end
end


%% Transforming Value Fn and Optimal Policy Indexes matrices back out of Kronecker Form
if vfoptions.outputkron==1
    V=VKron;
    Policy=PolicyKron;
    return
end

if N_d==0
    n_daprime=n_a;
else
    n_daprime=[n_d,n_a];
end

if N_e==0
    V=reshape(VKron,[n_a,n_z,N_j]);
    Policy=UnKronPolicyIndexes1_FHorz_z(PolicyKron,n_daprime,n_a,n_z,N_j,vfoptions);
else
    if N_z==0
        V=reshape(VKron,[n_a,vfoptions.n_e,N_j]);
        Policy=UnKronPolicyIndexes1_FHorz_z(PolicyKron,n_daprime,n_a,vfoptions.n_e,N_j,vfoptions);  % Treat e as z (because no z)
    else
        V=reshape(VKron,[n_a,n_z,vfoptions.n_e,N_j]);
        Policy=UnKronPolicyIndexes1_FHorz_z_e(PolicyKron,n_daprime,n_a,n_z,vfoptions.n_e,N_j,vfoptions);
    end
end


end
