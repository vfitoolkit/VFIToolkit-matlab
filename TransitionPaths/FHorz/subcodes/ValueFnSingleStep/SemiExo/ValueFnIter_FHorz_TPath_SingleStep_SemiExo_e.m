function [VKron, PolicyKron, aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_e(VKron,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j,d1_gridvals,d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% The VKron input is next period value fn, the VKron output is this period.
% VKron is in kron form: (N_a,N_bothz,N_e,N_j), where bothz=(semiz,z) with semiz indexing fastest
% semiz_gridvals_J is (N_semiz,l_semiz,N_j) [standard form]
% pi_e_J is (N_e,N_j) [standard form]
% pi_semiz_J is (semiz,semiz',d2,j) [standard form, transition probabilities depend on d2]

aprimeReferencePolicyNew=[];

N_d1=prod(n_d1);
N_a=prod(n_a);
N_bothz=prod(n_semiz)*prod(n_z);
N_e=prod(n_e);

if ~isscalar(n_a)
    error('Transition paths with semi-exogenous states only allow a single endogenous state (cannot have length(n_a)>1)')
end

% Both defaulted HERE, ABOVE THEIR FIRST READ, because some callers of this command pass a vfoptions that has
% never heard of them. localsearchseed is internal, set only by Step1.
if ~isfield(vfoptions,'localsearch')
    vfoptions.localsearch=0;
end
if ~isfield(vfoptions,'localsearchseed')
    vfoptions.localsearchseed=0;
end
% ONLY 0 AND 1 ARE MEANINGFUL HERE, see ValueFnIter_FHorz_TPath_SingleStep
if vfoptions.localsearch~=0 && vfoptions.localsearch~=1
    error('vfoptions.localsearch must be 0 or 1 here; the value 2 is only meaningful to ValueFnOnTransPath_Case1_FHorz, which uses it to force a restricted search it would otherwise ignore')
end

if vfoptions.localsearchseed==1 && vfoptions.localsearch==0
    %% The SEED sweep: unrestricted, but returning a reference for vfoptions.localsearch
    % Every branch returns THE COARSE ARGMAX OF THE UNRESTRICTED SEARCH, per (d1,d2), as in
    % ValueFnIter_FHorz_TPath_SingleStep: without GI or DC the LSseed raw unfolds (d1,aprime); with GI the
    % GI raw's own midpoint; SEED SWEEPS HONOUR divideandconquer, and the DC raws return the same object.
    if vfoptions.divideandconquer==0
        if vfoptions.gridinterplayer==0
            if N_d1==0
                [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LSseed_nod1_e_raw(VKron,n_d2,n_a,n_z,n_semiz,n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
            else
                [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LSseed_e_raw(VKron,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
            end
        else
            if N_d1==0
                [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_GI1_nod1_e_raw(VKron,n_d2,n_a,n_z,n_semiz,n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
            else
                [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_GI1_e_raw(VKron,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
            end
        end
    else
        if vfoptions.gridinterplayer==0
            if N_d1==0
                [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_DC1_nod1_e_raw(VKron,n_d2,n_a,n_z,n_semiz,n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
            else
                [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_DC1_e_raw(VKron,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
            end
        else
            if N_d1==0
                [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_DC1_GI1_nod1_e_raw(VKron,n_d2,n_a,n_z,n_semiz,n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
            else
                [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_DC1_GI1_e_raw(VKron,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
            end
        end
    end
elseif vfoptions.localsearch==1
    %% Local search: aprime restricted to a window around aprimeReferencePolicy, per (d1,d2)
    % lowmemory and divideandconquer are IGNORED on a restricted sweep, silently and by design, as in
    % ValueFnIter_FHorz_TPath_SingleStep.
    vfoptions.divideandconquer=0;
    vfoptions.lowmemory=0;
    N_dref=max(N_d1,1)*prod(n_d2);
    if isempty(aprimeReferencePolicy)
        % Default reference: the current a index, so the window sits around staying put. Only
        % ValueFnOnTransPath_Case1_FHorz at localsearch=2 gets here. The reference is [N_dref,N_a,N_bothz,N_e,N_j].
        aprimeReferencePolicy=repmat((1:1:N_a),[N_dref,1,N_bothz*N_e*N_j]);
    elseif ~(size(aprimeReferencePolicy,1)==N_dref && numel(aprimeReferencePolicy)==N_dref*N_a*N_bothz*N_e*N_j)
        % numel rather than size(...,3) because MATLAB drops trailing singletons
        error('aprimeReferencePolicy must hold one aprime index per state the search conditions on: N_dref-by-(N_a*N_bothz*N_e*N_j) in any trailing shape, N_dref=N_d1*N_d2 (N_d2 with no d1)')
    end
    if vfoptions.gridinterplayer==0
        if N_d1==0
            [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LS1_nod1_e_raw(VKron,n_d2,n_a,n_z,n_semiz,n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions);
        else
            [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LS1_e_raw(VKron,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions);
        end
    else
        if N_d1==0
            [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LS1_GI1_nod1_e_raw(VKron,n_d2,n_a,n_z,n_semiz,n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions);
        else
            [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LS1_GI1_e_raw(VKron,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions);
        end
    end
    % Both kinds of sweep return Policy in the same form as the unrestricted raws, so the UnKron below
    % applies unchanged.
elseif vfoptions.divideandconquer==0
    if vfoptions.gridinterplayer==0
        if N_d1==0
            [VKron,PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_nod1_e_raw(VKron,n_d2,n_a,n_z,n_semiz,n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        else
            [VKron,PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_e_raw(VKron,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        end
    else % vfoptions.gridinterplayer==1
        if N_d1==0
            [VKron,PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_GI1_nod1_e_raw(VKron,n_d2,n_a,n_z,n_semiz,n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        else
            [VKron,PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_GI1_e_raw(VKron,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        end
    end
else % vfoptions.divideandconquer==1
    if vfoptions.gridinterplayer==0
        if N_d1==0
            [VKron,PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_DC1_nod1_e_raw(VKron,n_d2,n_a,n_z,n_semiz,n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        else
            [VKron,PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_DC1_e_raw(VKron,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        end
    else % vfoptions.gridinterplayer==1
        if N_d1==0
            [VKron,PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_DC1_GI1_nod1_e_raw(VKron,n_d2,n_a,n_z,n_semiz,n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        else
            [VKron,PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_DC1_GI1_e_raw(VKron,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        end
    end
end

%% Policy in transition paths
% slowOLG semiz raws already return Policy with d1/d2/aprime in separate rows (plus aprimeL2index,L2flag rows with grid interpolation)
% The UnKron just unpacks any multi-dimensional d1 (and would unpack multi-dimensional aprime, but semiz only allows scalar n_a)
if N_d1==0
    PolicyKron=UnKronPolicyIndexes2_FHorz_z_e(PolicyKron,n_d2,n_a,N_a,N_bothz,N_e,N_j,vfoptions);
else
    PolicyKron=UnKronPolicyIndexes3_FHorz_z_e(PolicyKron,n_d1,n_d2,n_a,N_a,N_bothz,N_e,N_j,vfoptions);
end

end
