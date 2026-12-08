function [VKron, PolicyKron, aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_e(VKron,n_d1,n_d2,n_a1,n_a2,n_z,n_e,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, aprimeReferencePolicy, vfoptions)
% The VKron input is next period value fn, the VKron output is this period.
% 'fastOLG' just means parallelizing across all of the "ages" (j) at once.
%
% aprimeReferencePolicy and the third output are for vfoptions.localsearch, as in
% ValueFnIter_FHorz_TPath_SingleStep, with the window over a1prime only and the reference CONDITIONAL ON
% d=(d1,d2), as the experience asset divide-and-conquer conditions on (d,a2,z) (a2prime is set by aprimeFn, it
% is not a choice): the a1prime index at the centre of each window, [N_dref,N_a,N_j,N_z,N_e] with N_dref=N_d1*N_d2
% (d1 fastest), N_dref=N_d2 with no d1, and N_a=N_a1*N_a2. The third output comes back empty unless this is a
% localsearch sweep or a seed sweep.
aprimeReferencePolicyNew=[];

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

% V is done as (a,j)-by-z-by-e [this form makes the expectations easier]
% Policy is done as a-by-j-by-z-by-e [this form is easier later, and easier for handling DC1]
% (fastOLG requires swapping order of j and z)

N_d1=prod(n_d1);
N_z=prod(n_z);
N_e=prod(n_e);
% N_z=0 is handled elsewhere
% N_e=0 is handled elsewhere


if strcmp(vfoptions.exoticpreferences,'None')
    if vfoptions.localsearchseed==1 && vfoptions.localsearch==0
        %% The SEED sweep: unrestricted, but returning a reference for vfoptions.localsearch
        % Every branch returns THE COARSE a1prime ARGMAX OF THE UNRESTRICTED SEARCH, per d=(d1,d2), as in
        % ValueFnIter_FHorz_TPath_SingleStep: without GI or DC the LSseed raw unfolds (d,a1prime); with GI the GI raw's
        % own first layer; SEED SWEEPS HONOUR divideandconquer, and the DC raws return the same object.
        if vfoptions.divideandconquer==0
            if vfoptions.gridinterplayer==0
                if N_d1==0
                    [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_LSseed_nod1_e_raw(VKron,n_d2,n_a1,n_a2, n_z, n_e, N_j, d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
                else
                    [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_LSseed_e_raw(VKron,n_d1,n_d2,n_a1,n_a2,n_z, n_e, N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
                end
            else
                if N_d1==0
                    [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_GI1_nod1_e_raw(VKron,n_d2,n_a1,n_a2, n_z, n_e, N_j, d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn,  aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
                else
                    [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_GI1_e_raw(VKron,n_d1,n_d2,n_a1,n_a2,n_z, n_e, N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
                end
            end
        else
            if vfoptions.gridinterplayer==0
                if N_d1==0
                    [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_DC1_nod1_e_raw(VKron,n_d2,n_a1,n_a2, n_z, n_e, N_j, d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
                else
                    [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_DC1_e_raw(VKron,n_d1,n_d2,n_a1,n_a2,n_z, n_e, N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
                end
            else
                if N_d1==0
                    [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_DC1_GI1_nod1_e_raw(VKron,n_d2,n_a1,n_a2, n_z, n_e, N_j, d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
                else
                    [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_DC1_GI1_e_raw(VKron,n_d1,n_d2,n_a1,n_a2,n_z, n_e, N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
                end
            end
        end
    elseif vfoptions.localsearch==1
        %% Local search: a1prime restricted to a window around aprimeReferencePolicy, per d=(d1,d2)
        % lowmemory and divideandconquer are IGNORED on a restricted sweep, silently and by design, as in
        % ValueFnIter_FHorz_TPath_SingleStep.
        vfoptions.divideandconquer=0;
        vfoptions.lowmemory=0;
        N_dref=max(prod(n_d1),1)*prod(n_d2);
        N_a1ref=prod(n_a1);
        N_aref=prod([n_a1,n_a2]);
        if isempty(aprimeReferencePolicy)
            % Default reference: the current a1 index, so the window sits around staying put in a1. Only
            % ValueFnOnTransPath_Case1_FHorz at localsearch=2 gets here.
            aprimeReferencePolicy=repmat(repmat((1:1:N_a1ref),1,N_aref/N_a1ref),[N_dref,1,prod(n_z)*prod(n_e)*N_j]);
        elseif ~(size(aprimeReferencePolicy,1)==N_dref && numel(aprimeReferencePolicy)==N_dref*N_aref*prod(n_z)*prod(n_e)*N_j)
            % numel rather than size(...,3) because MATLAB drops trailing singletons
            error('aprimeReferencePolicy must hold one a1prime index per state the search conditions on: N_dref-by-(the rest) in any trailing shape, N_dref=N_d1*N_d2 (N_d2 with no d1)')
        end
        if vfoptions.gridinterplayer==0
            if N_d1==0
                [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_LS1_nod1_e_raw(VKron,n_d2,n_a1,n_a2, n_z, n_e, N_j, d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, aprimeReferencePolicy, vfoptions);
            else
                [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_LS1_e_raw(VKron,n_d1,n_d2,n_a1,n_a2,n_z, n_e, N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, aprimeReferencePolicy, vfoptions);
            end
        else
            if N_d1==0
                [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_LS1_GI1_nod1_e_raw(VKron,n_d2,n_a1,n_a2, n_z, n_e, N_j, d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn,  aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, aprimeReferencePolicy, vfoptions);
            else
                [VKron,PolicyKron,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_LS1_GI1_e_raw(VKron,n_d1,n_d2,n_a1,n_a2,n_z, n_e, N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, aprimeReferencePolicy, vfoptions);
            end
        end
        % Both kinds of sweep return Policy in the same form as the unrestricted raws, so the UnKron below
        % applies unchanged.
    elseif vfoptions.divideandconquer==0
        if vfoptions.gridinterplayer==0
            if N_d1==0
                [VKron,PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_nod1_e_raw(VKron,n_d2,n_a1,n_a2, n_z, n_e, N_j, d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
            else
                [VKron, PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_e_raw(VKron,n_d1,n_d2,n_a1,n_a2,n_z, n_e, N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
            end
        else % vfoptions.gridinterplayer==1
            if N_d1==0
                [VKron,PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_GI1_nod1_e_raw(VKron,n_d2,n_a1,n_a2, n_z, n_e, N_j, d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn,  aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
            else
                [VKron, PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_GI1_e_raw(VKron,n_d1,n_d2,n_a1,n_a2,n_z, n_e, N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
            end
        end
    else % vfoptions.divideandconquer==1
        if vfoptions.gridinterplayer==0
            if N_d1==0
                [VKron,PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_DC1_nod1_e_raw(VKron,n_d2,n_a1,n_a2, n_z, n_e, N_j, d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
            else
                [VKron, PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_DC1_e_raw(VKron,n_d1,n_d2,n_a1,n_a2,n_z, n_e, N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
            end
        else % vfoptions.gridinterplayer==1
            if N_d1==0
                [VKron,PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_DC1_GI1_nod1_e_raw(VKron,n_d2,n_a1,n_a2, n_z, n_e, N_j, d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
            else
                [VKron, PolicyKron]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_DC1_GI1_e_raw(VKron,n_d1,n_d2,n_a1,n_a2,n_z, n_e, N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions);
            end
        end
    end
else
    error('Not yet implemented exoticpreferences for transtion paths (email me :)')
end

%% Policy in transition paths
N_a=prod([n_a1,n_a2]);
if vfoptions.gridinterplayer==0
    if N_d1==0
        PolicyKron=UnKronPolicyIndexes1_FHorz_z_e(PolicyKron,[n_d2,n_a1],N_a,N_j,N_z,N_e,vfoptions); % fastOLG: pass N_j,N_z,N_e (not N_z,N_e,N_j) so UnKron reshape is (a,j,z,e)
    else
        PolicyKron=UnKronPolicyIndexes1_FHorz_z_e(PolicyKron,[n_d1,n_d2,n_a1],N_a,N_j,N_z,N_e,vfoptions); % fastOLG: pass N_j,N_z,N_e (not N_z,N_e,N_j) so UnKron reshape is (a,j,z,e)
    end
else % vfoptions.gridinterplayer==1
    if N_d1==0
        PolicyKron=UnKronPolicyIndexes2_FHorz_z_e(PolicyKron,n_d2,n_a1,N_a,N_j,N_z,N_e,vfoptions); % fastOLG: pass N_j,N_z,N_e (not N_z,N_e,N_j) so UnKron reshape is (a,j,z,e)
    else
        PolicyKron=UnKronPolicyIndexes2_FHorz_z_e(PolicyKron,[n_d1,n_d2],n_a1,N_a,N_j,N_z,N_e,vfoptions); % fastOLG: pass N_j,N_z,N_e (not N_z,N_e,N_j) so UnKron reshape is (a,j,z,e)
    end
end

end
