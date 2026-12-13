function [GEcondns,aprimeReferencePaths]=TransitionPath_FHorz_PType_Anderson_resid(pvec,aprimeReferencePaths,uselocalsearch,nPrices, PricePathNames, PricePathSizeVec, PricePathSizeVec_ii, ParamPath, ParamPathNames, ParamPathSizeVec, T, FnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, transpathoptions, PTypeStructure)
% The residual AndersonAccelerationTPath evaluates with vfoptions.localsearch on a transition path with permanent types,
% as a TWO-OUTPUT call so that the reference policies (one per ptype, a structure with a field per ptype) are carried in
% and out. The PType counterpart of TransitionPath_FHorz_Anderson_resid, see there. It is a file and not an anonymous
% function because an anonymous function forwards its body's outputs IN ORDER, and what is wanted is outputs 1 and 4 of
% TransitionPath_FHorz_PType_singlepathiter.
% The argument list is TransitionPath_FHorz_PType_singlepathiter's (PricePathOld replaced by pvec, aprimeReferencePaths
% moved to the front, and lsstate built here).
%
% ONE FUNCTION SERVES BOTH CLOSURES: uselocalsearch=1 is the restricted residual Anderson iterates on, uselocalsearch=0
% the VerifyFn that certifies convergence. Both leave every ptype's reference behind for the next restricted sweep, the
% unrestricted one by way of localsearchseed.
% An empty aprimeReferencePaths forces an unrestricted sweep: the first sweep of a solve is what builds them.
% nlocalsearch is NOT ratcheted with Anderson (as in TransitionPath_FHorz_Anderson): each ptype keeps its own input value.
if isempty(aprimeReferencePaths)
    uselocalsearch=0;
    aprimeReferencePaths=struct();
    for ii=1:PTypeStructure.N_i
        aprimeReferencePaths.(PTypeStructure.Names_i{ii})=[]; % Step1 allocates and fills it on this sweep
    end
end
lsstate.localsearch=uselocalsearch;
lsstate.localsearchseed=1-uselocalsearch;
lsstate.nlocalsearch=PTypeStructure.nlocalsearch;

[GEcondnPath,~,~,aprimeReferencePaths]=TransitionPath_FHorz_PType_singlepathiter(reshape(pvec,T,nPrices), PricePathNames, PricePathSizeVec, PricePathSizeVec_ii, ParamPath, ParamPathNames, ParamPathSizeVec, T, FnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, transpathoptions, PTypeStructure, aprimeReferencePaths, lsstate);

GEcondns=reshape(GEcondnPath,[],1);

end
