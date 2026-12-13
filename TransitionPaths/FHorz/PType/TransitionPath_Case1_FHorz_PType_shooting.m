function [PricePathOld,GEcondnPath]=TransitionPath_Case1_FHorz_PType_shooting(PricePathOld, PricePathNames, PricePathSizeVec, PricePathSizeVec_ii, ParamPath, ParamPathNames, ParamPathSizeVec, T, FnNames, GEeqnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, transpathoptions, PTypeStructure)
% The shooting algorithm (transpathoptions.GEnewprice=3) for the transition path with permanent types.
% The same as TransitionPath_FHorz_shooting, with TransitionPath_FHorz_PType_singlepathiter as the
% single path iteration. Things like z, e, semiz and fastOLG are handled per ptype inside it (to permit
% that they differ across ptype).
%
% PricePathOld is matrix of size T-by-'number of prices' (a price that depends on ptype has N_i columns)
% ParamPath is matrix of size T-by-'number of parameters that change over path'

if transpathoptions.verbose==1
    % Set up some things to be used later
    pathnametitles=strjoin(PricePathNames,' ');
    wpathnametitle=10*length(PricePathNames); % roughly the space that will use to print the prices themselves
end

%% Titles for the graph of the price path: a price that depends on ptype has N_i (blocks of) columns, drawn as
% lines in its subplot in Names_i order, so the title lists them
PricePathNames_plot=PricePathNames;
for pp=1:length(PricePathNames)
    if PTypeStructure.PricePath_Idependsonptype(pp)==1
        PricePathNames_plot{pp}=[PricePathNames{pp},' (',strjoin(PTypeStructure.Names_i,', '),')'];
    end
end
%% Names for the graph of the general eqm conditions: a condition that depends on ptype (transpathoptions.GEptype)
% has N_i (blocks of) columns in GEcondnPath, one per ptype, titled <eqn>_<ptype name> (as the per-ptype aggregates are
% named in Parameters). One that depends on age (transpathoptions.GE_by_age) has N_j columns (in each block), all drawn
% in one subplot: createTPathFeedbackPlots reads that from GE_by_age, so it is given one entry per name (transpathoptions_plot)
GEeqnNames_plot={};
GE_by_age_plot=repelem(transpathoptions.GE_by_age,1+(PTypeStructure.N_i-1)*transpathoptions.GEptype); % one entry per name in GEeqnNames_plot
for gg=1:length(GEeqnNames)
    if transpathoptions.GEptype(gg)==0
        GEeqnNames_plot{end+1}=GEeqnNames{gg};
    else
        for ii=1:PTypeStructure.N_i
            GEeqnNames_plot{end+1}=[GEeqnNames{gg},'_',PTypeStructure.Names_i{ii}];
        end
    end
end
transpathoptions_plot=transpathoptions;
transpathoptions_plot.GE_by_age=GE_by_age_plot;

%%
PricePathDist=Inf;
GEcondnPathDist=Inf;
itercounter=1;

% Constraints on the prices: the top-level command sets useconstraints and the bounds, but default them here too,
% above their read, as this command reads them itself
if ~isfield(transpathoptions,'useconstraints')
    transpathoptions.useconstraints=0;
end
% transpathoptions.usefinaleqm=1 (internal, set by TransitionPath_Case1_FHorz_PType when transpathoptions.finaleqm is used):
% period T is the final stationary eqm, solved together with the path. GEcondnPath then has a T-th row (the final eqm's
% general eqm conditions, weighted by transpathoptions.finaleqm.multiGEweights), and period T is updated, and measured,
% like the others. Defaulted here, above its read.
if ~isfield(transpathoptions,'usefinaleqm')
    transpathoptions.usefinaleqm=0;
end
Tupd=T-1+transpathoptions.usefinaleqm; % the periods whose prices are updated
GEweightsMatrix=repmat(transpathoptions.multiGEweights,T-1,1);
if transpathoptions.usefinaleqm==1
    GEweightsMatrix=[GEweightsMatrix; transpathoptions.finaleqm.multiGEweights];
end
nconstraintcuts=0; % how many (period,price) elements the constraints cut back on the most recent update
nconstraintiters=0; % how many updates the constraints cut back at all
%% Local search, vfoptions.localsearch=1 (PTypeStructure.uselocalsearch, the same for every ptype)
% The scheme is TransitionPath_FHorz_shooting's, see there for the reasoning. Iteration 1 is a FULL sweep of every ptype
% that also seeds each ptype's reference; later iterations restrict aprime to a window around the previous iteration's
% answer at the same (j,t), ptype by ptype; when those converge, ONE full sweep of every ptype re-evaluates the SAME price
% path, and only that can end the solve. If it moves us, its answer reseeds every reference and local search resumes.
% Each ptype has its OWN window: it starts at that ptype's nlocalsearch, resets to it on entering local search (after
% iteration 1 and after every verification sweep), and then ratchets on that ptype's own edge count -- up by its
% nlocalsearchup whenever its answer sat on a window edge anywhere, down by its nlocalsearchdown otherwise, floor 1, cap
% where the window is its whole grid. (One shared window would be set by whichever ptype is hardest.)
aprimeReferencePaths=struct();
lsstate=struct();
if PTypeStructure.uselocalsearch==1
    for ii=1:PTypeStructure.N_i
        aprimeReferencePaths.(PTypeStructure.Names_i{ii})=[]; % Step1 allocates and fills it on that first sweep
    end
    lsstate.localsearch=0; % iteration 1 is a full sweep
    lsstate.localsearchseed=1;
    lsstate.nlocalsearch=PTypeStructure.nlocalsearch;
    nverify=0;
    lsmovemax=zeros(1,PTypeStructure.N_i); lsnedge=zeros(1,PTypeStructure.N_i); lsntotal=zeros(1,PTypeStructure.N_i); lsnedgedstar=zeros(1,PTypeStructure.N_i); lsntotaldstar=zeros(1,PTypeStructure.N_i);
    lsnmin=Inf(1,PTypeStructure.N_i); lsnmax=zeros(1,PTypeStructure.N_i); lsnup=zeros(1,PTypeStructure.N_i); lsndown=zeros(1,PTypeStructure.N_i); lsnpinned=zeros(1,PTypeStructure.N_i);
end
converged=0;
while itercounter<=transpathoptions.maxiter % convergence is tested further down, at the point where the distances are known, so that the loop stops on the path it just evaluated

    %% One iteration of the path: each ptype, value fn backwards and agent dist forwards, then the general eqm conditions on the pooled aggregates
    [GEcondnPath,AggVarsPooledPath,~,aprimeReferencePaths,lsdiag]=TransitionPath_FHorz_PType_singlepathiter(PricePathOld, PricePathNames, PricePathSizeVec, PricePathSizeVec_ii, ParamPath, ParamPathNames, ParamPathSizeVec, T, FnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, transpathoptions, PTypeStructure, aprimeReferencePaths, lsstate);

    %% Now update prices, give verbose feedback, and check for convergence
    % Every general eqm condition, for every period, is now known, so the update can use them together
    PricePathNew=updatePricePathNew_TPath_T(GEcondnPath,PricePathOld,T,itercounter,transpathoptions);

    % See how far apart the price paths are
    % A price path can reach somewhere the model cannot be solved, and the general eqm conditions then
    % come back non-finite. Stop rather than carry on: every later update just propagates it, and
    % there is no good path left to fall back to. Note that a NaN passes silently through any > or <=
    % test, so without this the iteration would either run out its full maxiter or, worse, look
    % converged and return the NaN path as the answer.
    if any(~isfinite(GEcondnPath),'all')
        error(['TransitionPath_Case1_FHorz_PType_shooting: the general eqm conditions are NaN/Inf at iteration %i. ' ...
            'The price path has reached somewhere the model cannot be solved. Try a smaller factor ' ...
            'in GEnewprice3.howtoupdate, a less aggressive GEnewprice3.additionalfactor, or a ' ...
            'starting price path closer to the solution.'],itercounter)
    end

    PricePathDist=max(abs(reshape(PricePathNew(1:Tupd,:)-PricePathOld(1:Tupd,:),[numel(PricePathOld(1:Tupd,:)),1])));
    % Notice that the distance is calculated ignoring the time t=T periods, as these needn't ever converges (except with
    % transpathoptions.finaleqm, where period T is the final stationary eqm and is updated like the others)
    % And how far the general eqm conditions are from zero. Scalarize across the general eqm eqns in each
    % time period the same way the stationary general eqm does, then take the L-Infinity norm over time
    % (the same norm as is used for the prices). GEcondnPath is the raw conditions, before the permute
    % and before updateaccuracycutoff is applied.
    if transpathoptions.multiGEcriterion==0
        GEcondnPathDist=max(sum(abs(GEweightsMatrix.*GEcondnPath),2));
    elseif transpathoptions.multiGEcriterion==1
        GEcondnPathDist=max(sqrt(sum(GEweightsMatrix.*(GEcondnPath.^2),2)));
    end

    if transpathoptions.verbose==1
        fprintf(' \n')
        fprintf('%-*s || %-*s \n',wpathnametitle,'Old',wpathnametitle,'New')
        fprintf('%-*s || %-*s \n',wpathnametitle,pathnametitles,wpathnametitle,pathnametitles)

        % Would be nice to have a way to get the iteration count without having the whole printout of path values (I think that would be useful?)
        [PricePathOld,PricePathNew]
    end

    % Create plots of the transition path (before we update pricepath)
    createTPathFeedbackPlots(PricePathNames_plot,FnNames,GEeqnNames_plot,PricePathOld,AggVarsPooledPath,GEcondnPath(1:T-1,:),transpathoptions_plot,PricePathSizeVec);

    TransPathConvergence=max(PricePathDist/transpathoptions.toleranceGEprices,GEcondnPathDist/transpathoptions.toleranceGEcondns); % So when this gets to 1 we have convergence, we require convergence in both
    if transpathoptions.verbose==1
        fprintf('Number of iterations on transition path: %i \n',itercounter)
        if isfinite(transpathoptions.toleranceGEprices)
            fprintf('Current distance between old and new price path (in L-Infinity norm): %8.6f \n', PricePathDist)
        end
        fprintf('Current distance of the general eqm conditions from zero: %8.6f \n', GEcondnPathDist)
        fprintf('Ratio of current distance to the convergence tolerance: %.2f (convergence when reaches 1) \n',TransPathConvergence)
    end

    if transpathoptions.historyofpricepath==1
        % Store the whole history of the price path and save it every ten iterations
        PricePathHistory{itercounter,1}=PricePathDist;
        PricePathHistory{itercounter,2}=PricePathOld;
        if rem(itercounter,10)==1
            save ./SavedOutput/TransPath_Internal.mat PricePathHistory
        end
    end

    % Convergence. Tested here, after the distances are known but before the price path is updated,
    % so that what gets returned is the path whose general eqm conditions were actually evaluated.
    % Testing it at the top of the loop instead would leave the loop having applied one more update
    % than it checked, and so return a path one step past the GEcondnPath returned alongside it.
    % The ratchet on each ptype's nlocalsearch, driven by the edge count of that ptype's restricted sweep just done
    if PTypeStructure.uselocalsearch==1
        for ii=1:PTypeStructure.N_i
            lsdiag_ii=lsdiag.(PTypeStructure.Names_i{ii});
            if ~isempty(lsdiag_ii)
                lsmovemax(ii)=max(lsmovemax(ii),lsdiag_ii.movemax);
                lsnedge(ii)=lsnedge(ii)+lsdiag_ii.nedge;
                lsntotal(ii)=lsntotal(ii)+lsdiag_ii.ntotal;
                lsnedgedstar(ii)=lsnedgedstar(ii)+lsdiag_ii.nedgedstar;
                lsntotaldstar(ii)=lsntotaldstar(ii)+lsdiag_ii.ntotaldstar;
                lsnmin(ii)=min(lsnmin(ii),lsstate.nlocalsearch(ii));
                lsnmax(ii)=max(lsnmax(ii),lsstate.nlocalsearch(ii));
                if lsdiag_ii.nedge>0
                    lsstate.nlocalsearch(ii)=min(lsstate.nlocalsearch(ii)+PTypeStructure.nlocalsearchup(ii),PTypeStructure.nlocalsearchcap(ii));
                    lsnup(ii)=lsnup(ii)+1;
                else
                    lsstate.nlocalsearch(ii)=max(lsstate.nlocalsearch(ii)-PTypeStructure.nlocalsearchdown(ii),1);
                    lsndown(ii)=lsndown(ii)+1;
                end
                if lsstate.nlocalsearch(ii)>=PTypeStructure.nlocalsearchcap(ii)
                    lsnpinned(ii)=lsnpinned(ii)+1;
                end
            end
        end
    end

    if PricePathDist<=transpathoptions.toleranceGEprices && GEcondnPathDist<=transpathoptions.toleranceGEcondns
        if PTypeStructure.uselocalsearch==0
            converged=1;
            break
        elseif lsstate.localsearch==0
            converged=1;
            break % converged under a full sweep, so the answer is certified
        else
            % Converged under local search. Re-evaluate THIS SAME path with a full sweep of every ptype: the
            % prices are deliberately NOT updated, or the check would be of a different path.
            lsstate.localsearch=0;
            lsstate.localsearchseed=1; % the verification sweep reseeds every ptype's reference
            nverify=nverify+1;
            if transpathoptions.verbose==1
                fprintf('Local search converged at iteration %i, checking it with a standard sweep \n',itercounter)
            end
            itercounter=itercounter+1;
            continue
        end
    end

    if PTypeStructure.uselocalsearch==1
        if lsstate.localsearch==0
            lsstate.localsearch=1; % every ptype has a reference now, so the restricted search can start
            lsstate.localsearchseed=0;
            lsstate.nlocalsearch=PTypeStructure.nlocalsearch; % each ptype's input value is its window immediately after every full sweep
        end
    end

    % Update PricePathOld
    PricePathProposed=updatePricePath(PricePathOld,PricePathNew,transpathoptions,T);
    if transpathoptions.useconstraints==1
        % Fraction-to-the-boundary: any (period,price) that the update would take to or past its bound moves only
        % constraintstepfraction of the way from its current value to that bound instead. Everything else is the
        % update exactly as proposed. PricePathOld is strictly inside the bounds (the initial guess is checked, and
        % this rule keeps it there), so the result is too. Row T is never updated (except with transpathoptions.finaleqm).
        % Done by logical indexing, never by multiplying by an indicator: an unconstrained column has bounds -Inf and
        % Inf, and 0*Inf is NaN.
        Theta=repmat(transpathoptions.constraintstepfractionvec,Tupd,1); % the step fraction can differ by price
        LB=repmat(transpathoptions.pricepathlowerbound,Tupd,1);
        UB=repmat(transpathoptions.pricepathupperbound,Tupd,1);
        Pprop=PricePathProposed(1:Tupd,:);
        Pold=PricePathOld(1:Tupd,:);
        belowlb=(Pprop<=LB);
        aboveub=(Pprop>=UB);
        Pprop(belowlb)=Pold(belowlb)+Theta(belowlb).*(LB(belowlb)-Pold(belowlb));
        Pprop(aboveub)=Pold(aboveub)+Theta(aboveub).*(UB(aboveub)-Pold(aboveub));
        PricePathProposed(1:Tupd,:)=Pprop;
        nconstraintcuts=gather(sum(belowlb(:))+sum(aboveub(:)));
        if nconstraintcuts>0
            nconstraintiters=nconstraintiters+1;
        end
        if transpathoptions.verbose==1
            fprintf('Constraints on the prices cut back %i (period,price) elements of this update \n',nconstraintcuts)
        end
    end
    PricePathOld=PricePathProposed;

    itercounter=itercounter+1;

end

%% Constraints on the prices report
% One line whenever constraints were set, as for local search: they are opt-in, and whether they ever bound is what
% the user needs to know. If they cut back the last update, the path was still pressing against a bound, and a
% solution right at a bound cannot be reached exactly (the bounds are open), so that gets a warning.
if transpathoptions.useconstraints==1
    fprintf('Constraints on the prices: cut back %i of the %i updates \n',nconstraintiters,itercounter-1)
    if nconstraintcuts>0
        warning('The constraints on the prices cut back the last update (%i elements), so the price path may be pressing against a bound',nconstraintcuts)
    end
end

%% Local search report
% As in TransitionPath_FHorz_shooting (printed whenever local search was used, not only when verbose is on), with the
% window lines for each ptype, as each has its own window.
if PTypeStructure.uselocalsearch==1
    fprintf('Local search: %i iterations, of which %i standard verification sweep(s) \n',itercounter,nverify)
    for ii=1:PTypeStructure.N_i
        if lsnup(ii)+lsndown(ii)>0
            fprintf('Local search, permanent type %s: nlocalsearch started at %i, ranged %i to %i, ended at %i, with %i ratchet(s) up and %i down \n',PTypeStructure.Names_i{ii},PTypeStructure.nlocalsearch(ii),lsnmin(ii),lsnmax(ii),lsstate.nlocalsearch(ii),lsnup(ii),lsndown(ii))
            fprintf('Local search, permanent type %s: the answer sat on a window edge, excluding the grid ends, at %.2f%% of state-age-periods; the largest move from a reference was %i grid points, which the window bounds \n',PTypeStructure.Names_i{ii},100*lsnedge(ii)/max(lsntotal(ii),1),lsmovemax(ii))
            if lsntotaldstar(ii)>0
                fprintf('Local search, permanent type %s: that edge rate is over every d; at the CHOSEN d only it is %.2f%% of state-age-periods \n',PTypeStructure.Names_i{ii},100*lsnedgedstar(ii)/max(lsntotaldstar(ii),1))
            end
        end
        if lsnpinned(ii)>0
            fprintf('Local search, permanent type %s: WARNING nlocalsearch reached its cap of %i on %i iteration(s). At the cap the window covers the whole grid AND pays the index overhead, so local search is strictly worse than not using it on this model. \n',PTypeStructure.Names_i{ii},PTypeStructure.nlocalsearchcap(ii),lsnpinned(ii))
        end
    end
end


if converged==0
    warning(['TransitionPath_Case1_FHorz_PType_shooting: reached maxiter (%i) without convergence; the general eqm ' ...
        'conditions are %8.6f from zero, against toleranceGEcondns=%g. Consider increasing ' ...
        'transpathoptions.maxiter, or adjusting the GEnewprice3.howtoupdate factors.'], ...
        transpathoptions.maxiter,GEcondnPathDist,transpathoptions.toleranceGEcondns)
end

end
