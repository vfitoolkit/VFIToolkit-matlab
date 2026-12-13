function [PricePathOld,GEcondnPath]=TransitionPath_FHorz_PType_Anderson(PricePathOld, PricePathNames, PricePathSizeVec, PricePathSizeVec_ii, ParamPath, ParamPathNames, ParamPathSizeVec, T, FnNames, GEeqnNames, nGeneralEqmEqns_acrossptypes, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, transpathoptions, PTypeStructure)
% Anderson Acceleration of the shooting map on the whole price path, for the transition path with
% permanent types. Selected by transpathoptions.GEnewprice=2. The same as TransitionPath_FHorz_Anderson,
% with TransitionPath_FHorz_PType_singlepathiter as the single path iteration.
%
% The shooting algorithm (GEnewprice=3) is the fixed-point iteration p <-- G(p), where G() applies
% the howtoupdate rule period by period. Anderson mixing combines the last m iterates of that same
% map to take a quasi-Newton-like step, without ever building a Jacobian. So it costs the same one
% path solve per iteration as shooting (plus one more per Anderson step when the safeguard is on).
%
% The iterate is the whole price path flattened to a column, T*nPrices long, where a price that
% depends on ptype has N_i columns. Period T is included even though it never moves:
% updatePricePathNew_TPath_T copies the terminal row through unchanged, so those coordinates are a
% fixed point of G() and contribute nothing to the Anderson history.
% Except with transpathoptions.finaleqm, where period T is the final stationary eqm, solved together
% with the path: the residual then has a T-th row (the final eqm's general eqm conditions), and
% updatePricePathNew_TPath_T updates period T from it.
% A general eqm condition that depends on ptype (transpathoptions.GEptype) is N_i conditions, one that depends on age
% (transpathoptions.GE_by_age) is N_j, and one that depends on both N_i*N_j, so
% there are nGeneralEqmEqns_acrossptypes of them, and setupGEnewprice3_shooting has already expanded
% howtoupdate to match.
%
% Everything Anderson-specific lives in AndersonAcceleration(), which is shared with the stationary
% general eqm solver (heteroagentoptions.fminalgo=9) and with the other transition path Anderson commands.

nPrices=size(PricePathOld,2);
nGEcondns=nGeneralEqmEqns_acrossptypes;

% Anderson builds its step out of the history of iterates, which only means anything if G() is the
% same map at every iteration. That rules out the additional-factor ramp (setupGEnewprice3_shooting
% errors if it is set for GEnewprice=2), and it is why itercounter is held at 1.
itercounter=1;

%% The three things Anderson Acceleration needs: the residual, the map, and the distance
% GEcondnsFn is the expensive one, a full solve of the path (value fn, agent dist, aggregates, for
% every ptype, then the general eqm conditions). ShootingMapFn is the ordinary shooting update, which
% is cheap because it is handed the general eqm conditions rather than recomputing them. DistanceFn is
% the convergence criterion, and is also what the safeguard judges trial points on.
% A full sweep of every ptype that builds no reference (aprimeReferencePathsNone, lsstateFull): what GEcondnsFn is
% without local search (where neither is read), and what the graph below solves the path with
aprimeReferencePathsNone=struct();
lsstateFull=struct();
if PTypeStructure.uselocalsearch==1
    for ii=1:PTypeStructure.N_i
        aprimeReferencePathsNone.(PTypeStructure.Names_i{ii})=[];
    end
    lsstateFull.localsearch=0;
    lsstateFull.localsearchseed=0;
    lsstateFull.nlocalsearch=PTypeStructure.nlocalsearch;
end
GEcondnsFn=@(p) reshape(TransitionPath_FHorz_PType_singlepathiter(reshape(p,T,nPrices), PricePathNames, PricePathSizeVec, PricePathSizeVec_ii, ParamPath, ParamPathNames, ParamPathSizeVec, T, FnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, transpathoptions, PTypeStructure, aprimeReferencePathsNone, lsstateFull),[],1);
% transpathoptions.usefinaleqm=1 (internal, set by TransitionPath_Case1_FHorz_PType when transpathoptions.finaleqm is used):
% the general eqm conditions have a T-th row, those of the final stationary eqm (in the order of
% transpathoptions.finaleqm.GeneralEqmEqns, one per price), which update the period-T prices; they enter the distance with
% their own weights, transpathoptions.finaleqm.multiGEweights. Defaulted here, above its read.
if ~isfield(transpathoptions,'usefinaleqm')
    transpathoptions.usefinaleqm=0;
end
nGErows=T-1+transpathoptions.usefinaleqm;
GEweightsMatrix=repmat(transpathoptions.multiGEweights,T-1,1);
if transpathoptions.usefinaleqm==1
    GEweightsMatrix=[GEweightsMatrix; transpathoptions.finaleqm.multiGEweights];
end
ShootingMapFn=@(p,GEc) reshape(updatePricePathNew_TPath_T(reshape(GEc,nGErows,nGEcondns),reshape(p,T,nPrices),T,itercounter,transpathoptions),[],1);
if transpathoptions.multiGEcriterion==0
    DistanceFn=@(GEc) max(sum(abs(GEweightsMatrix.*reshape(GEc,nGErows,nGEcondns)),2));
elseif transpathoptions.multiGEcriterion==1
    DistanceFn=@(GEc) max(sqrt(sum(GEweightsMatrix.*(reshape(GEc,nGErows,nGEcondns).^2),2)));
end

andersonoptions=transpathoptions.anderson;
andersonoptions.verbose=transpathoptions.verbose;
if ~isfield(andersonoptions,'maxiter')
    andersonoptions.maxiter=transpathoptions.maxiter; % so that transpathoptions.maxiter means what it does for every other transition path algorithm
end
% Constraints on the prices: AndersonAcceleration (and AndersonAccelerationTPath, with local search) applies them,
% given the bounds on each element of p (which is the price path stacked by column, so each price's bounds repeat over
% the T periods). See TransitionPath_Case1_FHorz for the rule. Defaulted above its read, as this command reads it itself.
if ~isfield(transpathoptions,'useconstraints')
    transpathoptions.useconstraints=0;
end
if transpathoptions.useconstraints==1
    andersonoptions.lowerbound=reshape(repmat(gpuArray(transpathoptions.pricepathlowerbound),T,1),[],1);
    andersonoptions.upperbound=reshape(repmat(gpuArray(transpathoptions.pricepathupperbound),T,1),[],1);
    andersonoptions.stepfraction=reshape(repmat(gpuArray(transpathoptions.constraintstepfractionvec),T,1),[],1); % can differ by price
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

%% Solve
% WITH LOCAL SEARCH the residual carries state -- each ptype's reference policy, which its restricted value fn search
% centres its window on -- so it goes to the forked accelerator, exactly as in TransitionPath_FHorz_Anderson. The two
% closures are the same shim called two ways: the restricted residual Anderson iterates on, and an unrestricted VerifyFn
% that certifies convergence before it is believed. The references start empty and the shim makes the first sweep
% unrestricted, which builds them. nlocalsearch is NOT ratcheted here (it is in TransitionPath_Case1_FHorz_PType_shooting):
% Anderson's history needs the same map at every iteration, and the certification sweep is what guards the answer.
if PTypeStructure.uselocalsearch==1
    GEcondnsFnLS=@(p,ref) TransitionPath_FHorz_PType_Anderson_resid(p,ref,1,nPrices, PricePathNames, PricePathSizeVec, PricePathSizeVec_ii, ParamPath, ParamPathNames, ParamPathSizeVec, T, FnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, transpathoptions, PTypeStructure);
    VerifyFnLS=@(p) TransitionPath_FHorz_PType_Anderson_resid(p,[],0,nPrices, PricePathNames, PricePathSizeVec, PricePathSizeVec_ii, ParamPath, ParamPathNames, ParamPathSizeVec, T, FnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, transpathoptions, PTypeStructure);
    [p,GEcondns,output]=AndersonAccelerationTPath(GEcondnsFnLS,ShootingMapFn,DistanceFn,VerifyFnLS,[],reshape(PricePathOld,[],1),transpathoptions.toleranceGEcondns,andersonoptions);
else
    [p,GEcondns,output]=AndersonAcceleration(GEcondnsFn,ShootingMapFn,DistanceFn,reshape(PricePathOld,[],1),transpathoptions.toleranceGEcondns,andersonoptions);
end

PricePathOld=reshape(p,T,nPrices);
GEcondnPath=reshape(GEcondns,nGErows,nGEcondns); % with transpathoptions.finaleqm, row T is the final eqm's conditions

% One line whenever constraints were set (as for shooting): whether they bound is what the user needs to know
if transpathoptions.useconstraints==1
    % Counted per evaluation of the shooting map, not per iteration: the Type-I Anderson evaluates it up to twice an
    % iteration (at the trial point and at the current iterate), so the count can exceed the number of iterations
    fprintf('Constraints on the prices: over %i iterations, cut back the shooting step %i time(s) (%i elements in all), and %i Anderson step(s) left the bounds and were not taken \n',output.iterations,output.nconstraintiters,output.nconstraintcuts,output.ninfeasiblesteps)
end

if transpathoptions.verbose==1
    fprintf('Number of iterations on transition path (Anderson): %i \n',output.iterations)
    fprintf('Current distance of the general eqm conditions from zero: %8.6f \n', DistanceFn(GEcondns))
    fprintf('Ratio of current distance to the convergence tolerance: %.2f (convergence when reaches 1) \n',DistanceFn(GEcondns)/transpathoptions.toleranceGEcondns)
    fprintf('Number of Anderson steps rejected by the safeguard along the way: %i \n',output.nrejectedsteps)
end
% Printed whenever local search was used, not only when verbose is on, as in the shooting report
if isfield(output,'nverify')
    fprintf('Local search (Anderson): %i iterations, %i unrestricted certification sweep(s), of which %i put the solve back outside tolerance and restarted the history \n',output.iterations,output.nverify,output.nverifyfailed)
end

%% Create plots of the transition path
% Unlike the other algorithms these are only drawn once, at the end. The Anderson iteration lives
% inside AndersonAcceleration(), which has no way to return the aggregate variables of the path it
% is currently on, so drawing them each iteration would mean solving the path a second time.
if transpathoptions.graphpricepath==1 || transpathoptions.graphaggvarspath==1 || transpathoptions.graphGEcondns==1
    AggVarsPooledPath=zeros(T-1,length(FnNames),'gpuArray'); % only the aggregate variables graph needs these, and getting them means solving the path once more
    if transpathoptions.graphaggvarspath==1
        [~,AggVarsPooledPath]=TransitionPath_FHorz_PType_singlepathiter(PricePathOld, PricePathNames, PricePathSizeVec, PricePathSizeVec_ii, ParamPath, ParamPathNames, ParamPathSizeVec, T, FnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, transpathoptions, PTypeStructure, aprimeReferencePathsNone, lsstateFull);
    end
    createTPathFeedbackPlots(PricePathNames_plot,FnNames,GEeqnNames_plot,PricePathOld,AggVarsPooledPath,GEcondnPath(1:T-1,:),transpathoptions_plot,PricePathSizeVec);
end

end
