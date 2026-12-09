function [GEcondnPath,AggVarsPath,PolicyIndexesPath,PricePathNew,aprimeReferencePath,lsdiag]=TransitionPath_InfHorz_singlepathiter(PricePathOld, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, AgentDist_initial, n_d, n_a, n_z, n_e, N_a, N_z, N_e, l_d, l_aprime, d_gridvals, aprime_gridvals, a_gridvals, a_grid, z_gridvals, e_gridvals, ze_gridvals, pi_z, pi_z_sparse, pi_e, ReturnFn, FnsToEvaluateCell, AggVarNames, FnsToEvaluateParamNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, Parameters, DiscountFactorParamNames, ReturnFnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, use_stockvars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, stockvarsNames, stockvarInPricePathNames, vfoptions, simoptions, transpathoptions, itercounter, PolicyIndexesPath, aprimeReferencePath, N_probs, II1, II2)
% One iteration of the transition path at a given price path: the value function backwards over t,
% then the agent distribution forwards over t; the general eqm conditions are evaluated after the forward loop (or, under updatepert=1, inside it).
% This is a pure function of PricePathOld given the setup: the agent distribution is reset to
% AgentDist_initial, every _tminus1 entry is reset from transpathoptions.initialvalues, and
% PolicyIndexesPath is only scratch that Step1_ValueFnIter overwrites. That is what lets the Newton
% options call it repeatedly at perturbed price paths to build a Jacobian.
%
% PricePathNew is an output rather than an input: it is only filled when
% transpathoptions.updatepert=1, which updates each price inside the loop over t. With updatepert=0
% (the default) the update happens afterwards, in updatePricePathNew_TPath_T, and PricePathNew comes
% back holding only the period-T terminal condition.
% itercounter is the current iteration, needed by the additional-factor ramp under updatepert=1.

if ~isfield(simoptions,'gpusparse')
    simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
end
if simoptions.gpusparse>0
    % Put the agent dist iteration index vectors on the gpu once per path, rather than every period (the single step raws do gpuArray() of them, which is then free)
    II1=gpuArray(II1);
    II2=gpuArray(II2);
end

PricePathNew=zeros(size(PricePathOld),'gpuArray');
PricePathNew(T,:)=PricePathOld(T,:);
AggVarsPath=zeros(T-1,length(AggVarNames),'gpuArray'); % Note: does not include the final AggVars
% transpathoptions.usefinaleqm=1 (internal only, set by TransitionPath_InfHorz when transpathoptions.finaleqm is used):
% the final stationary eqm is evaluated at the period-T prices, giving V_final (the input V_final is not used) and the
% aggregates that _tplus1 of an aggregate reads at T-1, and its general eqm conditions are a T-th row of GEcondnPath (in
% the order of transpathoptions.finaleqm.GeneralEqmEqns, one per price)
if ~isfield(transpathoptions,'usefinaleqm')
    transpathoptions.usefinaleqm=0;
end
GEcondnPath=zeros(T-1+transpathoptions.usefinaleqm,length(GeneralEqmEqnsCell),'gpuArray');

%% Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
% Skipped when the caller has already solved the value fn path itself and is handing in the finished
% PolicyIndexesPath. Only the triangular Jacobian build does that: it solves the backward pass for
% the periods a perturbed price can reach and reuses the baseline solve for the rest.
if ~isfield(transpathoptions,'skipStep1ValueFnIter')
    transpathoptions.skipStep1ValueFnIter=0;
end
lsdiag=[]; % Step1 sets it; this covers the skip path below, where no sweep happens
% Semi-exogenous states: Step1 routes itself (on vfoptions.n_semiz); Step2, Step3tt and the AggVars have SemiExo
% variants below, as they need the d2 index as well as aprime. n_semiz is defaulted above its read.
if ~isfield(simoptions,'n_semiz')
    simoptions.n_semiz=0;
end
N_semiz=prod(simoptions.n_semiz);
% _tplus1 of a ParamPath parameter is only allowed in the discount factor, so only Step1 needs it, and it travels in
% transpathoptions (set by TransitionPath_InfHorz). Defaulted here, above its read, as not every caller sets it.
if ~isfield(transpathoptions,'tplus1paramNames')
    transpathoptions.tplus1paramNames={};
end
% transpathoptions.tplus1paramNamesGE (internal, set by TransitionPath_InfHorz), defaulted here too as the final eqm below
% reads it before the forward iteration does
if ~isfield(transpathoptions,'tplus1paramNamesGE')
    transpathoptions.tplus1paramNamesGE={};
end

%% The final stationary eqm at the period-T prices (transpathoptions.finaleqm)
% With the user's own inputs (stashed by TransitionPath_InfHorz), by the stationary commands, from scratch (no warm start, so
% that this stays a function of the price path alone). Its value fn is the V_final of the backward pass, in the shape
% TransitionPath_InfHorz otherwise gives V_final; its aggregates are what the _tplus1 of an aggregate reads at T-1, and are
% used by the final eqm's own general eqm conditions after the forward iteration.
if transpathoptions.usefinaleqm==1
    Parameters_final=Parameters;
    for pp=1:length(PricePathNames)
        Parameters_final.(PricePathNames{pp})=gather(PricePathOld(T,PricePathSizeVec(1,pp):PricePathSizeVec(2,pp)));
    end
    for pp=1:length(ParamPathNames)
        Parameters_final.(ParamPathNames{pp})=gather(ParamPath(T,ParamPathSizeVec(1,pp):ParamPathSizeVec(2,pp)));
    end
    % The final eqm is stationary, so a _tminus1 or _tplus1 (in the ReturnFn, discount factor or FnsToEvaluate) is the period-T value itself
    for pp=1:length(tminus1priceNames)
        Parameters_final.([tminus1priceNames{pp},'_tminus1'])=Parameters_final.(tminus1priceNames{pp});
    end
    for pp=1:length(tminus1paramNames)
        Parameters_final.([tminus1paramNames{pp},'_tminus1'])=Parameters_final.(tminus1paramNames{pp});
    end
    for pp=1:length(tplus1priceNames)
        Parameters_final.([tplus1priceNames{pp},'_tplus1'])=Parameters_final.(tplus1priceNames{pp});
    end
    for pp=1:length(transpathoptions.tplus1paramNames)
        Parameters_final.([transpathoptions.tplus1paramNames{pp},'_tplus1'])=Parameters_final.(transpathoptions.tplus1paramNames{pp});
    end
    for pp=1:length(transpathoptions.tplus1paramNamesGE)
        Parameters_final.([transpathoptions.tplus1paramNamesGE{pp},'_tplus1'])=Parameters_final.(transpathoptions.tplus1paramNamesGE{pp});
    end
    [V_final,Policy_final]=ValueFnIter_InfHorz(transpathoptions.finaleqm.Inputs.n_d,transpathoptions.finaleqm.Inputs.n_a,transpathoptions.finaleqm.Inputs.n_z,transpathoptions.finaleqm.Inputs.d_grid,transpathoptions.finaleqm.Inputs.a_grid,transpathoptions.finaleqm.Inputs.z_grid,transpathoptions.finaleqm.Inputs.pi_z,transpathoptions.finaleqm.Inputs.ReturnFn,Parameters_final,transpathoptions.finaleqm.Inputs.DiscountFactorParamNames,[],transpathoptions.finaleqm.vfoptions);
    StationaryDist_final=StationaryDist_InfHorz(Policy_final,transpathoptions.finaleqm.Inputs.n_d,transpathoptions.finaleqm.Inputs.n_a,transpathoptions.finaleqm.Inputs.n_z,transpathoptions.finaleqm.Inputs.pi_z,transpathoptions.finaleqm.simoptions,Parameters_final);
    AggVars_final=EvalFnOnAgentDist_AggVars_InfHorz(StationaryDist_final,Policy_final,transpathoptions.finaleqm.Inputs.FnsToEvaluate,Parameters_final,[],transpathoptions.finaleqm.Inputs.n_d,transpathoptions.finaleqm.Inputs.n_a,transpathoptions.finaleqm.Inputs.n_z,transpathoptions.finaleqm.Inputs.d_grid,transpathoptions.finaleqm.Inputs.a_grid,transpathoptions.finaleqm.Inputs.z_grid,transpathoptions.finaleqm.simoptions);
    clear Policy_final StationaryDist_final
    % V_final into the shape of the transition path (as TransitionPath_InfHorz does with an input V_final; semi-exogenous
    % states are refused with transpathoptions.finaleqm)
    V_final=gpuArray(V_final);
    if N_e==0
        if N_z==0
            V_final=reshape(V_final,[N_a,1]);
        else
            V_final=reshape(V_final,[N_a,N_z]);
        end
    else
        if N_z==0
            V_final=reshape(V_final,[N_a,N_e]);
        else
            V_final=reshape(V_final,[N_a,N_z,N_e]);
        end
    end
end

if transpathoptions.skipStep1ValueFnIter==0
    [~,PolicyIndexesPath,aprimeReferencePath,lsdiag]=TransitionPath_InfHorz_substeps_Step1_ValueFnIter(T,PolicyIndexesPath,aprimeReferencePath,V_final,Parameters,PricePathOld,ParamPath,PricePathSizeVec,ParamPathSizeVec,PricePathNames,ParamPathNames,n_d,n_a,n_z,n_e,N_z,N_e,d_gridvals, a_grid, z_gridvals,e_gridvals,pi_z,pi_e,ReturnFn,DiscountFactorParamNames, ReturnFnParamNames, transpathoptions,vfoptions,tminus1priceNames,tminus1paramNames,tplus1priceNames,transpathoptions.tplus1paramNames);
end

%% Modify PolicyIndexesPath into forms needed for forward iteration
if N_semiz==0
    [PolicyPath_ForAgentDistIter,PolicyProbsPath,PolicyValuesPath]=TransitionPath_InfHorz_substeps_Step2_AdjustPolicy(PolicyIndexesPath,T,Parameters,n_d,n_a,n_z,n_e,l_d,l_aprime,N_a,N_z,N_e,N_probs,d_gridvals,aprime_gridvals,transpathoptions,vfoptions,simoptions);
else
    [Policy_dsemizPath,Policy_aprimePath,PolicyProbsPath,PolicyValuesPath]=TransitionPath_InfHorz_substeps_Step2_AdjustPolicy_SemiExo(PolicyIndexesPath,T,n_d,n_a,N_a,N_z,N_e,d_gridvals,aprime_gridvals,vfoptions,simoptions);
    % AggVars treat (semiz,z,e) as a single exogenous state, semiz fastest
    n_semizze=simoptions.n_semiz;
    if N_z>0
        n_semizze=[n_semizze,n_z];
    end
    if N_e>0
        n_semizze=[n_semizze,n_e];
    end
    semizze_gridvals=simoptions.setup_semiexo.semizze_gridvals;
end

%% Iterate forward over t: iterate agent dist, calculate aggvars (and with updatepert=1, evaluate general eqm)
% transpathoptions.tplus1paramNamesGE (internal, set by TransitionPath_InfHorz): the ParamPath parameters whose _tplus1 the
% FnsToEvaluate, GeneralEqmEqns or intermediateEqns use. The other callers of this command may not set it.
if ~isfield(transpathoptions,'tplus1paramNamesGE')
    transpathoptions.tplus1paramNamesGE={};
end
tplus1paramGEkk=zeros(1,length(transpathoptions.tplus1paramNamesGE)); % where each is in ParamPathNames
for pp=1:length(transpathoptions.tplus1paramNamesGE)
    tplus1paramGEkk(pp)=find(strcmp(ParamPathNames,transpathoptions.tplus1paramNamesGE{pp}));
end
% Call AgentDist the current periods distn and AgentDistnext the next periods distn which we must calculate
% transpathoptions.tplus1AggVarsNames (internal, set by TransitionPath_InfHorz): the aggregates whose _tplus1 the GeneralEqmEqns or
% intermediateEqns use. The other callers of this command may not set it.
if ~isfield(transpathoptions,'tplus1AggVarsNames')
    transpathoptions.tplus1AggVarsNames={};
end
% With updatepert=0 the intermediateEqns and general eqm conditions are evaluated after the loop over t, in a loop of their
% own, from each period's Parameters kept here (so a _tplus1 of an aggregate can be the next period's aggregate)
if transpathoptions.updatepert==0
    ParametersStore=cell(T-1,1);
end
AgentDist=AgentDist_initial;

% Initialise _tminus1 entries in Parameters from initialvalues (used at tt=1)
if use_tminus1price==1
    for pp=1:length(tminus1priceNames)
        Parameters.([tminus1priceNames{pp},'_tminus1'])=transpathoptions.initialvalues.(tminus1priceNames{pp});
    end
end
if use_tminus1params==1
    for pp=1:length(tminus1paramNames)
        Parameters.([tminus1paramNames{pp},'_tminus1'])=transpathoptions.initialvalues.(tminus1paramNames{pp});
    end
end
if use_tminus1AggVars==1
    for pp=1:length(tminus1AggVarsNames)
        Parameters.([tminus1AggVarsNames{pp},'_tminus1'])=transpathoptions.initialvalues.(tminus1AggVarsNames{pp});
    end
end
if use_stockvars==1
    for pp=1:length(stockvarsNames)
        Parameters.([stockvarsNames{pp},'_tminus1'])=transpathoptions.initialvalues.(stockvarsNames{pp});
    end
end

for tt=1:T-1
    %% Setup the Parameters for period tt

    % Get t-1 PricePath, ParamPath and AggVars before we update them
    if tt>1
        if use_tminus1price==1
            for pp=1:length(tminus1priceNames)
                Parameters.([tminus1priceNames{pp},'_tminus1'])=Parameters.(tminus1priceNames{pp});
            end
        end
        if use_tminus1params==1
            for pp=1:length(tminus1paramNames)
                Parameters.([tminus1paramNames{pp},'_tminus1'])=Parameters.(tminus1paramNames{pp});
            end
        end
        if use_tminus1AggVars==1
            for pp=1:length(tminus1AggVarsNames)
                % The AggVars have not yet been updated, so they still contain previous period values
                Parameters.([tminus1AggVarsNames{pp},'_tminus1'])=Parameters.(tminus1AggVarsNames{pp});
            end
        end
        if use_stockvars==1 % Comes from PricePathNew, unlike the _tminus1price, which comes from the PricePathOld
            for pp=1:length(stockvarsNames)
                Parameters.([stockvarsNames{pp},'_tminus1'])=PricePathNew(tt-1,PricePathSizeVec(1,stockvarInPricePathNames(pp)):PricePathSizeVec(2,stockvarInPricePathNames(pp)));
            end
        end
    end

    % Update current PricePath and ParamPath
    for pp=1:length(PricePathNames)
        Parameters.(PricePathNames{pp})=PricePathOld(tt,PricePathSizeVec(1,pp):PricePathSizeVec(2,pp));
    end
    for pp=1:length(ParamPathNames)
        Parameters.(ParamPathNames{pp})=ParamPath(tt,ParamPathSizeVec(1,pp):ParamPathSizeVec(2,pp));
    end

    % Get t+1 PricePath
    if use_tplus1price==1
        for pp=1:length(tplus1priceNames)
            kk=tplus1pricePathkk(pp);
            Parameters.([tplus1priceNames{pp},'_tplus1'])=PricePathOld(tt+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk)); % Make is so that the time t+1 variables can be used
        end
    end
    % Get t+1 ParamPath (only the names the FnsToEvaluate, GeneralEqmEqns and intermediateEqns use)
    for pp=1:length(tplus1paramGEkk)
        kk=tplus1paramGEkk(pp);
        Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(tt+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
    end

    %% Get the current optimal policy, and iterate the agent dist
    if N_semiz==0
        AgentDistnext=TransitionPath_InfHorz_substeps_Step3tt_IterAgentDist(AgentDist,PolicyPath_ForAgentDistIter,PolicyProbsPath,tt,N_a,N_z,N_e,N_probs,pi_z_sparse,pi_e,II1,II2,transpathoptions,simoptions);
    else
        AgentDistnext=TransitionPath_InfHorz_substeps_Step3tt_IterAgentDist_SemiExo(AgentDist,Policy_dsemizPath,Policy_aprimePath,PolicyProbsPath,tt,N_a,N_z,N_e,pi_z_sparse,pi_e,transpathoptions,simoptions);
    end

    %% AggVars
    if N_semiz>0
        % The single-step AggVars with the composite (semiz,z,e) in place of z; the semiz grid is fixed over the path,
        % but z and/or e grids may vary, in which case transpathoptions.semizze_gridvals_T holds the path
        if transpathoptions.zepathtrivial==0
            semizze_gridvals=transpathoptions.semizze_gridvals_T(:,:,tt);
        end
        AggVars=EvalFnOnAgentDist_InfHorz_TPath_SingleStep_AggVars(AgentDist, PolicyValuesPath(:,:,:,tt), FnsToEvaluateCell, Parameters, FnsToEvaluateParamNames, AggVarNames, n_a, n_semizze, a_gridvals, semizze_gridvals, 1);
    elseif N_z==0 && N_e==0
        AggVars=TransitionPath_InfHorz_substeps_Step4tt_AggVars(AgentDist,PolicyValuesPath(:,:,tt),tt,FnsToEvaluateCell,FnsToEvaluateParamNames,AggVarNames,Parameters,n_a,n_z,n_e,N_z,N_e,a_gridvals,ze_gridvals,transpathoptions);
    else
        AggVars=TransitionPath_InfHorz_substeps_Step4tt_AggVars(AgentDist,PolicyValuesPath(:,:,:,tt),tt,FnsToEvaluateCell,FnsToEvaluateParamNames,AggVarNames,Parameters,n_a,n_z,n_e,N_z,N_e,a_gridvals,ze_gridvals,transpathoptions);
    end

    for ff=1:length(AggVarNames) % Note: needed for _tminus1 as well as GeneralEqmEqns
        Parameters.(AggVarNames{ff})=AggVars.(AggVarNames{ff}).Mean;
    end

    if transpathoptions.updatepert==1
        %% Intermediate Eqns
        if transpathoptions.useintermediateEqns==1
            % Note: intermediateEqns just take in things from the Parameters structure, as do GeneralEqmEqns (AggVars get put into structure), hence just use the GeneralEqmConditions_Case1_v3g().
            intEqnnames=fieldnames(transpathoptions.intermediateEqns);
            intermediateEqnsVec=zeros(1,length(intEqnnames));
            % Do the intermediateEqns, in order
            for gg=1:length(intEqnnames)
                intermediateEqnsVec(gg)=GeneralEqmConditions_Case1_v3g(transpathoptions.intermediateEqnsCell{gg}, transpathoptions.intermediateEqnParamNames(gg).Names, Parameters);
                Parameters.(intEqnnames{gg})=intermediateEqnsVec(gg);
            end
        end

        %% General Eqm Eqns
        % Evaluate the general eqm conditions, and based on them create PricePathNew (interpretation depends on transpathoptions)
        [PricePathNew_tt,GEcondnPath_tt]=updatePricePathNew_TPath_tt(Parameters,GeneralEqmEqnsCell,GeneralEqmEqnParamNames,PricePathOld(tt,:),itercounter,transpathoptions);
        PricePathNew(tt,:)=PricePathNew_tt;
        GEcondnPath(tt,:)=GEcondnPath_tt;
    else
        % Keep this period's Parameters (prices, ParamPath, their leads and lags, and the aggregates); the intermediateEqns
        % and general eqm conditions are evaluated from them after the loop over t
        ParametersStore{tt}=Parameters;
    end

    % Sometimes, want to keep the AggVars to plot them
    if transpathoptions.graphaggvarspath==1
        for ii=1:length(AggVarNames)
            AggVarsPath(tt,ii)=AggVars.(AggVarNames{ii}).Mean;
        end
    end

    AgentDist=AgentDistnext;
end

%% Intermediate Eqns and General Eqm Eqns, period by period, from the Parameters kept in the loop over t (updatepert=0)
% Creating PricePathNew from the general eqm conditions happens afterwards, in updatePricePathNew_TPath_T, because the Newton
% options need the conditions from every period before they can produce an update.
if transpathoptions.updatepert==0
    for tt=1:T-1
        Parameters=ParametersStore{tt};
        % _tplus1 of an aggregate: the next period's (at T-1, the final stationary eqm value in transpathoptions.finalvalues)
        for pp=1:length(transpathoptions.tplus1AggVarsNames)
            if tt<T-1
                Parameters.([transpathoptions.tplus1AggVarsNames{pp},'_tplus1'])=ParametersStore{tt+1}.(transpathoptions.tplus1AggVarsNames{pp});
            elseif transpathoptions.usefinaleqm==1 % the aggregate of the final stationary eqm at the current period-T prices
                Parameters.([transpathoptions.tplus1AggVarsNames{pp},'_tplus1'])=AggVars_final.(transpathoptions.tplus1AggVarsNames{pp}).Mean;
            else
                Parameters.([transpathoptions.tplus1AggVarsNames{pp},'_tplus1'])=transpathoptions.finalvalues.(transpathoptions.tplus1AggVarsNames{pp});
            end
        end

        %% Intermediate Eqns
        if transpathoptions.useintermediateEqns==1
            % Note: intermediateEqns just take in things from the Parameters structure, as do GeneralEqmEqns (AggVars get put into structure), hence just use the GeneralEqmConditions_Case1_v3g().
            intEqnnames=fieldnames(transpathoptions.intermediateEqns);
            intermediateEqnsVec=zeros(1,length(intEqnnames));
            % Do the intermediateEqns, in order
            for gg=1:length(intEqnnames)
                intermediateEqnsVec(gg)=GeneralEqmConditions_Case1_v3g(transpathoptions.intermediateEqnsCell{gg}, transpathoptions.intermediateEqnParamNames(gg).Names, Parameters);
                Parameters.(intEqnnames{gg})=intermediateEqnsVec(gg);
            end
        end

        %% General Eqm Eqns
        for gg=1:length(GeneralEqmEqnsCell)
            % Note: _v3 rather than _v3g, so on CPU rather than GPU
            GEcondnPath(tt,gg)=GeneralEqmConditions_Case1_v3(GeneralEqmEqnsCell{gg}, GeneralEqmEqnParamNames(gg).Names, Parameters);
        end
    end
end

%% The general eqm conditions of the final stationary eqm (transpathoptions.finaleqm), as the T-th row of GEcondnPath
% At the period-T prices and ParamPath with the stationary aggregates. The intermediateEqns see the final eqm as stationary
% (every _tminus1 and _tplus1 the period-T value). Then, for the final eqm's own conditions only, name_tminus1 is period
% T-1 of the path (this is what ties the final eqm to the path), and name_tplus1 is the period-T value.
% (TransitionPath_InfHorz refuses updatepert=1 with transpathoptions.finaleqm, so ParametersStore exists.)
if transpathoptions.usefinaleqm==1
    Parameters=Parameters_final;
    for ff=1:length(AggVarNames)
        Parameters.(AggVarNames{ff})=AggVars_final.(AggVarNames{ff}).Mean;
    end
    for pp=1:length(tminus1AggVarsNames)
        Parameters.([tminus1AggVarsNames{pp},'_tminus1'])=Parameters.(tminus1AggVarsNames{pp});
    end
    for pp=1:length(transpathoptions.tplus1AggVarsNames)
        Parameters.([transpathoptions.tplus1AggVarsNames{pp},'_tplus1'])=Parameters.(transpathoptions.tplus1AggVarsNames{pp});
    end
    if transpathoptions.useintermediateEqns==1
        intEqnnames=fieldnames(transpathoptions.intermediateEqns);
        for gg=1:length(intEqnnames)
            Parameters.(intEqnnames{gg})=GeneralEqmConditions_Case1_v3g(transpathoptions.intermediateEqnsCell{gg}, transpathoptions.intermediateEqnParamNames(gg).Names, Parameters);
        end
    end
    for pp=1:length(transpathoptions.finaleqm.tminus1priceNames)
        kk=find(strcmp(PricePathNames,transpathoptions.finaleqm.tminus1priceNames{pp}));
        Parameters.([transpathoptions.finaleqm.tminus1priceNames{pp},'_tminus1'])=gather(PricePathOld(T-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk)));
    end
    for pp=1:length(transpathoptions.finaleqm.tminus1paramNames)
        kk=find(strcmp(ParamPathNames,transpathoptions.finaleqm.tminus1paramNames{pp}));
        Parameters.([transpathoptions.finaleqm.tminus1paramNames{pp},'_tminus1'])=gather(ParamPath(T-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk)));
    end
    for pp=1:length(transpathoptions.finaleqm.tminus1AggVarsNames)
        Parameters.([transpathoptions.finaleqm.tminus1AggVarsNames{pp},'_tminus1'])=ParametersStore{T-1}.(transpathoptions.finaleqm.tminus1AggVarsNames{pp});
    end
    for pp=1:length(transpathoptions.finaleqm.tplus1Names)
        Parameters.([transpathoptions.finaleqm.tplus1Names{pp},'_tplus1'])=Parameters.(transpathoptions.finaleqm.tplus1Names{pp});
    end
    for gg=1:length(transpathoptions.finaleqm.GeneralEqmEqnsCell)
        GEcondnPath(T,gg)=GeneralEqmConditions_Case1_v3(transpathoptions.finaleqm.GeneralEqmEqnsCell{gg}, transpathoptions.finaleqm.GeneralEqmEqnParamNames(gg).Names, Parameters);
    end
end

end
