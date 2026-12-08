function [GEcondnPath,AggVarsPath,PolicyIndexesPath,PricePathNew,aprimeReferencePath,lsdiag,CustomModelStatsStore]=TransitionPath_FHorz_singlepathiter(PricePathOld, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, AgentDist_initial, jequalOneDist, n_d,n_a,n_z,n_e,N_j, N_d,N_a,N_semiz,N_z,N_e, l_d,l_aprime,l_a,l_semiz,l_z,l_e, d_gridvals, aprime_gridvals,a_gridvals,a_grid,semiz_gridvals_J,z_gridvals_J,e_gridvals_J,semizze_gridvals_J_fastOLG, pi_semiz_J, pi_z_J,pi_e_J,pi_e_J_vf,pi_semiz_J_sim,pi_z_J_sim,pi_e_J_sim, ReturnFn, FnsToEvaluateCell, AggVarNames, FnsToEvaluateParamNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, Parameters, DiscountFactorParamNames, AgeWeights_T, ReturnFnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, use_stockvars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, stockvarsNames, stockvarInPricePathNames, vfoptions, simoptions, transpathoptions, itercounter, PolicyIndexesPath, aprimeReferencePath, N_probs, II1, II2, exceptlastj, exceptfirstj, justfirstj)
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
%
% pi_e_J_vf is the form of pi_e_J the SemiExo value fn wants, set up once by the caller (it is only
% used when N_semiz>0).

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
% A general eqm eqn that depends on age (transpathoptions.GE_by_age) is N_j conditions, so occupies N_j consecutive
% columns of GEcondnPath, in eqn order
if ~isfield(transpathoptions,'GE_by_age')
    transpathoptions.GE_by_age=zeros(1,length(GeneralEqmEqnsCell));
end
% transpathoptions.endogenousageweights=1 when the age weights are a price (internal only, set by TransitionPath_Case1_FHorz)
if ~isfield(transpathoptions,'endogenousageweights')
    transpathoptions.endogenousageweights=0;
end
% transpathoptions.useCustomModelStats=1 when there is a transpathoptions.CustomModelStats (internal only, set by TransitionPath_Case1_FHorz)
if ~isfield(transpathoptions,'useCustomModelStats')
    transpathoptions.useCustomModelStats=0;
end
% transpathoptions.CustomModelStatsStore=1 (internal only, set by TransitionPath_Case1_FHorz_PType for each ptype): rather
% than call CustomModelStats, keep each period's V, Policy and AgentDist (and z grids) in the output CustomModelStatsStore,
% a structure array over periods, so that TransitionPath_FHorz_PType_singlepathiter can call it once per period on every ptype
if ~isfield(transpathoptions,'CustomModelStatsStore')
    transpathoptions.CustomModelStatsStore=0;
end
CustomModelStatsStore=repmat(struct('V',[],'Policy',[],'AgentDist',[],'z_gridvals_J',[],'pi_z_J',[]),T-1,1); % stays empty unless transpathoptions.CustomModelStatsStore=1
% transpathoptions.usefinaleqm=1 (internal only, set by TransitionPath_Case1_FHorz when transpathoptions.finaleqm is used):
% the final stationary eqm is evaluated at the period-T prices, giving V_final (the input V_final is not used) and the
% aggregates that _tplus1 of an aggregate reads at T-1, and its general eqm conditions are a T-th row of GEcondnPath (in
% the order of transpathoptions.finaleqm.GeneralEqmEqns; prices are scalars, so they have as many columns as the path's)
if ~isfield(transpathoptions,'usefinaleqm')
    transpathoptions.usefinaleqm=0;
end
GEcondnPath=zeros(T-1+transpathoptions.usefinaleqm,sum(1+(N_j-1)*(transpathoptions.GE_by_age==1)),'gpuArray');

%%
% interpret jequalOneDist input
if transpathoptions.trivialjequalonedist==0
    % the jequalOneDist input is actually jequalOneDist_T
    jequalOneDist_T=jequalOneDist;
    jequalOneDist=jequalOneDist_T(:,1);
end

%% Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
% Skipped when the caller has already solved the value fn path itself and is handing in the finished
% PolicyIndexesPath. Only the triangular Jacobian build does that: it solves the backward pass for
% the periods a perturbed price can reach and reuses the baseline solve for the rest.
lsdiag=[]; % Step1 sets it (both the standard and the SemiExo one); this covers the skip path
VPath=[]; % Step1 fills it when transpathoptions.useCustomModelStats=1, [N_a*N_semiz*N_z*N_e*N_j,T] in the standard (a,semiz,z,e,j) order
if ~isfield(transpathoptions,'skipStep1ValueFnIter')
    transpathoptions.skipStep1ValueFnIter=0;
end
% transpathoptions.tplus1paramNames (internal, set by TransitionPath_Case1_FHorz): the ParamPath parameters whose _tplus1 the
% discount factor uses. The PType and MixHorz transition paths that also reach here may not set it.
if ~isfield(transpathoptions,'tplus1paramNames')
    transpathoptions.tplus1paramNames={};
end
% transpathoptions.tplus1paramNamesGE (internal, set by TransitionPath_Case1_FHorz), defaulted here too as the final eqm
% below reads it before the forward iteration does
if ~isfield(transpathoptions,'tplus1paramNamesGE')
    transpathoptions.tplus1paramNamesGE={};
end

%% The final stationary eqm at the period-T prices (transpathoptions.finaleqm)
% With the user's own inputs (stashed by TransitionPath_Case1_FHorz), by the stationary commands. Its value fn is the V_final
% of the backward pass, in the shape TransitionPath_Case1_FHorz otherwise gives V_final; its aggregates are what the
% _tplus1 of an aggregate reads at T-1, and are used by the final eqm's own general eqm conditions after the forward iteration.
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
    [V_final,Policy_final]=ValueFnIter_Case1_FHorz(transpathoptions.finaleqm.Inputs.n_d,transpathoptions.finaleqm.Inputs.n_a,transpathoptions.finaleqm.Inputs.n_z,N_j,transpathoptions.finaleqm.Inputs.d_grid,transpathoptions.finaleqm.Inputs.a_grid,transpathoptions.finaleqm.Inputs.z_grid,transpathoptions.finaleqm.Inputs.pi_z,transpathoptions.finaleqm.Inputs.ReturnFn,Parameters_final,transpathoptions.finaleqm.Inputs.DiscountFactorParamNames,[],transpathoptions.finaleqm.vfoptions);
    StationaryDist_final=StationaryDist_FHorz_Case1(transpathoptions.finaleqm.Inputs.jequaloneDist,transpathoptions.finaleqm.Inputs.AgeWeightsParamNames,Policy_final,transpathoptions.finaleqm.Inputs.n_d,transpathoptions.finaleqm.Inputs.n_a,transpathoptions.finaleqm.Inputs.n_z,N_j,transpathoptions.finaleqm.Inputs.pi_z,Parameters_final,transpathoptions.finaleqm.simoptions);
    AggVars_final=EvalFnOnAgentDist_AggVars_FHorz_Case1(StationaryDist_final,Policy_final,transpathoptions.finaleqm.Inputs.FnsToEvaluate,Parameters_final,[],transpathoptions.finaleqm.Inputs.n_d,transpathoptions.finaleqm.Inputs.n_a,transpathoptions.finaleqm.Inputs.n_z,N_j,transpathoptions.finaleqm.Inputs.d_grid,transpathoptions.finaleqm.Inputs.a_grid,transpathoptions.finaleqm.Inputs.z_grid,transpathoptions.finaleqm.simoptions);
    clear Policy_final StationaryDist_final
    % V_final into the shape of the transition path (as TransitionPath_Case1_FHorz does with an input V_final; semi-exogenous
    % states are refused with transpathoptions.finaleqm)
    V_final=gpuArray(V_final);
    if N_e==0
        if N_z==0
            V_final=reshape(V_final,[N_a,N_j]);
        else
            if transpathoptions.fastOLG==0
                V_final=reshape(V_final,[N_a,N_z,N_j]);
            else % fastOLG==1
                V_final=reshape(permute(reshape(V_final,[N_a,N_z,N_j]),[1,3,2]),[N_a*N_j,N_z]);
            end
        end
    else
        if N_z==0
            if transpathoptions.fastOLG==0
                V_final=reshape(V_final,[N_a,N_e,N_j]);
            else % fastOLG==1
                V_final=reshape(permute(reshape(V_final,[N_a,N_e,N_j]),[1,3,2]),[N_a*N_j,N_e]);
            end
        else
            if transpathoptions.fastOLG==0
                V_final=reshape(V_final,[N_a,N_z,N_e,N_j]);
            else % fastOLG==1
                V_final=reshape(permute(reshape(V_final,[N_a,N_z,N_e,N_j]),[1,4,2,3]),[N_a*N_j,N_z,N_e]);
            end
        end
    end
end

if transpathoptions.skipStep1ValueFnIter==0
    if N_semiz==0
        [VPath,PolicyIndexesPath,aprimeReferencePath,lsdiag]=TransitionPath_FHorz_substeps_Step1_ValueFnIter(T,PolicyIndexesPath,aprimeReferencePath,V_final,Parameters,PricePathOld,ParamPath,PricePathSizeVec,ParamPathSizeVec,PricePathNames,ParamPathNames,n_d,n_a,n_z,n_e,N_j,N_z,N_e,d_gridvals, a_grid, z_gridvals_J,e_gridvals_J,pi_z_J,pi_e_J,ReturnFn,DiscountFactorParamNames, ReturnFnParamNames, transpathoptions,vfoptions,tminus1priceNames,tminus1paramNames,tplus1priceNames,transpathoptions.tplus1paramNames);
    else
        [VPath,PolicyIndexesPath,aprimeReferencePath,lsdiag]=TransitionPath_FHorz_substeps_Step1_ValueFnIter_SemiExo(T,PolicyIndexesPath,aprimeReferencePath,V_final,Parameters,PricePathOld,ParamPath,PricePathSizeVec,ParamPathSizeVec,PricePathNames,ParamPathNames,simoptions.setup_semiexo.n_d1,simoptions.setup_semiexo.n_d2,n_a,simoptions.n_semiz,n_z,n_e,N_j,N_z,N_e,simoptions.setup_semiexo.d1_gridvals,simoptions.setup_semiexo.d2_gridvals,a_grid,z_gridvals_J,semiz_gridvals_J,e_gridvals_J,pi_z_J,pi_semiz_J,pi_e_J_vf,ReturnFn,DiscountFactorParamNames, ReturnFnParamNames, transpathoptions,vfoptions,tminus1priceNames,tminus1paramNames,tplus1priceNames,transpathoptions.tplus1paramNames);
    end
end

%% Modify PolicyIndexesPath into forms needed for forward iteration
% Done period by period, inside the loop over t below: Step2 is called on one period's slice of PolicyIndexesPath
% (with T=2, so its T-1 periods are just that one), and the whole-path versions of the arrays it makes are never
% built. A single operation on a whole-path array that size was seen to return zeros on the GPU (a 12 GB PolicyPath).
% PolicyIndexesPath is (rows,a,j,[z],[e],t) for fastOLG and (rows,a,[z],[e],j,t) for slowOLG, semiz counting as z.
nPolicyDims=4+(N_z>0 || N_semiz>0)+(N_e>0);
slicePolicy=repmat({':'},1,nPolicyDims-1);
% Step2 is handed the Parameters as they are here, before the loop over t changes them (as when it was called once on
% the whole path). With an experience asset it sets each period's prices and parameters itself, from the PricePath
% and ParamPath rows of that period, and reads that period's z grid.
Parameters_Step2=Parameters;
simoptions_Step2=simoptions;
PricePath_Step2=PricePathOld;
ParamPath_Step2=ParamPath;

%% Iterate forward over t: iterate agent dist, calculate aggvars (and with updatepert=1, evaluate general eqm)
% transpathoptions.tplus1paramNamesGE (internal, set by TransitionPath_Case1_FHorz): the ParamPath parameters whose _tplus1 the
% FnsToEvaluate, GeneralEqmEqns or intermediateEqns use. The other callers of this command may not set it.
if ~isfield(transpathoptions,'tplus1paramNamesGE')
    transpathoptions.tplus1paramNamesGE={};
end
tplus1paramGEkk=zeros(1,length(transpathoptions.tplus1paramNamesGE)); % where each is in ParamPathNames
for pp=1:length(transpathoptions.tplus1paramNamesGE)
    tplus1paramGEkk(pp)=find(strcmp(ParamPathNames,transpathoptions.tplus1paramNamesGE{pp}));
end
% Call AgentDist the current periods distn and AgentDistnext the next periods distn which we must calculate
% transpathoptions.tplus1AggVarsNames (internal, set by TransitionPath_Case1_FHorz): the aggregates whose _tplus1 the GeneralEqmEqns
% or intermediateEqns use. The other callers of this command may not set it.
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
            % Only filled under updatepert=1, which TransitionPath_Case1_FHorz enforces whenever there are stockvars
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
    if transpathoptions.trivialjequalonedist==0
        jequalOneDist=jequalOneDist_T(:,tt+1);  % Note: t+1 as we are about to create the next period AgentDist
    end
    if transpathoptions.endogenousageweights==0
        if simoptions.fastOLG==0 || N_e>0
            AgeWeights=AgeWeights_T(:,:,tt);
        else % simoptions.fastOLG==1
            AgeWeights=AgeWeights_T(:,tt);
        end
    else % The age weights are a price, so build this period's from that price (already put in Parameters above)
        AgeWeights=reshape(Parameters.(transpathoptions.ageweightsname),[N_j,1]); % N_j-by-1
        if simoptions.fastOLG==0
            AgeWeights=AgeWeights'; % 1-by-N_j, multiplies the [N_a*N_z*N_e,N_j] dist (semiz counted in z)
        else % simoptions.fastOLG==1
            AgeWeights=repmat(repelem(AgeWeights,N_a,1),max(N_semiz,1)*max(N_z,1),1); % [N_a*N_j*N_z,1], multiplies the (a,j,z) dist (with e as columns, semiz counted in z)
        end
    end

    % This period's policy, in the forms the agent dist iteration and the AggVars need (see above the loop)
    PolicyIndexes_tt=PolicyIndexesPath(slicePolicy{:},tt);
    if N_semiz==0
        if simoptions.experienceasset>=1 || simoptions.experienceassetz>=1
            PricePath_Step2=PricePathOld(tt,:);
            ParamPath_Step2=ParamPath(tt,:);
            if simoptions.experienceassetz>=1 && transpathoptions.zpathtrivial==0
                simoptions_Step2.setup_experienceasset.z_gridvals_J_T=simoptions.setup_experienceasset.z_gridvals_J_T(:,:,:,tt);
            end
        end
        [PolicyForAgentDistIter_tt,PolicyProbs_tt,PolicyValues_tt]=TransitionPath_FHorz_substeps_Step2_AdjustPolicy(PolicyIndexes_tt,2,Parameters_Step2,PricePath_Step2,PricePathNames,PricePathSizeVec,ParamPath_Step2,ParamPathNames,ParamPathSizeVec,n_d,n_a,n_z,n_e,N_j,l_d,l_aprime,N_a,N_z,N_e,N_probs,d_gridvals,aprime_gridvals,transpathoptions,vfoptions,simoptions_Step2);
        AgentDistnext=TransitionPath_FHorz_substeps_Step3tt_IterAgentDist(AgentDist,PolicyForAgentDistIter_tt,PolicyProbs_tt,tt,N_a,N_z,N_e,N_j,N_probs,pi_z_J,pi_z_J_sim,pi_e_J,pi_e_J_sim,II1,II2,exceptlastj,exceptfirstj,justfirstj,jequalOneDist,transpathoptions,simoptions);
    else
        [Policy_dsemiexo_tt,Policy_aprime_tt,PolicyProbs_tt,PolicyValues_tt]=TransitionPath_FHorz_substeps_Step2_AdjustPolicy_SemiExo(PolicyIndexes_tt,2,n_d,n_a,n_z,n_e,N_j,N_a,N_z,N_e,d_gridvals,aprime_gridvals,transpathoptions,vfoptions,simoptions);
        AgentDistnext=TransitionPath_FHorz_substeps_Step3tt_IterAgentDist_SemiExo(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,PolicyProbs_tt,tt,N_a,N_z,N_e,N_j,N_probs,pi_z_J,pi_z_J_sim,pi_e_J,pi_e_J_sim,pi_semiz_J_sim,jequalOneDist,transpathoptions,simoptions);
    end

    %% AggVars
    % simoptions.fastOLG tells Step4tt how the dist is laid out ((a,j,z) when =1, (a,z,j) when =0), with
    % semiz as part of z either way
    AggVars=TransitionPath_FHorz_substeps_Step4tt_AggVars(AgentDist,AgeWeights,PolicyValues_tt,tt,FnsToEvaluateCell,FnsToEvaluateParamNames,AggVarNames,Parameters,N_j,l_d,l_aprime,l_a,l_semiz,l_z,l_e,N_d,N_a,N_semiz,N_z,N_e,a_gridvals,semizze_gridvals_J_fastOLG,transpathoptions,simoptions.fastOLG);

    for ff=1:length(AggVarNames) % Note: needed for _tminus1 as well as GeneralEqmEqns
        Parameters.(AggVarNames{ff})=AggVars.(AggVarNames{ff}).Mean;
    end

    %% Custom Model Stats
    % As heteroagentoptions.CustomModelStats in stationary general eqm: this period's V, Policy and AgentDist, in the
    % standard shapes [n_a,(n_semiz),(n_z),(n_e),N_j] (Policy with its rows first), AgentDist including the age weights
    % (as StationaryDist does). Every field of the output is put into Parameters, for the intermediateEqns and
    % GeneralEqmEqns (and, if listed in transpathoptions.CustomModelStatsNames, for _tminus1 next period).
    if transpathoptions.useCustomModelStats==1
        N_bothze=max(N_semiz,1)*max(N_z,1)*max(N_e,1); % (semiz,z,e) all together, each is 1 when absent
        n_standard=n_a;
        if N_semiz>0
            n_standard=[n_standard,simoptions.n_semiz];
        end
        if N_z>0
            n_standard=[n_standard,n_z];
        end
        if N_e>0
            n_standard=[n_standard,n_e];
        end
        n_standard=[n_standard,N_j];
        % V: Step1 already stored it in the standard order
        V_tt=reshape(VPath(:,tt),n_standard);
        % Policy: slowOLG is (rows,a,semiz,z,e,j) already, fastOLG is (rows,a,j,semiz,z,e)
        if transpathoptions.fastOLG==0
            Policy_tt=reshape(PolicyIndexes_tt,[size(PolicyIndexes_tt,1),n_standard]);
        else
            Policy_tt=reshape(permute(reshape(PolicyIndexes_tt,[size(PolicyIndexes_tt,1),N_a,N_j,N_bothze]),[1,2,4,3]),[size(PolicyIndexes_tt,1),n_standard]);
        end
        % AgentDist: put the age weights in (AgeWeights is already in the shape of AgentDist), then simoptions.fastOLG=0 is
        % (a,semiz,z,e)-by-j already, and fastOLG=1 is (a,j,semiz,z) with e as columns
        AgentDist_tt=full(AgentDist.*AgeWeights);
        if simoptions.fastOLG==0
            AgentDist_tt=reshape(AgentDist_tt,n_standard);
        else
            AgentDist_tt=reshape(permute(reshape(AgentDist_tt,[N_a,N_j,N_bothze]),[1,3,2]),n_standard);
        end
        % z: as in stationary general eqm, CustomModelStats_usergrids=0 gives this period's internal joint-grid forms
        % [N_z,l_z,N_j] and [N_z,N_z,N_j-1] (set up by TransitionPath_Case1_FHorz), =1 gives exactly what the user input
        if isfield(transpathoptions,'CustomModelStats_usergrids') && transpathoptions.CustomModelStats_usergrids==1
            z_gridvals_J_CMS=transpathoptions.CustomModelStatsInputs.z_grid;
            pi_z_J_CMS=transpathoptions.CustomModelStatsInputs.pi_z;
        elseif isfield(transpathoptions.CustomModelStatsInputs,'z_gridvals_J_T') % z varies over the path
            z_gridvals_J_CMS=transpathoptions.CustomModelStatsInputs.z_gridvals_J_T(:,:,:,tt);
            pi_z_J_CMS=transpathoptions.CustomModelStatsInputs.pi_z_J_T(:,:,:,tt);
        else
            z_gridvals_J_CMS=transpathoptions.CustomModelStatsInputs.z_gridvals_J;
            pi_z_J_CMS=transpathoptions.CustomModelStatsInputs.pi_z_J;
        end
        if transpathoptions.CustomModelStatsStore==0
            CustomStats=transpathoptions.CustomModelStats(V_tt,Policy_tt,AgentDist_tt,Parameters,transpathoptions.CustomModelStatsInputs.FnsToEvaluate,transpathoptions.CustomModelStatsInputs.n_d,transpathoptions.CustomModelStatsInputs.n_a,transpathoptions.CustomModelStatsInputs.n_z,N_j,transpathoptions.CustomModelStatsInputs.d_grid,transpathoptions.CustomModelStatsInputs.a_grid,z_gridvals_J_CMS,pi_z_J_CMS,transpathoptions,transpathoptions.CustomModelStatsInputs.vfoptions,transpathoptions.CustomModelStatsInputs.simoptions);
            customstatnames=fieldnames(CustomStats);
            for pp=1:length(customstatnames)
                Parameters.(customstatnames{pp})=CustomStats.(customstatnames{pp});
            end
        else % keep them, for TransitionPath_FHorz_PType_singlepathiter
            CustomModelStatsStore(tt).V=V_tt;
            CustomModelStatsStore(tt).Policy=Policy_tt;
            CustomModelStatsStore(tt).AgentDist=AgentDist_tt;
            CustomModelStatsStore(tt).z_gridvals_J=z_gridvals_J_CMS;
            CustomModelStatsStore(tt).pi_z_J=pi_z_J_CMS;
        end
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
        % Keep this period's Parameters (prices, ParamPath, their leads and lags, the aggregates and CustomModelStats); the
        % intermediateEqns and general eqm conditions are evaluated from them after the loop over t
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
        gg_c=0;
        for gg=1:length(GeneralEqmEqnsCell)
            if transpathoptions.GE_by_age(gg)==0
                gg_c=gg_c+1;
                % Note: _v3 rather than _v3g, so on CPU rather than GPU
                GEcondnPath(tt,gg_c)=GeneralEqmConditions_Case1_v3(GeneralEqmEqnsCell{gg}, GeneralEqmEqnParamNames(gg).Names, Parameters);
            else
                % Depends on age: every input is passed whole, as a row (so a column age-dependent parameter and a
                % row price cannot silently broadcast to N_j-by-N_j), and the eqn returns N_j conditions
                GEageParamsCell=cell(length(GeneralEqmEqnParamNames(gg).Names),1);
                for pp=1:length(GeneralEqmEqnParamNames(gg).Names)
                    GEageParamsCell{pp}=reshape(gather(Parameters.(GeneralEqmEqnParamNames(gg).Names{pp})),1,[]);
                end
                GEcondnPath(tt,gg_c+1:gg_c+N_j)=reshape(GeneralEqmEqnsCell{gg}(GEageParamsCell{:}),1,N_j);
                gg_c=gg_c+N_j;
            end
        end
    end
end

%% The general eqm conditions of the final stationary eqm (transpathoptions.finaleqm), as the T-th row of GEcondnPath
% At the period-T prices and ParamPath with the stationary aggregates. The intermediateEqns see the final eqm as stationary
% (every _tminus1 and _tplus1 the period-T value). Then, for the final eqm's own conditions only, name_tminus1 is period
% T-1 of the path (this is what ties the final eqm to the path), and name_tplus1 is the period-T value.
% (TransitionPath_Case1_FHorz refuses updatepert=1 with transpathoptions.finaleqm, so ParametersStore exists.)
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
