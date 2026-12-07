function [GEcondnPath,AggVarsPooledPath,AggVarsFullPath]=TransitionPath_FHorz_PType_singlepathiter(PricePathOld, PricePathNames, PricePathSizeVec, PricePathSizeVec_ii, ParamPath, ParamPathNames, ParamPathSizeVec, T, FnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, transpathoptions, PTypeStructure)
% One iteration of the transition path with permanent types, at a given price path: each ptype is
% solved (value fn backwards, agent dist forwards, aggregate variables) by TransitionPath_FHorz_singlepathiter,
% exactly as a model without permanent types, then the aggregate variables are pooled across ptypes
% with the ptweights and the general eqm conditions are evaluated on them, period by period.
% This is a pure function of PricePathOld given the setup, which is what lets Anderson acceleration
% call it repeatedly.
%
% Output sizes:
%   GEcondnPath       is (T-1)-by-nGeneralEqmEqns_acrossptypes (a general eqm condition that depends on
%                     ptype, transpathoptions.GEptype, has N_i consecutive columns, one per ptype, and one that
%                     depends on age, transpathoptions.GE_by_age, N_j, or N_j in each of its N_i blocks if both)
%   AggVarsPooledPath is (T-1)-by-numFnsToEvaluate
%   AggVarsFullPath   is (T-1)-by-numFnsToEvaluate-by-N_i, the aggregate variables conditional on ptype
%                     (zero where a FnsToEvaluate is not relevant to that ptype)
%
% PricePathOld contains every price, with N_i blocks of columns for a price that depends on ptype (each
% 1 column, or N_j for an age-dependent price, PTypeStructure.PricePathWidth_ii). Each ptype gets just its
% own block (RelevantPricePath), so PricePathSizeVec_ii describes what it sees. Each ptype has its own
% ParamPath (PTypeStructure.(iistr).ParamPath, ParamPathNames, ParamPathSizeVec). ParamPath,
% ParamPathNames and ParamPathSizeVec here are only the parameters common to all ptypes, which is what the
% general eqm conditions that do not depend on ptype see.

N_i=PTypeStructure.N_i;
Names_i=PTypeStructure.Names_i;

%% Solve each ptype, and keep its aggregate variables
AggVarsFullPath=zeros(T-1,PTypeStructure.numFnsToEvaluate,N_i,'gpuArray'); % Does not include period T
for ii=1:N_i
    iistr=Names_i{ii};

    % Some parts of PricePath may depend on ptype: get just the columns of the current ptype
    PricePathOld_ii=PricePathOld(:,PTypeStructure.(iistr).RelevantPricePath);

    % No general eqm conditions (empty GeneralEqmEqnsCell), and no _tminus1 of the aggregate variables:
    % both need the aggregates of every ptype, so are done below. Likewise CustomModelStats, so with it each
    % ptype keeps its V, Policy and AgentDist of each period (CustomModelStatsStore_ii), and it is called below.
    [~,AggVarsPath_ii,~,~,~,~,CustomModelStatsStore_ii]=TransitionPath_FHorz_singlepathiter(PricePathOld_ii, PricePathNames, PricePathSizeVec_ii, PTypeStructure.(iistr).ParamPath, PTypeStructure.(iistr).ParamPathNames, PTypeStructure.(iistr).ParamPathSizeVec, T, PTypeStructure.(iistr).V_final, PTypeStructure.(iistr).AgentDist_initial, PTypeStructure.(iistr).jequalOneDist, ...
        PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).n_a,PTypeStructure.(iistr).n_z,PTypeStructure.(iistr).n_e,PTypeStructure.(iistr).N_j, PTypeStructure.(iistr).N_d,PTypeStructure.(iistr).N_a,PTypeStructure.(iistr).N_semiz,PTypeStructure.(iistr).N_z,PTypeStructure.(iistr).N_e, ...
        PTypeStructure.(iistr).l_d,PTypeStructure.(iistr).l_aprime,PTypeStructure.(iistr).l_a,PTypeStructure.(iistr).l_semiz,PTypeStructure.(iistr).l_z,PTypeStructure.(iistr).l_e, ...
        PTypeStructure.(iistr).d_gridvals, PTypeStructure.(iistr).aprime_gridvals,PTypeStructure.(iistr).a_gridvals,PTypeStructure.(iistr).a_grid,PTypeStructure.(iistr).semiz_gridvals_J,PTypeStructure.(iistr).z_gridvals_J,PTypeStructure.(iistr).e_gridvals_J,PTypeStructure.(iistr).semizze_gridvals_J_fastOLG, ...
        PTypeStructure.(iistr).pi_semiz_J, PTypeStructure.(iistr).pi_z_J,PTypeStructure.(iistr).pi_e_J,PTypeStructure.(iistr).pi_e_J_vf,PTypeStructure.(iistr).pi_semiz_J_sim,PTypeStructure.(iistr).pi_z_J_sim,PTypeStructure.(iistr).pi_e_J_sim, ...
        PTypeStructure.(iistr).ReturnFn, PTypeStructure.(iistr).FnsToEvaluateCell, PTypeStructure.(iistr).AggVarNames, PTypeStructure.(iistr).FnsToEvaluateParamNames, {}, struct('Names',{}), PTypeStructure.(iistr).Parameters, PTypeStructure.(iistr).DiscountFactorParamNames, PTypeStructure.(iistr).AgeWeights_T, PTypeStructure.(iistr).ReturnFnParamNames, ...
        use_tminus1price, use_tminus1params, use_tplus1price, 0, 0, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, {}, [], [], ...
        PTypeStructure.(iistr).vfoptions, PTypeStructure.(iistr).simoptions, PTypeStructure.(iistr).transpathoptions, 1, PTypeStructure.(iistr).PolicyIndexesPath, [], PTypeStructure.(iistr).N_probs, PTypeStructure.(iistr).II1, PTypeStructure.(iistr).II2, PTypeStructure.(iistr).exceptlastj, PTypeStructure.(iistr).exceptfirstj, PTypeStructure.(iistr).justfirstj);

    % AggVarsPath_ii holds only the FnsToEvaluate relevant to this ptype, in this ptype's order
    for kk=1:PTypeStructure.numFnsToEvaluate
        if PTypeStructure.(iistr).WhichFnsForCurrentPType(kk)>0
            AggVarsFullPath(:,kk,ii)=AggVarsPath_ii(:,PTypeStructure.(iistr).WhichFnsForCurrentPType(kk));
        end
    end
    if transpathoptions.useCustomModelStats==1
        CustomModelStatsStore.(iistr)=CustomModelStatsStore_ii;
    end
end

%% Pool the aggregate variables across ptypes
% The ptype weights can change over the path: period t is pooled with PTypeStructure.ptweights_T(:,t).
% A FnsToEvaluate that is only relevant to some ptypes is zero for the others, so this is the
% ptweight-weighted sum over the ptypes it is relevant to (as in EvalFnOnTransPath_AggVars_Case1_FHorz_PType)
AggVarsPooledPath=sum(AggVarsFullPath.*reshape(PTypeStructure.ptweights_T(:,1:T-1)',[T-1,1,N_i]),3);


%% Evaluate the general eqm conditions, period by period
% Each eqn is (GEptype?N_i:1)*(GE_by_age?N_j:1) columns, in eqn order, ptype the outer index (everything that depends
% on age has the same N_j for every ptype, TransitionPath_Case1_FHorz_PType checks this)
N_j=PTypeStructure.(Names_i{1}).N_j;
GEcondnPath=zeros(T-1,sum((1+(N_i-1)*(transpathoptions.GEptype==1)).*(1+(N_j-1)*(transpathoptions.GE_by_age==1))),'gpuArray');

% Parameters holds the values common to all ptypes, Parameters_ii.(iistr) those of ptype iistr (for the
% general eqm conditions that are evaluated conditional on ptype, transpathoptions.GEptype)
Parameters=PTypeStructure.ParametersRaw;
Parameters_ii=struct();
for ii=1:N_i
    iistr=Names_i{ii};
    Parameters_ii.(iistr)=PTypeStructure.(iistr).Parameters;
end

% Initialise _tminus1 entries in Parameters (and Parameters_ii) from initialvalues (used at tt=1)
% An initial value can depend on ptype, as a structure or as a vector of length N_i
if use_tminus1price==1
    for pp=1:length(tminus1priceNames)
        temp=transpathoptions.initialvalues.(tminus1priceNames{pp});
        Parameters.([tminus1priceNames{pp},'_tminus1'])=temp;
        for ii=1:N_i
            iistr=Names_i{ii};
            if isstruct(temp)
                Parameters_ii.(iistr).([tminus1priceNames{pp},'_tminus1'])=temp.(iistr);
            elseif length(temp)==N_i
                Parameters_ii.(iistr).([tminus1priceNames{pp},'_tminus1'])=temp(ii);
            else
                Parameters_ii.(iistr).([tminus1priceNames{pp},'_tminus1'])=temp;
            end
        end
    end
end
if use_tminus1params==1
    for pp=1:length(tminus1paramNames)
        temp=transpathoptions.initialvalues.(tminus1paramNames{pp});
        Parameters.([tminus1paramNames{pp},'_tminus1'])=temp;
        for ii=1:N_i
            iistr=Names_i{ii};
            if isstruct(temp)
                Parameters_ii.(iistr).([tminus1paramNames{pp},'_tminus1'])=temp.(iistr);
            elseif length(temp)==N_i
                Parameters_ii.(iistr).([tminus1paramNames{pp},'_tminus1'])=temp(ii);
            else
                Parameters_ii.(iistr).([tminus1paramNames{pp},'_tminus1'])=temp;
            end
        end
    end
end
if use_tminus1AggVars==1
    for pp=1:length(tminus1AggVarsNames)
        temp=transpathoptions.initialvalues.(tminus1AggVarsNames{pp});
        if isstruct(temp) % the initial value of an aggregate variable conditional on ptype
            for ii=1:N_i
                iistr=Names_i{ii};
                Parameters_ii.(iistr).([tminus1AggVarsNames{pp},'_tminus1'])=temp.(iistr);
            end
        else
            Parameters.([tminus1AggVarsNames{pp},'_tminus1'])=temp;
            for ii=1:N_i
                iistr=Names_i{ii};
                if length(temp)==N_i && N_i>1
                    Parameters_ii.(iistr).([tminus1AggVarsNames{pp},'_tminus1'])=temp(ii);
                else
                    Parameters_ii.(iistr).([tminus1AggVarsNames{pp},'_tminus1'])=temp;
                end
            end
        end
    end
end

% transpathoptions.tplus1paramNamesGE (internal, set by TransitionPath_Case1_FHorz_PType): the ParamPath parameters whose
% _tplus1 the GeneralEqmEqns or intermediateEqns use
if ~isfield(transpathoptions,'tplus1paramNamesGE')
    transpathoptions.tplus1paramNamesGE={};
end
% transpathoptions.tplus1AggVarsNames (internal, set by the transition path command): the aggregates whose _tplus1 the
% GeneralEqmEqns or intermediateEqns use
if ~isfield(transpathoptions,'tplus1AggVarsNames')
    transpathoptions.tplus1AggVarsNames={};
end
for tt=1:T-1

    % Get t-1 PricePath, ParamPath and AggVars before we update them
    if tt>1
        if use_tminus1price==1
            for pp=1:length(tminus1priceNames)
                Parameters.([tminus1priceNames{pp},'_tminus1'])=Parameters.(tminus1priceNames{pp});
                for ii=1:N_i
                    iistr=Names_i{ii};
                    Parameters_ii.(iistr).([tminus1priceNames{pp},'_tminus1'])=Parameters_ii.(iistr).(tminus1priceNames{pp});
                end
            end
        end
        if use_tminus1params==1
            for pp=1:length(tminus1paramNames)
                Parameters.([tminus1paramNames{pp},'_tminus1'])=Parameters.(tminus1paramNames{pp});
                for ii=1:N_i
                    iistr=Names_i{ii};
                    Parameters_ii.(iistr).([tminus1paramNames{pp},'_tminus1'])=Parameters_ii.(iistr).(tminus1paramNames{pp});
                end
            end
        end
        if use_tminus1AggVars==1
            for pp=1:length(tminus1AggVarsNames)
                % The AggVars have not yet been updated, so they still contain previous period values
                Parameters.([tminus1AggVarsNames{pp},'_tminus1'])=Parameters.(tminus1AggVarsNames{pp});
                for ii=1:N_i
                    iistr=Names_i{ii};
                    Parameters_ii.(iistr).([tminus1AggVarsNames{pp},'_tminus1'])=Parameters_ii.(iistr).(tminus1AggVarsNames{pp});
                end
            end
        end
    end

    % Update current PricePath and ParamPath
    % Parameters gets the whole of a price that depends on ptype (all N_i blocks of it), Parameters_ii just
    % its own block. Each ptype gets its own ParamPath; Parameters the parameters common to all ptypes.
    for kk=1:length(PricePathNames)
        Parameters.(PricePathNames{kk})=PricePathOld(tt,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
        for ii=1:N_i
            iistr=Names_i{ii};
            if PTypeStructure.PricePath_Idependsonptype(kk)==1
                Parameters_ii.(iistr).(PricePathNames{kk})=PricePathOld(tt,PricePathSizeVec(1,kk)+(ii-1)*PTypeStructure.PricePathWidth_ii(kk):PricePathSizeVec(1,kk)+ii*PTypeStructure.PricePathWidth_ii(kk)-1);
            else
                Parameters_ii.(iistr).(PricePathNames{kk})=Parameters.(PricePathNames{kk});
            end
        end
    end
    for kk=1:length(ParamPathNames)
        Parameters.(ParamPathNames{kk})=ParamPath(tt,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
    end
    for ii=1:N_i
        iistr=Names_i{ii};
        for kk=1:length(PTypeStructure.(iistr).ParamPathNames)
            Parameters_ii.(iistr).(PTypeStructure.(iistr).ParamPathNames{kk})=PTypeStructure.(iistr).ParamPath(tt,PTypeStructure.(iistr).ParamPathSizeVec(1,kk):PTypeStructure.(iistr).ParamPathSizeVec(2,kk));
        end
    end

    % Current AggVars: pooled in Parameters, conditional on ptype in Parameters_ii
    for ff=1:length(FnNames)
        Parameters.(FnNames{ff})=AggVarsPooledPath(tt,ff);
        for ii=1:N_i
            iistr=Names_i{ii};
            Parameters_ii.(iistr).(FnNames{ff})=AggVarsFullPath(tt,ff,ii);
        end
    end
    % Expose per-type AggVars with _name suffix in global Parameters (as the stationary
    % GEptype solver does), so global intermediateEqns / GE eqns can reference LT_L, LT_H, ...
    for ff=1:length(FnNames)
        for ii=1:N_i
            Parameters.([FnNames{ff},'_',Names_i{ii}])=AggVarsFullPath(tt,ff,ii);
        end
    end

    % Get t+1 AggVars (only the names the GeneralEqmEqns and intermediateEqns use): pooled in Parameters, conditional on ptype in
    % Parameters_ii. At T-1 from transpathoptions.finalvalues: a number is the pooled value and every ptype's; a structure gives
    % each ptype's, and the pooled value is then their sum weighted by the ptype weights of period T.
    for pp=1:length(transpathoptions.tplus1AggVarsNames)
        ff=find(strcmp(FnNames,transpathoptions.tplus1AggVarsNames{pp}));
        if tt<T-1
            Parameters.([FnNames{ff},'_tplus1'])=AggVarsPooledPath(tt+1,ff);
            for ii=1:N_i
                Parameters_ii.(Names_i{ii}).([FnNames{ff},'_tplus1'])=AggVarsFullPath(tt+1,ff,ii);
            end
        elseif isstruct(transpathoptions.finalvalues.(FnNames{ff}))
            Parameters.([FnNames{ff},'_tplus1'])=0;
            for ii=1:N_i
                Parameters_ii.(Names_i{ii}).([FnNames{ff},'_tplus1'])=transpathoptions.finalvalues.(FnNames{ff}).(Names_i{ii});
                Parameters.([FnNames{ff},'_tplus1'])=Parameters.([FnNames{ff},'_tplus1'])+PTypeStructure.ptweights_T(ii,T)*transpathoptions.finalvalues.(FnNames{ff}).(Names_i{ii});
            end
        else
            Parameters.([FnNames{ff},'_tplus1'])=transpathoptions.finalvalues.(FnNames{ff});
            for ii=1:N_i
                Parameters_ii.(Names_i{ii}).([FnNames{ff},'_tplus1'])=transpathoptions.finalvalues.(FnNames{ff});
            end
        end
    end

    % Get t+1 PricePath
    if use_tplus1price==1
        for pp=1:length(tplus1priceNames)
            kk=tplus1pricePathkk(pp);
            Parameters.([tplus1priceNames{pp},'_tplus1'])=PricePathOld(tt+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk)); % Make is so that the time t+1 variables can be used
            for ii=1:N_i
                iistr=Names_i{ii};
                if PTypeStructure.PricePath_Idependsonptype(kk)==1
                    Parameters_ii.(iistr).([tplus1priceNames{pp},'_tplus1'])=PricePathOld(tt+1,PricePathSizeVec(1,kk)+(ii-1)*PTypeStructure.PricePathWidth_ii(kk):PricePathSizeVec(1,kk)+ii*PTypeStructure.PricePathWidth_ii(kk)-1);
                else
                    Parameters_ii.(iistr).([tplus1priceNames{pp},'_tplus1'])=Parameters.([tplus1priceNames{pp},'_tplus1']);
                end
            end
        end
    end
    % Get t+1 ParamPath (only the names the GeneralEqmEqns and intermediateEqns use): Parameters the parameters common to
    % all ptypes, Parameters_ii each ptype's own
    for pp=1:length(transpathoptions.tplus1paramNamesGE)
        kk=find(strcmp(ParamPathNames,transpathoptions.tplus1paramNamesGE{pp}));
        if ~isempty(kk)
            Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(tt+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
        end
        for ii=1:N_i
            iistr=Names_i{ii};
            kk=find(strcmp(PTypeStructure.(iistr).ParamPathNames,transpathoptions.tplus1paramNamesGE{pp}));
            if ~isempty(kk)
                Parameters_ii.(iistr).([PTypeStructure.(iistr).ParamPathNames{kk},'_tplus1'])=PTypeStructure.(iistr).ParamPath(tt+1,PTypeStructure.(iistr).ParamPathSizeVec(1,kk):PTypeStructure.(iistr).ParamPathSizeVec(2,kk));
            end
        end
    end

    %% Custom Model Stats
    % As heteroagentoptions.CustomModelStats in stationary general eqm with permanent types: this period's V, Policy and
    % AgentDist, structures with a field per ptype (each kept by that ptype's single path iteration, in the standard
    % shapes, AgentDist including the age weights), and AgentDist.ptweights this period's ptype weights. Every field of
    % the output is put into Parameters and the parameters of every ptype, for the intermediateEqns and GeneralEqmEqns
    % (and, if listed in transpathoptions.CustomModelStatsNames, for _tminus1 next period).
    if transpathoptions.useCustomModelStats==1
        V_CMS=struct();
        Policy_CMS=struct();
        AgentDist_CMS=struct();
        z_gridvals_J_CMS=struct();
        pi_z_J_CMS=struct();
        for ii=1:N_i
            iistr=Names_i{ii};
            V_CMS.(iistr)=CustomModelStatsStore.(iistr)(tt).V;
            Policy_CMS.(iistr)=CustomModelStatsStore.(iistr)(tt).Policy;
            AgentDist_CMS.(iistr)=CustomModelStatsStore.(iistr)(tt).AgentDist;
            z_gridvals_J_CMS.(iistr)=CustomModelStatsStore.(iistr)(tt).z_gridvals_J;
            pi_z_J_CMS.(iistr)=CustomModelStatsStore.(iistr)(tt).pi_z_J;
        end
        AgentDist_CMS.ptweights=PTypeStructure.ptweights_T(:,tt);
        % z: CustomModelStats_usergrids=0 gives this period's internal joint-grid forms of each ptype (as kept by its
        % single path iteration), =1 gives exactly the z_grid and pi_z the user input
        if transpathoptions.CustomModelStats_usergrids==1
            z_gridvals_J_CMS=transpathoptions.CustomModelStatsInputs.z_grid;
            pi_z_J_CMS=transpathoptions.CustomModelStatsInputs.pi_z;
        end
        CustomStats=transpathoptions.CustomModelStats(V_CMS,Policy_CMS,AgentDist_CMS,Parameters,transpathoptions.CustomModelStatsInputs.FnsToEvaluate,transpathoptions.CustomModelStatsInputs.n_d,transpathoptions.CustomModelStatsInputs.n_a,transpathoptions.CustomModelStatsInputs.n_z,transpathoptions.CustomModelStatsInputs.N_j,Names_i,transpathoptions.CustomModelStatsInputs.d_grid,transpathoptions.CustomModelStatsInputs.a_grid,z_gridvals_J_CMS,pi_z_J_CMS,transpathoptions,transpathoptions.CustomModelStatsInputs.vfoptions,transpathoptions.CustomModelStatsInputs.simoptions);
        customstatnames=fieldnames(CustomStats);
        for pp=1:length(customstatnames)
            Parameters.(customstatnames{pp})=CustomStats.(customstatnames{pp});
            for ii=1:N_i
                Parameters_ii.(Names_i{ii}).(customstatnames{pp})=CustomStats.(customstatnames{pp});
            end
        end
    end

    % intermediateEqns: these have not been implemented in a manner that allows them to depend on per-ptype parameters, nor that lets them take different values for each ptype [NOTE: SHOULD be improved to allow this]
    if transpathoptions.useintermediateEqns==1
        intEqnnames=fieldnames(transpathoptions.intermediateEqns);
        for gg=1:length(intEqnnames)
            temp=GeneralEqmConditions_Case1_v3g(transpathoptions.intermediateEqnsCell{gg}, transpathoptions.intermediateEqnParamNames(gg).Names, Parameters);
            Parameters.(intEqnnames{gg})=temp;
            for ii=1:N_i
                Parameters_ii.(Names_i{ii}).(intEqnnames{gg})=temp;
            end
        end
    end

    %% General Eqm Eqns
    % Evaluated once, or once per ptype if the condition depends on ptype (transpathoptions.GEptype). One that depends
    % on age (transpathoptions.GE_by_age) has every input passed whole, as a row (so a column age-dependent parameter
    % and a row price cannot silently broadcast to N_j-by-N_j), and returns N_j conditions.
    gg_c=0;
    for gg=1:length(GeneralEqmEqnsCell)
        if transpathoptions.GEptype(gg)==0
            if transpathoptions.GE_by_age(gg)==0
                gg_c=gg_c+1;
                % Note: _v3 rather than _v3g, so on CPU rather than GPU
                GEcondnPath(tt,gg_c)=GeneralEqmConditions_Case1_v3(GeneralEqmEqnsCell{gg}, GeneralEqmEqnParamNames(gg).Names, Parameters);
            else
                GEageParamsCell=cell(length(GeneralEqmEqnParamNames(gg).Names),1);
                for pp=1:length(GeneralEqmEqnParamNames(gg).Names)
                    GEageParamsCell{pp}=reshape(gather(Parameters.(GeneralEqmEqnParamNames(gg).Names{pp})),1,[]);
                end
                GEcondnPath(tt,gg_c+1:gg_c+N_j)=reshape(GeneralEqmEqnsCell{gg}(GEageParamsCell{:}),1,N_j);
                gg_c=gg_c+N_j;
            end
        else
            for ii=1:N_i
                if transpathoptions.GE_by_age(gg)==0
                    gg_c=gg_c+1;
                    GEcondnPath(tt,gg_c)=GeneralEqmConditions_Case1_v3(GeneralEqmEqnsCell{gg}, GeneralEqmEqnParamNames(gg).Names, Parameters_ii.(Names_i{ii}));
                else
                    GEageParamsCell=cell(length(GeneralEqmEqnParamNames(gg).Names),1);
                    for pp=1:length(GeneralEqmEqnParamNames(gg).Names)
                        GEageParamsCell{pp}=reshape(gather(Parameters_ii.(Names_i{ii}).(GeneralEqmEqnParamNames(gg).Names{pp})),1,[]);
                    end
                    GEcondnPath(tt,gg_c+1:gg_c+N_j)=reshape(GeneralEqmEqnsCell{gg}(GEageParamsCell{:}),1,N_j);
                    gg_c=gg_c+N_j;
                end
            end
        end
    end
end

end
