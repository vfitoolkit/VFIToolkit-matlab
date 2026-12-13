function [GEcondnPath,AggVarsPooledPath,AggVarsFullPath,aprimeReferencePaths,lsdiag]=TransitionPath_FHorz_PType_singlepathiter(PricePathOld, PricePathNames, PricePathSizeVec, PricePathSizeVec_ii, ParamPath, ParamPathNames, ParamPathSizeVec, T, FnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, transpathoptions, PTypeStructure, aprimeReferencePaths, lsstate)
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
%                     (with transpathoptions.finaleqm it is T-by-, its T-th row the final eqm's general eqm conditions)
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
%
% Local search (PTypeStructure.uselocalsearch=1, vfoptions.localsearch, the same for every ptype): each ptype has its own
% reference policy, carried across GE iterations by the PType solvers in aprimeReferencePaths (a structure with a field
% per ptype, [] until a full sweep has built it), and its own window, lsstate.nlocalsearch(ii). lsstate.localsearch=1 is
% a restricted sweep of every ptype, =0 a full one, which with lsstate.localsearchseed=1 (re)builds every reference. Each
% ptype's reference comes back in aprimeReferencePaths, and the edge count of its restricted sweep (what drives the
% ratchet in TransitionPath_Case1_FHorz_PType_shooting) in lsdiag.(ptype name) ([] after a full sweep). Without local
% search, aprimeReferencePaths and lsstate are not read (pass struct()), and lsdiag comes back with every field [].

N_i=PTypeStructure.N_i;
Names_i=PTypeStructure.Names_i;

% transpathoptions.usefinaleqm=1 (internal only, set by TransitionPath_Case1_FHorz_PType when transpathoptions.finaleqm is
% used): the final stationary eqm is evaluated at the period-T prices, ptype by ptype, with the stationary commands and the
% inputs of that ptype (as the stationary commands with permanent types do it, stashed in PTypeStructure.(iistr).finaleqm).
% Each ptype's value fn is its V_final (PTypeStructure.(iistr).V_final is not used), and the aggregates, pooled with the
% ptype weights of period T, are what _tplus1 of an aggregate reads at T-1. The final eqm's general eqm conditions are a
% T-th row of GEcondnPath (in the order of transpathoptions.finaleqm.GeneralEqmEqns, one per price; prices that depend on
% ptype or age are refused with transpathoptions.finaleqm, so the path has the same number of columns).
if ~isfield(transpathoptions,'usefinaleqm')
    transpathoptions.usefinaleqm=0;
end
AggVarsFinalFull=zeros(PTypeStructure.numFnsToEvaluate,N_i,'gpuArray'); % the final eqm's aggregates conditional on ptype (only filled with transpathoptions.finaleqm)

%% Solve each ptype, and keep its aggregate variables
lsdiag=struct(); % one field per ptype, the edge count of its restricted sweep ([] after a full sweep)
AggVarsFullPath=zeros(T-1,PTypeStructure.numFnsToEvaluate,N_i,'gpuArray'); % Does not include period T
for ii=1:N_i
    iistr=Names_i{ii};

    % Some parts of PricePath may depend on ptype: get just the columns of the current ptype
    PricePathOld_ii=PricePathOld(:,PTypeStructure.(iistr).RelevantPricePath);

    %% The final stationary eqm of this ptype at the period-T prices (transpathoptions.finaleqm)
    V_final_ii=PTypeStructure.(iistr).V_final;
    if transpathoptions.usefinaleqm==1
        Parameters_final_ii=PTypeStructure.(iistr).Parameters;
        for kk=1:length(PricePathNames)
            Parameters_final_ii.(PricePathNames{kk})=gather(PricePathOld_ii(T,PricePathSizeVec_ii(1,kk):PricePathSizeVec_ii(2,kk)));
        end
        for kk=1:length(PTypeStructure.(iistr).ParamPathNames)
            Parameters_final_ii.(PTypeStructure.(iistr).ParamPathNames{kk})=gather(PTypeStructure.(iistr).ParamPath(T,PTypeStructure.(iistr).ParamPathSizeVec(1,kk):PTypeStructure.(iistr).ParamPathSizeVec(2,kk)));
        end
        % The final eqm is stationary, so a _tminus1 or _tplus1 (in the ReturnFn, discount factor or FnsToEvaluate) is the period-T value itself
        for pp=1:length(tminus1priceNames)
            Parameters_final_ii.([tminus1priceNames{pp},'_tminus1'])=Parameters_final_ii.(tminus1priceNames{pp});
        end
        for pp=1:length(tminus1paramNames)
            Parameters_final_ii.([tminus1paramNames{pp},'_tminus1'])=Parameters_final_ii.(tminus1paramNames{pp});
        end
        for pp=1:length(tplus1priceNames)
            Parameters_final_ii.([tplus1priceNames{pp},'_tplus1'])=Parameters_final_ii.(tplus1priceNames{pp});
        end
        for pp=1:length(PTypeStructure.(iistr).transpathoptions.tplus1paramNames)
            Parameters_final_ii.([PTypeStructure.(iistr).transpathoptions.tplus1paramNames{pp},'_tplus1'])=Parameters_final_ii.(PTypeStructure.(iistr).transpathoptions.tplus1paramNames{pp});
        end
        for pp=1:length(PTypeStructure.(iistr).transpathoptions.tplus1paramNamesGE)
            Parameters_final_ii.([PTypeStructure.(iistr).transpathoptions.tplus1paramNamesGE{pp},'_tplus1'])=Parameters_final_ii.(PTypeStructure.(iistr).transpathoptions.tplus1paramNamesGE{pp});
        end
        [V_final_ii,Policy_final_ii]=ValueFnIter_Case1_FHorz(PTypeStructure.(iistr).finaleqm.n_d,PTypeStructure.(iistr).finaleqm.n_a,PTypeStructure.(iistr).finaleqm.n_z,PTypeStructure.(iistr).finaleqm.N_j,PTypeStructure.(iistr).finaleqm.d_grid,PTypeStructure.(iistr).finaleqm.a_grid,PTypeStructure.(iistr).finaleqm.z_grid,PTypeStructure.(iistr).finaleqm.pi_z,PTypeStructure.(iistr).finaleqm.ReturnFn,Parameters_final_ii,PTypeStructure.(iistr).finaleqm.DiscountFactorParamNames,[],PTypeStructure.(iistr).finaleqm.vfoptions);
        StationaryDist_final_ii=StationaryDist_FHorz_Case1(PTypeStructure.(iistr).finaleqm.jequaloneDist,PTypeStructure.(iistr).finaleqm.AgeWeightParamNames,Policy_final_ii,PTypeStructure.(iistr).finaleqm.n_d,PTypeStructure.(iistr).finaleqm.n_a,PTypeStructure.(iistr).finaleqm.n_z,PTypeStructure.(iistr).finaleqm.N_j,PTypeStructure.(iistr).finaleqm.pi_z,Parameters_final_ii,PTypeStructure.(iistr).finaleqm.simoptions);
        AggVars_final_ii=EvalFnOnAgentDist_AggVars_FHorz_Case1(StationaryDist_final_ii,Policy_final_ii,PTypeStructure.(iistr).finaleqm.FnsToEvaluate,Parameters_final_ii,[],PTypeStructure.(iistr).finaleqm.n_d,PTypeStructure.(iistr).finaleqm.n_a,PTypeStructure.(iistr).finaleqm.n_z,PTypeStructure.(iistr).finaleqm.N_j,PTypeStructure.(iistr).finaleqm.d_grid,PTypeStructure.(iistr).finaleqm.a_grid,PTypeStructure.(iistr).finaleqm.z_grid,PTypeStructure.(iistr).finaleqm.simoptions);
        % Only the FnsToEvaluate relevant to this ptype (the others stay zero, as on the path)
        for kk=1:PTypeStructure.numFnsToEvaluate
            if PTypeStructure.(iistr).WhichFnsForCurrentPType(kk)>0
                AggVarsFinalFull(kk,ii)=AggVars_final_ii.(FnNames{kk}).Mean;
            end
        end
        clear Policy_final_ii StationaryDist_final_ii AggVars_final_ii Parameters_final_ii
        % V_final into the shape of the transition path (as TransitionPath_Case1_FHorz_PType does with an input V_final;
        % semi-exogenous states are refused with transpathoptions.finaleqm)
        V_final_ii=gpuArray(V_final_ii);
        if PTypeStructure.(iistr).N_e==0
            if PTypeStructure.(iistr).N_z==0
                V_final_ii=reshape(V_final_ii,[PTypeStructure.(iistr).N_a,PTypeStructure.(iistr).N_j]);
            else
                if PTypeStructure.(iistr).transpathoptions.fastOLG==0
                    V_final_ii=reshape(V_final_ii,[PTypeStructure.(iistr).N_a,PTypeStructure.(iistr).N_z,PTypeStructure.(iistr).N_j]);
                else % fastOLG==1
                    V_final_ii=reshape(permute(reshape(V_final_ii,[PTypeStructure.(iistr).N_a,PTypeStructure.(iistr).N_z,PTypeStructure.(iistr).N_j]),[1,3,2]),[PTypeStructure.(iistr).N_a*PTypeStructure.(iistr).N_j,PTypeStructure.(iistr).N_z]);
                end
            end
        else
            if PTypeStructure.(iistr).N_z==0
                if PTypeStructure.(iistr).transpathoptions.fastOLG==0
                    V_final_ii=reshape(V_final_ii,[PTypeStructure.(iistr).N_a,PTypeStructure.(iistr).N_e,PTypeStructure.(iistr).N_j]);
                else % fastOLG==1
                    V_final_ii=reshape(permute(reshape(V_final_ii,[PTypeStructure.(iistr).N_a,PTypeStructure.(iistr).N_e,PTypeStructure.(iistr).N_j]),[1,3,2]),[PTypeStructure.(iistr).N_a*PTypeStructure.(iistr).N_j,PTypeStructure.(iistr).N_e]);
                end
            else
                if PTypeStructure.(iistr).transpathoptions.fastOLG==0
                    V_final_ii=reshape(V_final_ii,[PTypeStructure.(iistr).N_a,PTypeStructure.(iistr).N_z,PTypeStructure.(iistr).N_e,PTypeStructure.(iistr).N_j]);
                else % fastOLG==1
                    V_final_ii=reshape(permute(reshape(V_final_ii,[PTypeStructure.(iistr).N_a,PTypeStructure.(iistr).N_z,PTypeStructure.(iistr).N_e,PTypeStructure.(iistr).N_j]),[1,4,2,3]),[PTypeStructure.(iistr).N_a*PTypeStructure.(iistr).N_j,PTypeStructure.(iistr).N_z,PTypeStructure.(iistr).N_e]);
                end
            end
        end
    end

    % Local search: this ptype's sweep (restricted or full, seeding or not), its window and its reference
    vfoptions_ii=PTypeStructure.(iistr).vfoptions;
    if PTypeStructure.uselocalsearch==1
        vfoptions_ii.localsearch=lsstate.localsearch;
        vfoptions_ii.localsearchseed=lsstate.localsearchseed;
        vfoptions_ii.nlocalsearch=lsstate.nlocalsearch(ii);
        aprimeReferencePath_ii=aprimeReferencePaths.(iistr);
    else
        aprimeReferencePath_ii=[];
    end

    % No general eqm conditions (empty GeneralEqmEqnsCell), and no _tminus1 of the aggregate variables:
    % both need the aggregates of every ptype, so are done below. Likewise CustomModelStats, so with it each
    % ptype keeps its V, Policy and AgentDist of each period (CustomModelStatsStore_ii), and it is called below.
    [~,AggVarsPath_ii,~,~,aprimeReferencePath_ii,lsdiag_ii,CustomModelStatsStore_ii]=TransitionPath_FHorz_singlepathiter(PricePathOld_ii, PricePathNames, PricePathSizeVec_ii, PTypeStructure.(iistr).ParamPath, PTypeStructure.(iistr).ParamPathNames, PTypeStructure.(iistr).ParamPathSizeVec, T, V_final_ii, PTypeStructure.(iistr).AgentDist_initial, PTypeStructure.(iistr).jequalOneDist, ...
        PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).n_a,PTypeStructure.(iistr).n_z,PTypeStructure.(iistr).n_e,PTypeStructure.(iistr).N_j, PTypeStructure.(iistr).N_d,PTypeStructure.(iistr).N_a,PTypeStructure.(iistr).N_semiz,PTypeStructure.(iistr).N_z,PTypeStructure.(iistr).N_e, ...
        PTypeStructure.(iistr).l_d,PTypeStructure.(iistr).l_aprime,PTypeStructure.(iistr).l_a,PTypeStructure.(iistr).l_semiz,PTypeStructure.(iistr).l_z,PTypeStructure.(iistr).l_e, ...
        PTypeStructure.(iistr).d_gridvals, PTypeStructure.(iistr).aprime_gridvals,PTypeStructure.(iistr).a_gridvals,PTypeStructure.(iistr).a_grid,PTypeStructure.(iistr).semiz_gridvals_J,PTypeStructure.(iistr).z_gridvals_J,PTypeStructure.(iistr).e_gridvals_J,PTypeStructure.(iistr).semizze_gridvals_J_fastOLG, ...
        PTypeStructure.(iistr).pi_semiz_J, PTypeStructure.(iistr).pi_z_J,PTypeStructure.(iistr).pi_e_J,PTypeStructure.(iistr).pi_e_J_vf,PTypeStructure.(iistr).pi_semiz_J_sim,PTypeStructure.(iistr).pi_z_J_sim,PTypeStructure.(iistr).pi_e_J_sim, ...
        PTypeStructure.(iistr).ReturnFn, PTypeStructure.(iistr).FnsToEvaluateCell, PTypeStructure.(iistr).AggVarNames, PTypeStructure.(iistr).FnsToEvaluateParamNames, {}, struct('Names',{}), PTypeStructure.(iistr).Parameters, PTypeStructure.(iistr).DiscountFactorParamNames, PTypeStructure.(iistr).AgeWeights_T, PTypeStructure.(iistr).ReturnFnParamNames, ...
        use_tminus1price, use_tminus1params, use_tplus1price, 0, 0, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, {}, [], [], ...
        vfoptions_ii, PTypeStructure.(iistr).simoptions, PTypeStructure.(iistr).transpathoptions, 1, PTypeStructure.(iistr).PolicyIndexesPath, aprimeReferencePath_ii, PTypeStructure.(iistr).N_probs, PTypeStructure.(iistr).II1, PTypeStructure.(iistr).II2, PTypeStructure.(iistr).exceptlastj, PTypeStructure.(iistr).exceptfirstj, PTypeStructure.(iistr).justfirstj);

    % AggVarsPath_ii holds only the FnsToEvaluate relevant to this ptype, in this ptype's order
    for kk=1:PTypeStructure.numFnsToEvaluate
        if PTypeStructure.(iistr).WhichFnsForCurrentPType(kk)>0
            AggVarsFullPath(:,kk,ii)=AggVarsPath_ii(:,PTypeStructure.(iistr).WhichFnsForCurrentPType(kk));
        end
    end
    if transpathoptions.useCustomModelStats==1
        CustomModelStatsStore.(iistr)=CustomModelStatsStore_ii;
    end
    % Local search: this ptype's reference (built by a seed sweep, or the one it was handed) and its edge count
    if PTypeStructure.uselocalsearch==1
        aprimeReferencePaths.(iistr)=aprimeReferencePath_ii;
    end
    lsdiag.(iistr)=lsdiag_ii;
    clear aprimeReferencePath_ii
end

%% Pool the aggregate variables across ptypes
% The ptype weights can change over the path: period t is pooled with PTypeStructure.ptweights_T(:,t).
% A FnsToEvaluate that is only relevant to some ptypes is zero for the others, so this is the
% ptweight-weighted sum over the ptypes it is relevant to (as in EvalFnOnTransPath_AggVars_Case1_FHorz_PType)
AggVarsPooledPath=sum(AggVarsFullPath.*reshape(PTypeStructure.ptweights_T(:,1:T-1)',[T-1,1,N_i]),3);
% The final stationary eqm (transpathoptions.finaleqm) is pooled with the ptype weights of period T, 1-by-numFnsToEvaluate
AggVarsFinalPooled=sum(AggVarsFinalFull.*reshape(PTypeStructure.ptweights_T(:,T),[1,N_i]),2)';


%% Evaluate the general eqm conditions, period by period
% Each eqn is (GEptype?N_i:1)*(GE_by_age?N_j:1) columns, in eqn order, ptype the outer index (everything that depends
% on age has the same N_j for every ptype, TransitionPath_Case1_FHorz_PType checks this)
N_j=PTypeStructure.(Names_i{1}).N_j;
GEcondnPath=zeros(T-1+transpathoptions.usefinaleqm,sum((1+(N_i-1)*(transpathoptions.GEptype==1)).*(1+(N_j-1)*(transpathoptions.GE_by_age==1))),'gpuArray');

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
        elseif transpathoptions.usefinaleqm==1 % the aggregates of the final stationary eqm at the current period-T prices
            Parameters.([FnNames{ff},'_tplus1'])=AggVarsFinalPooled(ff);
            for ii=1:N_i
                Parameters_ii.(Names_i{ii}).([FnNames{ff},'_tplus1'])=AggVarsFinalFull(ff,ii);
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

%% The general eqm conditions of the final stationary eqm (transpathoptions.finaleqm), as the T-th row of GEcondnPath
% At the period-T prices and ParamPath with the aggregates of the final eqm (pooled with the ptype weights of period T, and
% each ptype's as <name>_<ptype name>, as on the path). The intermediateEqns see the final eqm as stationary (every _tminus1
% and _tplus1 the period-T value). Then, for the final eqm's own conditions only, name_tminus1 is period T-1 of the path
% (this is what ties the final eqm to the path), and name_tplus1 is the period-T value. Prices that depend on ptype or age
% are refused with transpathoptions.finaleqm, so every condition is evaluated once, on the pooled Parameters.
if transpathoptions.usefinaleqm==1
    Parameters=PTypeStructure.ParametersRaw;
    for kk=1:length(PricePathNames)
        Parameters.(PricePathNames{kk})=gather(PricePathOld(T,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk)));
    end
    for kk=1:length(ParamPathNames)
        Parameters.(ParamPathNames{kk})=gather(ParamPath(T,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk)));
    end
    for pp=1:length(tminus1priceNames)
        Parameters.([tminus1priceNames{pp},'_tminus1'])=Parameters.(tminus1priceNames{pp});
    end
    for pp=1:length(tminus1paramNames)
        Parameters.([tminus1paramNames{pp},'_tminus1'])=Parameters.(tminus1paramNames{pp});
    end
    for pp=1:length(tplus1priceNames)
        Parameters.([tplus1priceNames{pp},'_tplus1'])=Parameters.(tplus1priceNames{pp});
    end
    for pp=1:length(transpathoptions.tplus1paramNamesGE)
        if any(strcmp(ParamPathNames,transpathoptions.tplus1paramNamesGE{pp}))
            Parameters.([transpathoptions.tplus1paramNamesGE{pp},'_tplus1'])=Parameters.(transpathoptions.tplus1paramNamesGE{pp});
        end
    end
    for ff=1:length(FnNames)
        Parameters.(FnNames{ff})=AggVarsFinalPooled(ff);
        for ii=1:N_i
            Parameters.([FnNames{ff},'_',Names_i{ii}])=AggVarsFinalFull(ff,ii);
        end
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
        ff=find(strcmp(FnNames,transpathoptions.finaleqm.tminus1AggVarsNames{pp}));
        Parameters.([transpathoptions.finaleqm.tminus1AggVarsNames{pp},'_tminus1'])=AggVarsPooledPath(T-1,ff);
    end
    for pp=1:length(transpathoptions.finaleqm.tplus1Names)
        Parameters.([transpathoptions.finaleqm.tplus1Names{pp},'_tplus1'])=Parameters.(transpathoptions.finaleqm.tplus1Names{pp});
    end
    for gg=1:length(transpathoptions.finaleqm.GeneralEqmEqnsCell)
        GEcondnPath(T,gg)=GeneralEqmConditions_Case1_v3(transpathoptions.finaleqm.GeneralEqmEqnsCell{gg}, transpathoptions.finaleqm.GeneralEqmEqnParamNames(gg).Names, Parameters);
    end
end

end
