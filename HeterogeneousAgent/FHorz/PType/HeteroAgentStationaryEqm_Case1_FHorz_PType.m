function varargout=HeteroAgentStationaryEqm_Case1_FHorz_PType(n_d, n_a, n_z, N_j, Names_i, n_p, pi_z, d_grid, a_grid, z_grid,jequaloneDist, ReturnFn, FnsToEvaluate, GeneralEqmEqns, Parameters, DiscountFactorParamNames, AgeWeightParamNames, PTypeDistParamNames, GEPriceParamNames,heteroagentoptions, simoptions, vfoptions)
% Outputs: [p_eqm, GeneralEqmConditions]
% Unless you use n_p and p_grid, in which case [p_eq, p_eqm_index, GeneralEqmConditions]
%
% Allows for different permanent (fixed) types of agent.
% See ValueFnIter_Case1_FHorz_PType for general idea.
%
% Rest of this description describes how those inputs not used for
% ValueFnIter_Case1_FHorz_PType should be set up.
%
% jequaloneDist can either be same for all permanent types, or must be passed as a structure.
% AgeWeightParamNames is either same for all permanent types, or must be passed as a structure.
%
%
%
% How exactly to handle these differences between permanent (fixed) types
% is to some extent left to the user. You can, for example, input
% parameters that differ by permanent type as a vector with different rows f
% for each type, or as a structure with different fields for each type.
%
% Any input that does not depend on the permanent type is just passed in
% exactly the same form as normal.
%
% Names_i can either be a cell containing the 'names' of the different
% permanent types, or if there are no structures used (just parameters that
% depend on permanent type and inputted as vectors or matrices as appropriate)
% then Names_i can just be the number of permanent types (but does not have to be, can still be names).


%% Check 'double fminalgo'
if exist('heteroagentoptions','var')
    if isfield(heteroagentoptions,'fminalgo')
        if length(heteroagentoptions.fminalgo)>1 && (~isfield(heteroagentoptions,'maxiter') || heteroagentoptions.maxiter>0) % maxiter=0 just evaluates the GE condns, so skip the two-stage solve (fminalgo stays a vector, which is harmless as maxiter=0 never reaches the optimizers)
            if isfield(heteroagentoptions,'toleranceGEcondns')
                heteroagentoptions.toleranceGEcondns=heteroagentoptions.toleranceGEcondns.*ones(1,length(heteroagentoptions.fminalgo));
            else
                heteroagentoptions.toleranceGEcondns=10^(-4).*ones(1,length(heteroagentoptions.fminalgo)); % Accuracy of general eqm prices
            end
            if isfield(heteroagentoptions,'toleranceGEprices')
                heteroagentoptions.toleranceGEprices=heteroagentoptions.toleranceGEprices.*ones(1,length(heteroagentoptions.fminalgo));
            else
                heteroagentoptions.toleranceGEprices=10^(-4).*ones(1,length(heteroagentoptions.fminalgo)); % Accuracy of general eqm prices
            end
            temp=heteroagentoptions.fminalgo;
            temp2=heteroagentoptions.toleranceGEcondns;
            temp3=heteroagentoptions.toleranceGEprices;
            heteroagentoptions.fminalgo=heteroagentoptions.fminalgo(1:end-1);
            heteroagentoptions.toleranceGEcondns=heteroagentoptions.toleranceGEcondns(1:end-1);
            heteroagentoptions.toleranceGEprices=heteroagentoptions.toleranceGEprices(1:end-1);
            p_eqm_previous=HeteroAgentStationaryEqm_Case1_FHorz_PType(n_d, n_a, n_z, N_j, Names_i, n_p, pi_z, d_grid, a_grid, z_grid,jequaloneDist, ReturnFn, FnsToEvaluate, GeneralEqmEqns, Parameters, DiscountFactorParamNames, AgeWeightParamNames, PTypeDistParamNames, GEPriceParamNames,heteroagentoptions, simoptions, vfoptions);
            for pp=1:length(GEPriceParamNames)
                Parameters.(GEPriceParamNames{pp})=p_eqm_previous.(GEPriceParamNames{pp});
            end
            heteroagentoptions.fminalgo=temp(end);
            heteroagentoptions.toleranceGEcondns=temp2(end);
            heteroagentoptions.toleranceGEprices=temp3(end);
        end
    end
end


%% Check which options have been used, set all others to defaults
N_p=prod(n_p);
if isempty(n_p)
    N_p=0;
end

if exist('heteroagentoptions','var')==0
    heteroagentoptions.fminalgo=1; % =1 use fminsearch. Main alternatives: =4 is CMA-ES (robust but slow), =5 is shooting (you set update rules), =8 is lsqnonlin() fast but requires Matlab Optimization Toolbox (and often not quite high accuracy of results)
    heteroagentoptions.multiGEcriterion=1; % How to combine multiple GE condns (default is sum-of-squares)
    heteroagentoptions.multiGEweights=ones(1,length(fieldnames(GeneralEqmEqns))); % Weights on GECondns, when being combined
    heteroagentoptions.toleranceGEprices=10^(-4); % Accuracy of general eqm prices
    heteroagentoptions.toleranceGEcondns=10^(-4); % Accuracy of general eqm eqns
    heteroagentoptions.maxiter=1000; % maximum iterations of optimization routine
    heteroagentoptions.GEptype={}; % zeros(1,length(fieldnames(GeneralEqmEqns))); % 1 indicates that this general eqm condition is 'conditional on permanent type' [input should be a cell of names; it gets reformatted internally to be this form]
    heteroagentoptions.GE_by_age={}; % names of general eqm eqns that depend on age (each gives N_j conditions, per ptype if also in GEptype, paired with an N_j-by-1 price, per ptype if also in GEptype) [input is a cell of names; it gets reformatted internally to be a vector of 1s and 0s]
    % heteroagentoptions.GEusenames=0; % =1, can use '_name' for Params and AggVars in the general eqm eqns
    % Constrain parameters
    heteroagentoptions.constrainpositive={}; % names of parameters to constrained to be positive (gets converted to binary-valued vector below)
    heteroagentoptions.constrainpositivemethod='softplus'; % 'log' (uparam=log(cparam)) or 'softplus' (cparam=log(1+exp(uparam))); see ParameterConstraints_TransformParamsToUnconstrained for which suits which parameter
    heteroagentoptions.constrain0to1={}; % names of parameters to be constrained to 0 to 1 (gets converted to binary-valued vector below)
    heteroagentoptions.constrainAtoB={}; % names of parameters to be constrained to interval A to B (gets converted to binary-valued vector below)
    % Verbose settings (feedback)
    heteroagentoptions.verbose=0; % =1, give feedback
    heteroagentoptions.verboseaccuracy1=4; % number of decimal places for GEPrices (among others)
    heteroagentoptions.verboseaccuracy2=6; % number of decimal places for GECondns
    heteroagentoptions.pricehistory=0; % =1, saves the history of the GEPrices during the convergence
    heteroagentoptions.countGEsolves=0; % =1, count GE-condn evaluations (model solves) in the subfn, for benchmarking
    % For internal use only
    % heteroagentoptions.outputGEform=0;
    heteroagentoptions.outputGEstruct=1; % output GE conditions as a structure (=2 will output as a vector)
    heteroagentoptions.outputgather=1; % output GE conditions on CPU [some optimization routines only work on CPU, some can handle GPU]
else
    if ~isfield(heteroagentoptions,'fminalgo')
        heteroagentoptions.fminalgo=1; % use fminsearch
    end
    if ~isfield(heteroagentoptions,'multiGEcriterion')
        heteroagentoptions.multiGEcriterion=1;
    end
    if ~isfield(heteroagentoptions,'multiGEweights')
        heteroagentoptions.multiGEweights=ones(1,length(fieldnames(GeneralEqmEqns)));
    end
    if ~isfield(heteroagentoptions,'toleranceGEprices')
        heteroagentoptions.toleranceGEprices=10^(-4); % Accuracy of general eqm prices
    end
    if ~isfield(heteroagentoptions,'toleranceGEcondns')
        heteroagentoptions.toleranceGEcondns=10^(-4); % Accuracy of general eqm prices
    end
    if ~isfield(heteroagentoptions,'maxiter')
        heteroagentoptions.maxiter=1000; % =0 just evaluate (rather than solves for) GE condns [1000 in every stationary GE command since 2026-10-09; was 200*length(GEPriceParamNames) here]
    end
    if N_p~=0
        if ~isfield(heteroagentoptions,'p_grid')
            error('You have set n_p to a non-zero value, but not declared heteroagentoptions.p_grid')
        end
    end
    if ~isfield(heteroagentoptions,'GEptype')
        heteroagentoptions.GEptype={}; % zeros(1,length(fieldnames(GeneralEqmEqns))); % 1 indicates that this general eqm condition is 'conditional on permanent type' [input should be a cell of names; it gets reformatted internally to be this form]
    end
    if ~isfield(heteroagentoptions,'GE_by_age')
        heteroagentoptions.GE_by_age={}; % names of general eqm eqns that depend on age (each gives N_j conditions, per ptype if also in GEptype, paired with an N_j-by-1 price, per ptype if also in GEptype) [input is a cell of names; it gets reformatted internally to be a vector of 1s and 0s]
    end
    % if ~isfield(heteroagentoptions,'GEusenames')
    %     heteroagentoptions.GEusenames=0; % =1, can use '_name' for Params and AggVars in the general eqm eqns
    % end
    % Constrain parameters
    if ~isfield(heteroagentoptions,'constrainpositive')
        heteroagentoptions.constrainpositive={}; % names of parameters to constrained to be positive (gets converted to binary-valued vector below)
        % Convert constrained positive p into x=log(p) which is unconstrained.
        % Then use p=exp(x) in the model.
    end
    if ~isfield(heteroagentoptions,'constrainpositivemethod')
        heteroagentoptions.constrainpositivemethod='softplus'; % 'log' (uparam=log(cparam)) or 'softplus' (cparam=log(1+exp(uparam))); see ParameterConstraints_TransformParamsToUnconstrained for which suits which parameter
    end
    if ~isfield(heteroagentoptions,'constrain0to1')
        heteroagentoptions.constrain0to1={}; % names of parameters to be constrained to 0 to 1 (gets converted to binary-valued vector below)
        % Handle 0 to 1 constraints by using log-odds function to switch parameter p into unconstrained x, so x=log(p/(1-p))
        % Then use the logistic-sigmoid p=1/(1+exp(-x)) when evaluating model.
    end
    if ~isfield(heteroagentoptions,'constrainAtoB')
        heteroagentoptions.constrainAtoB={}; % names of parameters to be constrained to interval A to B (gets converted to binary-valued vector below)
        % Handle A to B constraints by converting y=(p-A)/(B-A) which is 0 to 1, and then treating as constrained 0 to 1 y (so convert to unconstrained x using log-odds function)
        % Once we have the 0 to 1 y (by converting unconstrained x with the logistic sigmoid function), we convert to p=A+(B-A)*y
    elseif ~isempty(heteroagentoptions.constrainAtoB)
        if ~isfield(heteroagentoptions,'constrainAtoBlimits')
            error('You have used heteroagentoptions.constrainAtoB, but are missing heteroagentoptions.constrainAtoBlimits')
        end
    end
    % Verbose settings (feedback)
    if ~isfield(heteroagentoptions,'verbose')
        heteroagentoptions.verbose=0;
    end
    if ~isfield(heteroagentoptions,'verboseaccuracy1')
        heteroagentoptions.verboseaccuracy1=4; % number of decimal places for GEPrices (among others)
    end
    if ~isfield(heteroagentoptions,'verboseaccuracy2')
        heteroagentoptions.verboseaccuracy2=6; % number of decimal places for GECondns
    end
    if ~isfield(heteroagentoptions,'pricehistory')
        heteroagentoptions.pricehistory=0; % =1, saves the history of the GEPrices during the convergence
    end
    if ~isfield(heteroagentoptions,'countGEsolves')
        heteroagentoptions.countGEsolves=0; % =1, count GE-condn evaluations (model solves) in the subfn, for benchmarking
    end
    % For internal use only
    % heteroagentoptions.outputGEform=0;
    if ~isfield(heteroagentoptions,'outputGEstruct')
        heteroagentoptions.outputGEstruct=1; % output GE conditions as a structure (=2 will output as a vector)
    end
    if ~isfield(heteroagentoptions,'outputgather')
        heteroagentoptions.outputgather=1; % output GE conditions on CPU [some optimization routines only work on CPU, some can handle GPU]
    end
end

if ~isfield(simoptions,'jequaloneDist_usergrids')
    simoptions.jequaloneDist_usergrids=1; % =1: pass jequaloneDist (as a function) the z_grid in the form the user input; =0: pass the internal joint-grid form
end

if ~iscell(PTypeDistParamNames)
    error('PTypeDistParamNames should be a cell, it is not')
end

heteroagentoptions.useCustomModelStats=0;
if isfield(heteroagentoptions,'CustomModelStats')
    heteroagentoptions.useCustomModelStats=1;
    if ~isfield(heteroagentoptions,'CustomModelStats_usergrids')
        heteroagentoptions.CustomModelStats_usergrids=0; % =0: pass internal grids (struct with one field per ptype); =1: pass exactly the z_grid & pi_z the user input
    end
    % Stash some of the inputs so they can be passed to CustomModelStats later (only things we otherwise override).
    % So that user gets exactly what they input, not any internally reworked things
    heteroagentoptions.CustomModelStatsInputs.FnsToEvaluate=FnsToEvaluate;
    heteroagentoptions.CustomModelStatsInputs.n_d=n_d;
    heteroagentoptions.CustomModelStatsInputs.n_a=n_a;
    heteroagentoptions.CustomModelStatsInputs.n_z=n_z;
    heteroagentoptions.CustomModelStatsInputs.N_j=N_j;
    heteroagentoptions.CustomModelStatsInputs.d_grid=d_grid;
    heteroagentoptions.CustomModelStatsInputs.a_grid=a_grid;
    if heteroagentoptions.CustomModelStats_usergrids==1
        heteroagentoptions.CustomModelStatsInputs.z_grid=z_grid;
        heteroagentoptions.CustomModelStatsInputs.pi_z=pi_z;
    end
    heteroagentoptions.CustomModelStatsInputs.vfoptions=vfoptions;
    heteroagentoptions.CustomModelStatsInputs.simoptions=simoptions;
end

if heteroagentoptions.fminalgo==0
    heteroagentoptions.outputGEform=1;
elseif heteroagentoptions.fminalgo==5
    heteroagentoptions.outputGEform=1; % Need to output GE condns as a vector when using fminalgo=5
    heteroagentoptions.outputgather=0; % leave GE condns vector on GPU
elseif heteroagentoptions.fminalgo==7
    heteroagentoptions.outputGEform=1; % Need to output GE condns as a vector when using fminalgo=7
elseif heteroagentoptions.fminalgo==9
    heteroagentoptions.outputGEform=1; % Anderson Acceleration needs GE condns as a vector
else
    heteroagentoptions.outputGEform=0;
end

temp=size(heteroagentoptions.multiGEweights);
if temp(2)==1 % probably column vector
    heteroagentoptions.multiGEweights=heteroagentoptions.multiGEweights'; % make row vector
end
if length(heteroagentoptions.multiGEweights)~=length(fieldnames(GeneralEqmEqns))
    error('length(heteroagentoptions.multiGEweights)~=length(fieldnames(GeneralEqmEqns)) (the length of the GE weights is not equal to the number of general eqm equations')
end

AggVarNames=fieldnames(FnsToEvaluate);
if heteroagentoptions.countGEsolves==1
    StationaryGeneralEqm_subcode_GEsolvecounter('reset'); % set up the iteration counter and initialize value
end

nGEprices=length(GEPriceParamNames);

PTypeStructure.numFnsToEvaluate=length(fieldnames(FnsToEvaluate)); % Total number of functions to evaluate

%%
if iscell(Names_i)
    N_i=length(Names_i);
else
    N_i=Names_i;
    Names_i={'ptype001'};
    for ii=2:N_i
        if ii<10
            Names_i{ii}=['ptype00',num2str(ii)];
        elseif ii<100
            Names_i{ii}=['ptype0',num2str(ii)];
        elseif ii<1000
            Names_i{ii}=['ptype',num2str(ii)];
        end
    end
end

%%
heteroagentoptions.verboseaccuracy1ptype=['	%s: ',repmat([' %8.',num2str(heteroagentoptions.verboseaccuracy1),'f '],1,N_i),' \n']; % set up a string for printing things that are conditional on ptype
heteroagentoptions.verboseaccuracy2ptype=['	%s: ',repmat([' %8.',num2str(heteroagentoptions.verboseaccuracy2),'f '],1,N_i),' \n']; % set up a string for printing things that are conditional on ptype
heteroagentoptions.verboseaccuracy1=['	%s: %8.',num2str(heteroagentoptions.verboseaccuracy1),'f \n']; % set up a string
heteroagentoptions.verboseaccuracy2=['	%s: %8.',num2str(heteroagentoptions.verboseaccuracy2),'f \n']; % set up a string


%% Reformat heteroagentoptions.GEptype from cell of names into vector of 1s and 0s
if isempty(heteroagentoptions.GEptype)
    heteroagentoptions.GEptype=zeros(1,length(fieldnames(GeneralEqmEqns))); % 1 indicates that this general eqm condition is 'conditional on permanent type'
else
    temp=heteroagentoptions.GEptype;
    heteroagentoptions.GEptype=zeros(1,length(fieldnames(GeneralEqmEqns))); % 1 indicates that this general eqm condition is 'conditional on permanent type'
    GEeqnNames=fieldnames(GeneralEqmEqns);
    for gg1=1:length(temp)
        for gg2=1:length(GEeqnNames)
            if strcmp(temp{gg1},GEeqnNames{gg2})
                heteroagentoptions.GEptype(gg2)=1;
            end
        end
    end
end
if any(heteroagentoptions.GEptype==1)
    % heteroagentoptions.GEusenames=1; % Use the '_name' as part of handling this (keeps internal code simpler)
    % Adjust the size of weights for the dependence on ptype
    temp=heteroagentoptions.multiGEweights;
    heteroagentoptions.multiGEweights=zeros(1,sum(heteroagentoptions.GEptype==0)+N_i*sum(heteroagentoptions.GEptype==1));
    gg_c=0;
    for gg=1:length(fieldnames(GeneralEqmEqns))
        if heteroagentoptions.GEptype(gg)==0
            gg_c=gg_c+1;
            heteroagentoptions.multiGEweights(gg_c)=temp(gg);
        elseif heteroagentoptions.GEptype(gg)==1
            for ii=1:N_i
                gg_c=gg_c+1;
                heteroagentoptions.multiGEweights(gg_c)=temp(gg);
            end
        end
    end
    if ~isfield(heteroagentoptions,'GEptype_vectoroutput')
        heteroagentoptions.GEptype_vectoroutput=0;
    end
else
    heteroagentoptions.GEptype_vectoroutput=0;
end

%% General eqm eqns that depend on age (heteroagentoptions.GE_by_age)
% A GE_by_age eqn is evaluated with every input passed whole (scalar, or a 1-by-N_j row) and returns N_j conditions, one
% for each element of its N_j-by-1 price. If it is also in GEptype it is evaluated once per ptype (with the '_name'
% inputs, as GEptype eqns are) and its price is N_j-by-1 for each ptype. So each eqn is (GEptype?N_i:1)*(GE_by_age?N_j:1)
% conditions, in eqn order, with ptype as the outer index, and the prices are stacked in the same way.
% Reformat heteroagentoptions.GE_by_age from cell of names into vector of 1s and 0s
temp=heteroagentoptions.GE_by_age;
GEeqnNames=fieldnames(GeneralEqmEqns);
heteroagentoptions.GE_by_age=zeros(1,length(GEeqnNames));
for gg2=1:length(temp)
    if ~any(strcmp(GEeqnNames,temp{gg2}))
        error('heteroagentoptions.GE_by_age contains %s, which is not one of the GeneralEqmEqns',temp{gg2})
    end
    heteroagentoptions.GE_by_age(strcmp(GEeqnNames,temp{gg2}))=1;
end
% N_j, which everything that depends on age needs to be the same for every ptype (checked below, once it is known whether anything does)
if isstruct(N_j)
    temp=struct2cell(N_j);
    N_j_common=temp{1};
    N_jsdiffer=0;
    for ii=2:length(temp)
        if temp{ii}~=N_j_common
            N_jsdiffer=1;
        end
    end
else
    N_j_common=N_j;
    N_jsdiffer=0;
end
if N_jsdiffer==1 && any(heteroagentoptions.GE_by_age==1) % refuse here, before the setup of each ptype (a price that is N_j-by-1 is checked below, once the prices are read)
    error('General eqm eqns or prices that depend on age (heteroagentoptions.GE_by_age, or a general eqm price that is N_j-by-1) require every permanent type to have the same N_j')
end
if any(heteroagentoptions.GE_by_age==1)
    % An eqn that depends on age gives N_j conditions (in each of its N_i blocks if it is also in GEptype), each gets the weight of the eqn
    heteroagentoptions.multiGEweights=repelem(heteroagentoptions.multiGEweights,1+(N_j_common-1)*repelem(heteroagentoptions.GE_by_age,1+(N_i-1)*heteroagentoptions.GEptype));
end

%% If using _names, set up the parameters for this
% Note: I do this before PTypeStructure, which is maybe not the cleanest, but works fine.
paramnames=fieldnames(Parameters);
paramnamesptype={};
paramthatdependsonptype=zeros(1,length(paramnames));
N_i=length(Names_i);
for pp=1:length(paramnames)
    try
        if isstruct(Parameters.(paramnames{pp})) % parameter depends on ptype as a structure
            for ii=1:N_i
                Parameters.([paramnames{pp},'_',Names_i{ii}])=Parameters.(paramnames{pp}).(Names_i{ii});
            end
            paramthatdependsonptype(pp)=1;
            paramnamesptype{sum(paramthatdependsonptype)}=paramnames{pp};
        elseif any(size(Parameters.(paramnames{pp}))==N_i) % parameter depends on ptype as a vector
            temp=Parameters.(paramnames{pp});
            for ii=1:N_i
                Parameters.([paramnames{pp},'_',Names_i{ii}])=temp(ii);
            end
            paramthatdependsonptype(pp)=1;
            paramnamesptype{sum(paramthatdependsonptype)}=paramnames{pp};
        end
        % if not dependent on ptype, nothing to do
    catch ME
        % In OLGModels13.m, married couples have kappa_j1 and kappa_j2
        % parameters, but no kappa_j parameter. kappa_j leads to male and
        % female vectors, but no married vectors, so nothing to do.
    end
end


%%
% PTypeStructure contains everything for the different permanent types.
% There are two fields, PTypeStructure.Names_i, and PTypeStructure.N_i.
% Then everything else is stored in, eg., PTypeStructure.ptype004, for the
% 4th permanent type.
%
% Code implicitly assumes that simoptions.agedependentgrids contains the same as
% vfoptions.agedependentgrids. Seems likely that you would always want this
% to be the case anyway.

% PTypeStructure.Names_i never really gets used. Just makes things easier
% to read when you are looking at PTypeStructure (which only ever exists
% internally to the VFI Toolkit)
PTypeStructure.Names_i=Names_i;
PTypeStructure.N_i=N_i;

% If jequaloneDist is not a structure, then we deal with it here (as it may be dependent on PType, and we will turn it into a structure if it is)
if ~isstruct(jequaloneDist)
    if ~exist("simoptions","var")
        error('You must input simoptions to HeteroAgentStationaryEqm_Case1_FHorz_PType when using jequaloneDist as a structure')
    end
    [jequaloneDist,Parameters]=jequaloneDist_PType(jequaloneDist,Parameters,simoptions,n_a,n_z,PTypeStructure.N_i,PTypeStructure.Names_i,PTypeDistParamNames);
end

%%
usergridsExogShockFn=0; % =1 if some ptype uses ExogShockFn
for ii=1:PTypeStructure.N_i

    iistr=PTypeStructure.Names_i{ii};
    PTypeStructure.iistr{ii}=iistr;

    % vfoptions must be input, check if it depends on ptype
    PTypeStructure.(iistr).vfoptions=PType_Options(vfoptions,iistr); % some vfoptions will differ by permanent type, will clean these up as we go before they are passed
    % simoptions must be input, check if it depends on ptype
    PTypeStructure.(iistr).simoptions=PType_Options(simoptions,iistr); % some simoptions will differ by permanent type, will clean these up as we go before they are passed

    PTypeStructure.(iistr).simoptions.outputasstructure=0; % Used by AggVars (in heteroagent subfn)

    % Note: the grid interpolation layer must be set in both vfoptions and simoptions; if it is only set in
    % vfoptions then Policy has an extra row that the agent dist would silently ignore (giving a wrong answer)
    if isfield(PTypeStructure.(iistr).vfoptions,'gridinterplayer') && PTypeStructure.(iistr).vfoptions.gridinterplayer==1
        if ~isfield(PTypeStructure.(iistr).simoptions,'gridinterplayer')
            error(['When setting vfoptions.gridinterplayer you must also set simoptions.gridinterplayer, permanent type: ',iistr])
        end
    end

    if heteroagentoptions.verbose==1
        fprintf('Setting up, Permanent type: %i of %i \n',ii, PTypeStructure.N_i)
    end

    %% Go through everything which might be dependent on fixed type (PType)
    [PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).n_a,PTypeStructure.(iistr).d_grid,PTypeStructure.(iistr).a_grid]=PType_setup_da(iistr,n_d,n_a,d_grid,a_grid);
    if PTypeStructure.(iistr).n_d(1)==0
        PTypeStructure.(iistr).l_d=0;
    else
        PTypeStructure.(iistr).l_d=length(PTypeStructure.(iistr).n_d);
    end
    PTypeStructure.(iistr).l_a=length(PTypeStructure.(iistr).n_a);

    if isstruct(N_j)
        PTypeStructure.(iistr).N_j=N_j.(iistr);
    else
        PTypeStructure.(iistr).N_j=N_j;
    end

    % Exogenous shocks
    [PTypeStructure.(iistr).n_z,PTypeStructure.(iistr).z_grid,PTypeStructure.(iistr).pi_z,PTypeStructure.(iistr).vfoptions]=PType_setup_ExogShocks(ii,iistr,N_i,n_z,z_grid,pi_z,PTypeStructure.(iistr).vfoptions,3);
    PTypeStructure.(iistr).N_z=prod(PTypeStructure.(iistr).n_z);
    if PTypeStructure.(iistr).N_z==0
        PTypeStructure.(iistr).l_z=0;
    else
        PTypeStructure.(iistr).l_z=length(PTypeStructure.(iistr).n_z);
    end
    if prod(PTypeStructure.(iistr).simoptions.n_e)==0
        PTypeStructure.(iistr).l_e=0;
    else
        PTypeStructure.(iistr).l_e=length(PTypeStructure.(iistr).simoptions.n_e);
    end

    % ReturnFn and DiscountFactor
    [PTypeStructure.(iistr).ReturnFn, PTypeStructure.(iistr).DiscountFactorParamNames]=PType_setup_ReturnFnDiscountFactor(iistr,ReturnFn,DiscountFactorParamNames);

    % Parameters
    PTypeStructure.(iistr).Parameters=PType_setup_Parameters(ii,iistr,N_i,Parameters,3);
    
    % And set up the ReturnFnParamNames
    PTypeStructure.(iistr).ReturnFnParamNames=ReturnFnParamNamesFn(PTypeStructure.(iistr).ReturnFn,PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).n_a,PTypeStructure.(iistr).n_z,PTypeStructure.(iistr).N_j,PTypeStructure.(iistr).vfoptions,PTypeStructure.(iistr).Parameters);
    
    %% Set up exogenous shock grids now (so they can then just be reused every time)

    % Check if using ExogShockFn or EiidShockFn, and if so, do these use a parameter that is being determined in general eqm
    heteroagentoptions.gridsinGE(ii)=0;
    if isfield(PTypeStructure.(iistr).vfoptions,'ExogShockFn')
        tempExogShockFnParamNames=getAnonymousFnInputNames(PTypeStructure.(iistr).vfoptions.ExogShockFn);
        % can just leave action space in here as we only use it to see if GEPriceParamNames is part of it
        if ~isempty(intersect(tempExogShockFnParamNames,GEPriceParamNames))
            heteroagentoptions.gridsinGE(ii)=1;
        end
    end
    if isfield(PTypeStructure.(iistr).vfoptions,'EiidShockFn')
        tempEiidShockFnParamNames=getAnonymousFnInputNames(PTypeStructure.(iistr).vfoptions.EiidShockFn);
        % can just leave action space in here as we only use it to see if GEPriceParamNames is part of it
        if ~isempty(intersect(tempEiidShockFnParamNames,GEPriceParamNames))
            heteroagentoptions.gridsinGE(ii)=1;
        end
    end

    % Switch over to joint-grids
    % If z (and e) are not determined in GE, then compute z_gridvals_J and pi_z_J now (and e_gridvals_J and pi_e_J)
    if heteroagentoptions.gridsinGE(ii)==0
        % The user's own grids are needed if jequaloneDist as a function is given them, or if CustomModelStats is
        KeepOriginalGrid=(simoptions.jequaloneDist_usergrids==1 || (heteroagentoptions.useCustomModelStats==1 && heteroagentoptions.CustomModelStats_usergrids==1));
        [PTypeStructure.(iistr).z_gridvals_J, PTypeStructure.(iistr).pi_z_J, PTypeStructure.(iistr).vfoptions]=ExogShockSetup_FHorz(PTypeStructure.(iistr).n_z,PTypeStructure.(iistr).z_grid,PTypeStructure.(iistr).pi_z,PTypeStructure.(iistr).N_j,PTypeStructure.(iistr).Parameters,PTypeStructure.(iistr).vfoptions,3,KeepOriginalGrid);
        % Note: these are actually z_gridvals_J and pi_z_J
        if isfield(PTypeStructure.(iistr).simoptions,'z_grid')
            % alreadygridvals=1 is set further below, so any downstream code that
            % reads simoptions.z_grid (e.g. StationaryDist_FHorz_Case1 routing to
            % StationaryDist_FHorz_ExpAssetz) expects the joint-grid form. Mirror
            % z_gridvals_J into simoptions.z_grid here so that path works.
            PTypeStructure.(iistr).simoptions.z_grid=PTypeStructure.(iistr).z_gridvals_J;
        end
        PTypeStructure.(iistr).simoptions.e_gridvals_J=PTypeStructure.(iistr).vfoptions.e_gridvals_J; % Note, will be [] if no e
        PTypeStructure.(iistr).simoptions.pi_e_J=PTypeStructure.(iistr).vfoptions.pi_e_J; % Note, will be [] if no e
    else
        % Create placeholders, as these will need to be created in general eqm since they depend on General eqm parameters
        PTypeStructure.(iistr).z_gridvals_J=[];
        PTypeStructure.(iistr).pi_z_J=[];
    end
    PTypeStructure.(iistr)=rmfield(PTypeStructure.(iistr),'z_grid'); % Should not be used, as now have z_gridvals_J
    PTypeStructure.(iistr)=rmfield(PTypeStructure.(iistr),'pi_z'); % Should not be used, as now have pi_z_J
    if isfield(PTypeStructure.(iistr).simoptions,'ExogShockFn') % Note: ExogShockSetup_FHorz(,0) removed ExogShockFn from vfoptions but not from simoptions
        usergridsExogShockFn=1; % CustomModelStats_usergrids then gets every ptype's own grids, as a struct over ptypes (set after this loop)
        PTypeStructure.(iistr).simoptions=rmfield(PTypeStructure.(iistr).simoptions,'ExogShockFn');
    end
    % Regardless of whether they are done here of in _subfn, they will be precomputed by the time we get to the value fn, stationary dist, etc. So
    PTypeStructure.(iistr).vfoptions.alreadygridvals=1;
    PTypeStructure.(iistr).simoptions.alreadygridvals=1;

    % Now do same for semi-exogenous state if that is being used
    heteroagentoptions.gridsinGE_semiexo(ii)=0;
    if prod(PTypeStructure.(iistr).vfoptions.n_semiz)>0
        heteroagentoptions.gridsinGE_semiexo(ii)=0;
        if isfield(PTypeStructure.(iistr).vfoptions,'SemiExoShockFn')
            tempExogShockFnParamNames=getAnonymousFnInputNames(PTypeStructure.(iistr).vfoptions.SemiExoShockFn);
            % can just leave action space in here as we only use it to see if GEPriceParamNames is part of it
            if ~isempty(intersect(tempExogShockFnParamNames,GEPriceParamNames))
                heteroagentoptions.gridsinGE_semiexo(ii)=1;
            end
        end

        % Check if using semi_grid and pi_semiz with last dimension being ptype
        if size(PTypeStructure.(iistr).vfoptions.semiz_grid,ndims(PTypeStructure.(iistr).vfoptions.semiz_grid))==N_i
            otherdims = repmat({':'},1,ndims(PTypeStructure.(iistr).vfoptions.semiz_grid)-1);
            PTypeStructure.(iistr).vfoptions.semiz_grid=PTypeStructure.(iistr).vfoptions.semiz_grid(otherdims{:},ii);
        end
        if isfield(PTypeStructure.(iistr).vfoptions,'pi_semiz')
            if size(PTypeStructure.(iistr).vfoptions.pi_semiz,ndims(PTypeStructure.(iistr).vfoptions.pi_semiz))==N_i
                otherdims = repmat({':'},1,ndims(PTypeStructure.(iistr).vfoptions.pi_semiz)-1);
                PTypeStructure.(iistr).vfoptions.pi_semiz=PTypeStructure.(iistr).vfoptions.pi_semiz(otherdims{:},ii);
            end
        end

        PTypeStructure.(iistr).vfoptions=SemiExogShockSetup_FHorz(PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).N_j,PTypeStructure.(iistr).d_grid,PTypeStructure.(iistr).Parameters,PTypeStructure.(iistr).vfoptions,3);
        PTypeStructure.(iistr).simoptions.semiz_gridvals_J=PTypeStructure.(iistr).vfoptions.semiz_gridvals_J;
        PTypeStructure.(iistr).simoptions.pi_semiz_J=PTypeStructure.(iistr).vfoptions.pi_semiz_J;
        % Regardless of whether they are done here of in _subfn, they will be precomputed by the time we get to the value fn, stationary dist, etc. So
        PTypeStructure.(iistr).vfoptions.alreadygridvals_semiexo=1;
        PTypeStructure.(iistr).simoptions.alreadygridvals_semiexo=1;
    end


    %% jequaloneDist and AgeWeightsParamNames
    if simoptions.jequaloneDist_usergrids==1 && isfield(PTypeStructure.(iistr).vfoptions,'user_z_grid')
        % jequaloneDist as a function is given the user's own grids, and for this ptype they must
        % track the general eqm prices (the per-type setup above rebuilt them)
        PTypeStructure.(iistr).simoptions.user_z_grid=PTypeStructure.(iistr).vfoptions.user_z_grid;
        PTypeStructure.(iistr).simoptions.user_pi_z=PTypeStructure.(iistr).vfoptions.user_pi_z;
    end
    if isstruct(jequaloneDist)
        if isfield(jequaloneDist,PTypeStructure.Names_i{ii})
            % May be a function handle: deliberately not evaluated here. StationaryDist_FHorz_Case1 (called
            % from the subfn) evaluates it every general eqm iteration, with this ptype's own grids and the
            % current prices. Same as the non-PType path.
            PTypeStructure.(iistr).jequaloneDist=jequaloneDist.(iistr);
        else
            error(['You must input jequaloneDist for permanent type ', PTypeStructure.Names_i{ii}, ' \n'])
        end
    else
        PTypeStructure.(iistr).jequaloneDist=jequaloneDist;
    end

    PTypeStructure.(iistr).AgeWeightParamNames=AgeWeightParamNames;
    if isstruct(AgeWeightParamNames)
        if isfield(AgeWeightParamNames,Names_i{ii})
            PTypeStructure.(iistr).AgeWeightParamNames=AgeWeightParamNames.(iistr);
        else
            error(['You must input AgeWeightParamNames for permanent type ', Names_i{ii}, ' \n'])
        end
    end
    
    %% FnsToEvaluate
    % Figure out which functions are actually relevant to the present PType. Only the relevant ones need to be evaluated.
    % The dependence of FnsToEvaluate and FnsToEvaluateFnParamNames are necessarily the same.
    % Allows for FnsToEvaluate as structure.
    l_d_temp=PTypeStructure.(iistr).l_d;
    l_a_temp=PTypeStructure.(iistr).l_a;
    l_z_temp=PTypeStructure.(iistr).l_z+PTypeStructure.(iistr).l_e;
    [FnsToEvaluate_temp,FnsToEvaluateParamNames_temp, WhichFnsForCurrentPType,FnsAndPTypeIndicator_ii]=PType_FnsToEvaluate(FnsToEvaluate,Names_i,ii,l_d_temp,l_a_temp,l_z_temp,0);
    PTypeStructure.(iistr).FnsToEvaluate=FnsToEvaluate_temp;
    PTypeStructure.(iistr).FnsToEvaluateParamNames=FnsToEvaluateParamNames_temp;
    PTypeStructure.(iistr).WhichFnsForCurrentPType=WhichFnsForCurrentPType;
    PTypeStructure.(iistr).FnsAndPTypeIndicator_ii=FnsAndPTypeIndicator_ii;

    %% PType masses
    % PTypeDistParamNames is a cell (checked at the top). Taken straight from PTypeStructure.(iistr).Parameters, which already holds this ptype's value, so no '.(Names_i{ii})'.
    PTypeStructure.(iistr).PTypeWeight=PTypeStructure.(iistr).Parameters.(PTypeDistParamNames{1});
    PTypeStructure.ptweights(ii,1)=PTypeStructure.(iistr).PTypeWeight;
end
% CustomModelStats_usergrids=1 with ExogShockFn: give each ptype's own grids, as the user gave them (a struct over ptypes, as the subfns do
% when the grids depend on GE prices; then the subfns rebuild them every call, so they are not set here)
if heteroagentoptions.useCustomModelStats==1 && heteroagentoptions.CustomModelStats_usergrids==1 && usergridsExogShockFn==1 && ~any(heteroagentoptions.gridsinGE)
    heteroagentoptions.CustomModelStatsInputs.z_grid=struct();
    heteroagentoptions.CustomModelStatsInputs.pi_z=struct();
    for ii=1:PTypeStructure.N_i
        iistr=PTypeStructure.Names_i{ii};
        heteroagentoptions.CustomModelStatsInputs.z_grid.(iistr)=PTypeStructure.(iistr).vfoptions.user_z_grid;
        heteroagentoptions.CustomModelStatsInputs.pi_z.(iistr)=PTypeStructure.(iistr).vfoptions.user_pi_z;
    end
end



%% If using intermediateEqns, switch from structure to cell setup
AggVarNames_mod=AggVarNames; % AggVarNames_mod is used to check which inputs need to depend on ptype for things that are done by ptype

heteroagentoptions.useintermediateEqns=0;
if isfield(heteroagentoptions,'intermediateEqns')
    heteroagentoptions.useintermediateEqns=1;
    intEqnNames=fieldnames(heteroagentoptions.intermediateEqns);
    nIntEqns=length(intEqnNames);

    if isfield(heteroagentoptions,'intermediateEqnsptype')
        temp=heteroagentoptions.intermediateEqnsptype;
        heteroagentoptions.intermediateEqnsptype=zeros(1,nIntEqns); % 1 indicates that this intermediate eqn is 'conditional on permanent type'
        for gg1=1:length(temp)
            for gg2=1:length(intEqnNames)
                if strcmp(temp{gg1},intEqnNames{gg2})
                    heteroagentoptions.intermediateEqnsptype(gg2)=1;
                end
            end
        end
    else
        heteroagentoptions.intermediateEqnsptype=zeros(1,nIntEqns); % 1 indicates that this intermediate eqn is 'conditional on permanent type'
    end

    heteroagentoptions.intermediateEqnsCell=cell(1,nIntEqns);
    gg_c=0;
    for gg=1:nIntEqns
        intEqnnames_gg=intEqnNames{gg};
        temp=getAnonymousFnInputNames(heteroagentoptions.intermediateEqns.(intEqnNames{gg}));
        if heteroagentoptions.intermediateEqnsptype(gg)==1
            AggVarNames_mod{length(AggVarNames_mod)+1}=intEqnNames{gg}; % add to AggVarNames_mod in case used as input later

            for ii=1:N_i
                temp_ii=temp;
                gg_c=gg_c+1;
                for tt=1:length(temp_ii)
                    % Need to check if it is in AggVarNames_mod, in which case use '_name'
                    if any(strcmp(AggVarNames_mod,temp_ii{tt}))
                        for aa=1:length(AggVarNames_mod)
                            if strcmp(AggVarNames_mod{aa},temp_ii{tt})
                                temp_ii{tt}=[temp_ii{tt},'_',Names_i{ii}]; % use the '_name' for the AggVar inputs
                            end
                        end
                    end
                    % Need to check if it a parameter that depends on ptype, in which case use '_name'
                    if any(strcmp(paramnamesptype,temp_ii{tt}))
                        for pp=1:length(paramnamesptype)
                            if strcmp(paramnamesptype{pp},temp_ii{tt})
                                temp_ii{tt}=[temp_ii{tt},'_',Names_i{ii}]; % use the '_name' for the AggVar inputs
                            end
                        end
                    end
                end
                heteroagentoptions.intermediateEqnParamNames(gg_c).Names=temp_ii;
            end
        else
            gg_c=gg_c+1;
            heteroagentoptions.intermediateEqnParamNames(gg_c).Names=temp;

            % check if it is an _name, in which case need to put it into AggVarNames_mod so that it gets handled correctly if it is used as an input later
            checkunderscorename=0;
            for ii=1:N_i
                lname=length(Names_i{ii});
                if length(intEqnnames_gg)>lname+1 % only check if intEqnnames_gg is long enough to be possible
                    if strcmp(intEqnnames_gg(end-lname:end),['_',Names_i{ii}])
                        % E.g., creates Parameters.r.ptype001 from Parameters.r_ptype001
                        checkunderscorename=checkunderscorename+1;
                        intEqnNames_ggmod=intEqnnames_gg(1:end-lname-1);
                    end
                end
            end
            if checkunderscorename==1
                if ~any(strcmp(AggVarNames_mod,intEqnNames_ggmod))
                    AggVarNames_mod{length(AggVarNames_mod)+1}=intEqnNames_ggmod; % add to AggVarNames_mod in case used as input later
                end
            end
        end
        heteroagentoptions.intermediateEqnsCell{gg}=heteroagentoptions.intermediateEqns.(intEqnNames{gg});
    end
    % Now:
    %  heteroagentoptions.intermediateEqns is still the structure
    %  heteroagentoptions.intermediateEqnsCell is cell
    %  heteroagentoptions.intermediateEqnParamNames(gg_c).Names contains the names
    % Note:
    % intermediateEqnParamNames is based on gg_c, so that they can differ when using by-ptype in which case they use '_name'

end



%% GE eqns, switch from structure to cell setup
GEeqnNames=fieldnames(GeneralEqmEqns);
nGeneralEqmEqns=length(GEeqnNames);

GeneralEqmEqnsCell=cell(1,nGeneralEqmEqns);
gg_c=0;
for gg=1:nGeneralEqmEqns
    temp=getAnonymousFnInputNames(GeneralEqmEqns.(GEeqnNames{gg}));
    if heteroagentoptions.GEptype(gg)==1
        for ii=1:N_i
            temp_ii=temp;
            gg_c=gg_c+1;
            for tt=1:length(temp_ii)
                % Need to check if it is in AggVarNames_mod, in which case use '_name'
                if any(strcmp(AggVarNames_mod,temp_ii{tt}))
                    for aa=1:length(AggVarNames_mod)
                        if strcmp(AggVarNames_mod{aa},temp_ii{tt})
                            temp_ii{tt}=[temp_ii{tt},'_',Names_i{ii}]; % use the '_name' for the AggVar inputs
                        end
                    end
                end
                % Need to check if it a parameter that depends on ptype, in which case use '_name'
                if any(strcmp(paramnamesptype,temp_ii{tt}))
                    for pp=1:length(paramnamesptype)
                        if strcmp(paramnamesptype{pp},temp_ii{tt})
                            temp_ii{tt}=[temp_ii{tt},'_',Names_i{ii}]; % use the '_name' for the AggVar inputs
                        end
                    end
                end
            end
            GeneralEqmEqnParamNames(gg_c).Names=temp_ii;
        end
    else
        gg_c=gg_c+1;
        GeneralEqmEqnParamNames(gg_c).Names=temp;
    end
    GeneralEqmEqnsCell{gg}=GeneralEqmEqns.(GEeqnNames{gg});
end
% Now:
%  GeneralEqmEqns is still the structure
%  GeneralEqmEqnsCell is cell
%  GeneralEqmEqnParamNames(gg_c).Names contains the names
% Note:
% GeneralEqmEqnParamNames is based on gg_c, so that they can differ when using by-ptype in which case they use '_name'


%% Permit that some GEPriceParamNames might depend on PType (and/or on age)
% A price depends on ptype when it is a structure (a field per ptype) or a vector of length N_i, and on age when it
% (or each field of it) is N_j-by-1. GEparamsvec0 stacks them, a price that depends on ptype as N_i blocks (in Names_i
% order), each of N_j elements if it also depends on age. GEpriceindexes gives the [start,end] of each price in it.
GEparamsvec0=[]; % column vector
GEpriceindexes=zeros(nGEprices,1);
GEprice_ptype=zeros(nGEprices,1);
GEprice_byage=zeros(nGEprices,1); % 1 if the price (each ptype's block of it) is N_j-by-1
for pp=1:nGEprices
    if isstruct(Parameters.(GEPriceParamNames{pp}))
        for ii=1:PTypeStructure.N_i
            iistr=PTypeStructure.Names_i{ii};
            GEparamsvec0=[GEparamsvec0; reshape(gather(Parameters.(GEPriceParamNames{pp}).(iistr)),[],1)]; % reshape() is making sure it is a column vector
            if ii==1
                width_ii=numel(Parameters.(GEPriceParamNames{pp}).(iistr));
            elseif numel(Parameters.(GEPriceParamNames{pp}).(iistr))~=width_ii
                error('The general eqm price %s is a structure (depends on permanent type), so it must be the same size for every permanent type',GEPriceParamNames{pp})
            end
        end
        GEpriceindexes(pp)=PTypeStructure.N_i*width_ii;
        GEprice_ptype(pp)=1;
        if width_ii==N_j_common && N_j_common>1
            GEprice_byage(pp)=1;
        elseif width_ii~=1
            error('The general eqm price %s is a structure (depends on permanent type), so each of its fields must be a scalar, or N_j-by-1 (depends on age)',GEPriceParamNames{pp})
        end
    else
        GEparamsvec0=[GEparamsvec0;reshape(gather(Parameters.(GEPriceParamNames{pp})),[],1)]; % reshape() is making sure it is a column vector
        GEpriceindexes(pp)=numel(Parameters.(GEPriceParamNames{pp}));
        if numel(Parameters.(GEPriceParamNames{pp}))>1
            if numel(Parameters.(GEPriceParamNames{pp}))==N_j_common && (N_j_common~=N_i || any(heteroagentoptions.GE_by_age==1))
                if N_j_common==N_i
                    error('The general eqm price %s has N_i=N_j elements, so it is not clear if it depends on permanent type or on age: give it as a structure with a field per permanent type if it depends on permanent type (it is then read as depending on age)',GEPriceParamNames{pp})
                end
                GEprice_byage(pp)=1;
            else
                GEprice_ptype(pp)=1;
            end
        end
    end
end
GEpriceindexesB=[0; cumsum(GEpriceindexes)]; % unfortunately I have indexes set up different for GE and Calib, and transforming params follows calib
GEpriceindexes=[[1; 1+cumsum(GEpriceindexes(1:end-1))],cumsum(GEpriceindexes)];

% When anything depends on age, the _GEbyage subfn (and the _GEbyage fminalgo=5 and =9 subcodes) are used
heteroagentoptions.useGEbyage=(any(heteroagentoptions.GE_by_age==1) || any(GEprice_byage==1)); % internal
% A price that depends on ptype is N_i unknowns, so it needs a general eqm eqn that depends on ptype to pin it down
% (heteroagentoptions.GEptype). Without one it reaches the subfn for economy-wide eqns, which treats every price as a scalar.
if any(GEprice_ptype==1) && all(heteroagentoptions.GEptype==0) && heteroagentoptions.useGEbyage==0
    error('A general eqm price depends on permanent type (it is a structure, or has one element per ptype), but none of the general eqm eqns do: name the eqns that depend on ptype in heteroagentoptions.GEptype')
end
if heteroagentoptions.useGEbyage==1
    if N_jsdiffer==1
        error('General eqm eqns or prices that depend on age (heteroagentoptions.GE_by_age, or a general eqm price that is N_j-by-1) require every permanent type to have the same N_j')
    end
    if gpuDeviceCount==0 || (isfield(vfoptions,'parallel') && vfoptions.parallel~=2)
        error('General eqm eqns or prices that depend on age (heteroagentoptions.GE_by_age, or a general eqm price that is N_j-by-1) are only implemented on the GPU (vfoptions.parallel=2)')
    end
    if N_p~=0
        error('Cannot use n_p and p_grid with general eqm eqns or prices that depend on age (heteroagentoptions.GE_by_age, or a general eqm price that is N_j-by-1)')
    end
    % Shooting (and Anderson acceleration of shooting) updates each price from the eqn it is paired with in howtoupdate,
    % so the price must depend on ptype if and only if the eqn does (GEptype), and on age if and only if the eqn does (GE_by_age)
    if heteroagentoptions.fminalgo==5 || heteroagentoptions.fminalgo==9
        if heteroagentoptions.fminalgo==5
            temphowtoupdate=heteroagentoptions.fminalgo5.howtoupdate;
        else
            temphowtoupdate=heteroagentoptions.fminalgo9.howtoupdate;
        end
        for gg2=1:size(temphowtoupdate,1)
            gg=find(strcmp(GEeqnNames,temphowtoupdate{gg2,1}));
            pp=find(strcmp(GEPriceParamNames,temphowtoupdate{gg2,2}));
            if isempty(gg)
                error('howtoupdate row %i: %s is not one of the GeneralEqmEqns',gg2,temphowtoupdate{gg2,1})
            end
            if isempty(pp)
                error('howtoupdate row %i: %s is not one of the GEPriceParamNames',gg2,temphowtoupdate{gg2,2})
            end
            if heteroagentoptions.GE_by_age(gg)~=GEprice_byage(pp)
                error('howtoupdate pairs the general eqm eqn %s with the price %s, but only one of them depends on age (heteroagentoptions.GE_by_age, and a price that is N_j-by-1)',GEeqnNames{gg},GEPriceParamNames{pp})
            end
            if N_i>1 && heteroagentoptions.GEptype(gg)~=GEprice_ptype(pp)
                error('howtoupdate pairs the general eqm eqn %s with the price %s, but only one of them depends on permanent type (heteroagentoptions.GEptype, and a price that is a structure or has N_i elements)',GEeqnNames{gg},GEPriceParamNames{pp})
            end
        end
    end
end

% If the parameter is constrained in some way then we need to transform it
[GEparamsvec0,heteroagentoptions]=ParameterConstraints_TransformParamsToUnconstrained(GEparamsvec0,GEpriceindexesB,GEPriceParamNames,heteroagentoptions,1);
% Also converts the constraints info in estimoptions to be a vector rather than by name.


% If you are saving the price history, preallocate for this
if heteroagentoptions.pricehistory==1
    GEpricepath=zeros(length(GEparamsvec0),heteroagentoptions.maxiter);
    GEcondnpath=zeros(length(heteroagentoptions.multiGEweights),heteroagentoptions.maxiter); % one row per condition (N_i for an eqn that depends on ptype, N_j for one that depends on age)
    itercount=0;
    save pricehistory.mat GEpricepath GEcondnpath itercount
end

%% Have now finished creating PTypeStructure. Time to do the actual finding the HeteroAgentStationaryEqm:


%%
if heteroagentoptions.maxiter>0 % Can use heteroagentoptions.maxiter=0 to just evaluate the current general eqm eqns

    %%  Otherwise, use fminsearch to find the general equilibrium
    if heteroagentoptions.useGEbyage==1 % something depends on age (and maybe also on ptype)
        if heteroagentoptions.fminalgo~=8 && heteroagentoptions.fminalgo~=3
            GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_Case1_FHorz_PType_GEbyage_subfn(p, PTypeStructure, Parameters, GeneralEqmEqns, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GEPriceParamNames,AggVarNames,nGEprices,GEpriceindexes,GEprice_ptype,heteroagentoptions);
        elseif heteroagentoptions.fminalgo==3
            heteroagentoptions.outputGEform=1; % vector
            GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_Case1_FHorz_PType_GEbyage_subfn(p, PTypeStructure, Parameters, GeneralEqmEqns, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GEPriceParamNames,AggVarNames,nGEprices,GEpriceindexes,GEprice_ptype,heteroagentoptions);
        elseif heteroagentoptions.fminalgo==8
            heteroagentoptions.outputGEform=3; % vector of lsqnonlin() residuals: GE conditions weighted by sqrt(multiGEweights), with the constraint penalty appended
            GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_Case1_FHorz_PType_GEbyage_subfn(p, PTypeStructure, Parameters, GeneralEqmEqns, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GEPriceParamNames,AggVarNames,nGEprices,GEpriceindexes,GEprice_ptype,heteroagentoptions);
        end
    elseif all(heteroagentoptions.GEptype==0)
        if heteroagentoptions.fminalgo~=8 && heteroagentoptions.fminalgo~=3
            GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_Case1_FHorz_PType_subfn(p, PTypeStructure, Parameters, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GEPriceParamNames, GEeqnNames, AggVarNames, nGEprices,heteroagentoptions);
        elseif heteroagentoptions.fminalgo==3
            heteroagentoptions.outputGEform=1; % vector
            GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_Case1_FHorz_PType_subfn(p, PTypeStructure, Parameters, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GEPriceParamNames, GEeqnNames, AggVarNames, nGEprices,heteroagentoptions);
        elseif heteroagentoptions.fminalgo==8
            heteroagentoptions.outputGEform=3; % vector of lsqnonlin() residuals: GE conditions weighted by sqrt(multiGEweights), with the constraint penalty appended
            GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_Case1_FHorz_PType_subfn(p, PTypeStructure, Parameters, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GEPriceParamNames, GEeqnNames, AggVarNames, nGEprices,heteroagentoptions);
        end
    else % some GE condns depend on ptype
        if heteroagentoptions.fminalgo~=8 && heteroagentoptions.fminalgo~=3
            GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_Case1_FHorz_PType_GEptype_subfn(p, PTypeStructure, Parameters, GeneralEqmEqns, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GEPriceParamNames,AggVarNames,nGEprices,GEpriceindexes,GEprice_ptype,heteroagentoptions);
        elseif heteroagentoptions.fminalgo==3
            heteroagentoptions.outputGEform=1; % vector
            GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_Case1_FHorz_PType_GEptype_subfn(p, PTypeStructure, Parameters, GeneralEqmEqns, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GEPriceParamNames,AggVarNames,nGEprices,GEpriceindexes,GEprice_ptype,heteroagentoptions);
        elseif heteroagentoptions.fminalgo==8
            heteroagentoptions.outputGEform=3; % vector of lsqnonlin() residuals: GE conditions weighted by sqrt(multiGEweights), with the constraint penalty appended
            GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_Case1_FHorz_PType_GEptype_subfn(p, PTypeStructure, Parameters, GeneralEqmEqns, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GEPriceParamNames,AggVarNames,nGEprices,GEpriceindexes,GEprice_ptype,heteroagentoptions);
        end
    end

    % Choosing algorithm for the optimization problem
    % https://au.mathworks.com/help/optim/ug/choosing-the-algorithm.html#bscj42s
    minoptions = optimset('TolX',heteroagentoptions.toleranceGEprices,'TolFun',heteroagentoptions.toleranceGEcondns,'MaxIter',heteroagentoptions.maxiter,'MaxFunEvals',heteroagentoptions.maxiter); % same maxiter convention in every stationary GE command, MaxIter=MaxFunEvals=maxiter (standardised 2026-10-09)
    p_eqm_index=nan; % If not using p_grid then this is irrelevant/useless
    if N_p~=0 % Solving on p_grid
        p_gridvals=CreateGridvals(n_p,heteroagentoptions.p_grid,1);
        GeneralEqmConditions=zeros(size(p_gridvals)); %
        for pp_c=1:N_p
            pvec=p_gridvals(pp_c,:);
            GeneralEqmConditions(pp_c,:)=GeneralEqmConditionsFnOpt(pvec);
        end
        [~,p_eqm_index]=min(sum(GeneralEqmConditions.^2,2)); % the grid point where the general eqm conditions are closest to zero
        p_eqm_vec=p_gridvals(p_eqm_index,:);
        heteroagentoptions.outputGEstruct=0; % Output the GeneralEqmConditions as a matrix
    elseif heteroagentoptions.fminalgo==0 % fzero, is based on root-finding so it needs just the vector of GEcondns, not the sum-of-squares (it is not a minimization routine)
        [p_eqm_vec,GeneralEqmConditions]=fzero(GeneralEqmConditionsFnOpt,GEparamsvec0,minoptions);
    elseif heteroagentoptions.fminalgo==1
        [p_eqm_vec,GeneralEqmConditions]=fminsearch(GeneralEqmConditionsFnOpt,GEparamsvec0,minoptions);
    elseif heteroagentoptions.fminalgo==2
        % Use the optimization toolbox so as to take advantage of automatic differentiation
        z=optimvar('z',length(GEparamsvec0));
        optimfun=fcn2optimexpr(GeneralEqmConditionsFnOpt, z);
        prob = optimproblem("Objective",optimfun);
        z0.z=GEparamsvec0;
        [sol,GeneralEqmConditions]=solve(prob,z0);
        p_eqm_vec=sol.z;
        % Note, doesn't really work as automatic differentiation is only for
        % supported functions, and the objective here is not a supported function
    elseif heteroagentoptions.fminalgo==3
        goal=zeros(length(GEparamsvec0),1);
        weight=ones(length(GEparamsvec0),1); % I already implement weights via heteroagentoptions
        [p_eqm_vec,GeneralEqmConditionsVec] = fgoalattain(GeneralEqmConditionsFnOpt,GEparamsvec0,goal,weight);
        GeneralEqmConditions=sum(abs(GeneralEqmConditionsVec));
    elseif heteroagentoptions.fminalgo==4 % CMA-ES algorithm (Covariance-Matrix adaptation - Evolutionary Stategy)
        % https://en.wikipedia.org/wiki/CMA-ES
        % https://cma-es.github.io/
        % Code is cmaes.m from: https://cma-es.github.io/cmaes_sourcecode_page.html#matlab
        if ~isfield(heteroagentoptions,'insigma')
            % insigma: initial coordinate wise standard deviation(s)
            heteroagentoptions.insigma=0.3*abs(GEparamsvec0)+0.1*(GEparamsvec0==0); % Set standard deviation to 30% of the initial parameter value itself (cannot input zero, so add 0.1 to any zeros)
        end
        if ~isfield(heteroagentoptions,'inopts')
            % inopts: options struct, see defopts below
            heteroagentoptions.inopts=[];
        end
        if isfield(heteroagentoptions,'toleranceGEcondns')
            heteroagentoptions.inopts.StopFitness=heteroagentoptions.toleranceGEcondns;
        end
        % varargin (unused): arguments passed to objective function
        if heteroagentoptions.verbose==1
            disp('VFI Toolkit is using the CMA-ES algorithm, consider giving a cite to: Hansen, N. and S. Kern (2004). Evaluating the CMA Evolution Strategy on Multimodal Test Functions' )
        end
    	% This is a minor edit of cmaes, because I want to use 'GeneralEqmConditionsFnOpt' as a function_handle, but the original cmaes code only allows for 'GeneralEqmConditionsFnOpt' as a string
        [p_eqm_vec,GeneralEqmConditions,counteval,stopflag,out,bestever] = cmaes_vfitoolkit(GeneralEqmConditionsFnOpt,GEparamsvec0,heteroagentoptions.insigma,heteroagentoptions.inopts); % ,varargin);
    elseif heteroagentoptions.fminalgo==5
        if heteroagentoptions.useGEbyage==0
            [p_eqm_vec,GeneralEqmConditions]=StationaryGeneralEqm_subcode_fminalgo5_PType(GeneralEqmConditionsFnOpt,GEparamsvec0,Parameters,GeneralEqmEqns,GEPriceParamNames,GEpriceindexesB,heteroagentoptions,N_i,GEpriceindexes);
        else
            [p_eqm_vec,GeneralEqmConditions]=StationaryGeneralEqm_subcode_fminalgo5_GEbyage(GeneralEqmConditionsFnOpt,GEparamsvec0,Parameters,GeneralEqmEqns,GEPriceParamNames,GEpriceindexesB,heteroagentoptions,N_i,N_j_common,GEpriceindexes);
        end
    elseif heteroagentoptions.fminalgo==6
        if ~isfield(heteroagentoptions,'lb') || ~isfield(heteroagentoptions,'ub')
            error('When using constrained optimization (heteroagentoptions.fminalgo=6) you must set the lower and upper bounds of the GE price parameters using heteroagentoptions.lb and heteroagentoptions.ub')
        end
        [p_eqm_vec,GeneralEqmConditions]=fmincon(GeneralEqmConditionsFnOpt,GEparamsvec0,[],[],[],[],heteroagentoptions.lb,heteroagentoptions.ub,[],minoptions);
    elseif heteroagentoptions.fminalgo==7 % Matlab fsolve()
        heteroagentoptions.multiGEcriterion=0;
        [p_eqm_vec,GeneralEqmConditions]=fsolve(GeneralEqmConditionsFnOpt,GEparamsvec0,minoptions);
    elseif heteroagentoptions.fminalgo==8 % Matlab lsqnonlin()
        if ~isfield(heteroagentoptions,'finitedifferencestepsize')
            heteroagentoptions.finitedifferencestepsize=1e-2; % lsqnonlin's FiniteDifferenceStepSize (relative, times max(|x|,1), so an absolute step for prices below one); MATLAB's own default is sqrt(eps)
        end
        minoptions = optimoptions('lsqnonlin','FiniteDifferenceStepSize',heteroagentoptions.finitedifferencestepsize,'TolX',heteroagentoptions.toleranceGEprices,'TolFun',heteroagentoptions.toleranceGEcondns,'MaxFunEvals',heteroagentoptions.maxiter,'MaxIter',heteroagentoptions.maxiter);
        [p_eqm_vec,GeneralEqmConditions]=lsqnonlin(GeneralEqmConditionsFnOpt,GEparamsvec0,[],[],[],[],[],[],[],minoptions);
    elseif heteroagentoptions.fminalgo==9 % Anderson Acceleration of the shooting fixed-point map
        if heteroagentoptions.useGEbyage==0
            [p_eqm_vec,GeneralEqmConditions]=StationaryGeneralEqm_subcode_fminalgo9_AndersonAcceleration_PType(GeneralEqmConditionsFnOpt,GEparamsvec0,GeneralEqmEqns,GEPriceParamNames,GEpriceindexesB,heteroagentoptions,N_i,GEpriceindexes);
        else
            [p_eqm_vec,GeneralEqmConditions]=StationaryGeneralEqm_subcode_fminalgo9_AndersonAcceleration_GEbyage(GeneralEqmConditionsFnOpt,GEparamsvec0,GeneralEqmEqns,GEPriceParamNames,GEpriceindexesB,heteroagentoptions,N_i,N_j_common,GEpriceindexes);
        end
    end


    % p_eqm_vec contains the (transformed) unconstrained parameters, not the original (constrained) parameter values.
    [p_eqm_vec,~]=ParameterConstraints_TransformParamsToOriginal(p_eqm_vec,GEpriceindexesB,GEPriceParamNames,heteroagentoptions);
    % p_eqm_vec is now the original (constrained) parameter values.

    for pp=1:nGEprices
        if GEprice_ptype(pp)==0
            if GEprice_byage(pp)==1
                p_eqm.(GEPriceParamNames{pp})=reshape(p_eqm_vec(GEpriceindexes(pp,1):GEpriceindexes(pp,2)),[],1); % N_j-by-1
            else
                p_eqm.(GEPriceParamNames{pp})=p_eqm_vec(GEpriceindexes(pp,1):GEpriceindexes(pp,2));
            end
        else
            if heteroagentoptions.GEptype_vectoroutput==1
                if GEprice_byage(pp)==1
                    p_eqm.(GEPriceParamNames{pp})=reshape(p_eqm_vec(GEpriceindexes(pp,1):GEpriceindexes(pp,2)),[],1); % N_j*N_i-by-1 (N_i blocks of N_j)
                else
                    p_eqm.(GEPriceParamNames{pp})=p_eqm_vec(GEpriceindexes(pp,1):GEpriceindexes(pp,2));
                end
            elseif heteroagentoptions.GEptype_vectoroutput==0
                temp=p_eqm_vec(GEpriceindexes(pp,1):GEpriceindexes(pp,2));
                width_ii=length(temp)/N_i; % 1, or N_j for a price that also depends on age
                for ii=1:N_i
                    if GEprice_byage(pp)==1
                        p_eqm.(GEPriceParamNames{pp}).(PTypeStructure.Names_i{ii})=reshape(temp((ii-1)*width_ii+1:ii*width_ii),[],1); % N_j-by-1
                    else
                        p_eqm.(GEPriceParamNames{pp}).(PTypeStructure.Names_i{ii})=temp((ii-1)*width_ii+1:ii*width_ii);
                    end
                end
            end
        end
    end

%%
elseif heteroagentoptions.maxiter==0 % Can use heteroagentoptions.maxiter=0 to just evaluate the current general eqm eqns
    % Just use the prices that are currently in Params
    % Walk the prices in the same layout GEparamsvec0 was built in: a price that depends on the
    % permanent type holds one value per type (as a struct, or as a vector of length N_i), so it is
    % N_i entries of this vector rather than one. Indexing it as one entry silently mis-indexed any
    % multi-element price, and errored outright on a struct ('Conversion to double from struct').
    p_eqm_vec=zeros(length(GEparamsvec0),1);
    p_eqm=nan; % So user cannot misuse
    p_eqm_index=nan; % In case user asks for it
    pp_c=0;
    for pp=1:length(GEPriceParamNames)
        if isstruct(Parameters.(GEPriceParamNames{pp}))
            for ii=1:PTypeStructure.N_i
                temp=reshape(gather(Parameters.(GEPriceParamNames{pp}).(PTypeStructure.Names_i{ii})),[],1); % N_j elements for a price that also depends on age
                p_eqm_vec(pp_c+1:pp_c+length(temp))=temp;
                pp_c=pp_c+length(temp);
            end
        else
            temp=reshape(Parameters.(GEPriceParamNames{pp}),[],1);
            for kk=1:length(temp)
                pp_c=pp_c+1;
                p_eqm_vec(pp_c)=temp(kk);
            end
        end
    end
end



%% Add an evaluation of the general eqm eqns so that these can be output as a vectors/structure rather than just the sum of squares
if heteroagentoptions.outputGEstruct==1
    heteroagentoptions.outputGEform=2; % output as struct
elseif heteroagentoptions.outputGEstruct==2
    heteroagentoptions.outputGEform=1; % output as vector
end

if heteroagentoptions.outputGEstruct==1 || heteroagentoptions.outputGEstruct==2
    % Run once more to get the general eqm eqns in a nice form for output
    % Using the original (constrained) parameters, so just ignore the  constraints (otherwise it would assume they are the transformed parameters)
    if isfield(heteroagentoptions,'constrainpositive')
        heteroagentoptions.constrainpositive=zeros(length(p_eqm_vec),1);
    end
    if isfield(heteroagentoptions,'constrain0to1')
        heteroagentoptions.constrain0to1=zeros(length(p_eqm_vec),1);
    end
    if isfield(heteroagentoptions,'constrainAtoB')
        heteroagentoptions.constrainAtoB=zeros(length(p_eqm_vec),1);
    end
    if heteroagentoptions.useGEbyage==1
        GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_Case1_FHorz_PType_GEbyage_subfn(p, PTypeStructure, Parameters, GeneralEqmEqns, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GEPriceParamNames,AggVarNames,nGEprices,GEpriceindexes,GEprice_ptype,heteroagentoptions);
    elseif all(heteroagentoptions.GEptype==0)
        GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_Case1_FHorz_PType_subfn(p, PTypeStructure, Parameters, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GEPriceParamNames, GEeqnNames, AggVarNames, nGEprices,heteroagentoptions);
    else
        GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_Case1_FHorz_PType_GEptype_subfn(p, PTypeStructure, Parameters, GeneralEqmEqns, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GEPriceParamNames,AggVarNames,nGEprices,GEpriceindexes,GEprice_ptype,heteroagentoptions);
    end
    GeneralEqmConditions=GeneralEqmConditionsFnOpt(p_eqm_vec);
end
if heteroagentoptions.outputGEstruct==1
    % put GeneralEqmConditions structure on cpu for purely cosmetic reasons
    GEeqnNames=fieldnames(GeneralEqmEqns);
    for gg=1:length(GEeqnNames)
        GeneralEqmConditions.(GEeqnNames{gg})=gather(GeneralEqmConditions.(GEeqnNames{gg}));
    end
end






%% If using pricehistory, create a clean version for output to user
if heteroagentoptions.pricehistory==1
    load pricehistory.mat GEpricepath GEcondnpath itercount
    delete('pricehistory.mat')
    GEpricepath=GEpricepath(:,1:itercount); % drop the NaN at end
    GEcondnpath=GEcondnpath(:,1:itercount); % drop the NaN at end
    PriceHistory.itercount=itercount;

    for pp=1:nGEprices
        if GEprice_ptype(pp)==0
            PriceHistory.(GEPriceParamNames{pp})=GEpricepath(GEpriceindexes(pp,1):GEpriceindexes(pp,2),:);
        else
            if heteroagentoptions.GEptype_vectoroutput==1
                PriceHistory.(GEPriceParamNames{pp})=GEpricepath(GEpriceindexes(pp,1):GEpriceindexes(pp,2),:);
            elseif heteroagentoptions.GEptype_vectoroutput==0
                temp=GEpricepath(GEpriceindexes(pp,1):GEpriceindexes(pp,2),:);
                for ii=1:N_i
                    PriceHistory.(GEPriceParamNames{pp}).(Names_i{ii})=temp((ii-1)*size(temp,1)/N_i+1:ii*size(temp,1)/N_i,:); % N_j rows for a price that also depends on age
                end
            end
        end
    end
    % One row per condition: N_i rows for an eqn that depends on ptype, N_j for one that depends on age (N_j for each ptype if both)
    GENames=fieldnames(GeneralEqmEqns);
    gg_c=0;
    for gg=1:length(GENames)
        width_gg=(1+(N_i-1)*heteroagentoptions.GEptype(gg))*(1+(N_j_common-1)*heteroagentoptions.GE_by_age(gg));
        PriceHistory.(GENames{gg})=GEcondnpath(gg_c+1:gg_c+width_gg,:);
        gg_c=gg_c+width_gg;
    end
end


%% Check that the general eqm conditions are actually satisfied
% None of the fminalgo routines verify the point they stopped at. The tolerances are passed to them
% as TolX/TolFun, but TolFun is a test on the CHANGE in the objective between iterations, not on its
% value, so an optimizer that stalls returns a p_eqm that is not a general eqm and says nothing.
% Only outputGEstruct 1 and 2 hold the conditions evaluated at the returned prices (outputGEstruct=0
% is the n_p grid, where GeneralEqmConditions covers the whole grid). maxiter=0 is the 'just evaluate
% the current general eqm eqns' mode, which is not a solve and so is not checked.
if (heteroagentoptions.outputGEstruct==1 || heteroagentoptions.outputGEstruct==2) && heteroagentoptions.maxiter>0
    if isstruct(GeneralEqmConditions)
        % Looped rather than cell2mat(struct2cell()), because a general eqm condition that depends on
        % permanent type holds one value per ptype, so the fields are not all the same size
        GEcondnsnames=fieldnames(GeneralEqmConditions);
        GEcondnsmax=0;
        for gg=1:length(GEcondnsnames)
            GEcondnsmax=max(GEcondnsmax,max(abs(GeneralEqmConditions.(GEcondnsnames{gg})(:))));
        end
    else
        GEcondnsmax=max(abs(GeneralEqmConditions(:)));
    end
    if GEcondnsmax>heteroagentoptions.toleranceGEcondns
        warning('HeteroAgentStationaryEqm_Case1_FHorz_PType: the general eqm conditions are not all within heteroagentoptions.toleranceGEcondns (largest is %g, tolerance is %g)',GEcondnsmax,heteroagentoptions.toleranceGEcondns)
    end
end

%%
if heteroagentoptions.pricehistory==0
    if nargout==1
        varargout={p_eqm};
    elseif nargout==2
        varargout={p_eqm,GeneralEqmConditions};
    elseif nargout==3
        varargout={p_eqm,p_eqm_index,GeneralEqmConditions};
    end
elseif heteroagentoptions.pricehistory==1
    if nargout==1
        varargout={p_eqm};
    elseif nargout==2
        varargout={p_eqm,GeneralEqmConditions};
    elseif nargout==3
        varargout={p_eqm,GeneralEqmConditions,PriceHistory};
    elseif nargout==4
        varargout={p_eqm,p_eqm_index,GeneralEqmConditions,PriceHistory};
    end
end



end
