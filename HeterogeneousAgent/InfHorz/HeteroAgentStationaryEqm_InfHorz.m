function varargout=HeteroAgentStationaryEqm_InfHorz(n_d, n_a, n_z, n_p, pi_z, d_grid, a_grid, z_grid, ReturnFn, FnsToEvaluate, GeneralEqmEqns, Parameters, DiscountFactorParamNames, ReturnFnParamNames, FnsToEvaluateParamNames, GeneralEqmEqnParamNames, GEPriceParamNames,heteroagentoptions, simoptions, vfoptions, EntryExitParamNames)
% Outputs: [p_eqm, GeneralEqmConditions]
% Unless you use n_p and p_grid (n.b. heteroagentoptions.p_grid), in which case [p_eq, p_eqm_index, GeneralEqmConditions]

% Input heteroagentoptions and those that appear after it are all optional.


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
            if ~exist('EntryExitParamNames','var')
                EntryExitParamNames={};
            end
            temp=heteroagentoptions.fminalgo;
            temp2=heteroagentoptions.toleranceGEcondns;
            temp3=heteroagentoptions.toleranceGEprices;
            heteroagentoptions.fminalgo=heteroagentoptions.fminalgo(1:end-1);
            heteroagentoptions.toleranceGEcondns=heteroagentoptions.toleranceGEcondns(1:end-1);
            heteroagentoptions.toleranceGEprices=heteroagentoptions.toleranceGEprices(1:end-1);
            p_eqm_previous=HeteroAgentStationaryEqm_InfHorz(n_d, n_a, n_z, n_p, pi_z, d_grid, a_grid, z_grid, ReturnFn, FnsToEvaluate, GeneralEqmEqns, Parameters, DiscountFactorParamNames, ReturnFnParamNames, FnsToEvaluateParamNames, GeneralEqmEqnParamNames, GEPriceParamNames,heteroagentoptions, simoptions, vfoptions, EntryExitParamNames);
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

if ~exist('vfoptions','var')
    %If vfoptions is not given, just use all the defaults
    vfoptions.parallel=1+(gpuDeviceCount>0);
    %Note that the defaults will be set when we call 'ValueFnIter...'
    %commands and the like, so no need to set them here except for a few.
    vfoptions.n_e=0;
    vfoptions.n_semiz=0;
    vfoptions.verbose_advice=0; % silence advisory warnings (e.g. the postGI maxaprimediff advice) during the repeated VFI solves of the GE loop
else
    %Check vfoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(vfoptions,'parallel')
        vfoptions.parallel=1+(gpuDeviceCount>0);
    end
    if ~isfield(vfoptions,'n_e')
        vfoptions.n_e=0;
    end
    if ~isfield(vfoptions,'n_semiz')
        vfoptions.n_semiz=0;
    end
    if ~isfield(vfoptions,'verbose_advice')
        vfoptions.verbose_advice=0;
    end
end

if exist('simoptions','var')==0
    %If vfoptions is not given, just use all the defaults
    simoptions.parallel=1+(gpuDeviceCount>0);
    %Note that the defaults will be set when we call 'StationaryDist...'
    %commands and the like, so no need to set them here except for a few.
    % Exogenous shocks
    simoptions.n_e=0;
    simoptions.n_semiz=0;
else
    %Check simoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(simoptions,'parallel')
        simoptions.parallel=1+(gpuDeviceCount>0);
    end
    % Exogenous shocks
    if ~isfield(simoptions,'n_e')
        simoptions.n_e=0;
    end
    if ~isfield(simoptions,'n_semiz')
        simoptions.n_semiz=0;
    end
end
% Note: the grid interpolation layer must be set in both vfoptions and simoptions; if it is only set in
% vfoptions then Policy has an extra row that the agent dist would silently ignore (giving a wrong answer)
if isfield(vfoptions,'gridinterplayer') && vfoptions.gridinterplayer==1
    if ~isfield(simoptions,'gridinterplayer')
        error('When setting vfoptions.gridinterplayer you must also set simoptions.gridinterplayer')
    end
end

if exist('heteroagentoptions','var')==0
    heteroagentoptions.fminalgo=1; % =1 use fminsearch. Main alternatives: =4 is CMA-ES (robust but slow), =5 is shooting (you set update rules), =8 is lsqnonlin() fast but requires Matlab Optimization Toolbox (and often not quite high accuracy of results)
    heteroagentoptions.multiGEcriterion=1; % How to combine multiple GE condns (default is sum-of-squares)
    heteroagentoptions.multiGEweights=ones(1,length(fieldnames(GeneralEqmEqns))); % Weights on GECondns, when being combined
    heteroagentoptions.toleranceGEprices=10^(-4); % Accuracy of general eqm prices
    heteroagentoptions.toleranceGEcondns=10^(-4); % Accuracy of general eqm eqns
    heteroagentoptions.maxiter=1000; % maximum iterations of optimization routine
    % Constrain parameters
    heteroagentoptions.constrainpositive={}; % names of parameters to constrained to be positive (gets converted to binary-valued vector below)
    heteroagentoptions.constrainpositivemethod='softplus'; % 'log' (uparam=log(cparam)) or 'softplus' (cparam=log(1+exp(uparam))); see ParameterConstraints_TransformParamsToUnconstrained for which suits which parameter
    heteroagentoptions.constrain0to1={}; % names of parameters to be constrained to 0 to 1 (gets converted to binary-valued vector below)
    heteroagentoptions.constrainAtoB={}; % names of parameters to be constrained to interval A to B (gets converted to binary-valued vector below)
    % Verbose settings (feedback)
    heteroagentoptions.verbose=0; % =1, give feedback [=2, more feedback, good for debugging]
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
        heteroagentoptions.toleranceGEcondns=10^(-4); % Accuracy of general eqm eqns
    end
    if ~isfield(heteroagentoptions,'maxiter')
        heteroagentoptions.maxiter=1000; % maximum iterations of optimization routine
    end
    if N_p~=0
        if ~isfield(heteroagentoptions,'p_grid')
            error('You have set n_p to a non-zero value, but not declared heteroagentoptions.p_grid')
        end
    end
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
        heteroagentoptions.verbose=0; % =1, give feedback [=2, more feedback, good for debugging]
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

heteroagentoptions.useCustomModelStats=0;
if isfield(heteroagentoptions,'CustomModelStats')
    heteroagentoptions.useCustomModelStats=1;
    if ~isfield(heteroagentoptions,'CustomModelStats_usergrids')
        heteroagentoptions.CustomModelStats_usergrids=0; % =0: pass internal z_gridvals & pi_z; =1: pass exactly the z_grid & pi_z the user input
    end
    % Stash some of the inputs so they can be passed to CustomModelStats later (only things we otherwise override).
    % So that user gets exactly what they input, not any internally reworked things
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
elseif heteroagentoptions.fminalgo==9
    heteroagentoptions.outputGEform=1; % Anderson Acceleration needs GE condns as a vector (left on CPU: small least-squares solve)
elseif heteroagentoptions.fminalgo==7
    heteroagentoptions.outputGEform=1; % Need to output GE condns as a vector when using fminalgo=7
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

heteroagentoptions.verboseaccuracy1=['	%s: %8.',num2str(heteroagentoptions.verboseaccuracy1),'f \n']; % set up a string
heteroagentoptions.verboseaccuracy2=['	%s: %8.',num2str(heteroagentoptions.verboseaccuracy2),'f \n']; % set up a string
if heteroagentoptions.countGEsolves==1
    StationaryGeneralEqm_subcode_GEsolvecounter('reset'); % set up the iteration counter and initialize value
end

nGEprices=length(GEPriceParamNames);
GEeqnNames=fieldnames(GeneralEqmEqns);
nGeneralEqmEqns=length(GEeqnNames);
AggVarNames=fieldnames(FnsToEvaluate);

simoptions.outputasstructure=0;

if isfield(vfoptions,'divideandconquer') && isfield(vfoptions,'gridinterplayer')
    if vfoptions.divideandconquer==1 && vfoptions.gridinterplayer==1
        vfoptions.divideandconquer=0;
        warning('Cannot yet use divide-and-conquer with grid interpolation layer for InfHorz, so just ignoring the divide-and-conquer (and doing the gird interpolation layer)')
    end
end

%%
N_a=prod(n_a);
N_z=prod(n_z);

% Check if there is an initial guess for V0
if isfield(vfoptions,'V0')
    % just so we don't have to reshape every iteration
    vfoptions.V0=reshape(vfoptions.V0,[N_a,N_z]);
end


%% Set up exogenous shock grids now (so they can then just be reused every time)
% Check if using ExogShockFn or EiidShockFn, and if so, do these use a
% parameter that is being determined in general eqm
heteroagentoptions.gridsinGE=0;
if isfield(vfoptions,'ExogShockFn')
    tempExogShockFnParamNames=getAnonymousFnInputNames(vfoptions.ExogShockFn);
    % can just leave action space in here as we only use it to see if GEPriceParamNames is part of it
    if ~isempty(intersect(tempExogShockFnParamNames,GEPriceParamNames))
        heteroagentoptions.gridsinGE=1;
    end
end
if isfield(vfoptions,'EiidShockFn')
    tempEiidShockFnParamNames=getAnonymousFnInputNames(vfoptions.EiidShockFn);
    % can just leave action space in here as we only use it to see if GEPriceParamNames is part of it
    if ~isempty(intersect(tempEiidShockFnParamNames,GEPriceParamNames))
        heteroagentoptions.gridsinGE=1;
    end
end
% If z (and e) are not determined in GE, then compute z_gridvals and pi_z now (and e_gridvals and pi_e)
if heteroagentoptions.gridsinGE==0
    if vfoptions.parallel<2 % If on cpu, only allowed to use the very basics
        % e is not supported for cpu
        % pi_z is just simple, so leave as is.
        % You can have l_z=2, so
        z_gridvals=CreateGridvals(n_z,z_grid,1);
    else
        % Some of the shock grids depend on parameters that are determined in general eqm
        % The user's own grids are needed if CustomModelStats is given them
        KeepOriginalGrid=(heteroagentoptions.useCustomModelStats==1 && heteroagentoptions.CustomModelStats_usergrids==1);
        [z_gridvals, pi_z, vfoptions]=ExogShockSetup_InfHorz(n_z,z_grid,pi_z,Parameters,vfoptions,3,KeepOriginalGrid);
        % Note: these are actually z_gridvals and pi_z
        simoptions.e_gridvals=vfoptions.e_gridvals; % Note, will be [] if no e
        simoptions.pi_e=vfoptions.pi_e; % Note, will be [] if no e
        if isfield(simoptions,'ExogShockFn') % Note: ExogShockSetup_InfHorz(,0) removed ExogShockFn from vfoptions but not from simoptions
            if heteroagentoptions.useCustomModelStats==1 && heteroagentoptions.CustomModelStats_usergrids==1
                heteroagentoptions.CustomModelStatsInputs.z_grid=vfoptions.user_z_grid; % the user's own grids, as built from the current parameters
                heteroagentoptions.CustomModelStatsInputs.pi_z=vfoptions.user_pi_z;
            end
            simoptions=rmfield(simoptions,'ExogShockFn');
        end
    end
else
    z_gridvals=[];
end
% Regardless of whether they are done here of in _subfn, they will be
% precomputed by the time we get to the value fn, stationary dist, etc. So
vfoptions.alreadygridvals=1;
simoptions.alreadygridvals=1;


%% Change to FnsToEvaluate as cell so that it is not being recomputed all the time
if isstruct(FnsToEvaluate)
    l_d=length(n_d);
    if n_d(1)==0
        l_d=0;
    end
    l_a=length(n_a);
    l_aprime=l_a;
    l_z=length(n_z);
    if N_z==0
        l_z=0;
    end
    if isfield(simoptions,'SemiExoStateFn')
        l_z=l_z+length(simoptions.n_semiz);
    end
    l_e=0;
    if prod(simoptions.n_e)>0
        l_e=length(simoptions.n_e);
        if simoptions.n_e(1)==0
            l_e=0;
        end
    end
    if isfield(simoptions,'experienceasset')
        % One of the endogenous states should only be counted once
        l_aprime=l_aprime-simoptions.experienceasset;
    end
    if isfield(simoptions,'experienceassetu')
        % One of the endogenous states should only be counted once
        l_aprime=l_aprime-simoptions.experienceassetu;
    end
    if isfield(simoptions,'riskyasset')
        % One of the endogenous states should only be counted once
        l_aprime=l_aprime-simoptions.riskyasset;
    end
    if isfield(simoptions,'residualassset')
        % One of the endogenous states should only be counted once
        l_aprime=l_aprime-simoptions.residualassset;
    end
    if isfield(simoptions,'inheritanceasset')
        % One of the endogenous states should only be counted once
        l_aprime=l_aprime-simoptions.inheritanceasset;
    end

    AggVarNames=fieldnames(FnsToEvaluate);
    for ff=1:length(AggVarNames)
        temp=getAnonymousFnInputNames(FnsToEvaluate.(AggVarNames{ff}));
        if length(temp)>(l_d+l_aprime+l_a+l_z+l_e)
            FnsToEvaluateParamNames(ff).Names={temp{l_d+l_aprime+l_a+l_z+l_e+1:end}}; % the first inputs will always be (d,aprime,a)
        else
            FnsToEvaluateParamNames(ff).Names={};
        end
        FnsToEvaluateCell{ff}=FnsToEvaluate.(AggVarNames{ff});
    end
    % Now have FnsToEvaluate as structure, FnsToEvaluateCell as cell
else
    % Do nothing
end


%% If using intermediateEqns, switch from structure to cell setup
heteroagentoptions.useintermediateEqns=0;
if isfield(heteroagentoptions,'intermediateEqns')
    heteroagentoptions.useintermediateEqns=1;
    intEqnNames=fieldnames(heteroagentoptions.intermediateEqns);
    nIntEqns=length(intEqnNames);

    heteroagentoptions.intermediateEqnsCell=cell(1,nIntEqns);
    for gg=1:nIntEqns
        temp=getAnonymousFnInputNames(heteroagentoptions.intermediateEqns.(intEqnNames{gg}));
        heteroagentoptions.intermediateEqnParamNames(gg).Names=temp;
        heteroagentoptions.intermediateEqnsCell{gg}=heteroagentoptions.intermediateEqns.(intEqnNames{gg});
    end
    % Now:
    %  heteroagentoptions.intermediateEqns is still the structure
    %  heteroagentoptions.intermediateEqnsCell is cell
    %  heteroagentoptions.intermediateEqnParamNames(gg).Names contains the names
end

%% GE eqns, switch from structure to cell setup
GeneralEqmEqnsCell=cell(1,nGeneralEqmEqns);
for gg=1:nGeneralEqmEqns
    temp=getAnonymousFnInputNames(GeneralEqmEqns.(GEeqnNames{gg}));
    GeneralEqmEqnParamNames(gg).Names=temp;
    GeneralEqmEqnsCell{gg}=GeneralEqmEqns.(GEeqnNames{gg});
end
% Now:
%  GeneralEqmEqns is still the structure
%  GeneralEqmEqnsCell is cell
%  GeneralEqmEqnParamNames(gg).Names contains the names
% Note:


%% Set up GEparamsvec0 and parameter constraints
nGEParams=length(GEPriceParamNames);
if nGEParams==0
    error('GEPriceParamNames is empty, you must have a least one price to be determined in general eqm')
end
GEparamsvec0=zeros(nGEParams,1); % column vector
if heteroagentoptions.maxiter>0
    for pp=1:nGEParams
        GEparamsvec0(pp)=Parameters.(GEPriceParamNames{pp});
    end
end

% If the parameter is constrained in some way then we need to transform it
[GEparamsvec0,heteroagentoptions]=ParameterConstraints_TransformParamsToUnconstrained(GEparamsvec0,0:1:nGEParams,GEPriceParamNames,heteroagentoptions,1);
% Also converts the constraints info in estimoptions to be a vector rather than by name.

% If you are saving the price history, preallocate for this
if heteroagentoptions.pricehistory==1
    GEpricepath=zeros(length(GEparamsvec0),heteroagentoptions.maxiter);
    GEcondnpath=zeros(length(fieldnames(GeneralEqmEqns)),heteroagentoptions.maxiter);
    itercount=0;
    save pricehistory.mat GEpricepath GEcondnpath itercount
end


%% Enough setup, Time to do the actual finding the HeteroAgentStationaryEqm:


%% If there is entry and exit, then send to relevant command
if isfield(simoptions,'agententryandexit')==1
    if simoptions.agententryandexit>=1
        [p_eqm,p_eqm_index, GeneralEqmConditions]=HeteroAgentStationaryEqm_InfHorz_EntryExit(GEparamsvec0, n_d, n_a, n_z, n_p, d_grid, a_grid, z_gridvals, pi_z, ReturnFn, FnsToEvaluate, GeneralEqmEqns, Parameters, DiscountFactorParamNames, ReturnFnParamNames, FnsToEvaluateParamNames, GeneralEqmEqnParamNames, GEPriceParamNames, EntryExitParamNames, heteroagentoptions, simoptions, vfoptions);
        % The EntryExit codes already set p_eqm as a structure.
        varargout={p_eqm,p_eqm_index,GeneralEqmConditions};
        return
    end
end


%%
if heteroagentoptions.maxiter>0 % Can use heteroagentoptions.maxiter=0 to just evaluate the current general eqm eqns

    %% Otherwise, use fminsearch to find the general equilibrium

    if heteroagentoptions.fminalgo~=3 && heteroagentoptions.fminalgo~=8
        GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_InfHorz_subfn(p, n_d, n_a, n_z, d_grid, a_grid, z_gridvals, pi_z, ReturnFn, FnsToEvaluate, FnsToEvaluateCell, GeneralEqmEqnsCell, Parameters, DiscountFactorParamNames, ReturnFnParamNames, FnsToEvaluateParamNames, GeneralEqmEqnParamNames, GEPriceParamNames, GEeqnNames, AggVarNames, nGEprices, heteroagentoptions, simoptions, vfoptions);
    elseif heteroagentoptions.fminalgo==3
        heteroagentoptions.outputGEform=1; % vector
        GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_InfHorz_subfn(p, n_d, n_a, n_z, d_grid, a_grid, z_gridvals, pi_z, ReturnFn, FnsToEvaluate, FnsToEvaluateCell, GeneralEqmEqnsCell, Parameters, DiscountFactorParamNames, ReturnFnParamNames, FnsToEvaluateParamNames, GeneralEqmEqnParamNames, GEPriceParamNames, GEeqnNames, AggVarNames, nGEprices, heteroagentoptions, simoptions, vfoptions);
    elseif heteroagentoptions.fminalgo==8
        heteroagentoptions.outputGEform=3; % vector of lsqnonlin() residuals: GE conditions weighted by sqrt(multiGEweights), with the constraint penalty appended
        GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_InfHorz_subfn(p, n_d, n_a, n_z, d_grid, a_grid, z_gridvals, pi_z, ReturnFn, FnsToEvaluate, FnsToEvaluateCell, GeneralEqmEqnsCell, Parameters, DiscountFactorParamNames, ReturnFnParamNames, FnsToEvaluateParamNames, GeneralEqmEqnParamNames, GEPriceParamNames, GEeqnNames, AggVarNames, nGEprices, heteroagentoptions, simoptions, vfoptions);
    end


    % Choosing algorithm for the optimization problem
    % https://au.mathworks.com/help/optim/ug/choosing-the-algorithm.html#bscj42s
    minoptions = optimset('TolX',heteroagentoptions.toleranceGEprices,'TolFun',heteroagentoptions.toleranceGEcondns,'MaxIter',heteroagentoptions.maxiter,'MaxFunEvals',heteroagentoptions.maxiter);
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
        % Note, doesn't really work as automatic differentiation is only for supported functions, and the objective here is not a supported function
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
        [p_eqm_vec,GeneralEqmConditions]=StationaryGeneralEqm_subcode_fminalgo5(GeneralEqmConditionsFnOpt,GEparamsvec0,Parameters,GeneralEqmEqns,GEPriceParamNames,nGEParams,heteroagentoptions);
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
        [p_eqm_vec,GeneralEqmConditions]=StationaryGeneralEqm_subcode_fminalgo9_AndersonAcceleration(GeneralEqmConditionsFnOpt,GEparamsvec0,GeneralEqmEqns,GEPriceParamNames,nGEParams,heteroagentoptions);
    end

    % p_eqm_vec contains the (transformed) unconstrained parameters, not the original (constrained) parameter values.
    [p_eqm_vec,~]=ParameterConstraints_TransformParamsToOriginal(p_eqm_vec,0:1:nGEParams,GEPriceParamNames,heteroagentoptions);
    % p_eqm_vec is now the original (constrained) parameter values.

    for ii=1:length(GEPriceParamNames)
        p_eqm.(GEPriceParamNames{ii})=p_eqm_vec(ii);
    end

%%
elseif heteroagentoptions.maxiter==0 % Can use heteroagentoptions.maxiter=0 to just evaluate the current general eqm eqns
    % Just use the prices that are currently in Params
    p_eqm_vec=zeros(length(GEparamsvec0),1);
    p_eqm=nan; % So user cannot misuse
    p_eqm_index=nan; % In case user asks for it
    for ii=1:length(GEPriceParamNames)
        p_eqm_vec(ii)=Parameters.(GEPriceParamNames{ii});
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
    GeneralEqmConditionsFnOpt=@(p) HeteroAgentStationaryEqm_InfHorz_subfn(p, n_d, n_a, n_z, d_grid, a_grid, z_gridvals, pi_z, ReturnFn, FnsToEvaluate, FnsToEvaluateCell, GeneralEqmEqnsCell, Parameters, DiscountFactorParamNames, ReturnFnParamNames, FnsToEvaluateParamNames, GeneralEqmEqnParamNames, GEPriceParamNames, GEeqnNames, AggVarNames, nGEprices, heteroagentoptions, simoptions, vfoptions);
    GeneralEqmConditions=GeneralEqmConditionsFnOpt(p_eqm_vec);
end
if heteroagentoptions.outputGEstruct==1
    % structure is much easier to read if it is on cpu, just because matlab doesn't print the value of scalar for gpu but instead tells you it is gpu
    if heteroagentoptions.outputGEstruct==1
        GENames=fieldnames(GeneralEqmEqns);
        for gg=1:length(GENames)
            GeneralEqmConditions.(GENames{gg})=gather(GeneralEqmConditions.(GENames{gg}));
        end
    end

end


%% If using pricehistory, create a clean version for output to user
if heteroagentoptions.pricehistory==1
    load pricehistory.mat GEpricepath GEcondnpath itercount
    delete('pricehistory.mat')
    GEpricepath=GEpricepath(:,1:itercount); % drop the NaN at end
    GEcondnpath=GEcondnpath(:,1:itercount); % drop the NaN at end
    PriceHistory.itercount=itercount;
    for pp=1:length(GEPriceParamNames)
        PriceHistory.(GEPriceParamNames{pp})=GEpricepath(pp,:);
    end
    GENames=fieldnames(GeneralEqmEqns);
    for gg=1:length(GENames)
        PriceHistory.(GENames{gg})=GEcondnpath(gg,:);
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
        warning('HeteroAgentStationaryEqm_InfHorz: the general eqm conditions are not all within heteroagentoptions.toleranceGEcondns (largest is %g, tolerance is %g)',GEcondnsmax,heteroagentoptions.toleranceGEcondns)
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
