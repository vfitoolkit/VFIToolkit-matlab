function [tplus1priceNames,tminus1priceNames,tminus1AggVarsNames,tminus1paramNames,tplus1pricePathkk,use_tplus1price,use_tminus1price,use_tminus1params,use_tminus1AggVars,tplus1paramNames,use_tplus1params,tplus1paramNamesGE,tplus1AggVarsNames,Etplus1Names]=inputsFindtplus1tminus1(FnsToEvaluate,GeneralEqmEqns,PricePathNames,ParamPathNames,Names_i,transpathoptions,ReturnFnParamNames,DiscountFactorParamNames)
% Subscript that is used to determine if there are any '_tminus1' or
% '_tplus1' variables used as inputs to FnsToEvaluate or GeneralEqmEqns
% (Used as part of transition path codes). Also looks in transpathoptions.intermediateEqns, when there are any.
% Look for the _tplus1 in PricePath, and for _tminus1 in AggVars, PricePath, and ParamPath
%
% Names_i and transpathoptions are required inputs.
%  - Pass Names_i={} when permanent types are not relevant.
%  - Pass simoptions in place of transpathoptions when calling from
%    EvalFnOnTransPath_* commands (those store initialvalues on simoptions
%    rather than transpathoptions).
%
% ReturnFnParamNames and DiscountFactorParamNames are optional inputs (the value fn step of a transition
% path passes them; nothing else does). The ReturnFn can use _tminus1 of a price or a ParamPath parameter,
% and can NOT use _tplus1. The discount factor can use _tplus1 (and _tminus1) of a price or a ParamPath
% parameter. Neither can use an aggregate variable, as the value fn is solved backwards before the
% aggregates are known. Names found there are added to tminus1priceNames, tminus1paramNames and
% tplus1priceNames, and the discount factor's _tplus1 of a ParamPath parameter goes in tplus1paramNames.
% A _tplus1 of a ParamPath parameter in FnsToEvaluate, GeneralEqmEqns or intermediateEqns goes in tplus1paramNamesGE
% (the 12th output), kept apart so that the value fn step sets only its own.
% A _tplus1 of an aggregate (a FnsToEvaluate, or a transpathoptions.CustomModelStatsNames output) goes in tplus1AggVarsNames
% (the 13th output). It can only be used in GeneralEqmEqns and intermediateEqns, not in FnsToEvaluate (which are evaluated
% in the forward iteration, before the next period's aggregates exist); the transition path evaluates the general eqm
% conditions in a loop of its own, after the forward iteration, where the next period's aggregates are known.

% Check for using _tminus1 (for price or AggVars) or _tplus1
FnInputNames={}; % This is what we want to create
if isempty(Names_i)
    %% Get all the input names for FnsToEvaluate [these are where we might find _tplus1, _tminus1 being used]
    AggVarNames=fieldnames(FnsToEvaluate);
    for ff=1:length(AggVarNames)
        temp=getAnonymousFnInputNames(FnsToEvaluate.(AggVarNames{ff}));
        FnInputNames={FnInputNames{:},temp{:}}; % Note, this will include the (d,aprime,a,z), but that is irrelevant to our current purposes
    end
elseif ~isempty(Names_i)
    % Redo but this time looking for when there is Names_i [have to allow for the possibility that FnsToEvalute depends on ptype]
    %% Get all the input names for FnsToEvaluate [these are where we might find _tplus1, _tminus1 being used]
    AggVarNames=fieldnames(FnsToEvaluate);
    for ff=1:length(AggVarNames)
        if ~isstruct(FnsToEvaluate.(AggVarNames{ff})) % usual
            temp=getAnonymousFnInputNames(FnsToEvaluate.(AggVarNames{ff}));
            FnInputNames={FnInputNames{:},temp{:}}; % Note, this will include the (d,aprime,a,z), but that is irrelevant to our current purposes
        else % FnsToEvaluate.(AggVarNames{ff}) is a structure, which denotes dependence on Names_i
            for ii=1:length(Names_i)
                if isfield(FnsToEvaluate.(AggVarNames{ff}), Names_i{ii}) % this Fn need not be defined for every ptype (matches PType_FnsToEvaluate convention)
                    temp=getAnonymousFnInputNames(FnsToEvaluate.(AggVarNames{ff}).(Names_i{ii}));
                    FnInputNames={FnInputNames{:},temp{:}}; % Note, this will include the (d,aprime,a,z), but that is irrelevant to our current purposes
                end
            end
        end
    end
end

FnInputNamesFns=FnInputNames; % the inputs of the FnsToEvaluate (only), to refuse a _tplus1 of an aggregate in them

%% Outputs of transpathoptions.CustomModelStats (FHorz transition paths) can be used with _tminus1 exactly as AggVars are
% (they are put into Parameters each period, just after the AggVars). Their names are only known once the fn has been
% run, so the user lists them in transpathoptions.CustomModelStatsNames.
if isfield(transpathoptions,'CustomModelStatsNames')
    AggVarNames=[AggVarNames(:); transpathoptions.CustomModelStatsNames(:)];
end

%% Get all the input names for GeneralEqmEqns [these are where we might find _tplus1, _tminus1 being used]
GEeqnNames=fieldnames(GeneralEqmEqns);
for gg=1:length(GEeqnNames)
    temp=getAnonymousFnInputNames(GeneralEqmEqns.(GEeqnNames{gg}));
    FnInputNames={FnInputNames{:},temp{:}}; % Note, this will include the (d,aprime,a,z), but that is irrelevant to our current purposes
end

%% Get all the input names for transpathoptions.intermediateEqns [these are evaluated alongside the GeneralEqmEqns, from the same Parameters, so _tplus1 and _tminus1 can be used in them too]
% Without this a _tminus1 or _tplus1 that appears only in an intermediate eqn is never set, and the
% path fails with a missing parameter. EvalFnOnTransPath_* pass simoptions here, which has no
% intermediateEqns, so for them this does nothing.
if isfield(transpathoptions,'intermediateEqns')
    intEqnNames=fieldnames(transpathoptions.intermediateEqns);
    for gg=1:length(intEqnNames)
        if isa(transpathoptions.intermediateEqns.(intEqnNames{gg}),'function_handle')
            temp=getAnonymousFnInputNames(transpathoptions.intermediateEqns.(intEqnNames{gg}));
            FnInputNames={FnInputNames{:},temp{:}};
        end
    end
end

%% Now, get rid of all the duplicates
FnInputNames=unique(FnInputNames);



%% Find any which are _tplus1 or _tminus1
tplus1Names={};
ntplus1=0;
tminus1Names={};
ntminus1=0;
for ii=1:length(FnInputNames)
    if length(FnInputNames{ii})>7
        temp=FnInputNames{ii};
        if strcmp(temp(end-6:end),'_tplus1')
            ntplus1=ntplus1+1;
            tplus1Names{ntplus1}=temp(1:end-7); % Drop the _tminus1 from name
        end
        if length(FnInputNames{ii})>8
            if strcmp(temp(end-7:end),'_tminus1')
                ntminus1=ntminus1+1;
                tminus1Names{ntminus1}=temp(1:end-8); % Drop the _tminus1 from name
            end
        end
    end
end

tplus1UsedAsPriceOrAggVar=zeros(ntplus1,1); % I replace the zeros with ones as I find them
tminus1UsedAsPriceOrAggVar=zeros(ntminus1,1); % I replace the zeros with ones as I find them
tplus1priceNames={}; ntplus1prices=0;
tminus1priceNames={}; ntminus1prices=0;
tminus1paramNames={}; ntminus1params=0;
tminus1AggVarsNames={}; ntminus1AggVars=0;
tplus1pricePathkk=[];

% Check that they are prices, otherwise error
% Note: the for-loop over PricePathNames has to be inside the loop over
% ntplus1 because we need to follow the ordering in ntplus1 when creating
% tplus1priceNames and tplus1pricePathkk
for ii=1:ntplus1
    for kk=1:length(PricePathNames)
        if strcmp(tplus1Names{ii},PricePathNames{kk})
            ntplus1prices=ntplus1prices+1;
            tplus1priceNames{ntplus1prices}=tplus1Names{ii};
            tplus1UsedAsPriceOrAggVar(ii)=1;
            tplus1pricePathkk(ntplus1prices)=kk; % indexed as tplus1priceNames (was by ii, the same thing while every _tplus1 had to be a price)
        end
    end
end
% _tplus1 of a ParamPath parameter in FnsToEvaluate, GeneralEqmEqns or intermediateEqns: the parameter in period t+1
% (period T at t=T-1). Kept apart from tplus1paramNames, which is the discount factor's (the value fn step's) own list.
tplus1paramNamesGE={}; ntplus1paramsGE=0;
for ii=1:ntplus1
    if tplus1UsedAsPriceOrAggVar(ii)==0
        for kk=1:length(ParamPathNames)
            if strcmp(tplus1Names{ii},ParamPathNames{kk})
                ntplus1paramsGE=ntplus1paramsGE+1;
                tplus1paramNamesGE{ntplus1paramsGE}=tplus1Names{ii};
                tplus1UsedAsPriceOrAggVar(ii)=1;
            end
        end
    end
end
% _tplus1 of an aggregate (in GeneralEqmEqns or intermediateEqns only): the aggregate in period t+1 (at t=T-1, the value in
% transpathoptions.finalvalues, which the transition path command checks for)
tplus1AggVarsNames={}; ntplus1AggVars=0;
for ii=1:ntplus1
    if tplus1UsedAsPriceOrAggVar(ii)==0
        for ff=1:length(AggVarNames)
            if strcmp(tplus1Names{ii},AggVarNames{ff})
                if any(strcmp([tplus1Names{ii},'_tplus1'],FnInputNamesFns))
                    error('FnsToEvaluate cannot use %s_tplus1: _tplus1 of an aggregate can only be used in GeneralEqmEqns and intermediateEqns (the FnsToEvaluate are evaluated before the next period aggregates exist). If the lead multiplies a FnsToEvaluate, e.g. %s_tplus1*a, use an intermediateEqn that multiplies the aggregate of a by %s_tplus1 instead',tplus1Names{ii},tplus1Names{ii},tplus1Names{ii})
                end
                ntplus1AggVars=ntplus1AggVars+1;
                tplus1AggVarsNames{ntplus1AggVars}=tplus1Names{ii};
                tplus1UsedAsPriceOrAggVar(ii)=1;
            end
        end
    end
end
for ii=1:ntminus1
    for kk=1:length(PricePathNames)
        if strcmp(tminus1Names{ii},PricePathNames{kk})
            ntminus1prices=ntminus1prices+1;
            tminus1priceNames{ntminus1prices}=tminus1Names{ii};
            tminus1UsedAsPriceOrAggVar(ii)=1;
        end
    end
end
for ii=1:ntminus1
    for kk=1:length(ParamPathNames)
        if strcmp(tminus1Names{ii},ParamPathNames{kk})
            ntminus1params=ntminus1params+1;
            tminus1paramNames{ntminus1params}=tminus1Names{ii};
            tminus1UsedAsPriceOrAggVar(ii)=1;
        end
    end
end
% With permanent types the aggregate is the one pooled across ptypes (or, in a general eqm condition
% that depends on ptype, the one conditional on ptype). Only TransitionPath_Case1_FHorz_PType handles
% these; the InfHorz and MixHorz PType transition paths error if use_tminus1AggVars=1.
for ii=1:ntminus1
    for ff=1:length(AggVarNames)
        if strcmp(tminus1Names{ii},AggVarNames{ff})
            ntminus1AggVars=ntminus1AggVars+1;
            tminus1AggVarsNames{ntminus1AggVars}=tminus1Names{ii};
            tminus1UsedAsPriceOrAggVar(ii)=1;
        end
    end
end
% Check that they have all been used, otherwise error
if prod(tplus1UsedAsPriceOrAggVar)==0
    error('FnsToEvaluate or GeneralEqmEqns are trying to use a _tplus1 input that is NEITHER a price, NOR a ParamPath parameter, NOR an aggregate (determined by FnsToEvaluate)')
elseif prod(tminus1UsedAsPriceOrAggVar)==0
    error('FnsToEvaluate or GeneralEqmEqns are trying to use a _tminus1 input that is NEITHER a price NOR an an aggregate (determined by FnsToEvaluate)')
end

%% ReturnFn and discount factor (used by the value fn step of a transition path)
if ~exist('ReturnFnParamNames','var')
    ReturnFnParamNames={};
end
if ~exist('DiscountFactorParamNames','var')
    DiscountFactorParamNames={};
end
tplus1paramNames={}; ntplus1params=0;
% The ReturnFn can not use _tplus1 (of anything)
for ii=1:length(ReturnFnParamNames)
    temp=ReturnFnParamNames{ii};
    if length(temp)>7 && strcmp(temp(end-6:end),'_tplus1')
        error('ReturnFn cannot use _tplus1 inputs (found %s); _tplus1 can only be used in the discount factor (DiscountFactorParamNames)',temp)
    end
end
% _tminus1 in the ReturnFn and the discount factor, and _tplus1 in the discount factor, must be of a price or a ParamPath parameter
VFlagNames=[ReturnFnParamNames(:); DiscountFactorParamNames(:)];
VFlagWhere=[repmat({'ReturnFn'},length(ReturnFnParamNames),1); repmat({'discount factor'},length(DiscountFactorParamNames),1)];
for ii=1:length(VFlagNames)
    temp=VFlagNames{ii};
    if length(temp)>8 && strcmp(temp(end-7:end),'_tminus1')
        basename=temp(1:end-8);
        if any(strcmp(basename,PricePathNames))
            if ~any(strcmp(basename,tminus1priceNames))
                ntminus1prices=ntminus1prices+1;
                tminus1priceNames{ntminus1prices}=basename;
            end
        elseif any(strcmp(basename,ParamPathNames))
            if ~any(strcmp(basename,tminus1paramNames))
                ntminus1params=ntminus1params+1;
                tminus1paramNames{ntminus1params}=basename;
            end
        else
            error('The %s uses %s, but %s is neither in PricePath nor in ParamPath (the %s can only use _tminus1 of a price or a ParamPath parameter; not of an aggregate variable, as the value fn is solved before the aggregates are known)',VFlagWhere{ii},temp,basename,VFlagWhere{ii})
        end
    elseif length(temp)>7 && strcmp(temp(end-6:end),'_tplus1') % only the discount factor gets here (ReturnFn errored above)
        basename=temp(1:end-7);
        if any(strcmp(basename,PricePathNames))
            if ~any(strcmp(basename,tplus1priceNames))
                ntplus1prices=ntplus1prices+1;
                tplus1priceNames{ntplus1prices}=basename;
                tplus1pricePathkk(ntplus1prices)=find(strcmp(basename,PricePathNames));
            end
        elseif any(strcmp(basename,ParamPathNames))
            if ~any(strcmp(basename,tplus1paramNames))
                ntplus1params=ntplus1params+1;
                tplus1paramNames{ntplus1params}=basename;
            end
        else
            error('The %s uses %s, but %s is neither in PricePath nor in ParamPath (the %s can only use _tplus1 of a price or a ParamPath parameter)',VFlagWhere{ii},temp,basename,VFlagWhere{ii})
        end
    end
end

%% _Etplus1 (uncertain transition paths only): name_Etplus1 is known at the node, the expectation over the children of name
% Allowed in GeneralEqmEqns and intermediateEqns (of a price, a ParamPath parameter or an aggregate) and in the ReturnFn (of a
% price or a ParamPath parameter); not in FnsToEvaluate. The discount factor's own name_Etplus1 is handled by the uncertain value
% fn step, which does not pass it here. A name_Etplus1 that is itself a price or a ParamPath parameter is just that (the segments
% of an uncertain path pass the node expectations to ValueFnOnTransPath this way). transpathoptions.uncertainpath (internal) is
% set by the uncertain transition path commands; everything else refuses _Etplus1. The base names are the 14th output.
if ~isfield(transpathoptions,'uncertainpath')
    transpathoptions.uncertainpath=0;
end
Etplus1Names={};
EtCheckNames=[FnInputNames(:); ReturnFnParamNames(:); DiscountFactorParamNames(:)];
for ii=1:length(EtCheckNames)
    temp=EtCheckNames{ii};
    if length(temp)>8 && strcmp(temp(end-7:end),'_Etplus1') && ~any(strcmp(temp,[PricePathNames(:);ParamPathNames(:)]))
        basename=temp(1:end-8);
        if any(strcmp(temp,FnInputNamesFns))
            error('FnsToEvaluate cannot use %s: _Etplus1 can only be used in GeneralEqmEqns, intermediateEqns and the ReturnFn',temp)
        end
        if transpathoptions.uncertainpath==0
            error('%s is used, but _Etplus1 (the expectation at the node over the next period''s values) only exists on uncertain transition paths; on a deterministic path use %s_tplus1',temp,basename)
        end
        if any(strcmp(temp,ReturnFnParamNames)) && ~any(strcmp(basename,[PricePathNames(:);ParamPathNames(:)]))
            error('The ReturnFn uses %s, but %s is neither in PricePath nor in ParamPath (the ReturnFn can only use _Etplus1 of a price or a ParamPath parameter; not of an aggregate variable, as the value fn is solved before the aggregates are known)',temp,basename)
        end
        if ~any(strcmp(basename,[PricePathNames(:);ParamPathNames(:);AggVarNames(:)]))
            error('%s is used, but %s is NEITHER a price, NOR a ParamPath parameter, NOR an aggregate (determined by FnsToEvaluate)',temp,basename)
        end
        if ~any(strcmp(basename,Etplus1Names))
            Etplus1Names=[Etplus1Names,{basename}];
        end
    end
end

%% Set the use_* flags, and (where relevant) check that initialvalues are present in transpathoptions
use_tplus1price=0;
if ~isempty(tplus1priceNames)
    use_tplus1price=1;
end
use_tplus1params=0;
if ~isempty(tplus1paramNames)
    use_tplus1params=1;
end
use_tminus1price=0;
if ~isempty(tminus1priceNames)
    use_tminus1price=1;
    for ii=1:length(tminus1priceNames)
        if ~isfield(transpathoptions,'initialvalues') || ~isfield(transpathoptions.initialvalues,tminus1priceNames{ii})
            error('Using %s as an input (to FnsToEvaluate, GeneralEqmEqns, ReturnFn or discount factor) but it is not in transpathoptions.initialvalues \n',tminus1priceNames{ii})
        end
    end
end
use_tminus1params=0;
if ~isempty(tminus1paramNames)
    use_tminus1params=1;
    for ii=1:length(tminus1paramNames)
        if ~isfield(transpathoptions,'initialvalues') || ~isfield(transpathoptions.initialvalues,tminus1paramNames{ii})
            error('Using %s as an input (to FnsToEvaluate, GeneralEqmEqns, ReturnFn or discount factor) but it is not in transpathoptions.initialvalues \n',tminus1paramNames{ii})
        end
    end
end
use_tminus1AggVars=0;
if ~isempty(tminus1AggVarsNames)
    use_tminus1AggVars=1;
    % The initial value can depend on ptype (a structure, or a vector of length N_i); that is left to the caller
    if iscell(tminus1AggVarsNames)
        for ii=1:length(tminus1AggVarsNames)
            if ~isfield(transpathoptions.initialvalues,tminus1AggVarsNames{ii})
                error('Using %s as an input (to FnsToEvaluate or GeneralEqmEqns) but it is not in transpathoptions.initialvalues \n',tminus1AggVarsNames{ii})
            end
        end
    end
end
% Note: I used this approach (rather than just creating _tplus1 and _tminus1 for everything) as it will be same computation.

if isfield(transpathoptions,'verbose') && transpathoptions.verbose==2
    fprintf('Info on what _tminus1 and _tplus1 have been detected')
    use_tplus1price
    use_tminus1price
    use_tminus1params
    use_tminus1AggVars
    % tplus1pricePathkk
end

end
