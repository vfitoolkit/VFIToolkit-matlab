function ReturnFnParamNames=ReturnFnParamNamesFn(ReturnFn,n_d,n_a,n_z,N_j,vfoptions,Parameters,TPathNames)
% TPathNames is an optional input, used only by transition paths: the names of the prices and the ParamPath parameters,
% [PricePathNames(:); ParamPathNames(:)]. A ReturnFn input X_tminus1 with X in TPathNames is the lag of a price or ParamPath
% parameter, which the transition path sets each period (from the path, or from transpathoptions.initialvalues in period 1),
% so it need not be in Parameters. Everything else is checked against Parameters as usual.
if ~exist('TPathNames','var')
    TPathNames={};
end

if isempty(N_j) % N_j is optional input
    N_j=0; % Infinite horizon
end

if n_d(1)==0
    l_d=0;
else
    l_d=length(n_d);
end
if n_a(1)==0
    l_a=0;
else
    l_a=length(n_a);
end
l_aprime=l_a;

%% Exogenous states
l_z=length(n_z); % markov
if prod(n_z)==0
    l_z=0;
end
l_semizze=l_z;
if isfield(vfoptions,'n_semiz') && prod(vfoptions.n_semiz)>0 % semi-exogenous markov
    l_semizze=l_semizze+length(vfoptions.n_semiz);
end
if isfield(vfoptions,'n_e') && prod(vfoptions.n_e)>0 % iid
    l_semizze=l_semizze+length(vfoptions.n_e);
end

%% Endogenous states
if isfield(vfoptions,'experienceasset')
    % One of the endogenous states should only be counted once.
    l_aprime=l_aprime-vfoptions.experienceasset;
end
if isfield(vfoptions,'experienceassetz')
    % One of the endogenous states should only be counted once.
    l_aprime=l_aprime-vfoptions.experienceassetz;
end
if isfield(vfoptions,'experienceassete')
    % One of the endogenous states should only be counted once.
    l_aprime=l_aprime-vfoptions.experienceassete;
end
if isfield(vfoptions,'experienceassetze')
    % One of the endogenous states should only be counted once.
    l_aprime=l_aprime-vfoptions.experienceassetze;
end
if isfield(vfoptions,'experienceassetu')
    % One of the endogenous states should only be counted once.
    l_aprime=l_aprime-vfoptions.experienceassetu;
end
if isfield(vfoptions,'experienceassetsemiz')
    % One of the endogenous states should only be counted once.
    l_aprime=l_aprime-vfoptions.experienceassetsemiz;
end
if isfield(vfoptions,'riskyasset')
    % One of the endogenous states should only be counted once.
    l_aprime=l_aprime-vfoptions.riskyasset;
end
if isfield(vfoptions,'residualasset')
    % One of the endogenous states should only be counted once.
    l_aprime=l_aprime-vfoptions.residualasset;
end
if isfield(vfoptions,'inheritanceasset')
    % One of the endogenous states should only be counted once.
    l_aprime=l_aprime-vfoptions.inheritanceasset;
end
if isfield(vfoptions,'refine_d')
    % Remove d2
    l_d=l_d-vfoptions.refine_d(2);
end


%% Figure out ReturnFnParamNames from ReturnFn
temp=getAnonymousFnInputNames(ReturnFn);
if length(temp)>(l_d+l_aprime+l_a+l_semizze) % This is largely pointless, the ReturnFn is always going to have some parameters
    ReturnFnParamNames={temp{l_d+l_aprime+l_a+l_semizze+1:end}}; % the first inputs will always be (d,aprime,a,z,e)
else
    ReturnFnParamNames={};
end

% Decided to do the check of the parameters to here.
% Inputs to ReturnFn should all be in Parameters, and should either be scalar or age-dependent
for pp=1:length(ReturnFnParamNames)
    if length(ReturnFnParamNames{pp})>8 && strcmp(ReturnFnParamNames{pp}(end-7:end),'_tminus1') && any(strcmp(ReturnFnParamNames{pp}(1:end-8),TPathNames))
        % lag of a price or ParamPath parameter on a transition path (set by the transition path, not read from Parameters)
    elseif ~isfield(Parameters,ReturnFnParamNames{pp})
        error(['Cannot find the parameter ',ReturnFnParamNames{pp}, ' in the Parameters structure (it is needed as an input to the ReturnFn)'])
    else
        if isscalar(Parameters.(ReturnFnParamNames{pp}))
            %  scalar is fine
        elseif all(size(Parameters.(ReturnFnParamNames{pp}))==[1,N_j]) || all(size(Parameters.(ReturnFnParamNames{pp}))==[N_j,1])
            % age-dependent vector is fine
        else
            error(['The parameter ',ReturnFnParamNames{pp}, ' must be scalar or age-dependent (check the size of this parameter; it is needed as an input to the ReturnFn)'])
        end
    end
end


end
