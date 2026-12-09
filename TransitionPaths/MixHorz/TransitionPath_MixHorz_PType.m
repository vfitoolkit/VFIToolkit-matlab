function varargout=TransitionPath_MixHorz_PType(PricePath0, ParamPath, T, V_final, AgentDist_initial, jequalOneDist, n_d, n_a, n_z, N_j, Names_i, d_grid,a_grid,z_grid, pi_z, ReturnFn, FnsToEvaluate, GeneralEqmEqns, Parameters, DiscountFactorParamNames, AgeWeightsParamNames, PTypeDistParamNames, transpathoptions, simoptions, vfoptions)
% This code will work for all transition paths except those that involve at
% change in the transition matrix pi_z (can handle a change in pi_z, but
% only if it is a 'surprise', not anticipated changes)
%
% PricePathOld is a structure with fields names being the Prices and each field containing a T-by-1 path.
% ParamPath is a structure with fields names being the parameter names of those parameters which change over the path and each field containing a T-by-1 path.

% transpathoptions.finaleqm (the final stationary general eqm solved jointly with the path) is so far only implemented by
% TransitionPath_Case1_FHorz, without permanent types
if exist('transpathoptions','var')==1 && isstruct(transpathoptions) && isfield(transpathoptions,'finaleqm')
    error('transpathoptions.finaleqm is not yet implemented for MixHorz transition paths (only by TransitionPath_Case1_FHorz, without permanent types)')
end
% Remark to self: No real need for T as input, as this is anyway the length of PricePathOld

% Create N_i so I can use it
if iscell(Names_i)
    N_i=length(Names_i);
else
    N_i=Names_i;
end


%% Check which transpathoptions have been used, set all others to defaults
if exist('transpathoptions','var')==0
    % transpathoptions.GEnewprice must be set explicitly, and means the same as in TransitionPath_InfHorz and
    % TransitionPath_Case1_FHorz_PType: =3 is the shooting algorithm (=2, Anderson acceleration, and =1,
    % quasi-Newton, are not implemented for a mixed-horizon transition path). There is deliberately no default.
    % GEnewprice=1 used to be the default here and meant that the GeneralEqmEqns were price-updating
    % formulae; that mode is gone.
    error('transpathoptions.GEnewprice must be set: =3 for the shooting algorithm')
else
    %Check transpathoptions for missing fields, if there are some fill them with the defaults
    if isfield(transpathoptions,'tolerance')
        error('Old transpathoptions.tolerance, has now been renamed and you should use transpathoptions.toleranceGEcondns instead')
    end
    if ~isfield(transpathoptions,'toleranceGEprices')
        transpathoptions.toleranceGEprices=Inf; % convergence criterion for GE prices, set =Inf to turn this off (it is off by default)
    end
    if ~isfield(transpathoptions,'toleranceGEcondns')
        transpathoptions.toleranceGEcondns=1e-4; % convergence criterion for GE condns
    end
    if ~isfield(transpathoptions,'multiGEcriterion')
        transpathoptions.multiGEcriterion=1;
    end
    if ~isfield(transpathoptions,'multiGEweights')
        transpathoptions.multiGEweights=ones(1,length(fieldnames(GeneralEqmEqns))); % One weight per general eqm eqn (the ptype-dependent ones get duplicated later)
    end
    if ~isfield(transpathoptions,'parallel')
        transpathoptions.parallel=1+(gpuDeviceCount>0);
    end
    if ~isfield(transpathoptions,'GEnewprice')
        % No default, see the comment in the branch above where transpathoptions is not given at all
        error('transpathoptions.GEnewprice must be set: =3 for the shooting algorithm')
    end
    if ~isfield(transpathoptions,'GEptype')
        transpathoptions.GEptype={}; %zeros(1,length(fieldnames(GeneralEqmEqns))); % 1 indicates that this general eqm condition is 'conditional on permanent type'
    end
    if ~isfield(transpathoptions,'PricePathptype_vectoroutput')
        transpathoptions.PricePathptype_vectoroutput=0; % PricePath that depends on ptype defaults to being output as a structure
    end
    if ~isfield(transpathoptions,'oldpathweight')
        transpathoptions.oldpathweight=0.9;
        % Note that when using transpathoptions.GEnewprice==3
        % Implicitly it is setting transpathoptions.oldpathweight=0
        % because the user anyway has to specify them as part of setup
    end
    if ~isfield(transpathoptions,'weightscheme')
        transpathoptions.weightscheme=1;
    end
    if ~isfield(transpathoptions,'Ttheta')
        transpathoptions.Ttheta=1;
    end
    if ~isfield(transpathoptions,'maxiter')
        transpathoptions.maxiter=1000;
    end
    if ~isfield(transpathoptions,'verbose')
        transpathoptions.verbose=0;
    end
    if ~isfield(transpathoptions,'graphpricepath')
        transpathoptions.graphpricepath=0; % 1: creates a graph of the 'current' price path which updates each iteration.
    end
    if ~isfield(transpathoptions,'graphaggvarspath')
        transpathoptions.graphaggvarspath=0; % 1: creates a graph of the 'current' aggregate variables which updates each iteration.
    end
    if ~isfield(transpathoptions,'graphGEcondns')
        transpathoptions.graphGEcondns=0;  % 1: creates a graph of the 'current' general eqm conditions which updates each iteration.
    end
    if ~isfield(transpathoptions,'historyofpricepath')
        transpathoptions.historyofpricepath=0;
    end
    if ~isfield(transpathoptions,'stockvars')
        transpathoptions.stockvars={}; % 'stockvars' are prices where you write '_tminus1' and it should cumulate (to there will be a general eqm eqn that relates the _tminus1 to the t for a price in PricePath)
    end
    if ~isfield(transpathoptions,'fastOLG')
        transpathoptions.fastOLG=0; % fastOLG is done as (a,j,z), rather than standard (a,z,j)
    end
    % fastOLG=2 (fastOLG for the local search sweeps, slowOLG for the full sweeps) needs vfoptions.localsearch
    if transpathoptions.fastOLG==2
        error('transpathoptions.fastOLG=2 (fastOLG for the local search sweeps, slowOLG for the full sweeps) requires vfoptions.localsearch, which is not yet implemented on a transition path with permanent types; use transpathoptions.fastOLG=0 or 1')
    end
    % transpathoptions.updateageweights %Don't declare if not being used
end

if transpathoptions.parallel~=2
    error('Sorry but transition paths are not implemented for cpu, you will need a gpu to use them')
end
if transpathoptions.GEnewprice==1
    error('transpathoptions.GEnewprice=1 (quasi-Newton) is not implemented for a mixed-horizon transition path, use =3 (the shooting algorithm)')
elseif transpathoptions.GEnewprice==2
    error('transpathoptions.GEnewprice=2 (Anderson acceleration) is not yet implemented for a mixed-horizon transition path, use =3 (the shooting algorithm)')
elseif transpathoptions.GEnewprice~=3
    error('transpathoptions.GEnewprice must be 3 (the shooting algorithm) for a mixed-horizon transition path')
end

%% Reformat transpathoptions.GEptype from cell of names into vector of 1s and 0s
if isempty(transpathoptions.GEptype)
    transpathoptions.GEptype=zeros(1,length(fieldnames(GeneralEqmEqns))); % 1 indicates that this general eqm condition is 'conditional on permanent type'
else
    temp=transpathoptions.GEptype;
    transpathoptions.GEptype=zeros(1,length(fieldnames(GeneralEqmEqns))); % 1 indicates that this general eqm condition is 'conditional on permanent type'
    GEeqnNames=fieldnames(GeneralEqmEqns);
    for gg1=1:length(temp)
        for gg2=1:length(GEeqnNames)
            if strcmp(temp{gg1},GEeqnNames{gg2})
                transpathoptions.GEptype(gg2)=1;
            end
        end
    end
end


%% Some internal commands require a few vfoptions and simoptions to be set
% Local search needs a reference carried across GE iterations and a verification sweep, which this
% solver does not have; its Step1 calls would reach a restricted search with no reference
if isfield(vfoptions,'localsearch')
    if isstruct(vfoptions.localsearch) || vfoptions.localsearch~=0
        error('vfoptions.localsearch is not yet implemented on a mixed-horizon transition path (email me if you want this)')
    end
end
vfoptions.EVpre=0; % Not actually an option that can be used here
if ~isfield(vfoptions,'verbose')
    vfoptions.verbose=0;
end
if ~isfield(vfoptions,'experienceasset')
    for ii=1:N_i
        vfoptions.experienceasset.(Names_i{ii})=0;
    end
else
    % User created vfoptions.PType.experienceasset; we have Names_i
    for ii=1:N_i
        if isfield(vfoptions.experienceasset, Names_i{ii})
            if ~isfield(vfoptions,'aprimeFn') || ~isfield(vfoptions.aprimeFn, Names_i{ii})
                error('To use an experience asset you must define vfoptions.aprimeFn')
            end
        else
            vfoptions.experienceasset.(Names_i{ii})=0;
        end
    end
end
if ~isfield(vfoptions,'lowmemory')
    for ii=1:N_i
        vfoptions.lowmemory.(Names_i{ii})=0;
    end
else
    % User created vfoptions.PType.lowmemory; we have Names_i
    for ii=1:N_i
        if ~isfield(vfoptions.lowmemory, Names_i{ii})
            vfoptions.lowmemory.(Names_i{ii})=0;
        end
    end
end

%% Get AgeWeights from Parameters
if isstruct(AgeWeightsParamNames)
    for ii=1:N_i
        try
            AgeWeights=Parameters.(AgeWeightsParamNames.(Names_i{ii}){1});
            if length(AgeWeights)~=N_j.(Names_i{ii})
                error('Ageweights does not have age-like length')
            else
                break
            end
        catch
            if ii==N_i
                error(['Failed to find parameter ', AgeWeightsParamNames.(Names_i{ii}){1}])
            end
        end
    end
else
    try
        AgeWeights=Parameters.(AgeWeightsParamNames{1});
    catch
        error(['Failed to find parameter ', AgeWeightsParamNames{1}])
    end
end
% Later, when creating PTypeStructure, we get the ptype-specific versions out of this and create an AgeWeights_T structure.

%%
[PricePath0,ParamPath,PricePathNames,ParamPathNames,PricePathSizeVec,ParamPathSizeVec,PricePathSizeVec_ii,ParamPathSizeVec_ii]=PricePathParamPath_MixHorz_StructToMatrix(PricePath0,ParamPath,N_j,T,N_i);

if transpathoptions.verbose>1
    PricePathNames
    ParamPathNames
end


%% Check some inputs
if isstruct(GeneralEqmEqns)
    if length(PricePathNames)~=length(fieldnames(GeneralEqmEqns))
        fprintf('length(PricePathNames)=%i and length(fieldnames(GeneralEqmEqns))=%i (relates to following error) \n', length(PricePathNames), length(fieldnames(GeneralEqmEqns)))
        error('Initial PricePath contains fewer variables than GeneralEqmEqns (structure) \n')
    end
else
    if length(PricePathNames)~=length(GeneralEqmEqns)
        error('Initial PricePath contains fewer variables than GeneralEqmEqns')
    end
end


%% Create PTypeStructure

% PTypeStructure.Names_i never really gets used. Just makes things easier
% to read when you are looking at PTypeStructure (which only ever exists
% internally to the VFI Toolkit)
if iscell(Names_i)
    PTypeStructure.Names_i=Names_i;
    PTypeStructure.N_i=length(Names_i);
else
    PTypeStructure.N_i=Names_i;
    PTypeStructure.Names_i={'ptype001'};
    for ii=2:PTypeStructure.N_i
        if ii<10
            PTypeStructure.Names_i{ii}=['ptype00',num2str(ii)];
        elseif ii<100
            PTypeStructure.Names_i{ii}=['ptype0',num2str(ii)];
        elseif ii<1000
            PTypeStructure.Names_i{ii}=['ptype',num2str(ii)];
        end
    end
end


%% Fill out all of PTypeStructure
PTypeStructure.FnsAndPTypeIndicator=zeros(length(FnsToEvaluate),PTypeStructure.N_i,'gpuArray');

if transpathoptions.verbose==1
    fprintf('Setting up the permanent types for transition \n')
end

for ii=1:PTypeStructure.N_i

    iistr=PTypeStructure.Names_i{ii};
    PTypeStructure.iistr{ii}=iistr;

    if exist('vfoptions','var') % vfoptions.verbose (allowed to depend on permanent type)
        PTypeStructure.(iistr).vfoptions=PType_Options(vfoptions,iistr); % some vfoptions will differ by permanent type, will clean these up as we go before they are passed
    end

    if exist('simoptions','var') % vfoptions.verbose (allowed to depend on permanent type)
        PTypeStructure.(iistr).simoptions=PType_Options(simoptions,iistr); % some simoptions will differ by permanent type, will clean these up as we go before they are passed
    end

    % Need to fill in some defaults
    PTypeStructure.(iistr).vfoptions.parallel=2; % hardcode
    PTypeStructure.(iistr).simoptions.parallel=2; % hardcode
    PTypeStructure.(iistr).simoptions.fastOLG=0; % hardcode TESTING
    if ~isfield(PTypeStructure.(iistr).vfoptions,'n_e')
        PTypeStructure.(iistr).n_e=0;
    else
        PTypeStructure.(iistr).n_e=PTypeStructure.(iistr).vfoptions.n_e;
    end
    if ~isfield(PTypeStructure.(iistr).vfoptions,'n_semiz')
        PTypeStructure.(iistr).vfoptions.n_semiz=0;
    end
    if ~isfield(PTypeStructure.(iistr).vfoptions,'divideandconquer')
        PTypeStructure.(iistr).vfoptions.divideandconquer=0; %default
    else
        if PTypeStructure.(iistr).vfoptions.divideandconquer==1
            if ~isfield(PTypeStructure.(iistr).vfoptions,'level1n')
                PTypeStructure.(iistr).vfoptions.level1n=floor(sqrt(n_a.(iistr)(1))); % default
            end
        end
    end
    if ~isfield(PTypeStructure.(iistr).vfoptions,'gridinterplayer')
        PTypeStructure.(iistr).vfoptions.gridinterplayer=0; %default
    end
    if ~isfield(PTypeStructure.(iistr).simoptions,'gridinterplayer')
        PTypeStructure.(iistr).simoptions.gridinterplayer=0; %default
    end
    % Model setup
    if ~isfield(PTypeStructure.(iistr).vfoptions,'exoticpreferences')
        PTypeStructure.(iistr).vfoptions.exoticpreferences='None'; % not yet implemented, so hardcodes None
    else
        if ~strcmp(PTypeStructure.(iistr).vfoptions.exoticpreferences,'None')
            error('transition paths cannot yet handle exoticpreferences')
        end
    end
    if ~isfield(PTypeStructure.(iistr).vfoptions,'experienceasset')
        PTypeStructure.(iistr).vfoptions.experienceasset=0;
    end
    if ~isfield(PTypeStructure.(iistr).simoptions,'experienceasset')
        PTypeStructure.(iistr).simoptions.experienceasset=0;
    end

    %% Go through everything which might be dependent on fixed type (PType)
    [PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).n_a,PTypeStructure.(iistr).d_grid,PTypeStructure.(iistr).a_grid]=PType_setup_da(iistr,n_d,n_a,d_grid,a_grid);
    PTypeStructure.(iistr).d_grid=gpuArray(PTypeStructure.(iistr).d_grid);
    PTypeStructure.(iistr).a_grid=gpuArray(PTypeStructure.(iistr).a_grid);
    PTypeStructure.(iistr).N_d=prod(PTypeStructure.(iistr).n_d);
    PTypeStructure.(iistr).N_a=prod(PTypeStructure.(iistr).n_a);
    if PTypeStructure.(iistr).n_d(1)==0
        PTypeStructure.(iistr).l_d=0;
    else
        PTypeStructure.(iistr).l_d=length(PTypeStructure.(iistr).n_d);
    end
    PTypeStructure.(iistr).l_a=length(PTypeStructure.(iistr).n_a);
    PTypeStructure.(iistr).l_aprime=PTypeStructure.(iistr).l_a;
    if PTypeStructure.(iistr).vfoptions.experienceasset>=1
        PTypeStructure.(iistr).l_aprime=PTypeStructure.(iistr).l_aprime-1;
    end

    % Horizon is determined via N_j
    if isstruct(N_j)
        PTypeStructure.(iistr).N_j=N_j.(iistr);
    else
        PTypeStructure.(iistr).N_j=N_j;
    end

    % Exogenous shocks
    [PTypeStructure.(iistr).n_z,PTypeStructure.(iistr).z_grid,PTypeStructure.(iistr).pi_z,PTypeStructure.(iistr).vfoptions]=PType_setup_ExogShocks(ii,iistr,N_i,n_z,z_grid,pi_z,PTypeStructure.(iistr).vfoptions,3);
    PTypeStructure.(iistr).z_grid=gpuArray(PTypeStructure.(iistr).z_grid);
    PTypeStructure.(iistr).N_z=prod(PTypeStructure.(iistr).n_z);
    % Without semi-exogenous states, vfoptions.lowmemory=2 loops over both z and e, so it needs both z and e (and there is no lowmemory=3)
    % With semi-exogenous states, lowmemory=2 also loops over semiz (jointly with z, or outside e), so it needs z or e
    % and lowmemory=3 is a joint loop over semiz and z with an inner loop over e, so it needs both z and e
    if prod(PTypeStructure.(iistr).vfoptions.n_semiz)==0
        if PTypeStructure.(iistr).vfoptions.lowmemory==2 && (PTypeStructure.(iistr).N_z==0 || prod(PTypeStructure.(iistr).n_e)==0)
            error('vfoptions.lowmemory=2 is only possible in models with both z and e (it loops over both), use vfoptions.lowmemory=1')
        elseif PTypeStructure.(iistr).vfoptions.lowmemory==3
            error('vfoptions.lowmemory=3 is only possible in models with semi-exogenous states, z and e (joint loop over semiz and z, inner loop over e), use vfoptions.lowmemory=1')
        end
    else
        if PTypeStructure.(iistr).vfoptions.lowmemory==2 && PTypeStructure.(iistr).N_z==0 && prod(PTypeStructure.(iistr).n_e)==0
            error('vfoptions.lowmemory=2 with semi-exogenous states is only possible in models with z or e (it loops over semiz together with them), use vfoptions.lowmemory=1 (which already loops over semiz)')
        elseif PTypeStructure.(iistr).vfoptions.lowmemory==3 && (PTypeStructure.(iistr).N_z==0 || prod(PTypeStructure.(iistr).n_e)==0)
            error('vfoptions.lowmemory=3 with semi-exogenous states is only possible in models with both z and e (joint loop over semiz and z, inner loop over e), use vfoptions.lowmemory=2')
        end
    end
    if PTypeStructure.(iistr).N_z==0
        PTypeStructure.(iistr).l_z=0;
    else
        PTypeStructure.(iistr).l_z=length(PTypeStructure.(iistr).n_z);
    end
    PTypeStructure.(iistr).N_e=prod(PTypeStructure.(iistr).n_e);
    if PTypeStructure.(iistr).N_e==0
        PTypeStructure.(iistr).l_e=0;
    else
        PTypeStructure.(iistr).l_e=length(PTypeStructure.(iistr).n_e);
    end

    if PTypeStructure.(iistr).vfoptions.experienceasset
        % Borrowed from TransitionPaths/InfHorz/TransitionPath_Case1.m
        % Split decision variables into the standard ones and the one relevant to the experience asset
        if isscalar(PTypeStructure.(iistr).n_d)
            PTypeStructure.(iistr).n_d1=0;
        else
            PTypeStructure.(iistr).n_d1=PTypeStructure.(iistr).n_d(1:end-1);
        end
        PTypeStructure.(iistr).n_d2=PTypeStructure.(iistr).n_d(end); % n_d2 is the decision variable that influences next period vale of the experience asset
        PTypeStructure.(iistr).d1_grid=PTypeStructure.(iistr).d_grid(1:sum(PTypeStructure.(iistr).n_d1));
        PTypeStructure.(iistr).d2_grid=PTypeStructure.(iistr).d_grid(sum(PTypeStructure.(iistr).n_d1)+1:end);
        % Split endogenous assets into the standard ones and the experience asset
        if isscalar(PTypeStructure.(iistr).n_a)
            PTypeStructure.(iistr).n_a1=0;
        else
            PTypeStructure.(iistr).n_a1=PTypeStructure.(iistr).n_a(1:end-1);
        end
        PTypeStructure.(iistr).n_a2=PTypeStructure.(iistr).n_a(end); % n_a2 is the experience asset
        PTypeStructure.(iistr).a1_grid=PTypeStructure.(iistr).a_grid(1:sum(PTypeStructure.(iistr).n_a1));
        PTypeStructure.(iistr).a2_grid=PTypeStructure.(iistr).a_grid(sum(PTypeStructure.(iistr).n_a1)+1:end);

        % aprimeFnParamNames in same fashion
        l_d2=length(PTypeStructure.(iistr).n_d2);
        l_a2=length(PTypeStructure.(iistr).n_a2);
        temp=getAnonymousFnInputNames(PTypeStructure.(iistr).vfoptions.aprimeFn);
        if length(temp)>(l_d2+l_a2)
            PTypeStructure.(iistr).aprimeFnParamNames={temp{l_d2+l_a2+1:end}}; % the first inputs will always be (d2,a2)
        else
            PTypeStructure.(iistr).aprimeFnParamNames={};
        end

        PTypeStructure.(iistr).N_a1=prod(PTypeStructure.(iistr).n_a1);

        % to be able to EvalFnsOnAgentDist using fastOLG we also need
        PTypeStructure.(iistr).a_gridvals=gpuArray(CreateGridvals(PTypeStructure.(iistr).n_a,PTypeStructure.(iistr).a_grid,1)); % a_grivdals is [N_a,l_a]
        % use fine grid for aprime_gridvals
        if PTypeStructure.(iistr).vfoptions.gridinterplayer==0
            PTypeStructure.(iistr).aprime_gridvals=PTypeStructure.(iistr).a_gridvals;
        elseif PTypeStructure.(iistr).vfoptions.gridinterplayer==1
            if isscalar(PTypeStructure.(iistr).n_a)
                n_aprime=PTypeStructure.(iistr).n_a+(PTypeStructure.(iistr).n_a-1)*PTypeStructure.(iistr).vfoptions.ngridinterp;
                aprime_grid=interp1(gpuArray(1:1:PTypeStructure.(iistr).N_a)',PTypeStructure.(iistr).a_grid,gpuArray(linspace(1,PTypeStructure.(iistr).N_a,n_aprime))');
                PTypeStructure.(iistr).aprime_gridvals=CreateGridvals(n_aprime,aprime_grid,1);
            else
                a1_grid=PTypeStructure.(iistr).a_grid(1:PTypeStructure.(iistr).n_a(1));
                n_a1prime=PTypeStructure.(iistr).n_a(1)+(PTypeStructure.(iistr).n_a(1)-1)*PTypeStructure.(iistr).vfoptions.ngridinterp;
                n_aprime=[n_a1prime,PTypeStructure.(iistr).n_a(2:end)];
                a1prime_grid=interp1(gpuArray(1:1:PTypeStructure.(iistr).n_a(1))',a1_grid,gpuArray(linspace(1,PTypeStructure.(iistr).n_a(1),n_a1prime))');
                aprime_grid=[a1prime_grid; PTypeStructure.(iistr).a_grid(PTypeStructure.(iistr).n_a(1)+1:end)];
                PTypeStructure.(iistr).aprime_gridvals=CreateGridvals(n_aprime,aprime_grid,1);
            end
        end
        PTypeStructure.(iistr).d_gridvals=CreateGridvals(PTypeStructure.(iistr).n_d,gpuArray(PTypeStructure.(iistr).d_grid),1);
        % if N_d==0
        %     PTypeStructure.(iistr).daprime_gridvals=gpuArray(PTypeStructure.(iistr).a_gridvals);
        % else
        %     PTypeStructure.(iistr).daprime_gridvals=gpuArray([kron(ones(N_a,1),CreateGridvals(PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).d_grid,1)), kron(PTypeStructure.(iistr).a_gridvals,ones(PTypeStructure.(iistr).N_d,1))]); % daprime_gridvals is [N_d*N_aprime,l_d+l_aprime]
        % end
    else
        % to be able to EvalFnsOnAgentDist using fastOLG we also need
        PTypeStructure.(iistr).a_gridvals=gpuArray(CreateGridvals(PTypeStructure.(iistr).n_a,PTypeStructure.(iistr).a_grid,1)); % a_grivdals is [N_a,l_a]
        % use fine grid for aprime_gridvals
        if PTypeStructure.(iistr).vfoptions.gridinterplayer==0
            PTypeStructure.(iistr).aprime_gridvals=PTypeStructure.(iistr).a_gridvals;
        elseif PTypeStructure.(iistr).vfoptions.gridinterplayer==1
            if isscalar(PTypeStructure.(iistr).n_a)
                n_aprime=PTypeStructure.(iistr).n_a+(PTypeStructure.(iistr).n_a-1)*PTypeStructure.(iistr).vfoptions.ngridinterp;
                aprime_grid=interp1(gpuArray(1:1:PTypeStructure.(iistr).N_a)',PTypeStructure.(iistr).a_grid,gpuArray(linspace(1,PTypeStructure.(iistr).N_a,n_aprime))');
                PTypeStructure.(iistr).aprime_gridvals=CreateGridvals(n_aprime,aprime_grid,1);
            else
                a1_grid=PTypeStructure.(iistr).a_grid(1:PTypeStructure.(iistr).n_a(1));
                n_a1prime=PTypeStructure.(iistr).n_a(1)+(PTypeStructure.(iistr).n_a(1)-1)*PTypeStructure.(iistr).vfoptions.ngridinterp;
                n_aprime=[n_a1prime,PTypeStructure.(iistr).n_a(2:end)];
                a1prime_grid=interp1(gpuArray(1:1:PTypeStructure.(iistr).n_a(1))',a1_grid,gpuArray(linspace(1,PTypeStructure.(iistr).n_a(1),n_a1prime))');
                aprime_grid=[a1prime_grid; PTypeStructure.(iistr).a_grid(PTypeStructure.(iistr).n_a(1)+1:end)];
                PTypeStructure.(iistr).aprime_gridvals=CreateGridvals(n_aprime,aprime_grid,1);
            end
        end
        PTypeStructure.(iistr).d_gridvals=CreateGridvals(PTypeStructure.(iistr).n_d,gpuArray(PTypeStructure.(iistr).d_grid),1);
        % if N_d==0
        %     PTypeStructure.(iistr).daprime_gridvals=gpuArray(PTypeStructure.(iistr).a_gridvals);
        % else
        %     PTypeStructure.(iistr).daprime_gridvals=gpuArray([kron(ones(N_a,1),CreateGridvals(PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).d_grid,1)), kron(PTypeStructure.(iistr).a_gridvals,ones(PTypeStructure.(iistr).N_d,1))]); % daprime_gridvals is [N_d*N_aprime,l_d+l_aprime]
        % end
    end

    [PTypeStructure.(iistr).ReturnFn, PTypeStructure.(iistr).DiscountFactorParamNames]=PType_setup_ReturnFnDiscountFactor(iistr,ReturnFn,DiscountFactorParamNames);

    % Parameters are allowed to be given as structure, or as vector/matrix (in terms of their dependence on permanent type).
    % So go through each of these in term.
    % ie. Parameters.alpha=[0;1]; or Parameters.alpha.ptype1=0; Parameters.alpha.ptype2=1;
    PTypeStructure.(iistr).Parameters=Parameters;
    FullParamNames=fieldnames(Parameters); % all the different parameters
    nFields=length(FullParamNames);
    for kField=1:nFields
        if isa(Parameters.(FullParamNames{kField}), 'struct') % Check the current parameter for permanent type in structure form
            % Check if this parameter is used for the current permanent type (it may or may not be, some parameters are only used be a subset of permanent types)
            if isfield(Parameters.(FullParamNames{kField}),iistr)
                PTypeStructure.(iistr).Parameters.(FullParamNames{kField})=Parameters.(FullParamNames{kField}).(iistr);
            end
        elseif sum(size(Parameters.(FullParamNames{kField}))==PTypeStructure.N_i)>=1 % Check for permanent type in vector/matrix form.
            temp=Parameters.(FullParamNames{kField});
            [~,ptypedim]=max(size(Parameters.(FullParamNames{kField}))==PTypeStructure.N_i); % Parameters as vector/matrix can be at most two dimensional, figure out which relates to PType, it should be the row dimension, if it is not then give a warning.
            if ptypedim==1
                PTypeStructure.(iistr).Parameters.(FullParamNames{kField})=temp(ii,:);
            elseif ptypedim==2
                if ~strcmp(FullParamNames{kField},PTypeDistParamNames{1})
                    sprintf('Possible Warning: some parameters appear to have been imputted with dependence on permanent type indexed by column rather than row \n')
                    sprintf(['Specifically, parameter: ', FullParamNames{kField}, ' \n'])
                    sprintf('(it is possible this is just a coincidence of number of columns) \n')
                    dbstack
                end
            end
        end
    end
    % THIS TREATMENT OF PARAMETERS COULD BE IMPROVED TO BETTER DETECT INPUT SHAPE ERRORS.
    PTypeStructure.ParametersRaw=Parameters; % For use in General eqm conditions (as we might want them across ptypes for some purposes)

    % Implement new way of handling ReturnFn inputs (note l_d, l_a, l_z are just created for this and then not used for anything else later)
    if PTypeStructure.(iistr).n_d(1)==0
        l_d=0;
    else
        l_d=length(PTypeStructure.(iistr).n_d);
    end
    if PTypeStructure.(iistr).vfoptions.experienceasset
        l_aprime=length(PTypeStructure.(iistr).n_a1);
        l_a=l_aprime+length(PTypeStructure.(iistr).n_a2);
    else
        l_aprime=length(PTypeStructure.(iistr).n_a);
        l_a=l_aprime;
    end
    l_z=length(PTypeStructure.(iistr).n_z);
    if PTypeStructure.(iistr).N_z==0
        l_z=0;
    end
    if isfield(PTypeStructure.(iistr).vfoptions,'SemiExoStateFn')
        l_z=l_z+length(PTypeStructure.(iistr).vfoptions.n_semiz);
    end
    l_e=0;
    if isfield(PTypeStructure.(iistr).vfoptions,'n_e')
        if PTypeStructure.(iistr).vfoptions.n_e(1)~=0
            l_e=length(PTypeStructure.(iistr).vfoptions.n_e);
        end
    end
    %% Implement new way of handling ReturnFn inputs
    ReturnFnParamNames=ReturnFnParamNamesFn(PTypeStructure.(iistr).ReturnFn,PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).n_a,PTypeStructure.(iistr).n_z,PTypeStructure.(iistr).N_j,PTypeStructure.(iistr).vfoptions,Parameters,[PricePathNames(:);ParamPathNames(:)]); % path names, so that a X_tminus1 gets the not-yet-implemented refusal below rather than a missing-parameter error
    PTypeStructure.(iistr).ReturnFnParamNames=ReturnFnParamNames;
    % _tminus1/_tplus1 of a price or ParamPath parameter in the ReturnFn or discount factor is not yet implemented for MixHorz
    % (its value fn steps are not given the names, so they would be read as fixed parameters)
    VFnLagNames=[ReturnFnParamNames(:); PTypeStructure.(iistr).DiscountFactorParamNames(:)];
    for pp=1:length(VFnLagNames)
        if length(VFnLagNames{pp})>8 && strcmp(VFnLagNames{pp}(end-7:end),'_tminus1') && any(strcmp(VFnLagNames{pp}(1:end-8),[PricePathNames(:);ParamPathNames(:)]))
            error('The ReturnFn or discount factor of permanent type %s uses %s, but _tminus1/_tplus1 in the ReturnFn or discount factor is not yet implemented for MixHorz transition paths',iistr,VFnLagNames{pp})
        elseif length(VFnLagNames{pp})>7 && strcmp(VFnLagNames{pp}(end-6:end),'_tplus1') && any(strcmp(VFnLagNames{pp}(1:end-7),[PricePathNames(:);ParamPathNames(:)]))
            error('The ReturnFn or discount factor of permanent type %s uses %s, but _tminus1/_tplus1 in the ReturnFn or discount factor is not yet implemented for MixHorz transition paths',iistr,VFnLagNames{pp})
        end
    end


    %% Figure out which functions are actually relevant to the present PType. And then change to FnsToEvaluate as cell so that it is not being recomputed all the time
    % Only the relevant ones need to be evaluated.
    % The dependence of FnsToEvaluateFn and FnsToEvaluateFnParamNames are necessarily the same.
    % Initialised as an empty structure, not {}: a ptype that none of the FnsToEvaluate apply to keeps it empty, and the
    % fieldnames below must then give {} rather than error
    PTypeStructure.(iistr).FnsToEvaluate=struct();
    PTypeStructure.(iistr).FnsToEvaluateParamNames=struct('Names',{});

    FnNames=fieldnames(FnsToEvaluate);
    PTypeStructure.numFnsToEvaluate=length(fieldnames(FnsToEvaluate));
    PTypeStructure.(iistr).WhichFnsForCurrentPType=zeros(PTypeStructure.numFnsToEvaluate,1);
    jj=1; % jj indexes the FnsToEvaluate that are relevant to the current PType
    for kk=1:PTypeStructure.numFnsToEvaluate
        if isstruct(FnsToEvaluate.(FnNames{kk}))
            if isfield(FnsToEvaluate.(FnNames{kk}), iistr)
                PTypeStructure.(iistr).FnsToEvaluate.(FnNames{kk})=FnsToEvaluate.(FnNames{kk}).(iistr);
                % % Figure out FnsToEvaluateParamNames
                % temp=getAnonymousFnInputNames(FnsToEvaluate.(FnNames{kk}).(iistr));
                % PTypeStructure.(iistr).FnsToEvaluateParamNames(jj).Names={temp{l_d+l_a+l_a+l_z+l_e+1:end}}; % the first inputs will always be (d,aprime,a,z)
                PTypeStructure.(iistr).WhichFnsForCurrentPType(kk)=jj; jj=jj+1;
                PTypeStructure.FnsAndPTypeIndicator(kk,ii)=1;
                % else
                %  % do nothing as this FnToEvaluate is not relevant for the current PType
                % % Implicitly, PTypeStructure.(iistr).WhichFnsForCurrentPType(kk)=0
            end
        else
            % If the Fn is not a structure (if it is a function) it is assumed to be relevant to all PTypes.
            PTypeStructure.(iistr).FnsToEvaluate.(FnNames{kk})=FnsToEvaluate.(FnNames{kk});
            % Figure out FnsToEvaluateParamNames
            temp=getAnonymousFnInputNames(FnsToEvaluate.(FnNames{kk}));
            PTypeStructure.(iistr).FnsToEvaluateParamNames(jj).Names={temp{l_d+l_aprime+l_a+l_z+l_e+1:end}}; % the first inputs will always be (d,aprime,a,z)
            PTypeStructure.(iistr).WhichFnsForCurrentPType(kk)=jj; jj=jj+1;
            PTypeStructure.FnsAndPTypeIndicator(kk,ii)=1;
        end
    end

    % Now that all the relevant FnsToEvaluate for type ii are in PTypeStructure.(iistr).FnsToEvaluate
    PTypeStructure.(iistr).l_daprime=PTypeStructure.(iistr).l_d+PTypeStructure.(iistr).l_aprime;
    PTypeStructure.(iistr).AggVarNames=fieldnames(PTypeStructure.(iistr).FnsToEvaluate);
    PTypeStructure.(iistr).FnsToEvaluateCell=cell(1,length(PTypeStructure.(iistr).AggVarNames));
    for ff=1:length(PTypeStructure.(iistr).AggVarNames)
        temp=getAnonymousFnInputNames(PTypeStructure.(iistr).FnsToEvaluate.(PTypeStructure.(iistr).AggVarNames{ff}));
        if length(temp)>(PTypeStructure.(iistr).l_daprime+PTypeStructure.(iistr).l_a+PTypeStructure.(iistr).l_z+PTypeStructure.(iistr).l_e)
            PTypeStructure.(iistr).FnsToEvaluateParamNames(ff).Names={temp{PTypeStructure.(iistr).l_daprime+PTypeStructure.(iistr).l_a+PTypeStructure.(iistr).l_z+PTypeStructure.(iistr).l_e+1:end}}; % the first inputs will always be (d,aprime,a,z)
        else
            PTypeStructure.(iistr).FnsToEvaluateParamNames(ff).Names={};
        end
        PTypeStructure.(iistr).FnsToEvaluateCell{ff}=PTypeStructure.(iistr).FnsToEvaluate.(PTypeStructure.(iistr).AggVarNames{ff});
    end
    % Change FnsToEvaluate out of structure form, but want to still create AggVars as a structure
    PTypeStructure.(iistr).simoptions.outputasstructure=1;


    %% Set up exogenous shock processes
    if isfinite(PTypeStructure.(iistr).N_j)
        [PTypeStructure.(iistr).z_gridvals_J, PTypeStructure.(iistr).pi_z_J, PTypeStructure.(iistr).pi_z_J_sim, PTypeStructure.(iistr).e_gridvals_J, PTypeStructure.(iistr).pi_e_J, PTypeStructure.(iistr).pi_e_J_sim, PTypeStructure.(iistr).ze_gridvals_J_fastOLG, transpathoptions, PTypeStructure.(iistr).simoptions]=ExogShockSetup_FHorz_TPath(PTypeStructure.(iistr).n_z,PTypeStructure.(iistr).z_grid,PTypeStructure.(iistr).pi_z,PTypeStructure.(iistr).N_a,PTypeStructure.(iistr).N_j,T,PTypeStructure.(iistr).Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,transpathoptions,PTypeStructure.(iistr).simoptions,4);
        % Convert z and e to age-dependent joint-grids and transtion matrix
        % output: z_gridvals_J, pi_z_J, e_gridvals_J, pi_e_J, transpathoptions,vfoptions,simoptions
    else
        [PTypeStructure.(iistr).z_gridvals, PTypeStructure.(iistr).pi_z, PTypeStructure.(iistr).pi_z_sparse, PTypeStructure.(iistr).e_gridvals, PTypeStructure.(iistr).pi_e, PTypeStructure.(iistr).pi_e_sparse, PTypeStructure.(iistr).ze_gridvals, transpathoptions, PTypeStructure.(iistr).simoptions]=ExogShockSetup_InfHorz_TPath(PTypeStructure.(iistr).n_z,PTypeStructure.(iistr).z_grid,PTypeStructure.(iistr).pi_z,PTypeStructure.(iistr).Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,T,transpathoptions,PTypeStructure.(iistr).simoptions,4);
    end

    %% If using any non-standard endogenous states, setup for those
    if isfinite(PTypeStructure.(iistr).N_j)
        [PTypeStructure.(iistr).vfoptions,PTypeStructure.(iistr).simoptions]=SetupNonStandardEndoStates_FHorz_TPath(PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).n_a,PTypeStructure.(iistr).d_grid,PTypeStructure.(iistr).a_grid,PTypeStructure.(iistr).vfoptions,PTypeStructure.(iistr).simoptions);
    else
        [PTypeStructure.(iistr).vfoptions,PTypeStructure.(iistr).simoptions]=SetupNonStandardEndoStates_InfHorz_TPath(PTypeStructure.(iistr).n_d,PTypeStructure.(iistr).n_a,PTypeStructure.(iistr).d_grid,PTypeStructure.(iistr).a_grid,PTypeStructure.(iistr).vfoptions,PTypeStructure.(iistr).simoptions);
    end

    %% Organise V_final and AgentDist_initial
    % The sizes of this ptype (the code below was written with them as plain variables)
    N_a=PTypeStructure.(iistr).N_a;
    N_z=PTypeStructure.(iistr).N_z;
    N_e=PTypeStructure.(iistr).N_e;
    % Reshape V_final
    N_j_temp=PTypeStructure.(iistr).N_j;
    if ~isfinite(N_j_temp)
        % If no z, then N_z=1 here
        V_final.(iistr)=reshape(V_final.(iistr),[N_a,max(N_z,1)]);
    else
        if N_z==0
            if N_e==0
                V_final.(iistr)=reshape(V_final.(iistr),[N_a,N_j_temp]);
            else
                V_final.(iistr)=reshape(V_final.(iistr),[N_a,N_e,N_j_temp]);
            end
        else
            if N_e==0
                V_final.(iistr)=reshape(V_final.(iistr),[N_a,N_z,N_j_temp]);
            else
                V_final.(iistr)=reshape(V_final.(iistr),[N_a,N_z,N_e,N_j_temp]);
            end
        end
        if transpathoptions.fastOLG==1
            if N_z==0
                if N_e==0
                    % Already reshaped
                    % V_final.(iistr)=reshape(V_final.(iistr),[N_a,N_j_temp]);
                else
                    V_final.(iistr)=reshape(permute(V_final.(iistr),[1,3,2]),[N_a*N_j_temp,N_e]);
                end
            else
                if N_e==0
                    V_final.(iistr)=reshape(permute(V_final.(iistr),[1,3,2]),[N_a*N_j_temp,N_z]);
                else
                    V_final.(iistr)=reshape(permute(V_final.(iistr),[1,4,2,3]),[N_a*N_j_temp,N_z,N_e]);
                end
            end
        end
    end
    % Reshape AgentDist_initial and turn AgeWeights_T into appropriate size so that we can always just do AgentDist.*AgeWeights
    % Note when simoptions.fastOLG==1 we have shapes of [N_a*N_j_temp*whatever,1-or-N_e] instead of [N_a,whatever-and-maybe-N_e,N_j_temp]
    AgentDist_init=AgentDist_initial.(iistr);
    if isfinite(PTypeStructure.(iistr).N_j)
        N_j_temp=PTypeStructure.(iistr).N_j;
        if N_z==0
            if N_e==0
                AgentDist_init=reshape(AgentDist_init,[N_a,N_j_temp]); % if simoptions.fastOLG==0
                AgeWeights_init=sum(AgentDist_init,1); % [1,N_j]
                if PTypeStructure.(iistr).simoptions.fastOLG
                    AgentDist_init=reshape(AgentDist_init,[N_a*N_j_temp,1]);
                    AgeWeights_init=repelem(AgeWeights_init',N_a,1);
                end
            else
                AgentDist_init=reshape(AgentDist_init,[N_a*N_e,N_j_temp]); % if simoptions.fastOLG==0
                AgeWeights_init=sum(AgentDist_init,1); % [1,N_j]
                if PTypeStructure.(iistr).simoptions.fastOLG % simoptions.fastOLG==1, so AgentDist is treated as : (a,j,z)-by-1
                    AgentDist_init=reshape(permute(reshape(AgentDist_init,[N_a,N_e,N_j_temp]),[1,3,2]),[N_a*N_j_temp,N_e]);
                    AgeWeights_init=repelem(AgeWeights_init',N_a,1);
                end
            end
        else
            if N_e==0
                AgentDist_init=reshape(AgentDist_init,[N_a*N_z,N_j_temp]); % if simoptions.fastOLG==0
                AgeWeights_init=sum(AgentDist_init,1); % [1,N_j]
                if PTypeStructure.(iistr).simoptions.fastOLG % simoptions.fastOLG==1, so AgentDist is treated as : (a,j,z)-by-1
                    AgentDist_init=reshape(permute(reshape(AgentDist_init,[N_a,N_z,N_j_temp]),[1,3,2]),[N_a*N_j_temp*N_z,1]);
                    AgeWeights_init=repelem(AgeWeights_init',N_a,1);
                end
            else
                AgentDist_init=reshape(AgentDist_init,[N_a*N_z*N_e,N_j_temp]); % if simoptions.fastOLG==0
                AgeWeights_init=sum(AgentDist_init,1); % [1,N_j]
                if PTypeStructure.(iistr).simoptions.fastOLG % simoptions.fastOLG==1, so AgentDist is treated as : (a,j,z)-by-1
                    AgentDist_init=reshape(permute(reshape(AgentDist_init,[N_a,N_z,N_e,N_j_temp]),[1,4,2,3]),[N_a*N_j_temp*N_z,N_e]);
                    AgeWeights_init=repelem(AgeWeights_init',N_a,1);
                end
            end
        end

        % Get AgeWeights and switch into the transpathoptions.ageweightstrivial=0 setup (and this is what subfns hardcode when doing PTypes)
        % It is assumed there is only one Age Weight Parameter (name))
        % AgeWeights_T is (a,j,z)-by-T (create as N_j-by-T to start, then switch)
        if isstruct(AgeWeights)
            AgeWeights_ii=AgeWeights.(iistr);
            if all(size(AgeWeights_ii)==[N_j_temp,1])
                % Does not depend on transition path period
                PTypeStructure.(iistr).AgeWeights_T=gather(AgeWeights_ii.*ones(1,T));
            elseif all(size(AgeWeights_ii)==[1,N_j_temp])
                % Does not depend on transition path period
                PTypeStructure.(iistr).AgeWeights_T=gather(AgeWeights_ii'.*ones(1,T));
            else
                fprintf('Following error applies to agent permanent type: %s \n',iistr)
                error('The age weights parameter seems to be the wrong size')
            end
        else % not a structure, so must apply to all permanent types
            if all(size(AgeWeights)==[N_j_temp,1])
                % Does not depend on transition path period
                PTypeStructure.(iistr).AgeWeights_T=gather(AgeWeights.*ones(1,T));
            elseif all(size(AgeWeights)==[1,N_j_temp])
                % Does not depend on transition path period
                PTypeStructure.(iistr).AgeWeights_T=gather(AgeWeights'.*ones(1,T));
            else
                error('The age weights parameter seems to be the wrong size')
            end
        end

        %% Set up jequalOneDist_T.(iistr) [hardcodes transpathoptions.trivialjequalonedist=0]
        if ~isstruct(jequalOneDist)
            jequalOneDist_temp=gpuArray(jequalOneDist);
        else % jequalOneDist is a structure
            jequalOneDist_temp=gpuArray(jequalOneDist.(iistr));
        end
        % Check if jequalOneDistPath is a path or not (and reshape appropriately)
        temp=size(jequalOneDist_temp);
        if temp(end)==T % jequalOneDist depends on T
            transpathoptions.(iistr).trivialjequalonedist=0;
            if N_z==0
                if N_e==0
                    jequalOneDist_temp=reshape(jequalOneDist_temp,[N_a,T]);
                else
                    jequalOneDist_temp=reshape(jequalOneDist_temp,[N_a*N_e,T]); % simoptions.fastOLG==1
                end
            else
                if N_e==0
                    jequalOneDist_temp=reshape(jequalOneDist_temp,[N_a*N_z,T]); % simoptions.fastOLG==1
                else
                    jequalOneDist_temp=reshape(jequalOneDist_temp,[N_a*N_z*N_e,T]); % simoptions.fastOLG==1
                end
            end
            PTypeStructure.(iistr).jequalOneDist_T=jequalOneDist_temp;
        else
            transpathoptions.(iistr).trivialjequalonedist=1;
            if N_z==0
                if N_e==0
                    jequalOneDist_temp=reshape(jequalOneDist_temp,[N_a,1]);
                else
                    jequalOneDist_temp=reshape(jequalOneDist_temp,[N_a*N_e,1]); % simoptions.fastOLG==1
                end
            else
                if N_e==0
                    jequalOneDist_temp=reshape(jequalOneDist_temp,[N_a*N_z,1]); % simoptions.fastOLG==1
                else
                    jequalOneDist_temp=reshape(jequalOneDist_temp,[N_a*N_z*N_e,1]); % simoptions.fastOLG==1 (how different than simoptions.fastOLG==0?)
                end
            end
            PTypeStructure.(iistr).jequalOneDist=jequalOneDist_temp;
        end

        % Check ParamPath to see if the AgeWeights vary over the transition
        % (and overwrite PTypeStructure.(iistr).AgeWeights_T if it does)
        if isstruct(AgeWeightsParamNames)
            temp=strcmp(ParamPathNames,AgeWeightsParamNames.(iistr){1});
        else
            temp=strcmp(ParamPathNames,AgeWeightsParamNames{1});
        end
        if any(temp)
            transpathoptions.ageweightstrivial=0; % AgeWeights vary over the transition
            [~,kk]=max(temp); % Get index for the AgeWeightsParamNames{1} in ParamPathNames
            % Create AgeWeights_T
            PTypeStructure.(iistr).AgeWeights_T=ParamPath(:,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk))'; % This will always be N_j-by-T (as transpose)
            % Note: still leave it in ParamPath just in case it is used in AggVars or somesuch
        end

        % Because ptypes hardcodes transpathoptions.ageweightstrivial=0, we need
        if PTypeStructure.(iistr).simoptions.fastOLG==1
            if N_z==0
                PTypeStructure.(iistr).AgeWeights_T=repelem(PTypeStructure.(iistr).AgeWeights_T,N_a,1); % simoptions.fastOLG=1 so this is (a,j)-by-1
            else
                PTypeStructure.(iistr).AgeWeights_T=repmat(repelem(PTypeStructure.(iistr).AgeWeights_T,N_a,1),N_z,1); % simoptions.fastOLG=1 so this is (a,j,z)-by-1
            end
        end
    else % InfHorz case
        if N_z==0
            AgentDist_init=reshape(AgentDist_init,[N_a,1]);
        else
            AgentDist_init=reshape(AgentDist_init,[N_a*N_z,1]);
        end
    end

    AgentDist_initial.(iistr)=AgentDist_init;
    clear AgentDist_init

    %% Which parts of ParamPath and PricePath relate to ptype ii
    % Some ParamPath and PricePath parameters may depend on ptype
    PTypeStructure.(iistr).RelevantPricePath=ones(1,size(PricePath0,2)); % start will all relevant
    for pp=1:length(PricePathNames)
        if PricePathSizeVec(2,pp)-PricePathSizeVec(1,pp)+1==PTypeStructure.N_i
            % This depends on ii, so only keep the ii-th one
            PTypeStructure.(iistr).RelevantPricePath(PricePathSizeVec(1,pp):PricePathSizeVec(2,pp))=zeros(1,PTypeStructure.N_i);
            PTypeStructure.(iistr).RelevantPricePath(PricePathSizeVec(1,pp)+ii-1)=1;
        end
    end
    PTypeStructure.(iistr).RelevantPricePath=logical(PTypeStructure.(iistr).RelevantPricePath); % logical, so easier to use later
    PTypeStructure.(iistr).RelevantParamPath=ones(1,size(ParamPath,2)); % start will all relevant
    for pp=1:length(ParamPathNames)
        if ParamPathSizeVec(2,pp)-ParamPathSizeVec(1,pp)+1==PTypeStructure.N_i
            % This depends on ii, so only keep the ii-th one
            PTypeStructure.(iistr).RelevantParamPath(ParamPathSizeVec(1,pp):ParamPathSizeVec(2,pp))=zeros(1,PTypeStructure.N_i);
            PTypeStructure.(iistr).RelevantParamPath(ParamPathSizeVec(1,pp)+ii-1)=1;
        end
    end
    PTypeStructure.(iistr).RelevantParamPath=logical(PTypeStructure.(iistr).RelevantParamPath); % logical, so easier to use later


    if ii==1
        PTypeStructure.PricePath_Idependsonptype=zeros(1,length(PricePathNames));
        for pp=1:length(PricePathNames)
            if PricePathSizeVec(2,pp)-PricePathSizeVec(1,pp)+1==PTypeStructure.N_i
                PTypeStructure.PricePath_Idependsonptype(pp)=1; % This depends on ii
            end
        end
        PTypeStructure.ParamPath_Idependsonptype=zeros(1,length(ParamPathNames));
        for pp=1:length(ParamPathNames)
            if ParamPathSizeVec(2,pp)-ParamPathSizeVec(1,pp)+1==PTypeStructure.N_i
                PTypeStructure.ParamPath_Idependsonptype(pp)=1; % This depends on ii
            end
        end
    end
end

%% If using intermediateEqns, switch from structure to cell setup
transpathoptions.useintermediateEqns=0;
if isfield(transpathoptions,'intermediateEqns')
    transpathoptions.useintermediateEqns=1;
    intEqnNames=fieldnames(transpathoptions.intermediateEqns);
    nIntEqns=length(intEqnNames);

    transpathoptions.intermediateEqnsCell=cell(1,nIntEqns);
    for gg=1:nIntEqns
        temp=getAnonymousFnInputNames(transpathoptions.intermediateEqns.(intEqnNames{gg}));
        transpathoptions.intermediateEqnParamNames(gg).Names=temp;
        transpathoptions.intermediateEqnsCell{gg}=transpathoptions.intermediateEqns.(intEqnNames{gg});
    end
    % Now:
    %  transpathoptions.intermediateEqns is still the structure
    %  transpathoptions.intermediateEqnsCell is cell
    %  transpathoptions.intermediateEqnParamNames(gg).Names contains the names
end

%% GE eqns, switch from structure to cell setup
GEeqnNames=fieldnames(GeneralEqmEqns);
nGeneralEqmEqns=length(GEeqnNames);
nGeneralEqmEqns_acrossptypes=sum(transpathoptions.GEptype==0)+N_i*sum(transpathoptions.GEptype==1);
% transpathoptions.multiGEweights is one weight per general eqm eqn. A general eqm condition that
% depends on ptype is evaluated once per ptype and so occupies N_i consecutive entries of
% GEcondnPath, in eqn order, so duplicate its weight N_i times to line the two up.
if ~all(transpathoptions.GEptype==0)
    transpathoptions.multiGEweights=repelem(transpathoptions.multiGEweights,1+(N_i-1)*(transpathoptions.GEptype==1));
end

GeneralEqmEqnsCell=cell(1,nGeneralEqmEqns);
for gg=1:nGeneralEqmEqns
    temp=getAnonymousFnInputNames(GeneralEqmEqns.(GEeqnNames{gg}));
    GeneralEqmEqnParamNames(gg).Names=temp;
    GeneralEqmEqnsCell{gg}=GeneralEqmEqns.(GEeqnNames{gg});
end
% Now:
%  GeneralEqmEqns is still the structure
%  GeneralEqmEqnsCell is cell
%  GeneralEqmEqnParamNames(ff).Names contains the names



if transpathoptions.verbose==1
    fprintf('Completed setup, beginning transition computation \n')
end


%% If using a shooting algorithm, set that up
transpathoptions=setupGEnewprice3_shooting(transpathoptions,GeneralEqmEqns,PricePathNames,N_i,PricePathSizeVec);

%% Check if using _tminus1 and/or _tplus1 variables, and update PTypeStructure
[tplus1priceNames,tminus1priceNames,tminus1AggVarsNames,tminus1paramNames,tplus1pricePathkk,use_tplus1price,use_tminus1price,use_tminus1params,use_tminus1AggVars,~,~,tplus1paramNamesGE,tplus1AggVarsNames]=inputsFindtplus1tminus1(FnsToEvaluate,GeneralEqmEqns,PricePathNames,ParamPathNames,Names_i,transpathoptions);
% _tplus1 of an aggregate (in GeneralEqmEqns or intermediateEqns) is only implemented for transition paths without permanent types
% that are not uncertain (TransitionPath_InfHorz, TransitionPath_Case1_FHorz)
if ~isempty(tplus1AggVarsNames)
    error('GeneralEqmEqns or intermediateEqns use %s_tplus1, but _tplus1 of an aggregate is not yet implemented for MixHorz transition paths',tplus1AggVarsNames{1})
end
% _tplus1 of a ParamPath parameter in FnsToEvaluate, GeneralEqmEqns or intermediateEqns is not yet implemented for MixHorz
if ~isempty(tplus1paramNamesGE)
    error('FnsToEvaluate or GeneralEqmEqns use %s_tplus1, but _tplus1 of a ParamPath parameter is not yet implemented for MixHorz transition paths',tplus1paramNamesGE{1})
end
% _tminus1 of an aggregate variable is only implemented for the FHorz transition path with permanent types
if use_tminus1AggVars==1
    error('_tminus1 of an aggregate variable (%s) is not yet implemented for MixHorz transition paths with permanent types (email me if you want this)',tminus1AggVarsNames{1})
end
if isstruct(tminus1AggVarsNames)
    AggVarsPTypes=fieldnames(tminus1AggVarsNames);
    for ii=1:length(AggVarsPTypes)
        PTypeStructure.(AggVarsPTypes{ii}).tminus1AggVarsNames=tminus1AggVarsNames.(AggVarsPTypes{ii});
    end
    % inputsFindtplus1tminus1 only validates the cell form of tminus1AggVarsNames; validate struct form here.
    for nn=1:length(AggVarsPTypes)
        for ii=1:length(tminus1AggVarsNames.(AggVarsPTypes{nn}))
            if ~isfield(transpathoptions.initialvalues,tminus1AggVarsNames.(AggVarsPTypes{nn}){ii})
                error('Using %s as an input (to FnsToEvaluate or GeneralEqmEqns) but it is not in transpathoptions.initialvalues \n',tminus1AggVarsNames.(AggVarsPTypes{nn}){ii})
            end
        end
    end
end

% Following lines remove transpathoptions.stockvars from tminus1priceNames, and update use_tminus1price if necessary
if ~isempty(transpathoptions.stockvars)
    use_stockvars=1;
    stockvarsNames=transpathoptions.stockvars;
    transpathoptions=rmfield(transpathoptions,'stockvars');


    % how to find stockvars in PricePathNames
    stockvarsInPricePathNames=zeros(length(stockvarsNames),1); %% the pp index in PricePathNames that corresponds to each stockvar
    for kk=1:length(stockvarsNames)
        % throw error if the stockvar is not in PriceParamNames
        if ~any(strcmp(stockvarsNames{kk},PricePathNames))
            fprintf('Following error relates to stockvar: %s \n', stockvarsNames{kk})
            error('Cannot use a transpathoptions.stockvar which is not in PricePath')
        end
        % otherwise, find the matching index
        for pp=1:length(PricePathNames)
            if strcmp(stockvarsNames{kk},PricePathNames{pp})
                stockvarsInPricePathNames(kk)=pp;
            end
        end
    end

    % remove from stockvars from tminus1priceNames [stockvars have _tminus1 in name, but they 'cumulate' so have to be treated separately]
    for pp=1:length(stockvarsNames)
        if ~any(strcmp(stockvarsNames{pp},tminus1priceNames))
            error('transpathoptions.stockvars must appear as prices that are used with _tminus1')
        else
            tminus1priceNames(strcmp(tminus1priceNames, stockvarsNames{pp})) = [];
        end
    end
    if isempty(tminus1priceNames)
        use_tminus1price=0; % (was use_tminus1params=0, which switched off a lagged ParamPath parameter instead)
    end
else
    use_stockvars=0;
    stockvarsNames=[];
    stockvarsInPricePathNames=[];
end

if use_stockvars==1
    error('Cannot yet use ptype for stockvars')
    % stockvars does not yet work with ptype because in the _shooting command the tt loop over V, Dist, AggVars is done separately from the tt loop over GE condns. Need to rework so that they are all in one tt loop.
end


if transpathoptions.verbose>=1
    transpathoptions
end

%% Shooting algorithm (GEnewprice=3, the only one implemented here; checked above)
if transpathoptions.GEnewprice==3
    % For permanent types, there is just one shooting command,
    % because things like z,e, and fastOLG, as well as ExpAsset are handled on a per-PType basis (to permit that they differ across ptype)
    [PricePath,GEcondnPathmatrix]=TransitionPath_MixHorz_PType_shooting(PricePath0, PricePathNames, ParamPath, ParamPathNames, T, V_final, AgentDist_initial, FnsToEvaluate, GeneralEqmEqns, PricePathSizeVec, ParamPathSizeVec, PricePathSizeVec_ii, ParamPathSizeVec_ii, GEeqnNames,nGeneralEqmEqns,nGeneralEqmEqns_acrossptypes,GeneralEqmEqnsCell,GeneralEqmEqnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, use_stockvars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, stockvarsNames, stockvarsInPricePathNames, transpathoptions, PTypeStructure);

    % Switch the solution into structure for output.
    pp_indexinpricepath=zeros(1,length(PricePathNames));
    pp_c=0;
    for pp=1:length(PricePathNames)
        if PTypeStructure.PricePath_Idependsonptype(pp)==0
            pp_c=pp_c+1;
            pp_indexinpricepath(pp)=pp_c;
        else
            pp_c=pp_c+1;
            pp_indexinpricepath(pp)=pp_c;
            pp_c=pp_c+(PTypeStructure.N_i-1);
        end
    end

    for pp=1:length(PricePathNames)
        if PTypeStructure.PricePath_Idependsonptype(pp)==0
            PricePathStruct.(PricePathNames{pp})=PricePath(:,pp_indexinpricepath(pp));
        else
            if transpathoptions.PricePathptype_vectoroutput==1
                PricePathStruct.(PricePathNames{pp})=PricePath(:,pp_indexinpricepath(pp):pp_indexinpricepath(pp)+PTypeStructure.N_i-1);
            elseif transpathoptions.PricePathptype_vectoroutput==0
                for ii=1:N_i
                    PricePathStruct.(PricePathNames{pp}).(Names_i{ii})=PricePath(:,pp_indexinpricepath(pp)+ii-1);
                end
            end
        end
    end
    % GEcondnPath: a general eqm condition that depends on ptype (transpathoptions.GEptype) has N_i columns,
    % one per ptype, in eqn order, and is output as a structure with one path per ptype
    gg_c=0;
    for gg=1:length(GEeqnNames)
        if transpathoptions.GEptype(gg)==0
            gg_c=gg_c+1;
            GEcondnPath.(GEeqnNames{gg})=GEcondnPathmatrix(:,gg_c)';
        else
            for ii=1:N_i
                gg_c=gg_c+1;
                GEcondnPath.(GEeqnNames{gg}).(PTypeStructure.Names_i{ii})=GEcondnPathmatrix(:,gg_c)';
            end
        end
    end


    if nargout==1
        varargout={PricePathStruct};
    elseif nargout==2
        varargout={PricePathStruct,GEcondnPath};
    end

    return
end


end