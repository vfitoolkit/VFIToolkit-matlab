function varargout=ValueFnOnTransPath_Case1_FHorz(PricePath, ParamPath, T, V_final, Policy_final, Parameters, n_d, n_a, n_z, N_j, d_grid, a_grid,z_grid, pi_z, DiscountFactorParamNames, ReturnFn, transpathoptions, vfoptions)
% transpathoptions, vfoptions are optional inputs

%%
% The ReturnFn can use _tminus1 (not _tplus1), and the discount factor _tplus1 and _tminus1, of prices and ParamPath
% parameters; a _tminus1 in period 1 is transpathoptions.initialvalues.<name>.

%% Check which transpathoptions have been used, set all others to defaults
if exist('transpathoptions','var')==0
    disp('No transpathoptions given, using defaults')
    % If transpathoptions is not given, just use all the defaults
    transpathoptions.fastOLG=0;
    transpathoptions.verbose=0;
else
    % Check transpathoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(transpathoptions,'fastOLG')
        transpathoptions.fastOLG=0;
    end
    if ~isfield(transpathoptions,'verbose')
        transpathoptions.verbose=0;
    end
end
transpathoptions.parallel=2; % transition path requires GPU


%% Check which vfoptions have been used, set all others to defaults
if ~exist('vfoptions','var')
    error('You must provide vfoptions when doing transition paths')
else
    % Check vfoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(vfoptions,'divideandconquer')
        vfoptions.divideandconquer=0;
    elseif vfoptions.divideandconquer==1
        if ~isfield(vfoptions,'level1n')
            if isscalar(n_a)
                vfoptions.level1n=floor(sqrt(n_a(1)));
            elseif length(n_a)==2
                vfoptions.level1n=[floor(sqrt(n_a(1))),n_a(2)]; % default DC2A: level1n(2)==n_a(2) triggers DC2A branch
            end
        end
    end
    if ~isfield(vfoptions,'gridinterplayer')
        vfoptions.gridinterplayer=0;
    elseif vfoptions.gridinterplayer==1
        if ~isfield(vfoptions,'ngridinterp')
            error('You have vfoptions.gridinterplayer, so must also set vfoptions.ngridinterp')
        end
    end
    if ~isfield(vfoptions,'lowmemory')
        vfoptions.lowmemory=0;
    end
    if ~isfield(vfoptions,'verbose')
        vfoptions.verbose=0;
    end
    % Model setup
    if ~isfield(vfoptions,'exoticpreferences')
        vfoptions.exoticpreferences='None';
    end
    if strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic')
        % For QH on a transition path, V_final is the carry-state from the final ss:
        % Naive => Valt; Sophisticated => Vunderbar (which the FHorz QH wrapper aliases
        % as Valt). In both cases pass the 3rd output of ValueFnIter_Case1_FHorz with
        % vfoptions.exoticpreferences='QuasiHyperbolic' as V_final. Caller may also
        % request ValtPath (and Policyalt-Path for Naive) via additional outputs.
        if ~isfield(vfoptions,'quasi_hyperbolic')
            vfoptions.quasi_hyperbolic='Naive';
        elseif ~strcmp(vfoptions.quasi_hyperbolic,'Naive') && ~strcmp(vfoptions.quasi_hyperbolic,'Sophisticated')
            error('When using Quasi-Hyperbolic discounting vfoptions.quasi_hyperbolic must be either Naive or Sophisticated \n')
        end
        if ~isfield(vfoptions,'QHadditionaldiscount')
            error('You must declare vfoptions.QHadditionaldiscount when using quasi-hyperbolic discounting (vfoptions.exoticpreferences=QuasiHyperbolic)')
        elseif ~ischar(vfoptions.QHadditionaldiscount)
            error('vfoptions.QHadditionaldiscount must be the name of the additional discount parameter, given as a character vector such as ''beta0''')
        end
        % Read the additional discount factor once here; the TPath subcodes take it from vfoptions.beta0.
        vfoptions.beta0=Parameters.(vfoptions.QHadditionaldiscount);
        if ~isscalar(vfoptions.beta0)
            error('The quasi-hyperbolic additional discount factor (the parameter named by vfoptions.QHadditionaldiscount) must be a scalar; it cannot depend on age')
        end
    end
    if ~isfield(vfoptions,'experienceasset')
        vfoptions.experienceasset=0;
    elseif vfoptions.experienceasset>=1
        if isfield(vfoptions,'level1n')
            vfoptions.level1n=vfoptions.level1n(1);
        end
    end
    if ~isfield(vfoptions,'experienceassetz')
        vfoptions.experienceassetz=0;
    elseif vfoptions.experienceassetz>=1
        if isfield(vfoptions,'level1n')
            vfoptions.level1n=vfoptions.level1n(1);
        end
    end
    % Exogenous shocks
    if ~isfield(vfoptions,'n_e')
        vfoptions.n_e=0;
    end
    if ~isfield(vfoptions,'n_semiz')
        vfoptions.n_semiz=0;
    end
end
vfoptions.parallel=2; % transition path requires GPU
vfoptions.EVpre=0; % =1 is used by 'Matched Expecations Path', for TPath we want =0 (this relates to details of fastOLG=1 value fn code)

%% Local search is IGNORED here at vfoptions.localsearch=1, the value the TPath solver uses
% As in ValueFnOnTransPath_InfHorz. This command's output IS the welfare numbers and the agent
% distribution, and a single backward pass has no verification sweep to certify a restricted answer
% against, nor any reference to centre it on (the dispatcher's fallback is a window around staying put,
% which would silently restrict every period). Users pass the same vfoptions to the TPath command and to
% this one, so localsearch=1 is ignored with a warning rather than refused.
% localsearch=2 FORCES IT, as in InfHorz, for a caller who has seen the warning and accepts that this pass
% is uncertified (and for the test bank). The reference is left empty, so the dispatchers centre every
% window on staying put: nothing in this command carries a reference from one period to the next.
if isfield(vfoptions,'localsearch')
    if vfoptions.localsearch==1
        warning('ValueFnOnTransPath_Case1_FHorz: vfoptions.localsearch=1 is IGNORED here and the value function is solved without it, as this single backward pass has nothing to certify a restricted search against. Set vfoptions.localsearch=2 to force the restricted search anyway.')
        vfoptions.localsearch=0;
    elseif vfoptions.localsearch==2
        vfoptions.localsearch=1; % forced, deliberately, by a caller who asked twice
        if ~isfield(vfoptions,'nlocalsearch')
            error('When using vfoptions.localsearch=2 you must set vfoptions.nlocalsearch')
        end
        if vfoptions.nlocalsearch<1
            error('vfoptions.nlocalsearch must be at least 1')
        end
        if n_a(1)<2*vfoptions.nlocalsearch+1
            error('vfoptions.nlocalsearch is too large for the grid: need n_a>=2*nlocalsearch+1')
        end
        % The quasi-hyperbolic branch below calls its own single steps, bypassing the dispatchers, so without
        % this the option would be silently ignored. The semi-exogenous branch calls the semi-exogenous
        % dispatchers, which do the local search (per (d1,d2)); the experience asset branches call the
        % experience asset dispatchers, which do it over a1prime (per (d1,d2)), with the window around staying
        % put in a1. The restricted sweeps have no lowmemory branch, and the dispatchers zero it.
        if ~strcmp(vfoptions.exoticpreferences,'None') && ~strcmp(vfoptions.exoticpreferences,'EpsteinZin')
            error('vfoptions.localsearch is not implemented with exoticpreferences other than EpsteinZin')
        end
        % Two endogenous states: the window is over the first, conditional on (a2prime,a2)
        if length(n_a)>2
            error('vfoptions.localsearch is only implemented for one or two endogenous states')
        end
    elseif vfoptions.localsearch~=0
        error('vfoptions.localsearch must be 0, 1 (ignored here, with a warning) or 2 (forced)')
    end
end


%% transpathoptions.fastOLG=2 (TransitionPath_Case1_FHorz: fastOLG for the local search sweeps, slowOLG for the
% full sweeps). This command's single pass is a full sweep, so =2 is solved as fastOLG=0; when local search is
% forced (vfoptions.localsearch=2, now 1) it is a restricted sweep, so =2 is solved as fastOLG=1.
fastOLGwas2=(transpathoptions.fastOLG==2); % the reference of the internal option below is then in the fastOLG layout
if transpathoptions.fastOLG==2
    transpathoptions.fastOLG=0;
    if isfield(vfoptions,'localsearch')
        if vfoptions.localsearch==1
            transpathoptions.fastOLG=1;
        end
    end
end

%% Combinations that are not implemented on a transition path
% These must error rather than fall through: the dispatches below key off
% vfoptions.experienceasset/experienceassetz and vfoptions.n_semiz only, so anything
% else silently reaches the standard-endogenous-state code and returns the wrong model.
if ~isfield(vfoptions,'riskyasset')
    vfoptions.riskyasset=0;
elseif vfoptions.riskyasset>=1
    error('vfoptions.riskyasset is not yet implemented on a transition path (email me if you want this)')
end
if ~isfield(vfoptions,'residualasset')
    vfoptions.residualasset=0;
elseif vfoptions.residualasset>=1
    error('vfoptions.residualasset is not yet implemented on a transition path (email me if you want this)')
end
% Divide-and-conquer and the grid interpolation layer handle three or four standard endogenous states
% in ValueFnIter_Case1_FHorz, but not yet on a transition path
if (vfoptions.divideandconquer==1 || vfoptions.gridinterplayer==1) && length(n_a)>2 && vfoptions.experienceasset==0 && vfoptions.experienceassetz==0
    error('On a transition path, vfoptions.divideandconquer=1 and vfoptions.gridinterplayer=1 only allow one or two standard endogenous states (you have length(n_a)>2)')
end
% The transition path experience asset codes only have DC1/GI1 (one standard endogenous state) single steps
if (vfoptions.divideandconquer==1 || vfoptions.gridinterplayer==1) && length(n_a)>2 && (vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1)
    error('On a transition path, vfoptions.divideandconquer=1 and vfoptions.gridinterplayer=1 with an experience asset only allow one standard endogenous state (you have length(n_a)>2, the last being the experience asset)')
end
% The semiz-with-experienceasset and semiz-with-QuasiHyperbolic guards live in their own
% dispatch blocks further down, beside the call they are protecting.

%% Epstein-Zin preferences
% The option checks and defaults, done once here. The Epstein-Zin constants depend on each period's
% parameters (risk aversion, the EIS and the survival probabilities may all move along the path, on the
% ParamPath) and are rebuilt every period by ValueFnIter_FHorz_TPath_SingleStep_EpsteinZin. See
% ValueFnIter_FHorz_EpsteinZin for the formulation. V_final is the V of the final stationary solve
% (ValueFnIter_Case1_FHorz with the same vfoptions).
if strcmp(vfoptions.exoticpreferences,'EpsteinZin')
    if prod(vfoptions.n_semiz)>0
        error('Epstein-Zin preferences together with a semi-exogenous state are not yet implemented on a transition path (email me if you want this)')
    end
    if vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1
        error('Epstein-Zin preferences together with an experience asset are not yet implemented on a transition path (email me if you want this)')
    end
    if ~isscalar(n_a)
        error('Epstein-Zin preferences with two endogenous states are not yet implemented on a transition path (email me if you want this)')
    end
    if ~isfield(vfoptions,'EZriskaversion')
        error('When using Epstein-Zin preferences you must declare vfoptions.EZriskaversion (coefficient controlling risk aversion)')
    end
    if ~isfield(vfoptions,'EZutils')
        vfoptions.EZutils=1; % Use EZ preferences with general utility function (0 gives traditional EZ with exogenous labor)
    end
    if vfoptions.EZutils==1
        if ~isfield(vfoptions,'EZpositiveutility')
            warning('Using Epstein-Zin preferences it is assumed the utility/return function is negative valued, if not you need to set vfoptions.EZpositiveutility=1')
            vfoptions.EZpositiveutility=0; % User did not specify. Guess that it is negative as most common things (like CES) are negative valued.
        end
    else
        % Traditional EZ preferences requires you to specify the EIS parameter
        if ~isfield(vfoptions,'EZeis')
            error('When using Epstein-Zin preferences you must declare vfoptions.EZeis (elasticity of intertemporal substitution)')
        end
    end
    if ~isfield(vfoptions,'EZoneminusbeta')
        vfoptions.EZoneminusbeta=0; % default essentially does nothing
        %=1 Put a (1-beta)* term on the this period return
        %=2 Put a (1-sj*beta)* term on the this period return
    end
    if vfoptions.EZutils==0
        % Risk aversion and the EIS, in Parameters and, where they move along the path, on the ParamPath
        crisk=Parameters.(vfoptions.EZriskaversion);
        if isfield(ParamPath,vfoptions.EZriskaversion)
            crisk=[crisk(:); ParamPath.(vfoptions.EZriskaversion)(:)];
        end
        ceis=Parameters.(vfoptions.EZeis);
        if isfield(ParamPath,vfoptions.EZeis)
            ceis=[ceis(:); ParamPath.(vfoptions.EZeis)(:)];
        end
        if any(crisk<1)
            error('Cannot use EZriskaversion parameter less than one (must be risk averse) with Epstein-Zin preferences')
        end
        if any(ceis<=0)
            error('Cannot use EZeis parameter less than zero with Epstein-Zin preferences')
        end
        if any(ceis==1)
            error('Cannot use EZeis parameter equal to one with Epstein-Zin preferences (look at formula, it would mean having to raise to the power of zero; you can always put 0.99 or 1.01)')
        end
    end
    % Survival probabilities: of length N_j, in Parameters and in every period of the ParamPath
    if isfield(vfoptions,'survivalprobability')
        if any(strcmp(DiscountFactorParamNames,vfoptions.survivalprobability))
            warning('You have set vfoptions.survivalprobability=''%s'' and also put ''%s'' in DiscountFactorParamNames. With Epstein-Zin preferences the conditional survival probability should only be declared via vfoptions.survivalprobability (EZ treats it specially); remove it from DiscountFactorParamNames.',vfoptions.survivalprobability,vfoptions.survivalprobability)
        end
        if length(Parameters.(vfoptions.survivalprobability))~=N_j
            error('Survival probabilities (the parameter named by vfoptions.survivalprobability) must be of the same length as N_j')
        end
        if isfield(ParamPath,vfoptions.survivalprobability)
            if numel(ParamPath.(vfoptions.survivalprobability))~=N_j*T
                error('Survival probabilities on the ParamPath (the parameter named by vfoptions.survivalprobability) must be N_j-by-T: those of every age, in every period')
            end
        end
    elseif isfield(vfoptions,'WarmGlowBequestsFn')
        warning('You have used vfoptions.WarmGlowBequestsFn, but have not set vfoptions.survivalprobability, it is assumed you only want to have the warm-glow at the end of the final period')
    end
    if isfield(vfoptions,'WarmGlowBequestsFn')
        temp=getAnonymousFnInputNames(vfoptions.WarmGlowBequestsFn);
        vfoptions.WarmGlowBequestsFnParamsNames={temp{2:end}}; % the first input is aprime
    end
    if prod(n_z)==0 && prod(vfoptions.n_e)==0
        warning('Epstein-Zin preferences do not make much sense without any shocks (the certainty-equivalent is the identity), unless all you want is a reference for what happens in your model without shocks; solving anyway')
    end
end


%% Internally PricePath is matrix of size T-by-'number of prices'.
% ParamPath is matrix of size T-by-'number of parameters that change over the transition path'.
[PricePath,ParamPath,PricePathNames,ParamPathNames,PricePathSizeVec,ParamPathSizeVec]=PricePathParamPath_FHorz_StructToMatrix(PricePath,ParamPath,N_j,T);

%% Make sure all the relevant inputs are GPU arrays (not standard arrays)
pi_z=gpuArray(pi_z);
d_grid=gpuArray(d_grid);
a_grid=gpuArray(a_grid);
z_grid=gpuArray(z_grid);
V_final=gpuArray(V_final);

%% Check the sizes of some of the inputs
N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);
n_e=vfoptions.n_e;
N_e=prod(n_e);
% vfoptions.lowmemory=2 loops over both z and e, so it is only possible in models with both z and e
if vfoptions.lowmemory==2 && (N_z==0 || N_e==0)
    error('vfoptions.lowmemory=2 is only possible in models with both z and e (it loops over both), use vfoptions.lowmemory=1')
end

if N_d==0
    l_d=0;
else
    l_d=length(n_d);
end
l_a=length(n_a);
l_aprime=l_a;
if vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1
    l_aprime=l_aprime-1;
end


%% Implement new way of handling ReturnFn inputs
ReturnFnParamNames=ReturnFnParamNamesFn(ReturnFn,n_d,n_a,n_z,N_j,vfoptions,Parameters,[PricePathNames(:);ParamPathNames(:)]); % X_tminus1 of a price or ParamPath parameter need not be in Parameters

%% _tminus1 and _tplus1
% The ReturnFn can use _tminus1 (not _tplus1), and the discount factor _tplus1 and _tminus1. Found by the same
% parser the transition path uses; it errors on a ReturnFn _tplus1 and on a missing transpathoptions.initialvalues.
% It is handed only the initialvalues, as there are no FnsToEvaluate or GeneralEqmEqns here (a transpathoptions
% reused from TransitionPath_Case1_FHorz can carry intermediateEqns, which are not relevant to the value fn).
transpathoptions_lags=struct();
if isfield(transpathoptions,'initialvalues')
    transpathoptions_lags.initialvalues=transpathoptions.initialvalues;
end
[tplus1priceNames,tminus1priceNames,~,tminus1paramNames,~,~,~,~,~,tplus1paramNames]=inputsFindtplus1tminus1(struct(),struct(),PricePathNames,ParamPathNames,{},transpathoptions_lags,ReturnFnParamNames,DiscountFactorParamNames);
% The experience asset and quasi-hyperbolic branches keep their own copies of the backward loops, which do not yet set them
if ~isempty(tplus1priceNames) || ~isempty(tminus1priceNames) || ~isempty(tminus1paramNames) || ~isempty(tplus1paramNames)
    if vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1
        error('The ReturnFn or discount factor uses _tminus1 or _tplus1, which is not yet implemented on a transition path with an experience asset')
    end
    if strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic')
        error('The ReturnFn or discount factor uses _tminus1 or _tplus1, which is not yet implemented on a transition path with quasi-hyperbolic discounting')
    end
end

%% Set up exogenous shock processes
[z_gridvals_J, pi_z_J, ~, e_gridvals_J, pi_e_J, ~, ~, transpathoptions, vfoptions]=ExogShockSetup_FHorz_TPath(n_z,z_grid,pi_z,N_a,N_j,T,Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,transpathoptions,vfoptions,3);
% Convert z and e to age-dependent joint-grids and transtion matrix
% output: z_gridvals_J, pi_z_J, e_gridvals_J, pi_e_J, transpathoptions,vfoptions,simoptions

% Sets up
% transpathoptions.zpathtrivial=1; % z_gridvals_J and pi_z_J are not varying over the path
%                              =0; % they vary over path, so z_gridvals_J_T and pi_z_J_T
% transpathoptions.epathtrivial=1; % e_gridvals_J and pi_e_J are not varying over the path
%                              =0; % they vary over path, so e_gridvals_J_T and pi_e_J_T
% and
% transpathoptions.gridsinGE=1; % grids depend on a GE parameter and so need to be recomputed every iteration
%                           =0; % grids are exogenous

%%
if transpathoptions.verbose>=1
    transpathoptions
end

if transpathoptions.verbose==2
    DiscountFactorParamNames
    ReturnFnParamNames
    ParamPathNames
    PricePathNames
end

%% Reshape V_final and Policy_final
% One copy, used by every branch below. ValueFnOnTransPath_FHorz_QuasiHyperbolic and
% ValueFnOnTransPath_FHorz_SemiExo each used to carry their own duplicate of this block.
% N_bothz collapses the semi-exogenous state into the z slot, in the (a,semiz,z,e,j)
% ordering that n_bothz=[n_semiz,n_z] gives. With no semiz N_bothz==N_z, so this is
% bit-identical to what the standard and experienceasset branches were handed before.
N_semiz=prod(vfoptions.n_semiz);
if N_semiz==0
    N_bothz=N_z;
else
    N_bothz=N_semiz*max(N_z,1);
end
% Note: I keep Policy as having a first dimension (even if it is just 1)
if N_e==0
    if N_bothz==0
        Policy_final=reshape(Policy_final,[size(Policy_final,1),N_a,N_j]);
        V_final=reshape(V_final,[N_a,N_j]);
        % Note: Unusually, here fastOLG is a-by-j, rather than (a,j)-by-1. Saves a reshape.
    else
        Policy_final=reshape(Policy_final,[size(Policy_final,1),N_a,N_bothz,N_j]);
        if transpathoptions.fastOLG==0
            V_final=reshape(V_final,[N_a,N_bothz,N_j]);
        else % vfoptions.fastOLG==1
            V_final=reshape(permute(reshape(V_final,[N_a,N_bothz,N_j]),[1,3,2]),[N_a*N_j,N_bothz]);
            Policy_final=reshape(permute(Policy_final,[1,2,4,3]),[size(Policy_final,1),N_a,N_j,N_bothz]);
        end
    end
else
    if N_bothz==0
        Policy_final=reshape(Policy_final,[size(Policy_final,1),N_a,N_e,N_j]);
        if transpathoptions.fastOLG==0
            V_final=reshape(V_final,[N_a,N_e,N_j]);
        else % vfoptions.fastOLG==1
            V_final=reshape(permute(reshape(V_final,[N_a,N_e,N_j]),[1,3,2]),[N_a*N_j,N_e]);
            Policy_final=reshape(permute(Policy_final,[1,2,4,3]),[size(Policy_final,1),N_a,N_j,N_e]);
        end
    else
        Policy_final=reshape(Policy_final,[size(Policy_final,1),N_a,N_bothz,N_e,N_j]);
        if transpathoptions.fastOLG==0
            V_final=reshape(V_final,[N_a,N_bothz,N_e,N_j]);
        else % vfoptions.fastOLG==1
            V_final=reshape(permute(reshape(V_final,[N_a,N_bothz,N_e,N_j]),[1,4,2,3]),[N_a*N_j,N_bothz,N_e]);
            Policy_final=reshape(permute(Policy_final,[1,2,5,3,4]),[size(Policy_final,1),N_a,N_j,N_bothz,N_e]);
        end
    end
end


%% INTERNAL: a reference path for local search, carried in and out (ValueFnOnUncertainTransPath_FHorz only)
% As in ValueFnOnTransPath_InfHorz: this command on its own never carries a reference (see above), but
% ValueFnOnUncertainTransPath_FHorz, for UncertainTransitionPath_FHorz, carries one per node across its general eqm
% iterations and certifies the answer with a standard sweep exactly as TransitionPath_FHorz_shooting does.
%   vfoptions.aprimeReferencePath, with local search forced (vfoptions.localsearch=2): the reference of each period,
%     [N_dref,N_rest,T-1], N_dref=N_d with a d (else 1), N_rest the (a,z,e,j) of the period FLATTENED in the order of
%     the single steps' own Policy, as TransitionPath_FHorz_substeps_Step1_ValueFnIter stores it; period t's search is
%     centred on its slot t. The third output is the reference this sweep leaves behind (the argmax per d in each
%     window), and the fourth lsdiag, the edge counts the ratchet on nlocalsearch reads.
%   vfoptions.localsearchseed=1, on a standard sweep: the third output is the reference that sweep builds.
% The reference is in the layout of the RESTRICTED sweep. With transpathoptions.fastOLG=2 a standard sweep is slowOLG
% and a restricted one fastOLG (see above), so a seed built by a slowOLG sweep is put in the fastOLG layout before it
% is stored, as Step1 does under transpathoptions.fullsweepslowOLG.
if ~isfield(vfoptions,'localsearch')
    vfoptions.localsearch=0; % read just below, and by the loops, so defaulted here as above every read
end
if ~isfield(vfoptions,'localsearchseed')
    vfoptions.localsearchseed=0;
end
aprimeReferencePathIn=[];
if isfield(vfoptions,'aprimeReferencePath')
    aprimeReferencePathIn=vfoptions.aprimeReferencePath;
    vfoptions=rmfield(vfoptions,'aprimeReferencePath');
end
if ~isempty(aprimeReferencePathIn) && vfoptions.localsearch~=1
    error('ValueFnOnTransPath_Case1_FHorz: vfoptions.aprimeReferencePath (internal) is only used by a restricted sweep, vfoptions.localsearch=2')
end
userefpath=~isempty(aprimeReferencePathIn);
% With a semi-exogenous state the reference is conditional on (d1,d2), N_dref=N_d1*N_d2=N_d, and N_rest is over
% (a,semiz,z,e,j), as Step1_ValueFnIter_SemiExo stores it; ValueFnOnTransPath_FHorz_SemiExo carries it
if (userefpath || vfoptions.localsearchseed==1) && (strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic') || vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1 || ~isscalar(n_a))
    error('ValueFnOnTransPath_Case1_FHorz: vfoptions.aprimeReferencePath and vfoptions.localsearchseed (internal) are only implemented for the standard endogenous state (with or without a semi-exogenous state), with one endogenous state')
end
seedtofastOLG=(fastOLGwas2 && transpathoptions.fastOLG==0 && vfoptions.localsearchseed==1); % a slowOLG seed for fastOLG restricted sweeps
N_dref=max(N_d,1);
N_rest=N_a*max(N_bothz,1)*max(N_e,1)*N_j; % N_bothz=N_z without a semi-exogenous state
aprimeReferencePath=[];
if userefpath || vfoptions.localsearchseed==1
    aprimeReferencePath=zeros(N_dref,N_rest,T-1,'uint16','gpuArray');
end

%% Top-level dispatch: on the preferences (returns via varargout)
if strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic')
    if prod(vfoptions.n_semiz)>0
        error('Quasi-hyperbolic discounting together with a semi-exogenous state is not yet implemented on a transition path (email me if you want this)')
    end
    [varargout{1:nargout}]=ValueFnOnTransPath_FHorz_QuasiHyperbolic(PricePath, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, Policy_final, Parameters, n_d,n_a,n_z,n_e, N_a,N_z,N_e, N_j, d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, DiscountFactorParamNames, ReturnFn, ReturnFnParamNames, transpathoptions, vfoptions);
    return
end

%% Asset type (exoticpreferences=None; the exotic preferences handle their own asset types)
if vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1
    if prod(vfoptions.n_semiz)>0
        error('experienceasset (or experienceassetz) together with a semi-exogenous state is not yet implemented on a transition path (email me if you want this)')
    end
    if vfoptions.experienceasset>=1
        [VPath,PolicyPath]=ValueFnOnTransPath_FHorz_ExpAsset(PricePath, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, Policy_final, Parameters, n_d,n_a,n_z,n_e, N_a,N_z,N_e, N_j, d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, DiscountFactorParamNames, ReturnFn, ReturnFnParamNames, transpathoptions, vfoptions);
    else
        [VPath,PolicyPath]=ValueFnOnTransPath_FHorz_ExpAssetz(PricePath, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, Policy_final, Parameters, n_d,n_a,n_z,n_e, N_a,N_z,N_e, N_j, d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, DiscountFactorParamNames, ReturnFn, ReturnFnParamNames, transpathoptions, vfoptions);
    end
    varargout={VPath,PolicyPath};
    return
end

%% Semi-exogenous state
% Comes after the asset types, matching ValueFnIter_Case1_FHorz. It used to come before
% them (and before the reshape) because the reshape had no semiz dimension; the reshape
% above is now semiz-aware, so the subfunction is handed V_final/Policy_final ready to use.
if prod(vfoptions.n_semiz)>0
    [VPath,PolicyPath,aprimeReferencePath]=ValueFnOnTransPath_FHorz_SemiExo(PricePath, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, Policy_final, Parameters, n_d,n_a,n_z,n_e, N_a,N_z,N_e, N_j, d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, DiscountFactorParamNames, ReturnFn, ReturnFnParamNames, aprimeReferencePathIn, seedtofastOLG, transpathoptions, vfoptions, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1paramNames);
    % The edge counts of a restricted sweep with the internal reference, as for the standard case below (each
    % (d1,d2)'s argmax within its own window; an answer at the GRID's own edge is a corner solution and does not count)
    lsdiag=[];
    if userefpath
        lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0;
        nls=vfoptions.nlocalsearch;
        for tt=1:T-1
            refslot=double(aprimeReferencePathIn(:,:,tt)); % CAST: uint16 arithmetic saturates
            refnew=double(aprimeReferencePath(:,:,tt));
            loweredge=min(max(refslot-nls,1),N_a-2*nls);
            hitbottom=(refnew==loweredge) & (loweredge>1);
            hittop=(refnew==loweredge+2*nls) & (loweredge+2*nls<N_a);
            lsdiag.nedge=lsdiag.nedge+gather(sum(hitbottom | hittop,'all'));
            lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
            lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(refnew-refslot),[],'all')));
        end
    end
    varargout={VPath,PolicyPath,aprimeReferencePath,lsdiag};
    return
end

%% Just do the standard case
%%
if N_e==0
    if N_z==0
        if transpathoptions.fastOLG==0
            %% fastOLG=0, no z, no e
            VPath=zeros(N_a,N_j,T,'gpuArray');
            VPath(:,:,T)=V_final;
            PolicyPath=zeros(l_d+l_aprime+2*(vfoptions.gridinterplayer>0),N_a,N_j,T,'gpuArray'); %Periods 1 to T-1
            PolicyPath(:,:,:,T)=Policy_final;

            % Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
            V=V_final;
            for ttr=1:T-1 %so t=T-i
                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    if any(strcmp(PricePathNames{kk},tminus1priceNames))
                        if T-ttr>1
                            Parameters.([PricePathNames{kk},'_tminus1'])=PricePath(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                        else
                            Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                        end
                    end
                    if any(strcmp(PricePathNames{kk},tplus1priceNames))
                        Parameters.([PricePathNames{kk},'_tplus1'])=PricePath(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    end
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                        if T-ttr>1
                            Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                        else
                            Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                        end
                    end
                    if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                        Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    end
                end

                if userefpath
                    refslot=double(aprimeReferencePathIn(:,:,T-ttr)); % CAST: uint16 arithmetic saturates
                else
                    refslot=[];
                end
                [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_noz(V,n_d,n_a,N_j,d_grid, a_grid, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy is kept in the form where it is just a single-value in (d,a')

                PolicyPath(:,:,:,T-ttr)=Policy;
                VPath(:,:,T-ttr)=V;
                if userefpath || vfoptions.localsearchseed==1
                    aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]); % (a,j) in both layouts
                end
            end
        else
            %% fastOLG=1, no z, no e
            % Unusual for fastOLG as leave it as a-by-j rather than (a,j)-by-1. Saves a reshape.

            VPath=zeros(N_a,N_j,T,'gpuArray');
            VPath(:,:,T)=V_final;
            PolicyPath=zeros(l_d+l_aprime+2*(vfoptions.gridinterplayer>0),N_a,N_j,T,'gpuArray'); %Periods 1 to T
            PolicyPath(:,:,:,T)=Policy_final;

            % Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
            V=V_final;
            for ttr=1:T-1 %so t=T-i
                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    if any(strcmp(PricePathNames{kk},tminus1priceNames))
                        if T-ttr>1
                            Parameters.([PricePathNames{kk},'_tminus1'])=PricePath(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                        else
                            Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                        end
                    end
                    if any(strcmp(PricePathNames{kk},tplus1priceNames))
                        Parameters.([PricePathNames{kk},'_tplus1'])=PricePath(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    end
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                        if T-ttr>1
                            Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                        else
                            Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                        end
                    end
                    if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                        Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    end
                end

                if userefpath
                    refslot=double(aprimeReferencePathIn(:,:,T-ttr)); % CAST: uint16 arithmetic saturates
                else
                    refslot=[];
                end
                [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_noz(V,n_d,n_a,N_j,d_grid, a_grid, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy is kept in the form where it is just a single-value in (d,a')

                PolicyPath(:,:,:,T-ttr)=Policy;
                VPath(:,:,T-ttr)=V;
                if userefpath || vfoptions.localsearchseed==1
                    aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
                end
            end
        end

    else % N_z>0
        if transpathoptions.fastOLG==0
            %% fastOLG=0, z, no e
            VPath=zeros(N_a,N_z,N_j,T,'gpuArray');
            VPath(:,:,:,T)=V_final;
            PolicyPath=zeros(l_d+l_aprime+2*(vfoptions.gridinterplayer>0),N_a,N_z,N_j,T,'gpuArray'); %Periods 1 to T-1
            PolicyPath(:,:,:,:,T)=Policy_final;

            % Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
            V=V_final;
            for ttr=1:T-1 %so t=T-i

                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    if any(strcmp(PricePathNames{kk},tminus1priceNames))
                        if T-ttr>1
                            Parameters.([PricePathNames{kk},'_tminus1'])=PricePath(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                        else
                            Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                        end
                    end
                    if any(strcmp(PricePathNames{kk},tplus1priceNames))
                        Parameters.([PricePathNames{kk},'_tplus1'])=PricePath(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    end
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                        if T-ttr>1
                            Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                        else
                            Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                        end
                    end
                    if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                        Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    end
                end

                if transpathoptions.zpathtrivial==0
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr);
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end

                if userefpath
                    refslot=double(aprimeReferencePathIn(:,:,T-ttr)); % CAST: uint16 arithmetic saturates
                else
                    refslot=[];
                end
                [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep(V,n_d,n_a,n_z,N_j,d_grid, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy is kept in the form where it is just a single-value in (d,a')

                PolicyPath(:,:,:,:,T-ttr)=Policy;
                VPath(:,:,:,T-ttr)=V;
                if userefpath || vfoptions.localsearchseed==1
                    if seedtofastOLG
                        aprimeReferencePath(:,:,T-ttr)=reshape(permute(reshape(aprimeRefNew,[N_dref,N_a,N_z,N_j]),[1,2,4,3]),[N_dref,N_rest]); % (a,z,j) to the fastOLG (a,j,z)
                    else
                        aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
                    end
                end
            end

        else
            %% fastOLG=1, z, no e
            % Note: fastOLG with z: use V as (a,j)-by-z and Policy as a-by-j-by-z
            % VPath and PolicyPath are stored in the standard layout, (a,z,j), one period at a time as each is solved
            % (rather than in the fastOLG layout and permuted as a whole path at the end: a single permute of a
            % whole-path gpuArray this size was seen to return zeros)
            VPath=zeros(N_a,N_z,N_j,T,'gpuArray');
            VPath(:,:,:,T)=permute(reshape(V_final,[N_a,N_j,N_z]),[1,3,2]);
            PolicyPath=zeros(l_d+l_aprime+2*(vfoptions.gridinterplayer>0),N_a,N_z,N_j,T,'gpuArray');
            PolicyPath(:,:,:,:,T)=permute(Policy_final,[1,2,4,3]);

            %First, go from T-1 to 1 calculating the Value function and Optimal
            %policy function at each step. Since we won't need to keep the value
            %functions for anything later we just store the next period one in
            %Vnext, and the current period one to be calculated in V
            V=V_final;
            for ttr=1:T-1 %so tt=T-ttr

                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    if any(strcmp(PricePathNames{kk},tminus1priceNames))
                        if T-ttr>1
                            Parameters.([PricePathNames{kk},'_tminus1'])=PricePath(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                        else
                            Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                        end
                    end
                    if any(strcmp(PricePathNames{kk},tplus1priceNames))
                        Parameters.([PricePathNames{kk},'_tplus1'])=PricePath(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    end
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                        if T-ttr>1
                            Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                        else
                            Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                        end
                    end
                    if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                        Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    end
                end

                if transpathoptions.zpathtrivial==0
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr); % fastOLG value function uses (j,z',z)
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end

                if userefpath
                    refslot=double(aprimeReferencePathIn(:,:,T-ttr)); % CAST: uint16 arithmetic saturates
                else
                    refslot=[];
                end
                [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG(V,n_d,n_a,n_z,N_j,d_grid, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy in fastOLG is [1,N_a*N_j*N_z] and contains the joint-index for (d,aprime)

                PolicyPath(:,:,:,:,T-ttr)=permute(reshape(Policy,[size(PolicyPath,1),N_a,N_j,N_z]),[1,2,4,3]); % fastOLG (a,j,z) to standard (a,z,j)
                VPath(:,:,:,T-ttr)=permute(reshape(V,[N_a,N_j,N_z]),[1,3,2]); % fastOLG (a,j)-by-z to standard (a,z,j)
                if userefpath || vfoptions.localsearchseed==1
                    aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]); % in the fastOLG layout, (a,j,z)
                end
            end
        end
    end

else % N_e
    if N_z==0
        if transpathoptions.fastOLG==0
            %% fastOLG=0, no z, e
            VPath=zeros(N_a,N_e,N_j,T,'gpuArray');
            VPath(:,:,:,T)=V_final;
            PolicyPath=zeros(l_d+l_aprime+2*(vfoptions.gridinterplayer>0),N_a,N_e,N_j,T,'gpuArray'); %Periods 1 to T-1
            PolicyPath(:,:,:,:,T)=Policy_final;

            % Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
            V=V_final;
            for ttr=1:T-1 %so t=T-i

                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    if any(strcmp(PricePathNames{kk},tminus1priceNames))
                        if T-ttr>1
                            Parameters.([PricePathNames{kk},'_tminus1'])=PricePath(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                        else
                            Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                        end
                    end
                    if any(strcmp(PricePathNames{kk},tplus1priceNames))
                        Parameters.([PricePathNames{kk},'_tplus1'])=PricePath(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    end
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                        if T-ttr>1
                            Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                        else
                            Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                        end
                    end
                    if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                        Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    end
                end

                if transpathoptions.epathtrivial==0
                    pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr);
                    e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                end

                if userefpath
                    refslot=double(aprimeReferencePathIn(:,:,T-ttr)); % CAST: uint16 arithmetic saturates
                else
                    refslot=[];
                end
                [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_noz_e(V,n_d,n_a,n_e,N_j,d_grid, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy is kept in the form where it is just a single-value in (d,a')

                PolicyPath(:,:,:,:,T-ttr)=Policy;
                VPath(:,:,:,T-ttr)=V;
                if userefpath || vfoptions.localsearchseed==1
                    if seedtofastOLG
                        aprimeReferencePath(:,:,T-ttr)=reshape(permute(reshape(aprimeRefNew,[N_dref,N_a,N_e,N_j]),[1,2,4,3]),[N_dref,N_rest]); % (a,e,j) to the fastOLG (a,j,e)
                    else
                        aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
                    end
                end
            end

        else
            %% fastOLG=1, no z, e
            % Note: fastOLG with e: use V as (a,j)-by-e and Policy as a-by-j-by-e
            % VPath and PolicyPath are stored in the standard layout, (a,e,j), one period at a time as each is solved
            % (rather than in the fastOLG layout and permuted as a whole path at the end: a single permute of a
            % whole-path gpuArray this size was seen to return zeros)
            VPath=zeros(N_a,N_e,N_j,T,'gpuArray');
            VPath(:,:,:,T)=permute(reshape(V_final,[N_a,N_j,N_e]),[1,3,2]);
            PolicyPath=zeros(l_d+l_aprime+2*(vfoptions.gridinterplayer>0),N_a,N_e,N_j,T,'gpuArray');
            PolicyPath(:,:,:,:,T)=permute(Policy_final,[1,2,4,3]);

            %First, go from T-1 to 1 calculating the Value function and Optimal
            %policy function at each step. Since we won't need to keep the value
            %functions for anything later we just store the next period one in
            %Vnext, and the current period one to be calculated in V
            V=V_final;
            for ttr=1:T-1 %so tt=T-ttr

                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    if any(strcmp(PricePathNames{kk},tminus1priceNames))
                        if T-ttr>1
                            Parameters.([PricePathNames{kk},'_tminus1'])=PricePath(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                        else
                            Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                        end
                    end
                    if any(strcmp(PricePathNames{kk},tplus1priceNames))
                        Parameters.([PricePathNames{kk},'_tplus1'])=PricePath(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    end
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                        if T-ttr>1
                            Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                        else
                            Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                        end
                    end
                    if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                        Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    end
                end

                if transpathoptions.epathtrivial==0
                    pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr); % fastOLG value function uses (j,e)
                    e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                end

                if userefpath
                    refslot=double(aprimeReferencePathIn(:,:,T-ttr)); % CAST: uint16 arithmetic saturates
                else
                    refslot=[];
                end
                [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_noz_e(V,n_d,n_a,n_e,N_j,d_grid, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy in fastOLG is [1,N_a*N_j*N_e] and contains the joint-index for (d,aprime)

                PolicyPath(:,:,:,:,T-ttr)=permute(reshape(Policy,[size(PolicyPath,1),N_a,N_j,N_e]),[1,2,4,3]); % fastOLG (a,j,e) to standard (a,e,j)
                VPath(:,:,:,T-ttr)=permute(reshape(V,[N_a,N_j,N_e]),[1,3,2]); % fastOLG (a,j)-by-e to standard (a,e,j)
                if userefpath || vfoptions.localsearchseed==1
                    aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]); % in the fastOLG layout, (a,j,e)
                end
            end
        end
    else % N_z>0
        if transpathoptions.fastOLG==0
            %% fastOLG=0, z, e
            VPath=zeros(N_a,N_z,N_e,N_j,T,'gpuArray');
            VPath(:,:,:,:,T)=V_final;
            PolicyPath=zeros(l_d+l_aprime+2*(vfoptions.gridinterplayer>0),N_a,N_z,N_e,N_j,T,'gpuArray'); %Periods 1 to T-1
            PolicyPath(:,:,:,:,:,T)=Policy_final;

            % Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
            V=V_final;
            for ttr=1:T-1 %so t=T-i

                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    if any(strcmp(PricePathNames{kk},tminus1priceNames))
                        if T-ttr>1
                            Parameters.([PricePathNames{kk},'_tminus1'])=PricePath(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                        else
                            Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                        end
                    end
                    if any(strcmp(PricePathNames{kk},tplus1priceNames))
                        Parameters.([PricePathNames{kk},'_tplus1'])=PricePath(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    end
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                        if T-ttr>1
                            Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                        else
                            Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                        end
                    end
                    if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                        Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    end
                end

                if transpathoptions.epathtrivial==0
                    pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr);
                    e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                end
                if transpathoptions.zpathtrivial==0
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr);
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end

                if userefpath
                    refslot=double(aprimeReferencePathIn(:,:,T-ttr)); % CAST: uint16 arithmetic saturates
                else
                    refslot=[];
                end
                [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_e(V,n_d,n_a,n_z,n_e,N_j,d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy is kept in the form where it is just a single-value in (d,a')

                PolicyPath(:,:,:,:,:,T-ttr)=Policy;
                VPath(:,:,:,:,T-ttr)=V;
                if userefpath || vfoptions.localsearchseed==1
                    if seedtofastOLG
                        aprimeReferencePath(:,:,T-ttr)=reshape(permute(reshape(aprimeRefNew,[N_dref,N_a,N_z,N_e,N_j]),[1,2,5,3,4]),[N_dref,N_rest]); % (a,z,e,j) to the fastOLG (a,j,z,e)
                    else
                        aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
                    end
                end
            end

        else % transpathoptions.fastOLG==1
            %% fastOLG=1, z, e
            % VPath and PolicyPath are stored in the standard layout, (a,z,e,j), one period at a time as each is solved
            % (rather than in the fastOLG layout and permuted as a whole path at the end: a single permute of a
            % whole-path gpuArray this size was seen to return zeros)
            VPath=zeros(N_a,N_z,N_e,N_j,T,'gpuArray');
            VPath(:,:,:,:,T)=permute(reshape(V_final,[N_a,N_j,N_z,N_e]),[1,3,4,2]);
            PolicyPath=zeros(l_d+l_aprime+2*(vfoptions.gridinterplayer>0),N_a,N_z,N_e,N_j,T,'gpuArray');
            PolicyPath(:,:,:,:,:,T)=permute(Policy_final,[1,2,4,5,3]);

            %First, go from T-1 to 1 calculating the Value function and Optimal
            %policy function at each step. Since we won't need to keep the value
            %functions for anything later we just store the next period one in
            %Vnext, and the current period one to be calculated in V
            V=V_final;
            for ttr=1:T-1 %so tt=T-ttr

                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    if any(strcmp(PricePathNames{kk},tminus1priceNames))
                        if T-ttr>1
                            Parameters.([PricePathNames{kk},'_tminus1'])=PricePath(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                        else
                            Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                        end
                    end
                    if any(strcmp(PricePathNames{kk},tplus1priceNames))
                        Parameters.([PricePathNames{kk},'_tplus1'])=PricePath(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    end
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                        if T-ttr>1
                            Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                        else
                            Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                        end
                    end
                    if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                        Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    end
                end

                if transpathoptions.epathtrivial==0
                    pi_e_J=transpathoptions.pi_e_J_T(:,:,:,T-ttr); % fastOLG with z: pi_e_J_T is [N_a*N_j,1,N_e,T]
                    e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,:,T-ttr); % fastOLG with z: e_gridvals_J_T is [N_j,1,N_e,l_e,T]
                end
                if transpathoptions.zpathtrivial==0
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr); % fastOLG value function uses (j,z',z)
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end

                if userefpath
                    refslot=double(aprimeReferencePathIn(:,:,T-ttr)); % CAST: uint16 arithmetic saturates
                else
                    refslot=[];
                end
                [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_e(V,n_d,n_a,n_z,n_e, N_j,d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy in fastOLG is [1,N_a*N_j*N_z*N_e] and contains the joint-index for (d,aprime)

                PolicyPath(:,:,:,:,:,T-ttr)=permute(reshape(Policy,[size(PolicyPath,1),N_a,N_j,N_z,N_e]),[1,2,4,5,3]); % fastOLG (a,j,z,e) to standard (a,z,e,j)
                VPath(:,:,:,:,T-ttr)=permute(reshape(V,[N_a,N_j,N_z,N_e]),[1,3,4,2]); % fastOLG (a,j)-by-z-by-e to standard (a,z,e,j)
                if userefpath || vfoptions.localsearchseed==1
                    aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]); % in the fastOLG layout, (a,j,z,e)
                end
            end
        end
    end
end

%% INTERNAL: the edge counts of a restricted sweep, for the ratchet on nlocalsearch (see the internal option above)
% THE EDGE TEST of TransitionPath_FHorz_substeps_Step1_ValueFnIter, once over the whole path: the window is recomputed
% from the reference this sweep was handed, by the raws' own line, and tested on the new reference (each d's argmax
% within its own window). An answer at the GRID's own edge is a corner solution, not a too-narrow window, so it does
% not count. Counted over every d; movemax is bounded by the window, reported, never used to set nlocalsearch.
lsdiag=[];
if userefpath
    lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0;
    nls=vfoptions.nlocalsearch;
    for tt=1:T-1
        refslot=double(aprimeReferencePathIn(:,:,tt)); % CAST: uint16 arithmetic saturates
        refnew=double(aprimeReferencePath(:,:,tt));
        loweredge=min(max(refslot-nls,1),N_a-2*nls);
        hitbottom=(refnew==loweredge) & (loweredge>1);
        hittop=(refnew==loweredge+2*nls) & (loweredge+2*nls<N_a);
        lsdiag.nedge=lsdiag.nedge+gather(sum(hitbottom | hittop,'all'));
        lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
        lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(refnew-refslot),[],'all')));
    end
end

%% Unkron to get into the shape for output (the standard case only)
% Each of the four dispatchers above returns V/Policy already unkronned, matching
% ValueFnIter_Case1_FHorz where every early-returning branch does the same. This block
% therefore only serves the standard case that falls through to it.
% Both layouts store VPath and PolicyPath in the standard ordering (fastOLG puts each period into it as it is
% solved, see above), so all that is left is to unkron the endogenous state
if N_e==0
    if N_z==0
        VPath=reshape(VPath,[n_a,N_j,T]);
        PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,N_j,T]);
    else
        VPath=reshape(VPath,[n_a,n_z,N_j,T]);
        PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,n_z,N_j,T]);
    end
else
    if N_z==0
        VPath=reshape(VPath,[n_a,n_e,N_j,T]);
        PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,n_e,N_j,T]);
    else
        VPath=reshape(VPath,[n_a,n_z,n_e,N_j,T]);
        PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,n_z,n_e,N_j,T]);
    end
end

varargout={VPath,PolicyPath,aprimeReferencePath,lsdiag};

end
