function varargout=TransitionPath_Case1_FHorz(PricePath0, ParamPath, T, V_final, AgentDist_initial, jequalOneDist, n_d, n_a, n_z, N_j, d_grid,a_grid,z_grid, pi_z, ReturnFn, FnsToEvaluate, GeneralEqmEqns, Parameters, DiscountFactorParamNames, AgeWeightsParamNames, transpathoptions, simoptions, vfoptions)
% This code will work for all transition paths except those that involve at
% change in the transition matrix pi_z (can handle a change in pi_z, but
% only if it is a 'surprise', not anticipated changes)
%
% PricePath0 is a structure with fields names being the Prices and each field containing a T-by-1 path. It is the initial guess for the PricePath.
% ParamPath is a structure with fields names being the parameter names of those parameters which change over the path and each field containing a T-by-1 path.
%
% Only works for v2, and only with GPU

% jequalOneDist can be a path

% Remark to self: No real need for T as input, as this is anyway the length
% of PricePathOld. Keeping it as helps double-check inputs are correct size.

%% Check which transpathoptions have been used, set all others to defaults
if exist('transpathoptions','var')==0
    disp('No transpathoptions given, using defaults')
    % If transpathoptions is not given, just use all the defaults
    transpathoptions.fastOLG=0; % fastOLG is done as (a,j,z), rather than standard (a,z,j)
    transpathoptions.toleranceGEprices=Inf; % convergence criterion for GE prices, set =Inf to turn this off (it is off by default)
    transpathoptions.toleranceGEcondns=1e-4; % convergence criterion for GE condns
    transpathoptions.multiGEcriterion=1; % How to combine multiple GE condns (default is sum-of-squares)
    transpathoptions.multiGEweights=ones(1,length(fieldnames(GeneralEqmEqns)));
    % transpathoptions.GEnewprice must be set explicitly: =1 is quasi-Newton with Broyden updates, =2 is Anderson
    % acceleration, =3 is the shooting algorithm. There is deliberately no default, as InfHorz, because the three
    % want different things from the user (2 and 3 need a howtoupdate) and silently picking one would be the
    % wrong kind of convenience. GEnewprice=1 used to be the default here and meant that the GeneralEqmEqns were
    % price-updating formulae; that mode is gone, and the numbers now mean the same as in TransitionPath_InfHorz.
    error('transpathoptions.GEnewprice must be set: =1 for quasi-Newton with Broyden updates, =2 for Anderson acceleration, =3 for the shooting algorithm')
    transpathoptions.maxiter=1000; % Based on personal experience anything that hasn't converged well before this is just hung-up on trying to get the 4th decimal place (typically because the number of grid points was not large enough to allow this level of accuracy).
    % Feedback options
    transpathoptions.verbose=0;
    transpathoptions.graphpricepath=0; % 1: creates a graph of the 'current' price path which updates each iteration.
    transpathoptions.graphaggvarspath=0; % 1: creates a graph of the 'current' aggregate variables which updates each iteration.
    transpathoptions.graphGEcondns=0;  % 1: creates a graph of the 'current' general eqm conditions which updates each iteration.
    transpathoptions.historyofpricepath=0;
    transpathoptions.stockvars={}; % 'stockvars' are prices where you write '_tminus1' and it should cumulate (to there will be a general eqm eqn that relates the _tminus1 to the t for a price in PricePath)
    transpathoptions.GE_by_age={}; % names of general eqm eqns that depend on age: each is paired with an N_j-by-T price, and returns N_j conditions per period
    % Update rule options
    transpathoptions.oldpathweight=0.9; % default =0.9
    transpathoptions.weightscheme=1; % default =1
    transpathoptions.Ttheta=1;
    % transpathoptions.updateageweights % Don't declare if not being used
else
    % Check transpathoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(transpathoptions,'fastOLG')
        transpathoptions.fastOLG=0; % fastOLG is done as (a,j,z), rather than standard (a,z,j)
    end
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
        transpathoptions.multiGEweights=ones(1,length(fieldnames(GeneralEqmEqns)));
    end
    if ~isfield(transpathoptions,'parallel')
        transpathoptions.parallel=1+(gpuDeviceCount>0); % GPU where available
    end
    if ~isfield(transpathoptions,'GEnewprice')
        % No default, see the comment in the branch above where transpathoptions is not given at all
        error('transpathoptions.GEnewprice must be set: =1 for quasi-Newton with Broyden updates, =2 for Anderson acceleration, =3 for the shooting algorithm')
    end
    if ~isfield(transpathoptions,'t_updateJacobian')
        transpathoptions.t_updateJacobian=Inf; % GEnewprice=1 only: recompute the Jacobian from scratch every t_updateJacobian iterations, with Broyden rank-one updates in between. =1 is a full Newton method, =Inf computes it once and relies on Broyden thereafter
    end
    if ~isfield(transpathoptions,'GEnewprice1') || ~isfield(transpathoptions.GEnewprice1,'Jacobianmethod')
        transpathoptions.GEnewprice1.Jacobianmethod='LudwigPath'; % How the initial/reinitialised Jacobian is built for GEnewprice=1. 'LudwigPath' is the Omega kron I structure of Ludwig (2007) GSQN with Omega measured by perturbing the current price path in every period, costing nPrices path solves per rebuild. 'LudwigStationary' is the same structure with Omega taken instead at the final stationary eqm, as Ludwig sec 3.2 prescribes, costing nPrices+1 stationary solves once and never rebuilt. 'FullJacobian' finite-differences every (period,price) at (T-1)*nPrices path solves and assumes no structure, so it is the oracle the other two are checked against. 'LudwigSSJ' uses the sequence-space Jacobian (fake-news algorithm) as the initial matrix, keeping the cross-time structure that the two Ludwig methods collapse to the identity
    end
    % transpathoptions.GEnewprice1.LudwigGeneralEqmEqns has no default. It is only needed by
    % Jacobianmethod='LudwigStationary', and only when the GeneralEqmEqns refer to the previous or next period
    % (t-1 or t+1 prices, parameters or aggregate variables), which have no meaning in the stationary
    % general eqm that Ludwig's W is built from. It is then a copy of GeneralEqmEqns written with
    % same-period names only, same eqn names in the same order. TransitionPath_FHorz_LudwigWstationary errors
    % with an explanation if it is needed and absent.
    if ~isfield(transpathoptions.GEnewprice1,'quasiNewton_reinitJacobian')
        if strcmp(transpathoptions.GEnewprice1.Jacobianmethod,'FullJacobian')
            transpathoptions.GEnewprice1.quasiNewton_reinitJacobian=10; % how many times the step may be halved before giving up on the direction and reinitialising the Jacobian. Rebuilding the full Jacobian costs (T-1)*nPrices path solves, so it is worth backtracking a long way first
        else
            transpathoptions.GEnewprice1.quasiNewton_reinitJacobian=3; % Ludwig's prescription: three line-search failures then reinitialise, which is cheap when the Jacobian is nPrices path solves
        end
    end
    if ~isfield(transpathoptions.GEnewprice1,'factor')
        transpathoptions.GEnewprice1.factor=0.1; % pnew=p+factor*dp, the factor on 'dp' when updating prices in the Newton (with Broyden) algorithm; a dampening hyperparameter, the smaller this number the smaller the update each iteration
    end
    if ~isfield(transpathoptions,'epsprice')
        transpathoptions.epsprice=1e-3; % Finite-difference step used to build the Jacobian (GEnewprice=1). Do NOT make this small: with discretized choice the residual is a step function of the prices, so a tiny perturbation moves no policy and the difference is discretization noise rather than a derivative (see TransitionPath_InfHorz for the measurements behind 1e-3)
    end
    if ~isfield(transpathoptions.GEnewprice1,'BroydenRegularisation')
        transpathoptions.GEnewprice1.BroydenRegularisation='minimumnorm'; % GEnewprice=1 only: how to regularise the Newton step, since the Jacobian of a price path is badly conditioned. 'minimumnorm' drops the directions the Jacobian does not resolve, 'TikhonovRegularisation' fades them out instead, 'stepcap' limits how far the plain step may move the path
    end
    if ~isfield(transpathoptions.GEnewprice1,'Tikhonovlambda')
        transpathoptions.GEnewprice1.Tikhonovlambda=1e-4; % GEnewprice=1 only, and only used by BroydenRegularisation='TikhonovRegularisation': the regularisation weight, taken relative to the largest singular value of the Jacobian so that it does not depend on the units of the prices
    end
    if ~isfield(transpathoptions.GEnewprice1,'stepcap')
        transpathoptions.GEnewprice1.stepcap=0.1; % GEnewprice=1 only, and only used by BroydenRegularisation='stepcap': the most the Newton step may move the price path in one iteration, as a fraction of the length of the path itself
    end
    if ~isfield(transpathoptions.GEnewprice1,'FullJacobianReuseVpath')
        transpathoptions.GEnewprice1.FullJacobianReuseVpath=0; % GEnewprice=1 with Jacobianmethod='FullJacobian' only: =0 builds the Jacobian one full path solve per column. =1 restarts the backward pass at the perturbed period instead, since the value fn at a later period cannot depend on an earlier price, which is exact and roughly halves the value fn work, at the cost of holding the whole path of V in memory
    end
    % transpathoptions.updatepert is defaulted further down, once it is known whether there are stockvars
    if ~isfield(transpathoptions,'anderson')
        transpathoptions.anderson=struct(); % GEnewprice=2 only: the Anderson acceleration options, all documented in AndersonAcceleration(). Defaults are set there, except for safeguard just below
    end
    if ~isfield(transpathoptions.anderson,'safeguard')
        transpathoptions.anderson.safeguard=0; % GEnewprice=2 only: 0: take every Anderson step. 1: evaluate the general eqm conditions at the trial point too, and fall back to a plain shooting step if the distance got worse, which costs a second path solve on every Anderson iteration
    end
    if ~isfield(transpathoptions,'maxiter')
        transpathoptions.maxiter=1000;
    end
    % Feedback options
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
    % Constraints on the prices (see the setup below where PricePath becomes a matrix)
    if ~isfield(transpathoptions,'constrainpositive')
        transpathoptions.constrainpositive={}; % names of prices constrained to be positive
    end
    if ~isfield(transpathoptions,'constrain0to1')
        transpathoptions.constrain0to1={}; % names of prices constrained to be between 0 and 1
    end
    if ~isfield(transpathoptions,'constrainAtoB')
        transpathoptions.constrainAtoB={}; % names of prices constrained to be between A and B, with transpathoptions.constrainAtoBlimits.(name)=[A,B]
    end
    if ~isfield(transpathoptions,'constraintstepfraction')
        % when an update would take a constrained price past its bound, it moves this fraction of the way to the bound
        % instead. A scalar, or a struct by price name (.r=0.25). Default 0.5, but 0.99 for quasi-Newton (GEnewprice=1),
        % whose step is a Newton direction and only its length is in doubt (the value interior-point methods use)
        if transpathoptions.GEnewprice==1
            transpathoptions.constraintstepfraction=0.99;
        else
            transpathoptions.constraintstepfraction=0.5;
        end
    end
    if ~isfield(transpathoptions,'stockvars')
        transpathoptions.stockvars={}; % 'stockvars' are prices where you write '_tminus1' and it should cumulate (to there will be a general eqm eqn that relates the _tminus1 to the t for a price in PricePath)
    end
    if ~isfield(transpathoptions,'GE_by_age')
        transpathoptions.GE_by_age={}; % names of general eqm eqns that depend on age: each is paired with an N_j-by-T price, and returns N_j conditions per period
    end
    % Update rule options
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
    % transpathoptions.updateageweights % Don't declare if not being used
end
transpathoptions.parallel=2; % transition path is GPU only


%% transpathoptions.finaleqm: the final stationary general eqm solved jointly with the path
% Without it the final stationary general eqm is an input: V_final, the period-T prices (the last row of PricePath0, which
% never updates) and transpathoptions.finalvalues all come from a stationary solve done before the path. That is wrong
% whenever the final eqm depends on what happens along the path (debt accumulated on the path, any stock reached on it).
% With transpathoptions.finaleqm the period-T prices are unknowns like those of every other period. Each iteration of the
% path evaluates the stationary eqm at the period-T prices (the value fn, the stationary agent dist and the aggregates,
% with ValueFnIter_Case1_FHorz, StationaryDist_FHorz_Case1 and EvalFnOnAgentDist_AggVars_FHorz_Case1), which gives the
% V_final the backward pass starts from and the aggregates that _tplus1 of an aggregate reads at T-1, and evaluates the
% general eqm conditions of the final eqm, which update the period-T prices in the same step (shooting or Anderson) that
% updates the rest of the path.
%   transpathoptions.finaleqm.GeneralEqmEqns: the general eqm conditions of the final stationary eqm, one per price
%       (required, there is no default). They are evaluated with the period-T prices, ParamPath and aggregates (the
%       stationary ones). name_tminus1, of a price, a ParamPath parameter or an aggregate, is its value in period T-1 of
%       the path: that is how the final eqm is tied to the path (e.g. debt: D-D_tminus1, the final debt is the debt
%       reached on the path). name_tplus1 is the period-T value itself (the final eqm is stationary).
%   transpathoptions.finaleqm.howtoupdate: pairs each of them with a price, in the format of GEnewprice2.howtoupdate
%       (eqn name, price name, add, factor), with factors of its own.
%   transpathoptions.finaleqm.multiGEweights (optional, default all ones): their weights in the convergence criterion.
%   transpathoptions.finaleqm.vfoptions and .simoptions (optional, default the vfoptions and simoptions input here):
%       the options of the stationary value fn and agent dist commands.
% Inside the stationary problem a _tminus1 or _tplus1 (in the ReturnFn, discount factor or FnsToEvaluate) is the period-T
% value itself. V_final must be input as [] (it is computed), and transpathoptions.finalvalues must not be set (they are
% the stationary aggregates). The third output is the final eqm: its prices, general eqm conditions, V, Policy,
% StationaryDist and AggVars.
% Not yet implemented with permanent types, InfHorz, quasi-Newton (GEnewprice=1), stockvars or updatepert=1,
% N_j-by-T prices (GE_by_age), CustomModelStats, localsearch, semi-exogenous states, experience assets or exotic
% preferences; each is refused below.
transpathoptions.usefinaleqm=0; % internal
if isfield(transpathoptions,'finaleqm')
    transpathoptions.usefinaleqm=1;
    if ~isempty(V_final)
        error('With transpathoptions.finaleqm the final stationary eqm is solved together with the path, and V_final is computed from the period-T prices in every iteration: input V_final as []')
    end
    % The inputs of the stationary commands, exactly as the user gave them (before vfoptions and simoptions get the
    % defaults and the internal setup of the transition path)
    if ~isfield(transpathoptions.finaleqm,'vfoptions')
        if exist('vfoptions','var')==1
            transpathoptions.finaleqm.vfoptions=vfoptions;
        else
            transpathoptions.finaleqm.vfoptions=struct();
        end
    end
    if ~isfield(transpathoptions.finaleqm,'simoptions')
        if exist('simoptions','var')==1
            transpathoptions.finaleqm.simoptions=simoptions;
        else
            transpathoptions.finaleqm.simoptions=struct();
        end
    end
    transpathoptions.finaleqm.Inputs.n_d=n_d;
    transpathoptions.finaleqm.Inputs.n_a=n_a;
    transpathoptions.finaleqm.Inputs.n_z=n_z;
    transpathoptions.finaleqm.Inputs.d_grid=d_grid;
    transpathoptions.finaleqm.Inputs.a_grid=a_grid;
    transpathoptions.finaleqm.Inputs.z_grid=z_grid;
    transpathoptions.finaleqm.Inputs.pi_z=pi_z;
    transpathoptions.finaleqm.Inputs.ReturnFn=ReturnFn;
    transpathoptions.finaleqm.Inputs.FnsToEvaluate=FnsToEvaluate;
    transpathoptions.finaleqm.Inputs.DiscountFactorParamNames=DiscountFactorParamNames;
    transpathoptions.finaleqm.Inputs.AgeWeightsParamNames=AgeWeightsParamNames;
    if isfield(transpathoptions.finaleqm.vfoptions,'n_semiz')
        if prod(transpathoptions.finaleqm.vfoptions.n_semiz)>0
            error('transpathoptions.finaleqm is not yet implemented with semi-exogenous states (email me if you want this)')
        end
    end
    % The newborns of the final eqm: jequalOneDist, or its period T if it is a path
    N_e_finaleqm=0;
    if isfield(transpathoptions.finaleqm.vfoptions,'n_e')
        N_e_finaleqm=prod(transpathoptions.finaleqm.vfoptions.n_e);
    end
    jeqshape=n_a;
    if prod(n_z)>0
        jeqshape=[jeqshape,n_z];
    end
    if N_e_finaleqm>0
        jeqshape=[jeqshape,transpathoptions.finaleqm.vfoptions.n_e];
    end
    if numel(jequalOneDist)==prod(jeqshape)
        transpathoptions.finaleqm.Inputs.jequaloneDist=reshape(jequalOneDist,[jeqshape,1]);
    elseif numel(jequalOneDist)==prod(jeqshape)*T
        temp=reshape(jequalOneDist,[prod(jeqshape),T]);
        transpathoptions.finaleqm.Inputs.jequaloneDist=reshape(temp(:,T),[jeqshape,1]);
    else
        error('With transpathoptions.finaleqm, jequalOneDist must be [n_a,n_z,n_e] (the same every period) or [n_a,n_z,n_e,T] (n_z and n_e only if used)')
    end
    clear N_e_finaleqm jeqshape temp
elseif nargout>=3
    error('The third output of TransitionPath_Case1_FHorz is the final stationary eqm, which only exists with transpathoptions.finaleqm')
end


%% Check which vfoptions have been used, set all others to defaults
if exist('vfoptions','var')==0
    disp('No vfoptions given, using defaults')
    %If vfoptions is not given, just use all the defaults
    vfoptions.divideandconquer=0;
    vfoptions.gridinterplayer=0;
    vfoptions.lowmemory=0;
    % Feedback options
    vfoptions.verbose=0;
    % Model setup
    vfoptions.exoticpreferences='None';
    vfoptions.experienceasset=0;
    vfoptions.experienceassetz=0;
    % Exogenous shocks
    vfoptions.n_semiz=0;
    vfoptions.n_e=0;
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
    % Feedback options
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
        % vfoptions.exoticpreferences='QuasiHyperbolic' as V_final.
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
    end
    if ~isfield(vfoptions,'experienceassetz')
        vfoptions.experienceassetz=0;
    end
    % Exogenous shocks
    if ~isfield(vfoptions,'n_semiz')
        vfoptions.n_semiz=0;
    end
    if ~isfield(vfoptions,'n_e')
        vfoptions.n_e=0;
    end
end
vfoptions.parallel=2; % transition path is GPU only
vfoptions.EVpre=0; % =1 is used by 'Matched Expecations Path', for TPath we want =0 (this relates to details of fastOLG=1 value fn code)



%% transpathoptions.fastOLG=2: fastOLG for the local search sweeps, slowOLG for the full sweeps
% Everything outside the full value fn sweeps works in the fastOLG layout, so =2 is turned here into fastOLG=1
% plus an internal flag, transpathoptions.fullsweepslowOLG, which only Step1 reads: it runs the full sweeps (the
% first of a solve, and every seed or verification sweep) age by age, and stores what they produce in the
% fastOLG layout. The full sweep is the memory peak of fastOLG (every age's whole return matrix at once), while a
% restricted sweep is 2*nlocalsearch+1 points per age, which is where vectorising over ages pays.
if transpathoptions.fastOLG==2
    if ~isfield(vfoptions,'localsearch')
        error('transpathoptions.fastOLG=2 means fastOLG for the local search sweeps and slowOLG for the full sweeps, so it requires vfoptions.localsearch=1 (without local search use transpathoptions.fastOLG=0 or 1)')
    elseif vfoptions.localsearch~=1
        error('transpathoptions.fastOLG=2 means fastOLG for the local search sweeps and slowOLG for the full sweeps, so it requires vfoptions.localsearch=1 (without local search use transpathoptions.fastOLG=0 or 1)')
    end
    transpathoptions.fastOLG=1;
    transpathoptions.fullsweepslowOLG=1;
else
    transpathoptions.fullsweepslowOLG=0;
end


%% Check which simoptions have been used, set all others to defaults
if transpathoptions.fastOLG==1
    simoptions.fastOLG=1;
end
if exist('simoptions','var')==0
    simoptions.verbose=0;
    simoptions.fastOLG=1;
    simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
    simoptions.gridinterplayer=0;
    % Model setup
    simoptions.experienceasset=0;
    simoptions.experienceassetz=0;
else
    % Check vfoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(simoptions,'verbose')
        simoptions.verbose=0;
    end
    if ~isfield(simoptions,'fastOLG')
        simoptions.fastOLG=1;
    end
    if ~isfield(simoptions,'gpusparse')
        simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
    end
    if ~isfield(simoptions,'gridinterplayer')
        simoptions.gridinterplayer=0;
    end
    % Model setup
    if ~isfield(simoptions,'experienceasset')
        simoptions.experienceasset=0;
    end
    if ~isfield(simoptions,'experienceassetz')
        simoptions.experienceassetz=0;
    end
end

if transpathoptions.fastOLG==1 && simoptions.fastOLG==0
    error('If you set transpathoptions.fastOLG=1 then you must have simoptions.fastOLG=1 (I just have not implemented simoptions.fastOLG=0 for this')
end

if transpathoptions.fastOLG==0 && vfoptions.lowmemory>0
    error('On transtion paths you can only use vfoptions.lowmemory>0 when using transpathoptions.fastOLG=1, because otherwise the runtimes will anyway be so slow as to be essentially unusable')
end

%% Combinations that are not implemented on a transition path
% The substeps key off experienceasset/experienceassetz and n_semiz only, so anything
% else silently reaches the standard-endogenous-state code and returns the wrong model.
if isfield(vfoptions,'riskyasset')
    if vfoptions.riskyasset>=1
        error('vfoptions.riskyasset is not yet implemented on a transition path (email me if you want this)')
    end
end
if isfield(vfoptions,'residualasset')
    if vfoptions.residualasset>=1
        error('vfoptions.residualasset is not yet implemented on a transition path (email me if you want this)')
    end
end
if prod(vfoptions.n_semiz)>0 && (vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1)
    error('experienceasset (or experienceassetz) together with a semi-exogenous state is not yet implemented on a transition path (email me if you want this)')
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
% The GE path does not reuse ValueFnOnTransPath_FHorz_QuasiHyperbolic; it has its own
% implementation in TransitionPath_FHorz_substeps_Step1_ValueFnIter_QuasiHyperbolic, which
% is reached only after the experienceasset branches have already returned, and which never
% reads n_semiz. So both of these need guarding here as well as there.
if strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic')
    if vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1
        error('Quasi-hyperbolic discounting together with an experience asset is not yet implemented on a transition path (email me if you want this)')
    end
    if prod(vfoptions.n_semiz)>0
        error('Quasi-hyperbolic discounting together with a semi-exogenous state is not yet implemented on a transition path (email me if you want this)')
    end
end

%% CustomModelStats
% transpathoptions.CustomModelStats is a fn, with the same inputs as heteroagentoptions.CustomModelStats in stationary
% general eqm, so the same fn can be used for both:
%     CustomStats=CustomModelStats(V,Policy,AgentDist,Parameters,FnsToEvaluate,n_d,n_a,n_z,N_j,d_grid,a_grid,z_gridvals_J,pi_z_J,transpathoptions,vfoptions,simoptions)
% It is evaluated once per period, after the AggVars, and every field of CustomStats is put into Parameters, so the
% intermediateEqns and GeneralEqmEqns can use them (and GE_by_age eqns can use one that is 1-by-N_j). V, Policy and
% AgentDist are that period's, in the standard shapes (AgentDist includes the age weights, as StationaryDist does).
% As in stationary general eqm, transpathoptions.CustomModelStats_usergrids
%    =0 (default): z_gridvals_J and pi_z_J are the internal joint-grid forms, [N_z,l_z,N_j] and [N_z,N_z,N_j-1], of that
%        period (as in stationary general eqm, pi_z_J has no final-age slice: slice j is the transition from age j to j+1)
%    =1: they are exactly the z_grid and pi_z the user input (grids that change over the path can be rebuilt from
%        Parameters, which holds that period's prices and ParamPath)
% vfoptions and simoptions are exactly what the user input.
% transpathoptions.CustomModelStatsNames (optional) lists the names of the fields of CustomStats, which is needed to
% use them with _tminus1 (they then work exactly as AggVars do with _tminus1, including transpathoptions.initialvalues)
transpathoptions.useCustomModelStats=0; % internal
if isfield(transpathoptions,'CustomModelStats')
    transpathoptions.useCustomModelStats=1;
    if transpathoptions.GEnewprice==1
        error('transpathoptions.CustomModelStats cannot be used with transpathoptions.GEnewprice=1 (quasi-Newton), as its Jacobians evaluate the general eqm eqns without it. Use GEnewprice=2 (Anderson acceleration) or =3 (the shooting algorithm)')
    end
    if vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1
        error('transpathoptions.CustomModelStats is not yet implemented with an experience asset on a transition path (email me if you want this)')
    end
    if strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic')
        error('transpathoptions.CustomModelStats is not yet implemented with quasi-hyperbolic discounting on a transition path (email me if you want this)')
    end
    if ~isfield(transpathoptions,'CustomModelStats_usergrids')
        transpathoptions.CustomModelStats_usergrids=0; % =0: pass internal z_gridvals_J & pi_z_J of the period; =1: pass exactly the z_grid & pi_z the user input
    end
    % Stash the inputs that are passed to CustomModelStats, so that user gets exactly what they input, not any internally reworked things
    % (with CustomModelStats_usergrids=0 the internal z_gridvals_J and pi_z_J are added when the shocks are set up, below)
    transpathoptions.CustomModelStatsInputs.FnsToEvaluate=FnsToEvaluate;
    transpathoptions.CustomModelStatsInputs.n_d=n_d;
    transpathoptions.CustomModelStatsInputs.n_a=n_a;
    transpathoptions.CustomModelStatsInputs.n_z=n_z;
    transpathoptions.CustomModelStatsInputs.d_grid=d_grid;
    transpathoptions.CustomModelStatsInputs.a_grid=a_grid;
    transpathoptions.CustomModelStatsInputs.z_grid=z_grid;
    transpathoptions.CustomModelStatsInputs.pi_z=pi_z;
    transpathoptions.CustomModelStatsInputs.vfoptions=vfoptions;
    transpathoptions.CustomModelStatsInputs.simoptions=simoptions;
elseif isfield(transpathoptions,'CustomModelStatsNames')
    error('transpathoptions.CustomModelStatsNames is only for use with transpathoptions.CustomModelStats')
end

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

%% Local search, vfoptions.localsearch
% Restricts the aprime choice in the value fn step to a window of 2*nlocalsearch+1 grid points around
% the previous GE iteration's answer at the same (age,period). See TransitionPath_FHorz_shooting.
% Implemented for one endogenous state, two endogenous states (window over a1, conditional on (a2prime,a2)),
% a semi-exogenous state and an experience asset (window over a1, conditional on (d1,d2)), with or without d,
% z, e and the grid interpolation layer, on
% both layouts (transpathoptions.fastOLG=0 and 1), by shooting (GEnewprice=3, which ratchets
% nlocalsearch) and by Anderson (GEnewprice=2, through AndersonAccelerationTPath). divideandconquer and
% lowmemory are honoured on the full (seed) sweeps and ignored on the restricted ones. Everything else is
% REFUSED rather than ignored, because the substeps that would be reached do not know about local search
% and would run every iteration unrestricted -- or, worse, restricted against a reference that is never
% refreshed and never certified.
if ~isfield(vfoptions,'localsearch')
    vfoptions.localsearch=0;
end
% ONLY 0 AND 1 ARE MEANINGFUL HERE. A 2 is ValueFnOnTransPath's "force it" value, and would otherwise
% fall through every ==1 test below, running unrestricted AND skipping all of this validation.
if vfoptions.localsearch~=0 && vfoptions.localsearch~=1
    error('vfoptions.localsearch must be 0 or 1 here; the value 2 is only meaningful to ValueFnOnTransPath_Case1_FHorz, which uses it to force a restricted search it would otherwise ignore')
elseif vfoptions.localsearch==1
    if ~isfield(vfoptions,'nlocalsearch')
        error('When using vfoptions.localsearch=1 you must set vfoptions.nlocalsearch')
    end
    if vfoptions.nlocalsearch<1
        error('vfoptions.nlocalsearch must be at least 1')
    end
    % nlocalsearch is the STARTING window; TransitionPath_FHorz_shooting ratchets it
    if ~isfield(vfoptions,'nlocalsearchup')
        vfoptions.nlocalsearchup=2;
    end
    if ~isfield(vfoptions,'nlocalsearchdown')
        vfoptions.nlocalsearchdown=1;
    end
    if vfoptions.nlocalsearchup<1 || vfoptions.nlocalsearchdown<1
        error('vfoptions.nlocalsearchup and vfoptions.nlocalsearchdown must both be at least 1')
    end
    % QUASI-NEWTON (GEnewprice=1) is refused for the InfHorz reason: it perturbs prices to build a
    % Jacobian, and a perturbed path's reference has to be the BASELINE path's, not the previous
    % perturbation's.
    if transpathoptions.GEnewprice~=3 && transpathoptions.GEnewprice~=2
        error('vfoptions.localsearch=1 currently requires transpathoptions.GEnewprice=3 (shooting) or 2 (Anderson)')
    end
    % Semi-exogenous states: Step1_ValueFnIter_SemiExo and the semi-exogenous dispatchers do the local search,
    % with the reference conditional on (d1,d2)
    % Experience asset: Step1_ValueFnIter_ExpAsset(z) and the experience asset dispatchers do it, with the window
    % over a1prime and the reference conditional on (d1,d2) (a2prime is set by aprimeFn, it is not a choice).
    % n_a is then [n_a1,n_a2], so the checks on two endogenous states below must not see it.
    if vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1
        if length(n_a)>2
            error('vfoptions.localsearch=1 with an experience asset is only implemented for one standard endogenous state (a1)')
        end
        % The local search and seed raws of the experience asset have no lowmemory branch
        if vfoptions.lowmemory>0
            error('vfoptions.localsearch=1 with an experience asset does not support vfoptions.lowmemory>0')
        end
    end
    % The quasi-hyperbolic branch of Step1 calls its own single steps directly, bypassing the dispatcher, so
    % without this the option would be silently ignored
    if ~strcmp(vfoptions.exoticpreferences,'None') && ~strcmp(vfoptions.exoticpreferences,'EpsteinZin')
        error('vfoptions.localsearch=1 is not implemented with exoticpreferences other than EpsteinZin')
    end
    % Two endogenous states: the window is over the first one, CONDITIONAL ON (a2prime,a2), as GI2A conditions
    % its first layer (see TransitionPath_FHorz_substeps_Step1_ValueFnIter)
    if length(n_a)>2
        error('vfoptions.localsearch=1 is only implemented for one or two endogenous states')
    end
    if ~isscalar(n_a) && prod(vfoptions.n_semiz)>0
        error('vfoptions.localsearch=1 with two endogenous states and a semi-exogenous state is not implemented (transition paths with semi-exogenous states only allow one endogenous state)')
    end
    % The seed sweeps of two endogenous states have no lowmemory branch (in either layout), nor do the slowOLG ones
    % with a semi-exogenous state, which transpathoptions.fastOLG=2 uses for its full sweeps
    if vfoptions.lowmemory>0 && ~isscalar(n_a) && vfoptions.experienceasset==0 && vfoptions.experienceassetz==0
        error('vfoptions.localsearch=1 with two endogenous states does not support vfoptions.lowmemory>0')
    end
    if vfoptions.lowmemory>0 && prod(vfoptions.n_semiz)>0 && transpathoptions.fullsweepslowOLG==1
        error('vfoptions.localsearch=1 with a semi-exogenous state and transpathoptions.fastOLG=2 does not support vfoptions.lowmemory>0 (use transpathoptions.fastOLG=1)')
    end
    % The window slides at the grid ends to stay 2*nlocalsearch+1 points wide
    if n_a(1)<2*vfoptions.nlocalsearch+1
        error('vfoptions.nlocalsearch is too large for the grid: need n_a>=2*nlocalsearch+1')
    end
    % The reference path is stored as uint16, see TransitionPath_FHorz_substeps_Step1_ValueFnIter
    if n_a(1)>65535
        error('vfoptions.localsearch=1 stores the reference policy as uint16, so needs n_a<=65535')
    end
end


%% Internally PricePath is matrix of size T-by-'number of prices'.
% ParamPath is matrix of size T-by-'number of parameters that change over the transition path'.
[PricePath0,ParamPath,PricePathNames,ParamPathNames,PricePathSizeVec,ParamPathSizeVec]=PricePathParamPath_FHorz_StructToMatrix(PricePath0,ParamPath,N_j,T);

PricePathStruct=struct();

%% Constraints on the prices
% transpathoptions.constrainpositive, constrain0to1 and constrainAtoB (with constrainAtoBlimits.(name)=[A,B]) take
% the names of PricePath prices, with the same meanings as the heteroagentoptions of the same names, and apply to
% every period (and every column of a price that has more than one, e.g. one that depends on age). The bounds are
% open: the prices must stay strictly inside them.
% They are NOT handled by a change of variables, as the stationary general eqm does. The transition path
% algorithms are not optimizers: their updates are defined in price units (howtoupdate moves a price by a factor
% times its general eqm residual), and a change of variables would change what every update means, even where no
% constraint is anywhere near binding. Instead the algorithm proposes its update as usual, and any (period,price)
% that the update would take past a bound moves only transpathoptions.constraintstepfraction of the way from its
% current value to the bound (a fraction-to-the-boundary rule, as interior-point methods use). Elements that stay
% inside are untouched, so a path whose constraints never bind is computed exactly as without them, and the bound
% is approached geometrically when the solution is near it. As in TransitionPath_InfHorz.
% So there is nothing to choose between a log and a softplus transform here, and constrainpositivemethod (which
% heteroagentoptions has) is ignored.
% transpathoptions.constraintstepfraction is a scalar (the same for every constrained price), or a struct by price name,
% e.g. constraintstepfraction.r=0.25, like constrainAtoBlimits; a constrained price that is not named gets the default.
% The bounds are put in transpathoptions.pricepathlowerbound and pricepathupperbound, and the step fractions in
% transpathoptions.constraintstepfractionvec, one entry per column of PricePath (-Inf and Inf, and the default, where
% unconstrained), which is all the solvers need.
nPricePathCols=size(PricePath0,2);
transpathoptions.pricepathlowerbound=-Inf(1,nPricePathCols);
transpathoptions.pricepathupperbound=Inf(1,nPricePathCols);
transpathoptions.useconstraints=0;
constrainednames={};
for cc=1:3
    if cc==1
        connames=transpathoptions.constrainpositive;
        conname='constrainpositive';
    elseif cc==2
        connames=transpathoptions.constrain0to1;
        conname='constrain0to1';
    else
        connames=transpathoptions.constrainAtoB;
        conname='constrainAtoB';
    end
    if ischar(connames)
        connames={connames};
    end
    for nn=1:length(connames)
        pp=find(strcmp(connames{nn},PricePathNames));
        if isempty(pp)
            error('transpathoptions.%s contains ''%s'', which is not a price in PricePath (only prices can be constrained on a transition path)',conname,connames{nn})
        end
        if any(strcmp(connames{nn},constrainednames))
            error('The price ''%s'' appears in more than one of transpathoptions.constrainpositive, constrain0to1 and constrainAtoB',connames{nn})
        end
        constrainednames=[constrainednames,connames(nn)];
        if cc==1
            lb=0; ub=Inf;
        elseif cc==2
            lb=0; ub=1;
        else
            if ~isfield(transpathoptions,'constrainAtoBlimits') || ~isfield(transpathoptions.constrainAtoBlimits,connames{nn})
                error('transpathoptions.constrainAtoB contains ''%s'', so you must set transpathoptions.constrainAtoBlimits.%s=[A,B]',connames{nn},connames{nn})
            end
            temp=transpathoptions.constrainAtoBlimits.(connames{nn});
            if numel(temp)~=2 || temp(2)<=temp(1)
                error('transpathoptions.constrainAtoBlimits.%s must be [A,B] with A<B',connames{nn})
            end
            lb=temp(1); ub=temp(2);
        end
        transpathoptions.pricepathlowerbound(PricePathSizeVec(1,pp):PricePathSizeVec(2,pp))=lb;
        transpathoptions.pricepathupperbound(PricePathSizeVec(1,pp):PricePathSizeVec(2,pp))=ub;
        transpathoptions.useconstraints=1;
    end
end
if transpathoptions.useconstraints==1
    % The step fraction, per column of PricePath
    % A constrained price not named in a struct gets the default, which is 0.99 for quasi-Newton and 0.5 otherwise
    if transpathoptions.GEnewprice==1
        transpathoptions.constraintstepfractionvec=0.99*ones(1,nPricePathCols);
    else
        transpathoptions.constraintstepfractionvec=0.5*ones(1,nPricePathCols);
    end
    if isstruct(transpathoptions.constraintstepfraction)
        temp=fieldnames(transpathoptions.constraintstepfraction);
        for nn=1:length(temp)
            if ~any(strcmp(temp{nn},constrainednames))
                error('transpathoptions.constraintstepfraction.%s is set, but ''%s'' is not a constrained price (it is not in constrainpositive, constrain0to1 or constrainAtoB)',temp{nn},temp{nn})
            end
            pp=find(strcmp(temp{nn},PricePathNames));
            transpathoptions.constraintstepfractionvec(PricePathSizeVec(1,pp):PricePathSizeVec(2,pp))=transpathoptions.constraintstepfraction.(temp{nn});
        end
    elseif isscalar(transpathoptions.constraintstepfraction)
        transpathoptions.constraintstepfractionvec(:)=transpathoptions.constraintstepfraction;
    else
        error('transpathoptions.constraintstepfraction must be a scalar, or a struct with one field per constrained price (e.g. transpathoptions.constraintstepfraction.r=0.25)')
    end
    if ~all(transpathoptions.constraintstepfractionvec>0 & transpathoptions.constraintstepfractionvec<1)
        error('transpathoptions.constraintstepfraction must be strictly between 0 and 1 (for every price it is set for)')
    end
    % The initial guess has to be strictly inside the bounds, in every period including the final one (which the
    % solvers never update), else the rule has no interior point to step from
    for pp=1:length(PricePathNames)
        cols=PricePathSizeVec(1,pp):PricePathSizeVec(2,pp);
        temp=gather(PricePath0(:,cols));
        if any(temp(:)<=min(transpathoptions.pricepathlowerbound(cols))) || any(temp(:)>=max(transpathoptions.pricepathupperbound(cols)))
            error('The initial PricePath for ''%s'' is not strictly inside its constraint (bounds [%g,%g]) in every period',PricePathNames{pp},transpathoptions.pricepathlowerbound(cols(1)),transpathoptions.pricepathupperbound(cols(1)))
        end
    end
    % All three algorithms apply the constraints: shooting (GEnewprice=3) and Anderson (=2, with and without local
    % search) cut back each element of the update by constraintstepfraction; quasi-Newton (=1) shortens the whole
    % Newton step by one scalar, so as to keep its direction (see TransitionPath_FHorz_quasiNewton).
end


%% Check some inputs
if isstruct(GeneralEqmEqns)
    if length(PricePathNames)~=length(fieldnames(GeneralEqmEqns))
        error('Initial PricePath contains less variables than GeneralEqmEqns (structure) \n')
    end
else
    if length(PricePathNames)~=length(GeneralEqmEqns)
        error('Initial PricePath contains less variables than GeneralEqmEqns')
    end
end

%% Make sure all the relevant inputs are GPU arrays (not standard arrays)
pi_z=gpuArray(pi_z);
d_grid=gpuArray(d_grid);
a_grid=gpuArray(a_grid);
z_grid=gpuArray(z_grid);
PricePath0=gpuArray(PricePath0);
V_final=gpuArray(V_final);
% Tan improvement means we want agent dist on cpu
AgentDist_initial=gather(AgentDist_initial);


%% Check the sizes of some of the inputs
N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(vfoptions.n_e);
N_semiz=prod(vfoptions.n_semiz);
% Without semi-exogenous states, vfoptions.lowmemory=2 loops over both z and e, so it needs both z and e (and there is no lowmemory=3)
% With semi-exogenous states, lowmemory=2 also loops over semiz (jointly with z, or outside e), so it needs z or e
% and lowmemory=3 is a joint loop over semiz and z with an inner loop over e, so it needs both z and e
if N_semiz==0
    if vfoptions.lowmemory==2 && (N_z==0 || N_e==0)
        error('vfoptions.lowmemory=2 is only possible in models with both z and e (it loops over both), use vfoptions.lowmemory=1')
    elseif vfoptions.lowmemory==3
        error('vfoptions.lowmemory=3 is only possible in models with semi-exogenous states, z and e (joint loop over semiz and z, inner loop over e), use vfoptions.lowmemory=1')
    end
else
    if vfoptions.lowmemory==2 && N_z==0 && N_e==0
        error('vfoptions.lowmemory=2 with semi-exogenous states is only possible in models with z or e (it loops over semiz together with them), use vfoptions.lowmemory=1 (which already loops over semiz)')
    elseif vfoptions.lowmemory==3 && (N_z==0 || N_e==0)
        error('vfoptions.lowmemory=3 with semi-exogenous states is only possible in models with both z and e (joint loop over semiz and z, inner loop over e), use vfoptions.lowmemory=2')
    end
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
if N_z==0
    l_z=0;
else
    l_z=length(n_z);
end
if N_e==0
    l_e=0;
else
    l_e=length(vfoptions.n_e);
end
if prod(vfoptions.n_semiz)==0
    l_semiz=0;
else
    l_semiz=length(vfoptions.n_semiz);
end

%% Implement new way of handling ReturnFn inputs
ReturnFnParamNames=ReturnFnParamNamesFn(ReturnFn,n_d,n_a,n_z,N_j,vfoptions,Parameters,[PricePathNames(:);ParamPathNames(:)]); % X_tminus1 of a price or ParamPath parameter need not be in Parameters

%% Set up exogenous shock processes
if transpathoptions.fullsweepslowOLG==1
    % transpathoptions.fastOLG=2: the full sweeps are solved age by age (see Step1), so they need the shocks in
    % the slowOLG layout too. Set up below on copies, so nothing of the fastOLG setup is overwritten. The copies
    % are taken BEFORE the fastOLG setup, as ExogShockSetup_FHorz_TPath removes n_e from the options it returns
    % (copied after it, the slowOLG setup would see no e)
    transpathoptionsslowOLG=transpathoptions;
    transpathoptionsslowOLG.fastOLG=0;
    simoptionsslowOLG=simoptions;
    simoptionsslowOLG.fastOLG=0;
end
if transpathoptions.useCustomModelStats==1 && transpathoptions.CustomModelStats_usergrids==0
    % CustomModelStats is given z in the standard joint-grid form, which is the slowOLG one, whatever the fastOLG of
    % the path. Copies taken BEFORE the setup, for the same reason as for fastOLG=2 just above.
    transpathoptionsCMS=transpathoptions;
    transpathoptionsCMS.fastOLG=0;
    simoptionsCMS=simoptions;
    simoptionsCMS.fastOLG=0;
end
[z_gridvals_J, pi_z_J, pi_z_J_sim, e_gridvals_J, pi_e_J, pi_e_J_sim, ze_gridvals_J_fastOLG, transpathoptions, simoptions]=ExogShockSetup_FHorz_TPath(n_z,z_grid,pi_z,N_a,N_j,T,Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,transpathoptions,simoptions,4);
if transpathoptions.fullsweepslowOLG==1
    [transpathoptions.fullsweep.z_gridvals_J, transpathoptions.fullsweep.pi_z_J, ~, transpathoptions.fullsweep.e_gridvals_J, transpathoptions.fullsweep.pi_e_J, ~, ~, transpathoptionsslowOLG]=ExogShockSetup_FHorz_TPath(n_z,z_grid,pi_z,N_a,N_j,T,Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,transpathoptionsslowOLG,simoptionsslowOLG,3);
    if transpathoptions.zpathtrivial==0
        transpathoptions.fullsweep.z_gridvals_J_T=transpathoptionsslowOLG.z_gridvals_J_T;
        transpathoptions.fullsweep.pi_z_J_T=transpathoptionsslowOLG.pi_z_J_T;
    end
    if transpathoptions.epathtrivial==0
        transpathoptions.fullsweep.e_gridvals_J_T=transpathoptionsslowOLG.e_gridvals_J_T;
        transpathoptions.fullsweep.pi_e_J_T=transpathoptionsslowOLG.pi_e_J_T;
    end
    clear transpathoptionsslowOLG simoptionsslowOLG
end
if transpathoptions.useCustomModelStats==1 && transpathoptions.CustomModelStats_usergrids==0
    % z_gridvals_J [N_z,l_z,N_j] and pi_z_J [N_z,N_z,N_j-1] for CustomModelStats, and their paths [...,T] when z varies over the path
    [transpathoptions.CustomModelStatsInputs.z_gridvals_J, transpathoptions.CustomModelStatsInputs.pi_z_J, ~, ~, ~, ~, ~, transpathoptionsCMS]=ExogShockSetup_FHorz_TPath(n_z,z_grid,pi_z,N_a,N_j,T,Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,transpathoptionsCMS,simoptionsCMS,3);
    if transpathoptions.zpathtrivial==0
        transpathoptions.CustomModelStatsInputs.z_gridvals_J_T=transpathoptionsCMS.z_gridvals_J_T;
        transpathoptions.CustomModelStatsInputs.pi_z_J_T=transpathoptionsCMS.pi_z_J_T;
    end
    clear transpathoptionsCMS simoptionsCMS
end
% Convert z and e to age-dependent joint-grids and transition matrix
% output: z_gridvals_J, pi_z_J, e_gridvals_J, pi_e_J, transpathoptions,vfoptions,simoptions

% Sets up
% transpathoptions.zpathtrivial=1; % z_gridvals_J and pi_z_J are not varying over the path
%                              =0; % they vary over path, so z_gridvals_J_T and pi_z_J_T
% transpathoptions.epathtrivial=1; % e_gridvals_J and pi_e_J are not varying over the path
%                              =0; % they vary over path, so e_gridvals_J_T and pi_e_J_T
% and
% transpathoptions.gridsinGE=1; % grids depend on a GE parameter and so need to be recomputed every iteration
%                           =0; % grids are exogenous
%
% transpathoptions.zepathtrivial=0 when either of zpathtrival and epathtrivial both are zero

%% Semi-exogenous states
% The semi-exogenous transition (semiz->semiz') depends on the decision d2, so semiz is carried as part of the
% composite exogenous state bothz=(semiz,z) [semiz indexes fastest, e kept separate] in the value function, and
% bothze=(semiz,z,e) in the agent distribution. Setup is stashed in vfoptions/simoptions; the Step1/Step2/Step3tt/Step4tt
% substeps dispatch to their SemiExo variants when prod(simoptions.n_semiz)>0.
vfoptionspresemiz=vfoptions; % for the fastOLG=2 slowOLG copy below, which must see the options as this call does
[semiz_gridvals_J, pi_semiz_J, pi_semiz_J_sim, transpathoptions, vfoptions, simoptions]=SemiExogShockSetup_FHorz_TPath(n_d,N_j,d_grid,Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,T,transpathoptions,vfoptions,simoptions,4);
% semiz_gridvals_J and pi_semiz_J are value-fn-oriented: for transpathoptions.fastOLG=1, pi_semiz_J is
% (j,semiz',semiz,d2) with an appended j=N_j zero row (and transpathoptions.pi_semiz_J_T likewise when
% semizpathtrivial=0). pi_semiz_J_sim is the standard form for the agent distribution. All [] if no semiz.
if transpathoptions.fullsweepslowOLG==1 && prod(vfoptions.n_semiz)>0
    % transpathoptions.fastOLG=2: the full sweeps are solved age by age by the slowOLG semi-exogenous dispatchers
    % (see Step1_ValueFnIter_SemiExo), so they need semiz in the slowOLG layout too, as z and e above. Set up on
    % copies, so nothing of the fastOLG setup is overwritten.
    transpathoptionsslowOLG=transpathoptions;
    transpathoptionsslowOLG.fastOLG=0;
    simoptionsslowOLG=simoptions;
    simoptionsslowOLG.fastOLG=0;
    [transpathoptions.fullsweep.semiz_gridvals_J, transpathoptions.fullsweep.pi_semiz_J, ~, transpathoptionsslowOLG]=SemiExogShockSetup_FHorz_TPath(n_d,N_j,d_grid,Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,T,transpathoptionsslowOLG,vfoptionspresemiz,simoptionsslowOLG,3);
    if transpathoptions.semizpathtrivial==0
        transpathoptions.fullsweep.semiz_gridvals_J_T=transpathoptionsslowOLG.semiz_gridvals_J_T;
        transpathoptions.fullsweep.pi_semiz_J_T=transpathoptionsslowOLG.pi_semiz_J_T;
    end
    clear transpathoptionsslowOLG simoptionsslowOLG
end
clear vfoptionspresemiz
N_semiz=prod(vfoptions.n_semiz);
if N_semiz>0
    % Composite sizes used by the semiz reshape branches below
    N_asemiz=N_a*N_semiz;
    if N_z==0
        N_bothz=N_semiz; 
    else
        N_bothz=N_semiz*N_z;
    end
    if N_e==0
        N_bothze=N_bothz; 
    else
        N_bothze=N_bothz*N_e;
    end
    
    % Add semiz to ze_gridvals_J_fastOLG -> semizze_gridvals_J_fastOLG (disguise semiz as part of z for AggVars; semiz indexes fastest)
    semiz_gridvals_J_fastOLG=shiftdim(permute(vfoptions.semiz_gridvals_J,[3,1,2]),-1); % [1,N_j,N_semiz,l_semiz]
    if isempty(ze_gridvals_J_fastOLG) % no z, no e
        semizze_gridvals_J_fastOLG=semiz_gridvals_J_fastOLG;
    else
        N_ze=size(ze_gridvals_J_fastOLG,3);
        semizze_gridvals_J_fastOLG=cat(4, repmat(semiz_gridvals_J_fastOLG,1,1,N_ze,1), repelem(ze_gridvals_J_fastOLG,1,1,N_semiz,1));
        if transpathoptions.zepathtrivial==0
            % z and/or e vary over the path: the same combination for every period, from ze_gridvals_J_T_fastOLG
            % [1,N_j,N_ze,l_ze,T] (the semiz grid itself cannot vary over the path, only its transitions). Step4tt
            % reads this; the fields it used to read were never created.
            transpathoptions.semizze_gridvals_J_T_fastOLG=cat(4, repmat(semiz_gridvals_J_fastOLG,1,1,N_ze,1,T), repelem(transpathoptions.ze_gridvals_J_T_fastOLG,1,1,N_semiz,1,1)); % [1,N_j,N_semiz*N_ze,l_semiz+l_ze,T]
        end
    end

    if transpathoptions.fastOLG==1 && N_z>0
        % The fastOLG SemiExo value fn raws form joint bothz=(semiz,z) expectations over all N_j slices, so
        % pi_z_J needs the same appended j=N_j zero row as pi_semiz_J (no continuation value in the final
        % period; the plain no-semiz fastOLG raws instead receive N_j-1 slices and append in-file)
        pi_z_J=cat(1,pi_z_J,zeros(1,N_z,N_z,'gpuArray'));
        if transpathoptions.zpathtrivial==0
            transpathoptions.pi_z_J_T=cat(1,transpathoptions.pi_z_J_T,zeros(1,N_z,N_z,T,'gpuArray')); % so the per-period overrides in Step1 arrive pre-appended
        end
    end
else
    semizze_gridvals_J_fastOLG=ze_gridvals_J_fastOLG;
end


%% If using any non-standard endogenous states, setup for those
% experienceassetz evaluates the aprimeFn on z. When z varies over the path, the setup is given the period-1 grid in
% the standard joint form [N_z,l_z,N_j] (it builds the grid with the stationary shock setup, which cannot read a
% grid with a T dimension), and Step2 then uses each period's grid from setup_experienceasset.z_gridvals_J_T
z_grid_expassetz=z_grid;
if vfoptions.experienceassetz>=1 && transpathoptions.zpathtrivial==0
    if transpathoptions.fastOLG==1
        z_gridvals_J_T_expassetz=permute(transpathoptions.z_gridvals_J_T,[2,3,1,4]); % [N_j,N_z,l_z,T] -> [N_z,l_z,N_j,T]
    else
        z_gridvals_J_T_expassetz=transpathoptions.z_gridvals_J_T; % [N_z,l_z,N_j,T]
    end
    z_grid_expassetz=z_gridvals_J_T_expassetz(:,:,:,1);
end
[vfoptions,simoptions]=SetupNonStandardEndoStates_FHorz_TPath(n_d,n_a,d_grid,a_grid,vfoptions,simoptions,n_z,z_grid_expassetz,N_j,Parameters);
if vfoptions.experienceassetz>=1 && transpathoptions.zpathtrivial==0
    simoptions.setup_experienceasset.z_gridvals_J_T=z_gridvals_J_T_expassetz; % [N_z,l_z,N_j,T], read period by period in Step2
end


%% Setup for V_final
% Note: I keep Policy as having a first dimension (even if it is just 1)
% With transpathoptions.finaleqm, V_final is [] here: it is computed from the period-T prices in every iteration, by
% TransitionPath_FHorz_singlepathiter, which puts it in the same shapes as below
if transpathoptions.usefinaleqm==0
    if N_semiz==0
        if N_e==0
            if N_z==0
                V_final=reshape(V_final,[N_a,N_j]);
            else
                if transpathoptions.fastOLG==0
                    V_final=reshape(V_final,[N_a,N_z,N_j]);
                else % vfoptions.fastOLG==1
                    V_final=reshape(permute(reshape(V_final,[N_a,N_z,N_j]),[1,3,2]),[N_a*N_j,N_z]);
                end
            end
        else
            if N_z==0
                if transpathoptions.fastOLG==0
                    V_final=reshape(V_final,[N_a,N_e,N_j]);
                else % vfoptions.fastOLG==1
                    V_final=reshape(permute(reshape(V_final,[N_a,N_e,N_j]),[1,3,2]),[N_a*N_j,N_e]);
                end
            else
                if transpathoptions.fastOLG==0
                    V_final=reshape(V_final,[N_a,N_z,N_e,N_j]);
                else % vfoptions.fastOLG==1
                    V_final=reshape(permute(reshape(V_final,[N_a,N_z,N_e,N_j]),[1,4,2,3]),[N_a*N_j,N_z,N_e]);
                end
            end
        end
    else % semiz: V keeps the composite bothz=(semiz,z) dimension (e separate)
        if N_e==0
            if transpathoptions.fastOLG==0
                V_final=reshape(V_final,[N_a,N_bothz,N_j]);
            else % fastOLG==1
                V_final=reshape(permute(reshape(V_final,[N_a,N_bothz,N_j]),[1,3,2]),[N_a*N_j,N_bothz]);
            end
        else
            if transpathoptions.fastOLG==0
                V_final=reshape(V_final,[N_a,N_bothz,N_e,N_j]);
            else % fastOLG==1
                V_final=reshape(permute(reshape(V_final,[N_a,N_bothz,N_e,N_j]),[1,4,2,3]),[N_a*N_j,N_bothz,N_e]);
            end
        end
    end
end


%% Get the age weights, check if they depend on path, and make sure they are the right shape
% It is assumed there is only one Age Weight Parameter (name))
% The age weights can be a price (an N_j-by-T PricePath, solved for along with the other prices, e.g. a population
% that depends on fertility). Then they change with every iteration, so there is no AgeWeights_T: singlepathiter
% builds each period's age weights from that period's price, in the shape AgentDist needs, just before the AggVars.
% transpathoptions.endogenousageweights and transpathoptions.ageweightsname are internal only.
transpathoptions.endogenousageweights=0;
transpathoptions.ageweightsname=AgeWeightsParamNames{1};
if any(strcmp(PricePathNames,AgeWeightsParamNames{1}))
    transpathoptions.endogenousageweights=1;
    [~,kk]=max(strcmp(PricePathNames,AgeWeightsParamNames{1}));
    if PricePathSizeVec(2,kk)-PricePathSizeVec(1,kk)+1~=N_j
        error('The age weights, %s, are in PricePath, so they must be N_j-by-T',AgeWeightsParamNames{1})
    end
    if any(strcmp(ParamPathNames,AgeWeightsParamNames{1}))
        error('The age weights, %s, are in both PricePath and ParamPath; they can only be in one of them',AgeWeightsParamNames{1})
    end
end
if transpathoptions.endogenousageweights==0
    try
        AgeWeights=gpuArray(Parameters.(AgeWeightsParamNames{1}));
    catch
        error(['Failed to find parameter ', AgeWeightsParamNames{1}])
    end
    % If the AgeWeights do not vary over the transition, then we will just set them up now.
    transpathoptions.ageweightstrivial=1;
    if all(size(AgeWeights)==[N_j,1])
        % Does not depend on transition path period
    elseif all(size(AgeWeights)==[1,N_j])
        % Does not depend on transition path period
        % Make AgeWeights a column vector
        AgeWeights=AgeWeights';
    end
    AgeWeights_T=repelem(AgeWeights,1,T); % N_j-by-T
    % Check ParamPath to see if the AgeWeights vary over the transition
    temp=strcmp(ParamPathNames,AgeWeightsParamNames{1});
    if any(temp)
        transpathoptions.ageweightstrivial=0; % AgeWeights vary over the transition
        [~,kk]=max(temp); % Get index for the AgeWeightsParamNames{1} in ParamPathNames
        % Create AgeWeights_T
        AgeWeights_T=ParamPath(:,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk))'; % N_j-by-T
    end
    AgeWeights_path1=AgeWeights_T(:,1); % period 1 of the age weights, kept for the check against the initial agent distribution (AgeWeights_T is reshaped below)


    % Turn AgeWeights_T into appropriate size so that we can always just do AgentDist.*AgeWeights
    % Currently it is N_j-by-T
    if N_semiz==0
        if simoptions.fastOLG==0
            if N_e==0
                if N_z==0
                    AgeWeights_T=repelem(shiftdim(AgeWeights_T,-1),N_a,1,1); % [N_a,N_j,T]
                else
                    AgeWeights_T=repelem(shiftdim(AgeWeights_T,-1),N_a*N_z,1,1); % [N_a*N_z,N_j,T]
                end
            else % N_e>0
                if N_z==0
                    AgeWeights_T=repelem(shiftdim(AgeWeights_T,-1),N_a*N_e,1,1); % [N_a*N_e,N_j,T]
                else
                    AgeWeights_T=repelem(shiftdim(AgeWeights_T,-1),N_a*N_z*N_e,1,1); % [N_a*N_z*N_e,N_j,T]
                end
            end
        elseif simoptions.fastOLG==1
            if N_e==0
                if N_z==0
                    AgeWeights_T=repelem(AgeWeights_T,N_a,1); % [N_a*N_j,T]
                else
                    AgeWeights_T=repmat(repelem(AgeWeights_T,N_a,1),N_z,1); % [N_a*N_j*N_z,T]
                end
            else % N_e>0
                if N_z==0
                    AgeWeights_T=repelem(reshape(AgeWeights_T,[N_j,1,T]),N_a,N_e); % [N_a*N_j,N_e,T]
                else
                    AgeWeights_T=repmat(repelem(reshape(AgeWeights_T,[N_j,1,T]),N_a,1),N_z,N_e); % [N_a*N_j*N_z,N_e,T]
                end
            end
        end
    else % semiz: dist carries the composite bothze=(semiz,z,e); shaped as without semiz, with bothz=(semiz,z) in place of z
        if simoptions.fastOLG==0
            AgeWeights_T=repelem(shiftdim(AgeWeights_T,-1),N_a*N_bothze,1,1); % [N_a*N_bothze,N_j,T]
        elseif simoptions.fastOLG==1
            % fastOLG dist is (a,j,bothz) with e trailing, the same as without semiz but with bothz=(semiz,z) in place of z
            if N_e==0
                AgeWeights_T=repmat(repelem(AgeWeights_T,N_a,1),N_bothz,1); % [N_a*N_j*N_bothz,T]
            else % N_e>0
                AgeWeights_T=repmat(repelem(reshape(AgeWeights_T,[N_j,1,T]),N_a,1),N_bothz,N_e); % [N_a*N_j*N_bothz,N_e,T]
            end
        end
    end
else % endogenousageweights==1, the age weights are a price
    transpathoptions.ageweightstrivial=0; % AgeWeights vary over the transition
    AgeWeights_T=[]; % not used, singlepathiter builds each period's age weights from the price
    AgeWeights_path1=reshape(PricePath0(1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk)),[N_j,1]); % period 1 of the age weights, kept for the check against the initial agent distribution
end


%% Setup for AgentDist_initial (includes a check that if AgeWeights do not change over the transition then they should match the initial agent distribution)
if N_semiz==0
    if N_e==0  % no z, no e
        if N_z==0
            AgentDist_initial=reshape(AgentDist_initial,[N_a,N_j]);
            AgeWeights_initial=sum(AgentDist_initial,1); % [1,N_j]
            if simoptions.fastOLG==1
                AgentDist_initial=reshape(AgentDist_initial,[N_a*N_j,1]);
            end
        else % z, no e
            AgentDist_initial=reshape(AgentDist_initial,[N_a*N_z,N_j]);
            AgeWeights_initial=sum(AgentDist_initial,1); % [1,N_j]
            if simoptions.fastOLG==1
                AgentDist_initial=reshape(AgentDist_initial,[N_a,N_z,N_j]);
                AgentDist_initial=permute(AgentDist_initial,[1,3,2]);
                AgentDist_initial=reshape(AgentDist_initial,[N_a*N_j*N_z,1]);
            end
        end
    else
        if N_z==0 % no z, e
            AgentDist_initial=reshape(AgentDist_initial,[N_a*N_e,N_j]);
            AgeWeights_initial=sum(AgentDist_initial,1); % [1,N_j]
            if simoptions.fastOLG==1
                AgentDist_initial=reshape(AgentDist_initial,[N_a,N_e,N_j]);
                AgentDist_initial=permute(AgentDist_initial,[1,3,2]);
                AgentDist_initial=reshape(AgentDist_initial,[N_a*N_j,N_e]);
            end
        else % z & e
            AgentDist_initial=reshape(AgentDist_initial,[N_a*N_z*N_e,N_j]);
            AgeWeights_initial=sum(AgentDist_initial,1); % [1,N_j]
            if simoptions.fastOLG==1
                AgentDist_initial=reshape(AgentDist_initial,[N_a,N_z,N_e,N_j]);
                AgentDist_initial=permute(AgentDist_initial,[1,4,2,3]);
                AgentDist_initial=reshape(AgentDist_initial,[N_a*N_j*N_z,N_e]);
            end
        end
    end
else % semiz: dist carries the composite bothze=(semiz,z,e); fastOLG uses (a,j,bothz) with e trailing, bothz=(semiz,z), as without semiz but with bothz in place of z
    AgentDist_initial=reshape(AgentDist_initial,[N_a*N_bothze,N_j]);
    AgeWeights_initial=sum(AgentDist_initial,1); % [1,N_j]
    if simoptions.fastOLG==1
        if N_e==0
            AgentDist_initial=reshape(permute(reshape(AgentDist_initial,[N_a,N_bothz,N_j]),[1,3,2]),[N_a*N_j*N_bothz,1]);
        else
            AgentDist_initial=reshape(permute(reshape(AgentDist_initial,[N_a,N_bothz,N_e,N_j]),[1,4,2,3]),[N_a*N_j*N_bothz,N_e]);
        end
    end
end
if transpathoptions.ageweightstrivial==1
    if max(abs(AgeWeights_initial-AgeWeights'))>10^(-9) % was 10^(-13), but this was problematic with numerical rounding errors
        % Note: AgeWeights_inital is [1,N_j], while AgeWeights is [N_j,1], hence we need the transpose on AgeWeights
        fprintf('AgeWeights are: \n')
        AgeWeights
        fprintf('AgeWeights implicit in the initial agent distribution are: \n')
        AgeWeights_initial
        error('AgeWeights differs from the weights implicit in the initial agent distribution')
    end
elseif max(abs(AgeWeights_initial(:)-AgeWeights_path1))>10^(-9)
    % The age weights are on the ParamPath, so period 1 aggregates use their first period. If the initial agent
    % distribution has other age weights, those are not used (it is normalised within each age first), which
    % is legitimate if the population is meant to jump at the start of the path, but is more often a mistake.
    warning('TransitionPath_Case1_FHorz: the age weights in period 1 of the ParamPath (%s) differ from those implicit in the initial agent distribution, by up to %g. Period 1 uses the ParamPath ones; the initial distribution is only used within each age.',AgeWeightsParamNames{1},max(abs(AgeWeights_initial(:)-AgeWeights_path1)))
end

%% Remove the age weights and do all the iterations. Only put the age weights back in when performing FnsToEvaluate (faster as saves putting weights in and then removing them T times)
% Weights are all in AgeWeights_T
if N_semiz==0
    if N_e==0
        if N_z==0
            if simoptions.fastOLG==0
                AgentDist_initial=AgentDist_initial./AgeWeights_initial; % remove age weights
            elseif simoptions.fastOLG==1
                AgentDist_initial=AgentDist_initial./repelem(AgeWeights_initial',N_a,1); % remove age weights
            end
        else % N_e>0
            if simoptions.fastOLG==0
                AgentDist_initial=AgentDist_initial./AgeWeights_initial; % remove age weights
            elseif simoptions.fastOLG==1
                AgentDist_initial=AgentDist_initial./repmat(repelem(AgeWeights_initial',N_a,1),N_z,1); % remove age weights
            end
        end
    else % N_e>0
        if N_z==0
            if simoptions.fastOLG==0
                AgentDist_initial=AgentDist_initial./AgeWeights_initial; % remove age weights
            elseif simoptions.fastOLG==1
                AgentDist_initial=AgentDist_initial./repelem(AgeWeights_initial',N_a,1); % remove age weights
            end
        else % N_e>0
            if simoptions.fastOLG==0
                AgentDist_initial=AgentDist_initial./AgeWeights_initial; % remove age weights
            elseif simoptions.fastOLG==1
                AgentDist_initial=AgentDist_initial./repmat(repelem(AgeWeights_initial',N_a,1),N_z,1); % remove age weights
            end
        end
    end
else % semiz
    if simoptions.fastOLG==0
        AgentDist_initial=AgentDist_initial./AgeWeights_initial; % remove age weights ([N_a*N_bothze,N_j])
    elseif simoptions.fastOLG==1
        AgentDist_initial=AgentDist_initial./repmat(repelem(AgeWeights_initial',N_a,1),N_bothz,1); % remove age weights ((a,j,bothz), e in columns)
    end
end


%% Check if jequalOneDistPath is a path or not (and reshape appropriately)
jequalOneDist=gpuArray(jequalOneDist);
temp=size(jequalOneDist);
% Note: simoptions.fastOLG is handled via 'justfirstj', rather than via shape of jequalOneDist
if temp(end)==T % jequalOneDist depends on T
    transpathoptions.trivialjequalonedist=0;
    if N_semiz>0
        error('jequalOneDist as a path (depending on t) is not yet implemented for semi-exogenous state transition paths')
    end
    if N_z==0
        if N_e==0
            jequalOneDist_T=reshape(jequalOneDist,[N_a,T]);
        else
            jequalOneDist_T=reshape(jequalOneDist,[N_a*N_e,T]);
        end
    else
        if N_e==0
            jequalOneDist_T=reshape(jequalOneDist,[N_a*N_z,T]);
        else
            jequalOneDist_T=reshape(jequalOneDist,[N_a*N_z*N_e,T]);
        end
    end
else
    transpathoptions.trivialjequalonedist=1;
    if N_semiz==0
        if N_z==0
            if N_e==0
                jequalOneDist=reshape(jequalOneDist,[N_a,1]);
            else
                jequalOneDist=reshape(jequalOneDist,[N_a*N_e,1]);
            end
        else
            if N_e==0
                jequalOneDist=reshape(jequalOneDist,[N_a*N_z,1]);
            else
                jequalOneDist=reshape(jequalOneDist,[N_a*N_z*N_e,1]);
            end
        end
    else % semiz: age-1 dist over the composite state, listed (a,semiz,(z),(e)); the fastOLG dist raws place it at j=1 of their (a,j,semiz,z) storage
        if simoptions.fastOLG==0
            jequalOneDist=reshape(jequalOneDist,[N_a*N_bothze,1]);
        else
            if N_z==0 && N_e==0
                jequalOneDist=reshape(jequalOneDist,[N_asemiz,1]);
            elseif N_e==0
                jequalOneDist=reshape(jequalOneDist,[N_asemiz*N_z,1]);
            elseif N_z==0
                jequalOneDist=reshape(jequalOneDist,[N_asemiz*N_e,1]);
            else
                jequalOneDist=reshape(jequalOneDist,[N_asemiz*N_z*N_e,1]);
            end
        end
    end
end

if transpathoptions.trivialjequalonedist==0
    jequalOneDist=jequalOneDist_T;
end


%% Change to FnsToEvaluate as cell so that it is not being recomputed all the time
l_daprime=l_d+l_a;
if vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1
    l_daprime=l_daprime-1;
end

AggVarNames=fieldnames(FnsToEvaluate);
FnsToEvaluateCell=cell(1,length(AggVarNames));
for ff=1:length(AggVarNames)
    temp=getAnonymousFnInputNames(FnsToEvaluate.(AggVarNames{ff}));
    if length(temp)>(l_daprime+l_a+l_semiz+l_z+l_e)
        FnsToEvaluateParamNames(ff).Names={temp{l_daprime+l_a+l_semiz+l_z+l_e+1:end}}; % the first inputs will always be (d,aprime,a,semiz,z,e)
    else
        FnsToEvaluateParamNames(ff).Names={};
    end
    FnsToEvaluateCell{ff}=FnsToEvaluate.(AggVarNames{ff});
end
% Change FnsToEvaluate out of structure form, but want to still create AggVars as a structure
simoptions.outputasstructure=1;

%% Set up Gridvals (used by FnsToEvaluate, among others)
a_gridvals=CreateGridvals(n_a,a_grid,1); % a_gridvals is [N_a,l_a]

if N_d>0
    % Gridvals: switch to joint-grids
    if all(size(d_grid)==[sum(n_d),1]) % if stacked-column grid
        d_gridvals=CreateGridvals(n_d,gpuArray(d_grid),1);
    elseif all(size(d_grid)==[prod(n_d),length(n_d)]) % if joint-grid
        d_gridvals=gpuArray(d_grid);
    end
else
    d_gridvals=[];
end

if vfoptions.gridinterplayer==0
    aprime_gridvals=a_gridvals;
elseif vfoptions.gridinterplayer==1
    % use fine grid for aprime_gridvals
    if isscalar(n_a)
        n_aprime=n_a+(n_a-1)*vfoptions.ngridinterp;
        aprime_grid=interp1(gpuArray(1:1:N_a)',a_grid,gpuArray(linspace(1,N_a,n_aprime))');
        aprime_gridvals=CreateGridvals(n_aprime,aprime_grid,1);
    else
        a1_grid=a_grid(1:n_a(1));
        n_a1prime=n_a(1)+(n_a(1)-1)*vfoptions.ngridinterp;
        n_aprime=[n_a1prime,n_a(2:end)];
        a1prime_grid=interp1(gpuArray(1:1:n_a(1))',a1_grid,gpuArray(linspace(1,n_a(1),n_a1prime))');
        aprime_grid=[a1prime_grid; a_grid(n_a(1)+1:end)];
        aprime_gridvals=CreateGridvals(n_aprime,aprime_grid,1);
    end
    vfoptions.policyind2val_finegridinput=1; % aprime_gridvals contains the fine grid for the first asset (tells PolicyInd2Val_FHorz_TPath)
end

%% GE eqns, switch from structure to cell setup
GEeqnNames=fieldnames(GeneralEqmEqns);
nGeneralEqmEqns=length(GEeqnNames);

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


%% General eqm eqns that depend on age (transpathoptions.GE_by_age)
% A GE_by_age eqn is evaluated once per period with every input passed whole (scalar, or a 1-by-N_j row), and
% returns N_j conditions, one for each column of its N_j-by-T price. So GEcondnPath has one column for each
% ordinary eqn and N_j columns for each GE_by_age eqn, in eqn order.
% Reformat transpathoptions.GE_by_age from cell of names into vector of 1s and 0s
temp=transpathoptions.GE_by_age;
transpathoptions.GE_by_age=zeros(1,nGeneralEqmEqns); % 1 indicates that this general eqm condition depends on age
for gg1=1:length(temp)
    if ~any(strcmp(temp{gg1},GEeqnNames))
        error('transpathoptions.GE_by_age contains %s, which is not one of the GeneralEqmEqns',temp{gg1})
    end
    transpathoptions.GE_by_age(strcmp(temp{gg1},GEeqnNames))=1;
end
if transpathoptions.GEnewprice==1
    if any(transpathoptions.GE_by_age==1)
        error('transpathoptions.GE_by_age cannot be used with transpathoptions.GEnewprice=1 (quasi-Newton). Use GEnewprice=2 (Anderson acceleration) or =3 (the shooting algorithm)')
    end
    for pp=1:length(PricePathNames)
        if PricePathSizeVec(2,pp)-PricePathSizeVec(1,pp)+1==N_j && N_j>1
            error('PricePath.%s is N_j-by-T, which needs a general eqm eqn in transpathoptions.GE_by_age, and that cannot be used with transpathoptions.GEnewprice=1 (quasi-Newton). Use GEnewprice=2 or 3',PricePathNames{pp})
        end
    end
elseif any(transpathoptions.GE_by_age==1) || any(PricePathSizeVec(2,:)-PricePathSizeVec(1,:)+1>1)
    % Each GE_by_age eqn must be paired (in howtoupdate) with an N_j-by-T price, and each N_j-by-T price with a GE_by_age eqn
    if transpathoptions.GEnewprice==2
        temp=transpathoptions.GEnewprice2.howtoupdate;
    else
        temp=transpathoptions.GEnewprice3.howtoupdate;
    end
    for gg=1:nGeneralEqmEqns
        for jj=1:size(temp,1)
            if strcmp(temp{jj,1},GEeqnNames{gg})
                for pp=1:length(PricePathNames)
                    if strcmp(temp{jj,2},PricePathNames{pp})
                        if transpathoptions.GE_by_age(gg)==1 && PricePathSizeVec(2,pp)-PricePathSizeVec(1,pp)+1~=N_j
                            error('General eqm eqn %s is in transpathoptions.GE_by_age, but the price it updates (in howtoupdate), %s, is not N_j-by-T',GEeqnNames{gg},PricePathNames{pp})
                        elseif transpathoptions.GE_by_age(gg)==0 && PricePathSizeVec(2,pp)-PricePathSizeVec(1,pp)+1~=1
                            error('The price %s is N_j-by-T, so the general eqm eqn that updates it (in howtoupdate), %s, must be in transpathoptions.GE_by_age',PricePathNames{pp},GEeqnNames{gg})
                        end
                    end
                end
            end
        end
    end
end
% transpathoptions.multiGEweights is one weight per general eqm eqn. A GE_by_age eqn occupies N_j consecutive
% columns of GEcondnPath, in eqn order, so duplicate its weight N_j times to line the two up.
if any(transpathoptions.GE_by_age==1)
    transpathoptions.multiGEweights=repelem(transpathoptions.multiGEweights,1+(N_j-1)*(transpathoptions.GE_by_age==1));
end


%% If using a shooting algorithm, set that up
transpathoptions=setupGEnewprice3_shooting(transpathoptions,GeneralEqmEqns,PricePathNames,1,PricePathSizeVec,N_j); % N_i=1 (no permanent types), N_j is only used by GE_by_age


%% Check if using _tminus1 and/or _tplus1 variables.
% The ReturnFn can use _tminus1 (not _tplus1), and the discount factor _tplus1 and _tminus1, of prices and ParamPath parameters
[tplus1priceNames,tminus1priceNames,tminus1AggVarsNames,tminus1paramNames,tplus1pricePathkk,use_tplus1price,use_tminus1price,use_tminus1params,use_tminus1AggVars,tplus1paramNames,~,tplus1paramNamesGE,tplus1AggVarsNames]=inputsFindtplus1tminus1(FnsToEvaluate,GeneralEqmEqns,PricePathNames,ParamPathNames,{},transpathoptions,ReturnFnParamNames,DiscountFactorParamNames);
% The discount factor's _tplus1 of a ParamPath parameter is set by the value fn step (Step1); it travels in
% transpathoptions so that the solvers between here and there do not change.
transpathoptions.tplus1paramNames=tplus1paramNames;
% _tplus1 of a ParamPath parameter in FnsToEvaluate, GeneralEqmEqns or intermediateEqns (set in the forward iteration, by
% TransitionPath_FHorz_singlepathiter, which reads it from transpathoptions so the solvers in between do not change)
transpathoptions.tplus1paramNamesGE=tplus1paramNamesGE;
% _tplus1 of an aggregate in GeneralEqmEqns or intermediateEqns (the singlepathiter evaluates them in a loop of their own, after
% the forward iteration, from the stored path of aggregates; at T-1 the lead is transpathoptions.finalvalues)
transpathoptions.tplus1AggVarsNames=tplus1AggVarsNames;
if ~isempty(tplus1AggVarsNames)
    for pp=1:length(tplus1AggVarsNames)
        % (with transpathoptions.finaleqm the lead at T-1 is the stationary aggregate of the final eqm, computed every iteration)
        if transpathoptions.usefinaleqm==0 && (~isfield(transpathoptions,'finalvalues') || ~isfield(transpathoptions.finalvalues,tplus1AggVarsNames{pp}))
            error('Using %s_tplus1 as an input (to GeneralEqmEqns or intermediateEqns) but %s is not in transpathoptions.finalvalues (needed for the lead in period T-1; the value of %s in the final stationary eqm)',tplus1AggVarsNames{pp},tplus1AggVarsNames{pp},tplus1AggVarsNames{pp})
        end
    end
    if transpathoptions.GEnewprice==1 && strcmp(transpathoptions.GEnewprice1.Jacobianmethod,'LudwigSSJ')
        error('transpathoptions.GEnewprice1.Jacobianmethod=''LudwigSSJ'' cannot be used when GeneralEqmEqns or intermediateEqns use _tplus1 of an aggregate (found %s_tplus1); use ''LudwigPath'' or ''FullJacobian'' instead',tplus1AggVarsNames{1})
    end
end
% Whether the ReturnFn or discount factor use any _tminus1 or _tplus1 (the parser has checked each is of a price or ParamPath parameter)
VFnUsesLags=0;
VFnLagNames=[ReturnFnParamNames(:);DiscountFactorParamNames(:)];
for pp=1:length(VFnLagNames)
    if (length(VFnLagNames{pp})>8 && strcmp(VFnLagNames{pp}(end-7:end),'_tminus1')) || (length(VFnLagNames{pp})>7 && strcmp(VFnLagNames{pp}(end-6:end),'_tplus1'))
        VFnUsesLags=1;
    end
end
if VFnUsesLags==1
    % The experience asset and quasi-hyperbolic branches of the value fn step keep their own copies of the backward loops, which do not yet set the _tminus1/_tplus1
    if vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1
        error('The ReturnFn or discount factor uses _tminus1 or _tplus1, which is not yet implemented on a transition path with an experience asset')
    end
    if strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic')
        error('The ReturnFn or discount factor uses _tminus1 or _tplus1, which is not yet implemented on a transition path with quasi-hyperbolic discounting')
    end
    % Ludwig's W is built from stationary general eqm solves, which would read the _tminus1/_tplus1 as fixed parameters rather than moving them with the price
    if transpathoptions.GEnewprice==1 && strcmp(transpathoptions.GEnewprice1.Jacobianmethod,'LudwigStationary')
        error('transpathoptions.GEnewprice1.Jacobianmethod=''LudwigStationary'' cannot be used when the ReturnFn or discount factor uses _tminus1 or _tplus1; use ''LudwigPath'' or ''FullJacobian'' instead')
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

    % A stockvar _tminus1 comes from the updated price path (PricePathNew) during the forward iteration, which
    % the value fn step (solved backwards, before it) does not have. So the ReturnFn and discount factor cannot use one.
    for pp=1:length(stockvarsNames)
        if any(strcmp([stockvarsNames{pp},'_tminus1'],ReturnFnParamNames)) || any(strcmp([stockvarsNames{pp},'_tminus1'],DiscountFactorParamNames))
            error('%s is a transpathoptions.stockvars, so %s_tminus1 cannot be used in the ReturnFn or discount factor (only in FnsToEvaluate and GeneralEqmEqns)',stockvarsNames{pp},stockvarsNames{pp})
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

%% How the price path is updated from the general eqm conditions
% updatepert=0 builds the new price path from every period at once, after the loop over t
% (updatePricePathNew_TPath_T); =1 builds it period by period inside the loop (updatePricePathNew_TPath_tt,
% the original). The two give the same answer for the shooting algorithm. Stock variables are the exception:
% their _tminus1 value is read from the new price path of the previous period while the loop over t is
% still running, which only exists under updatepert=1. So they default it to 1, and cannot be used with
% quasi-Newton or Anderson at all, as both need the conditions of every period before updating anything.
if use_stockvars==1
    if transpathoptions.GEnewprice==1 || transpathoptions.GEnewprice==2
        error('transpathoptions.stockvars cannot be used with transpathoptions.GEnewprice=1 (quasi-Newton) or =2 (Anderson acceleration), as a stock variable is read from the new price path inside the loop over t. Use GEnewprice=3 (the shooting algorithm)')
    end
    if ~isfield(transpathoptions,'updatepert')
        transpathoptions.updatepert=1;
    elseif transpathoptions.updatepert==0
        error('transpathoptions.stockvars needs transpathoptions.updatepert=1, as a stock variable is read from the new price path of the previous period while the loop over t is still running')
    end
elseif ~isfield(transpathoptions,'updatepert')
    transpathoptions.updatepert=0;
end
% _tplus1 of an aggregate needs the general eqm conditions of every period evaluated after the forward iteration, which
% updatepert=1 (and so stockvars) does not do: it updates each price inside the loop over t
if ~isempty(transpathoptions.tplus1AggVarsNames) && (transpathoptions.updatepert==1 || use_stockvars==1)
    error('GeneralEqmEqns or intermediateEqns use %s_tplus1 (_tplus1 of an aggregate), which cannot be used with transpathoptions.updatepert=1 or transpathoptions.stockvars (both evaluate the general eqm conditions inside the loop over t, before the next period aggregates exist)',transpathoptions.tplus1AggVarsNames{1})
end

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

l_p=length(PricePathNames);


%% transpathoptions.finaleqm: the general eqm conditions of the final stationary eqm, and what it cannot yet be used with
% (see the top of this command for what it does)
if transpathoptions.usefinaleqm==1
    if transpathoptions.GEnewprice==1
        error('transpathoptions.finaleqm cannot be used with transpathoptions.GEnewprice=1 (quasi-Newton), as its Jacobians do not know about the period-T prices. Use GEnewprice=2 (Anderson acceleration) or =3 (the shooting algorithm)')
    end
    if isfield(transpathoptions,'finalvalues')
        error('transpathoptions.finalvalues cannot be used with transpathoptions.finaleqm: the final values are the aggregates of the final stationary eqm, which is solved together with the path')
    end
    if use_stockvars==1 || transpathoptions.updatepert==1
        error('transpathoptions.finaleqm cannot be used with transpathoptions.stockvars or transpathoptions.updatepert=1 (both update the prices inside the loop over t, before the final eqm conditions exist)')
    end
    if any(transpathoptions.GE_by_age==1) || any(PricePathSizeVec(2,:)-PricePathSizeVec(1,:)+1>1)
        error('transpathoptions.finaleqm is not yet implemented with prices that are N_j-by-T (transpathoptions.GE_by_age, or age weights on the PricePath) (email me if you want this)')
    end
    if transpathoptions.useCustomModelStats==1
        error('transpathoptions.finaleqm is not yet implemented with transpathoptions.CustomModelStats (email me if you want this)')
    end
    if vfoptions.localsearch==1
        error('transpathoptions.finaleqm is not yet implemented with vfoptions.localsearch=1 (email me if you want this)')
    end
    if vfoptions.experienceasset>=1 || vfoptions.experienceassetz>=1
        error('transpathoptions.finaleqm is not yet implemented with an experience asset (email me if you want this)')
    end
    if ~strcmp(vfoptions.exoticpreferences,'None')
        error('transpathoptions.finaleqm is not yet implemented with vfoptions.exoticpreferences (email me if you want this)')
    end
    if ~isfield(transpathoptions.finaleqm,'GeneralEqmEqns')
        error('transpathoptions.finaleqm.GeneralEqmEqns must be set: the general eqm conditions of the final stationary eqm, one per price (there is no default, as the conditions of the path written for a stationary eqm are often not the right ones, e.g. debt accumulated on the path needs D-D_tminus1)')
    end
    if ~isfield(transpathoptions.finaleqm,'howtoupdate')
        error('transpathoptions.finaleqm.howtoupdate must be set: it pairs each of transpathoptions.finaleqm.GeneralEqmEqns with a price, in the same format as GEnewprice2.howtoupdate (eqn name, price name, add, factor)')
    end
    finaleqmEqnNames=fieldnames(transpathoptions.finaleqm.GeneralEqmEqns);
    nfinaleqmEqns=length(finaleqmEqnNames);
    if nfinaleqmEqns~=length(PricePathNames)
        error('transpathoptions.finaleqm.GeneralEqmEqns must have one general eqm condition for each price (it has %i, there are %i prices)',nfinaleqmEqns,length(PricePathNames))
    end
    % A FnsToEvaluate that uses _tminus1 of an aggregate has no meaning in a stationary eqm
    AggVarNamesFE=fieldnames(FnsToEvaluate);
    for ff=1:length(AggVarNamesFE)
        temp=getAnonymousFnInputNames(FnsToEvaluate.(AggVarNamesFE{ff}));
        for pp=1:length(temp)
            if length(temp{pp})>8 && strcmp(temp{pp}(end-7:end),'_tminus1') && any(strcmp(temp{pp}(1:end-8),AggVarNamesFE))
                error('transpathoptions.finaleqm cannot be used when FnsToEvaluate use _tminus1 of an aggregate (%s uses %s)',AggVarNamesFE{ff},temp{pp})
            end
        end
    end
    % The eqns as a cell, their input names, and the _tminus1 and _tplus1 among them: name_tminus1 is the value in period
    % T-1 (of a price, a ParamPath parameter or an aggregate), name_tplus1 the period-T value itself
    transpathoptions.finaleqm.GeneralEqmEqnsCell=cell(1,nfinaleqmEqns);
    transpathoptions.finaleqm.tminus1priceNames={};
    transpathoptions.finaleqm.tminus1paramNames={};
    transpathoptions.finaleqm.tminus1AggVarsNames={};
    transpathoptions.finaleqm.tplus1Names={};
    for gg=1:nfinaleqmEqns
        temp=getAnonymousFnInputNames(transpathoptions.finaleqm.GeneralEqmEqns.(finaleqmEqnNames{gg}));
        transpathoptions.finaleqm.GeneralEqmEqnParamNames(gg).Names=temp;
        transpathoptions.finaleqm.GeneralEqmEqnsCell{gg}=transpathoptions.finaleqm.GeneralEqmEqns.(finaleqmEqnNames{gg});
        for pp=1:length(temp)
            if length(temp{pp})>8 && strcmp(temp{pp}(end-7:end),'_tminus1')
                basename=temp{pp}(1:end-8);
                if any(strcmp(basename,PricePathNames))
                    if ~any(strcmp(basename,transpathoptions.finaleqm.tminus1priceNames))
                        transpathoptions.finaleqm.tminus1priceNames{end+1}=basename;
                    end
                elseif any(strcmp(basename,ParamPathNames))
                    if ~any(strcmp(basename,transpathoptions.finaleqm.tminus1paramNames))
                        transpathoptions.finaleqm.tminus1paramNames{end+1}=basename;
                    end
                elseif any(strcmp(basename,AggVarNamesFE))
                    if ~any(strcmp(basename,transpathoptions.finaleqm.tminus1AggVarsNames))
                        transpathoptions.finaleqm.tminus1AggVarsNames{end+1}=basename;
                    end
                else
                    error('transpathoptions.finaleqm.GeneralEqmEqns.%s uses %s, but %s is NEITHER a price, NOR a ParamPath parameter, NOR an aggregate (determined by FnsToEvaluate)',finaleqmEqnNames{gg},temp{pp},basename)
                end
            elseif length(temp{pp})>7 && strcmp(temp{pp}(end-6:end),'_tplus1')
                basename=temp{pp}(1:end-7);
                if ~any(strcmp(basename,PricePathNames)) && ~any(strcmp(basename,ParamPathNames)) && ~any(strcmp(basename,AggVarNamesFE))
                    error('transpathoptions.finaleqm.GeneralEqmEqns.%s uses %s, but %s is NEITHER a price, NOR a ParamPath parameter, NOR an aggregate (determined by FnsToEvaluate)',finaleqmEqnNames{gg},temp{pp},basename)
                end
                if ~any(strcmp(basename,transpathoptions.finaleqm.tplus1Names))
                    transpathoptions.finaleqm.tplus1Names{end+1}=basename;
                end
            end
        end
    end
    % The update of the period-T prices: the same shooting rule as the path, set up on a copy so that nothing of the
    % path's own setup is touched. Gives permute (the eqn, in finaleqm eqn order, that updates each price), add, factor and keepold.
    temp=struct();
    temp.GEnewprice=3;
    temp.GEnewprice3.howtoupdate=transpathoptions.finaleqm.howtoupdate;
    temp=setupGEnewprice3_shooting(temp,transpathoptions.finaleqm.GeneralEqmEqns,PricePathNames,1,PricePathSizeVec,N_j);
    transpathoptions.finaleqm.permute=temp.GEnewprice3.permute;
    transpathoptions.finaleqm.add=temp.GEnewprice3.add;
    transpathoptions.finaleqm.factor=temp.GEnewprice3.factor;
    transpathoptions.finaleqm.keepold=temp.GEnewprice3.keepold;
    if ~isfield(transpathoptions.finaleqm,'multiGEweights')
        transpathoptions.finaleqm.multiGEweights=ones(1,nfinaleqmEqns);
    elseif numel(transpathoptions.finaleqm.multiGEweights)~=nfinaleqmEqns
        error('transpathoptions.finaleqm.multiGEweights must have one weight for each of transpathoptions.finaleqm.GeneralEqmEqns')
    end
    transpathoptions.finaleqm.multiGEweights=reshape(transpathoptions.finaleqm.multiGEweights,1,nfinaleqmEqns);
    clear AggVarNamesFE temp basename
end


%% Solve for the general eqm path
% GEnewprice: =1 quasi-Newton with Broyden updates, =2 Anderson acceleration, =3 the shooting algorithm
if transpathoptions.GEnewprice==1 % Damped Newton on the whole price path, Jacobian by finite differences (or the fake-news algorithm) with Broyden updates
    [PricePath,GEcondnPathmatrix]=TransitionPath_FHorz_quasiNewton(PricePath0, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, AgentDist_initial, jequalOneDist, n_d,n_a,n_z,vfoptions.n_e,N_j, N_d,N_a,N_semiz,N_z,N_e, l_d,l_aprime,l_a,l_semiz,l_z,l_e, d_grid,a_grid,z_grid,pi_z, d_gridvals, aprime_gridvals,a_gridvals,semiz_gridvals_J,z_gridvals_J,e_gridvals_J,semizze_gridvals_J_fastOLG, pi_semiz_J, pi_z_J,pi_e_J,pi_semiz_J_sim,pi_z_J_sim,pi_e_J_sim, ReturnFn, FnsToEvaluate, FnsToEvaluateCell, AggVarNames, FnsToEvaluateParamNames, GEeqnNames, GeneralEqmEqns, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, Parameters, DiscountFactorParamNames, AgeWeightsParamNames, AgeWeights_T, ReturnFnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, use_stockvars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, stockvarsNames, stockvarsInPricePathNames, vfoptions, simoptions, transpathoptions);
elseif transpathoptions.GEnewprice==2 % Anderson acceleration of the shooting update
    [PricePath,GEcondnPathmatrix]=TransitionPath_FHorz_Anderson(PricePath0, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, AgentDist_initial, jequalOneDist, n_d,n_a,n_z,vfoptions.n_e,N_j, N_d,N_a,N_semiz,N_z,N_e, l_d,l_aprime,l_a,l_semiz,l_z,l_e, d_gridvals, aprime_gridvals,a_gridvals,a_grid,semiz_gridvals_J,z_gridvals_J,e_gridvals_J,semizze_gridvals_J_fastOLG, pi_semiz_J, pi_z_J,pi_e_J,pi_semiz_J_sim,pi_z_J_sim,pi_e_J_sim, ReturnFn, FnsToEvaluateCell, AggVarNames, FnsToEvaluateParamNames, GEeqnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, Parameters, DiscountFactorParamNames, AgeWeights_T, ReturnFnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, use_stockvars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, stockvarsNames, stockvarsInPricePathNames, vfoptions, simoptions, transpathoptions);
elseif transpathoptions.GEnewprice==3 % the shooting algorithm
    [PricePath,GEcondnPathmatrix]=TransitionPath_FHorz_shooting(PricePath0, PricePathNames, PricePathSizeVec, l_p, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, AgentDist_initial, jequalOneDist, n_d,n_a,vfoptions.n_semiz,n_z,vfoptions.n_e,N_j, N_d,N_a,N_semiz,N_z,N_e, l_d,l_aprime,l_a,l_semiz,l_z,l_e, d_gridvals, aprime_gridvals,a_gridvals,a_grid,semiz_gridvals_J,z_gridvals_J,e_gridvals_J,semizze_gridvals_J_fastOLG, pi_semiz_J, pi_z_J,pi_e_J,pi_semiz_J_sim,pi_z_J_sim,pi_e_J_sim, ReturnFn, FnsToEvaluateCell, AggVarNames, FnsToEvaluateParamNames, GEeqnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, Parameters, DiscountFactorParamNames, AgeWeights_T, ReturnFnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, use_stockvars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, stockvarsNames, stockvarsInPricePathNames, vfoptions, simoptions, transpathoptions);
else
    error('transpathoptions.GEnewprice must be 1 (quasi-Newton), 2 (Anderson acceleration) or 3 (the shooting algorithm)')
end

% Switch the solution into structure for output.
% A price that depends on age is N_j-by-T, and a GE_by_age eqn is N_j-by-(T-1)
% (with transpathoptions.finaleqm, GEcondnPathmatrix has a T-th row, the general eqm conditions of the final eqm, in the
% order of transpathoptions.finaleqm.GeneralEqmEqns; they go in the third output)
for pp=1:length(PricePathNames)
    PricePathStruct.(PricePathNames{pp})=PricePath(:,PricePathSizeVec(1,pp):PricePathSizeVec(2,pp))';
end
gg_c=0;
for gg=1:length(GEeqnNames)
    if transpathoptions.GE_by_age(gg)==0
        gg_c=gg_c+1;
        GEcondnPath.(GEeqnNames{gg})=GEcondnPathmatrix(1:T-1,gg_c)';
    else
        GEcondnPath.(GEeqnNames{gg})=GEcondnPathmatrix(1:T-1,gg_c+1:gg_c+N_j)';
        gg_c=gg_c+N_j;
    end
end

%% The final stationary eqm (transpathoptions.finaleqm): period T of the solved path
% The value fn, agent dist and aggregates at the period-T prices, computed as in TransitionPath_FHorz_singlepathiter
if transpathoptions.usefinaleqm==1 && nargout==3
    Parameters_final=Parameters;
    for pp=1:length(PricePathNames)
        Parameters_final.(PricePathNames{pp})=gather(PricePath(T,PricePathSizeVec(1,pp):PricePathSizeVec(2,pp)));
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
    FinalEqm=struct();
    [FinalEqm.V,FinalEqm.Policy]=ValueFnIter_Case1_FHorz(transpathoptions.finaleqm.Inputs.n_d,transpathoptions.finaleqm.Inputs.n_a,transpathoptions.finaleqm.Inputs.n_z,N_j,transpathoptions.finaleqm.Inputs.d_grid,transpathoptions.finaleqm.Inputs.a_grid,transpathoptions.finaleqm.Inputs.z_grid,transpathoptions.finaleqm.Inputs.pi_z,transpathoptions.finaleqm.Inputs.ReturnFn,Parameters_final,transpathoptions.finaleqm.Inputs.DiscountFactorParamNames,[],transpathoptions.finaleqm.vfoptions);
    FinalEqm.StationaryDist=StationaryDist_FHorz_Case1(transpathoptions.finaleqm.Inputs.jequaloneDist,transpathoptions.finaleqm.Inputs.AgeWeightsParamNames,FinalEqm.Policy,transpathoptions.finaleqm.Inputs.n_d,transpathoptions.finaleqm.Inputs.n_a,transpathoptions.finaleqm.Inputs.n_z,N_j,transpathoptions.finaleqm.Inputs.pi_z,Parameters_final,transpathoptions.finaleqm.simoptions);
    FinalEqm.AggVars=EvalFnOnAgentDist_AggVars_FHorz_Case1(FinalEqm.StationaryDist,FinalEqm.Policy,transpathoptions.finaleqm.Inputs.FnsToEvaluate,Parameters_final,[],transpathoptions.finaleqm.Inputs.n_d,transpathoptions.finaleqm.Inputs.n_a,transpathoptions.finaleqm.Inputs.n_z,N_j,transpathoptions.finaleqm.Inputs.d_grid,transpathoptions.finaleqm.Inputs.a_grid,transpathoptions.finaleqm.Inputs.z_grid,transpathoptions.finaleqm.simoptions);
    FinalEqm.p=struct();
    for pp=1:length(PricePathNames)
        FinalEqm.p.(PricePathNames{pp})=Parameters_final.(PricePathNames{pp});
    end
    finaleqmEqnNames=fieldnames(transpathoptions.finaleqm.GeneralEqmEqns);
    FinalEqm.GeneralEqmConditions=struct();
    for gg=1:length(finaleqmEqnNames)
        FinalEqm.GeneralEqmConditions.(finaleqmEqnNames{gg})=gather(GEcondnPathmatrix(T,gg));
    end
end

if nargout==1
    varargout={PricePathStruct};
elseif nargout==2
    varargout={PricePathStruct,GEcondnPath};
elseif nargout==3
    varargout={PricePathStruct,GEcondnPath,FinalEqm};
end


end
