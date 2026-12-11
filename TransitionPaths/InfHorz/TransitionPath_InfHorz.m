function varargout=TransitionPath_InfHorz(PricePath0, ParamPath, T, V_final, AgentDist_initial, n_d,n_a,n_z, d_grid,a_grid,z_grid, pi_z, ReturnFn, FnsToEvaluate, GeneralEqmEqns, Parameters, DiscountFactorParamNames, transpathoptions, simoptions, vfoptions, EntryExitParamNames)
% This code will work for all transition paths except those that involve at
% change in the transition matrix pi_z (can handle a change in pi_z, but
% only if it is a 'surprise', not anticipated changes)
%
% PricePath0 is a structure with fields names being the Prices and each field containing a T-by-1 path. It is the initial guess for the PricePath.
% ParamPath is a structure with fields names being the parameter names of those parameters which change over the path and each field containing a T-by-1 path.
%
% transpathoptions is not a required input.
%
% transpathoptions.finaleqm solves the final stationary general eqm together with the path (see below, where it is set up).

% Remark to self: No real need for T as input, as this is anyway the length of PricePathOld

if prod(n_z)>1 && all(size(d_grid)==[prod(n_z),prod(n_z)]) % prod(n_z)>1: without z (n_z=0) and without d, d_grid=[] is [0,0] and would trip this
    error('Check input order: pi_z comes after z_grid') % Keep this error message until end of 2007, can remove after that
end

%% Check which transpathoptions have been used, set all others to defaults
if exist('transpathoptions','var')==0
    disp('No transpathoptions given, using defaults')
    % If transpathoptions is not given, just use all the defaults
    transpathoptions.t_updateJacobian=Inf; % GEnewprice=1 only: recompute the Jacobian from scratch every t_updateJacobian iterations, with Broyden rank-one updates in between. =1 is a full Newton method, =Inf computes it once and relies on Broyden thereafter
    transpathoptions.GEnewprice1.Jacobianmethod='LudwigPath'; % How the initial/reinitialised Jacobian is built for GEnewprice=1. 'LudwigPath' is the Omega kron I structure of Ludwig (2007) GSQN with Omega measured by perturbing the current price path in every period, costing nPrices path solves per rebuild. 'LudwigStationary' is the same structure with Omega taken instead at the final stationary eqm, as Ludwig sec 3.2 prescribes, costing nPrices+1 stationary solves once and never rebuilt. 'FullJacobian' finite-differences every (period,price) at (T-1)*nPrices path solves and assumes no structure, so it is the oracle the other two are checked against. 'LudwigSSJ' uses the sequence-space Jacobian as the initial matrix, keeping the cross-time structure that the two Ludwig methods collapse to the identity
    if ~isfield(transpathoptions,'GEnewprice1') || ~isfield(transpathoptions.GEnewprice1,'quasiNewton_reinitJacobian')
        if strcmp(transpathoptions.GEnewprice1.Jacobianmethod,'FullJacobian')
            transpathoptions.GEnewprice1.quasiNewton_reinitJacobian=10; % how many times the step may be halved before giving up on the direction and reinitialising the Jacobian. Rebuilding the full Jacobian costs (T-1)*nPrices path solves, so it is worth backtracking a long way first
        else
            transpathoptions.GEnewprice1.quasiNewton_reinitJacobian=3; % Ludwig's prescription: three line-search failures then reinitialise, which is cheap when the Jacobian is nPrices path solves
        end
    end
    transpathoptions.GEnewprice1.factor=0.1; % pnew=p+factor*dp, the factor on 'dp' when updating prices in the Newton (with Broyden) algorithm; a dampening hyperparameter, the smaller this number the smaller the update each iteration
    transpathoptions.epsprice=1e-3; % Finite-difference step used to build the Jacobian (used by GEnewprice=1, and by the fake-news Jacobian when that arrives). Do NOT make this small: with discretized choice the residual is a step function of the prices, so a tiny perturbation moves no policy and the difference is discretization noise rather than a derivative. Measured on the d_z model of CoreInfHorzTPathAlgoTests, rcond of the Jacobian was 2.5e-6 at 1e-5 and 2.5e-3 at 1e-3, a thousand times better for the same cost. Do not use sqrt(eps): with discretized choice the policy is a step function of prices, so a machine-precision bump moves no policy at all
    transpathoptions.GEnewprice1.BroydenRegularisation='minimumnorm'; % GEnewprice=1 only: how to regularise the Newton step, since the Jacobian of a price path is badly conditioned. 'minimumnorm' drops the directions the Jacobian does not resolve, 'TikhonovRegularisation' fades them out instead
    transpathoptions.GEnewprice1.Tikhonovlambda=1e-4; % GEnewprice=1 only, and only used by BroydenRegularisation='TikhonovRegularisation': the regularisation weight, taken relative to the largest singular value of the Jacobian so that it does not depend on the units of the prices
    transpathoptions.GEnewprice1.stepcap=0.1; % GEnewprice=1 only, and only used by BroydenRegularisation='stepcap': the most the Newton step may move the price path in one iteration, as a fraction of the length of the path itself
    transpathoptions.GEnewprice1.FullJacobianReuseVpath=0; % GEnewprice=1 with Jacobianmethod='FullJacobian' only: =0 builds the Jacobian one full path solve per column. =1 restarts the backward pass at the perturbed period instead, since the value fn at a later period cannot depend on an earlier price, which is exact and roughly halves the value fn work, at the cost of holding the whole path of V in memory
    transpathoptions.updatepert=0; % 0: build the new price path from all periods at once after the loop over t (updatePricePathNew_TPath_T), 1: build it period by period inside the loop (updatePricePathNew_TPath_tt, the original). Same answer either way for the shooting algorithm; =0 is what the Newton options need, as their Jacobian couples periods
    transpathoptions.anderson=struct(); % GEnewprice=2 only: the Anderson acceleration options, all documented in AndersonAcceleration(). Defaults are set there, except for safeguard just below
    transpathoptions.anderson.safeguard=0; % GEnewprice=2 only: 0: take every Anderson step. 1: evaluate the general eqm conditions at the trial point too, and fall back to a plain shooting step if the distance got worse, which costs a second path solve on every Anderson iteration
    transpathoptions.toleranceGEprices=Inf; % convergence criterion for GE prices, set =Inf to turn this off (it is off by default)
    transpathoptions.toleranceGEcondns=1e-4; % convergence criterion for GE condns
    transpathoptions.multiGEcriterion=1; % How to combine multiple GE condns (default is sum-of-squares)
    transpathoptions.multiGEweights=ones(1,length(fieldnames(GeneralEqmEqns)));
    transpathoptions.updateaccuracycutoff=10^(-9); % If the suggested update is less than this then don't bother; 10^(-9) is decent odds to be numerical error anyway (currently only works for transpathoptions.GEnewprice=3)
    transpathoptions.parallel=1+(gpuDeviceCount>0);
    % transpathoptions.GEnewprice must be set explicitly for now: =1 is Newton with Broyden updates, =3 is the shooting algorithm.
    % There is deliberately no default while the Newton options are being built, because 1 and 3 want different things
    % from the user (3 needs GEnewprice3.howtoupdate) and silently picking one would be the wrong kind of convenience.
    % RESTORE A DEFAULT LATER. The old line was:
    % transpathoptions.GEnewprice=1; % 1 is shooting algorithm, 0 is that the GE should evaluate to zero and the 'new' is the old plus the "non-zero" (for each time period separately), 2 is to do optimization routine with 'distance between old and new path', 3 is just same as 0, but easier to set up
    error('transpathoptions.GEnewprice must be set: =1 for quasi-Newton with Broyden updates, =2 for Anderson acceleration, =3 for the shooting algorithm')
    transpathoptions.oldpathweight=0.9; % default =0.9
    transpathoptions.weightscheme=1; % default =1
    transpathoptions.Ttheta=1;
    transpathoptions.maxiter=1000;
    transpathoptions.verbose=0;
    transpathoptions.graphpricepath=0; % 1: creates a graph of the 'current' price path which updates each iteration.
    transpathoptions.graphaggvarspath=0; % 1: creates a graph of the 'current' aggregate variables which updates each iteration.
    transpathoptions.graphGEcondns=0;  % 1: creates a graph of the 'current' general eqm conditions which updates each iteration.
    transpathoptions.historyofpricepath=0;
    % Constraints on the prices (see the setup below where PricePath becomes a matrix)
    transpathoptions.constrainpositive={};
    transpathoptions.constrain0to1={};
    transpathoptions.constrainAtoB={};
    transpathoptions.constraintstepfraction=0.5;
    transpathoptions.stockvars={}; % 'stockvars' are prices where you write '_tminus1' and it should cumulate (to there will be a general eqm eqn that relates the _tminus1 to the t for a price in PricePath)
    transpathoptions.weightsforpath=ones(T,length(GeneralEqmEqns)); % Won't actually be used under the defaults, but am still setting it.
    transpathoptions.tanimprovement=1;
else
    % Check transpathoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(transpathoptions,'t_updateJacobian')
        transpathoptions.t_updateJacobian=Inf; % GEnewprice=1 only: recompute the Jacobian from scratch every t_updateJacobian iterations, with Broyden rank-one updates in between. =1 is a full Newton method, =Inf computes it once and relies on Broyden thereafter
    end
    if ~isfield(transpathoptions,'GEnewprice1') || ~isfield(transpathoptions.GEnewprice1,'Jacobianmethod')
        transpathoptions.GEnewprice1.Jacobianmethod='LudwigPath'; % How the initial/reinitialised Jacobian is built for GEnewprice=1. 'LudwigPath' is the Omega kron I structure of Ludwig (2007) GSQN with Omega measured by perturbing the current price path in every period, costing nPrices path solves per rebuild. 'LudwigStationary' is the same structure with Omega taken instead at the final stationary eqm, as Ludwig sec 3.2 prescribes, costing nPrices+1 stationary solves once and never rebuilt. 'FullJacobian' finite-differences every (period,price) at (T-1)*nPrices path solves and assumes no structure, so it is the oracle the other two are checked against. 'LudwigSSJ' uses the sequence-space Jacobian as the initial matrix, keeping the cross-time structure that the two Ludwig methods collapse to the identity
    end
    % transpathoptions.GEnewprice1.LudwigGeneralEqmEqns has no default. It is only needed by
    % Jacobianmethod='LudwigStationary', and only when the GeneralEqmEqns refer to the previous or next period
    % (t-1 or t+1 prices, parameters or aggregate variables), which have no meaning in the stationary
    % general eqm that Ludwig's W is built from. It is then a copy of GeneralEqmEqns written with
    % same-period names only, same eqn names in the same order. TransitionPath_InfHorz_LudwigW errors
    % with an explanation if it is needed and absent.
    if ~isfield(transpathoptions,'GEnewprice1') || ~isfield(transpathoptions.GEnewprice1,'quasiNewton_reinitJacobian')
        if strcmp(transpathoptions.GEnewprice1.Jacobianmethod,'FullJacobian')
            transpathoptions.GEnewprice1.quasiNewton_reinitJacobian=10; % how many times the step may be halved before giving up on the direction and reinitialising the Jacobian. Rebuilding the full Jacobian costs (T-1)*nPrices path solves, so it is worth backtracking a long way first
        else
            transpathoptions.GEnewprice1.quasiNewton_reinitJacobian=3; % Ludwig's prescription: three line-search failures then reinitialise, which is cheap when the Jacobian is nPrices path solves
        end
    end
    if ~isfield(transpathoptions,'GEnewprice1') || ~isfield(transpathoptions.GEnewprice1,'factor')
        transpathoptions.GEnewprice1.factor=0.1; % pnew=p+factor*dp, the factor on 'dp' when updating prices in the Newton (with Broyden) algorithm; a dampening hyperparameter, the smaller this number the smaller the update each iteration
    end
    if ~isfield(transpathoptions,'epsprice')
        transpathoptions.epsprice=1e-3; % Finite-difference step used to build the Jacobian (used by GEnewprice=1, and by the fake-news Jacobian when that arrives). Do NOT make this small: with discretized choice the residual is a step function of the prices, so a tiny perturbation moves no policy and the difference is discretization noise rather than a derivative. Measured on the d_z model of CoreInfHorzTPathAlgoTests, rcond of the Jacobian was 2.5e-6 at 1e-5 and 2.5e-3 at 1e-3, a thousand times better for the same cost. Do not use sqrt(eps): with discretized choice the policy is a step function of prices, so a machine-precision bump moves no policy at all
    end
    if ~isfield(transpathoptions,'GEnewprice1') || ~isfield(transpathoptions.GEnewprice1,'BroydenRegularisation')
        transpathoptions.GEnewprice1.BroydenRegularisation='minimumnorm'; % GEnewprice=1 only: how to regularise the Newton step, since the Jacobian of a price path is badly conditioned. 'minimumnorm' drops the directions the Jacobian does not resolve, 'TikhonovRegularisation' fades them out instead
    end
    if ~isfield(transpathoptions,'GEnewprice1') || ~isfield(transpathoptions.GEnewprice1,'Tikhonovlambda')
        transpathoptions.GEnewprice1.Tikhonovlambda=1e-4; % GEnewprice=1 only, and only used by BroydenRegularisation='TikhonovRegularisation': the regularisation weight, taken relative to the largest singular value of the Jacobian so that it does not depend on the units of the prices
    end
    if ~isfield(transpathoptions,'GEnewprice1') || ~isfield(transpathoptions.GEnewprice1,'stepcap')
        transpathoptions.GEnewprice1.stepcap=0.1; % GEnewprice=1 only, and only used by BroydenRegularisation='stepcap': the most the Newton step may move the price path in one iteration, as a fraction of the length of the path itself
    end
    if ~isfield(transpathoptions,'GEnewprice1') || ~isfield(transpathoptions.GEnewprice1,'FullJacobianReuseVpath')
        transpathoptions.GEnewprice1.FullJacobianReuseVpath=0; % GEnewprice=1 with Jacobianmethod='FullJacobian' only: =0 builds the Jacobian one full path solve per column. =1 restarts the backward pass at the perturbed period instead, since the value fn at a later period cannot depend on an earlier price, which is exact and roughly halves the value fn work, at the cost of holding the whole path of V in memory
    end

    if ~isfield(transpathoptions,'updatepert')
        transpathoptions.updatepert=0; % 0: build the new price path from all periods at once after the loop over t (updatePricePathNew_TPath_T), 1: build it period by period inside the loop (updatePricePathNew_TPath_tt, the original). Same answer either way for the shooting algorithm; =0 is what the Newton options need, as their Jacobian couples periods
    end
    if ~isfield(transpathoptions,'anderson')
        transpathoptions.anderson=struct(); % GEnewprice=2 only: the Anderson acceleration options, all documented in AndersonAcceleration(). Defaults are set there, except for safeguard just below
    end
    if ~isfield(transpathoptions.anderson,'safeguard')
        transpathoptions.anderson.safeguard=0; % GEnewprice=2 only: 0: take every Anderson step. 1: evaluate the general eqm conditions at the trial point too, and fall back to a plain shooting step if the distance got worse, which costs a second path solve on every Anderson iteration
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
    if ~isfield(transpathoptions,'updateaccuracycutoff')
        transpathoptions.updateaccuracycutoff=10^(-9);
    end
    if ~isfield(transpathoptions,'parallel')
        transpathoptions.parallel=1+(gpuDeviceCount>0);
    end
    if ~isfield(transpathoptions,'GEnewprice')
        % transpathoptions.GEnewprice must be set explicitly for now: =1 is Newton with Broyden updates, =3 is the shooting algorithm.
        % There is deliberately no default while the Newton options are being built, because 1 and 3 want different things
        % from the user (3 needs GEnewprice3.howtoupdate) and silently picking one would be the wrong kind of convenience.
        % RESTORE A DEFAULT LATER. The old line was:
        % transpathoptions.GEnewprice=1; % 1 is shooting algorithm, 0 is that the GE should evaluate to zero and the 'new' is the old plus the "non-zero" (for each time period separately), 2 is to do optimization routine with 'distance between old and new path', 3 is just same as 0, but easier to set up
        error('transpathoptions.GEnewprice must be set: =1 for quasi-Newton with Broyden updates, =2 for Anderson acceleration, =3 for the shooting algorithm')
    end
    if ~isfield(transpathoptions,'oldpathweight')
        if transpathoptions.GEnewprice==3
            transpathoptions.oldpathweight=0; % user has to specify them as part of setup
        else
            transpathoptions.oldpathweight=0.9;
        end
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
    if ~isfield(transpathoptions,'weightsforpath')
        transpathoptions.weightsforpath=ones(T,length(GeneralEqmEqns));
    end
    if ~isfield(transpathoptions,'tanimprovement')
        transpathoptions.tanimprovement=1;
    end
end
if transpathoptions.parallel~=2
    error('Transition paths can only be solved if you have a GPU')
end

%% transpathoptions.finaleqm: the final stationary general eqm solved jointly with the path
% As in TransitionPath_Case1_FHorz (see there for the details): without it the final stationary general eqm is an input
% (V_final, the period-T prices, transpathoptions.finalvalues); with it the period-T prices are unknowns like those of every
% other period. Each iteration of the path evaluates the stationary eqm at the period-T prices (ValueFnIter_InfHorz,
% StationaryDist_InfHorz and EvalFnOnAgentDist_AggVars_InfHorz, with the inputs exactly as given here), which gives the
% V_final the backward pass starts from and the aggregates that _tplus1 of an aggregate reads at T-1, and evaluates the
% general eqm conditions of the final eqm, which update the period-T prices in the same step (shooting or Anderson) that
% updates the rest of the path. The stationary problem is solved from scratch every iteration (no warm start from the
% previous iteration), so that one iteration of the path stays a function of the price path alone, as Anderson needs.
%   transpathoptions.finaleqm.GeneralEqmEqns: the general eqm conditions of the final stationary eqm, one per price
%       (required, there is no default). name_tminus1, of a price, a ParamPath parameter or an aggregate, is its value in
%       period T-1 of the path: that is how the final eqm is tied to the path (e.g. debt: D-D_tminus1). name_tplus1 is the
%       period-T value itself.
%   transpathoptions.finaleqm.howtoupdate: pairs each of them with a price, in the format of GEnewprice2.howtoupdate
%       (eqn name, price name, add, factor), with factors of its own.
%   transpathoptions.finaleqm.multiGEweights (optional, default all ones): their weights in the convergence criterion.
%   transpathoptions.finaleqm.vfoptions and .simoptions (optional, default the vfoptions and simoptions input here):
%       the options of the stationary value fn and agent dist commands.
% Inside the stationary problem a _tminus1 or _tplus1 (in the ReturnFn, discount factor or FnsToEvaluate) is the period-T
% value itself. V_final must be input as [] (it is computed), and transpathoptions.finalvalues must not be set. The third
% output is the final eqm: its prices, general eqm conditions, V, Policy, StationaryDist and AggVars.
% Not yet implemented with quasi-Newton (GEnewprice=1), stockvars or updatepert=1, prices with more than one column,
% localsearch, semi-exogenous states, experience assets or exotic preferences; each is refused below.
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
    if isfield(transpathoptions.finaleqm.vfoptions,'n_semiz')
        if prod(transpathoptions.finaleqm.vfoptions.n_semiz)>0
            error('transpathoptions.finaleqm is not yet implemented with semi-exogenous states (email me if you want this)')
        end
    end
elseif nargout>=3
    error('The third output of TransitionPath_InfHorz is the final stationary eqm, which only exists with transpathoptions.finaleqm')
end


%% Check which vfoptions have been used, set all others to defaults
% A diagnostic for vfoptions.localsearch, off by default. Defaulted HERE rather than inside the
% localsearch validation, because TransitionPath_InfHorz_shooting reads it on every solve and MATLAB
% evaluates the first operand of && before it can short-circuit, so an unset field errors even when
% local search is off. See the report at the end of TransitionPath_InfHorz_shooting.
if ~isfield(transpathoptions,'localsearchdiagnostic')
    transpathoptions.localsearchdiagnostic=0;
end

if exist('vfoptions','var')==0
    disp('No vfoptions given, using defaults')
    %If vfoptions is not given, just use all the defaults
    vfoptions.verbose=0;
    vfoptions.lowmemory=0;
    % Model setup:
    vfoptions.exoticpreferences='None';
    vfoptions.experienceasset=0;
    % Exogenous shocks
    vfoptions.n_semiz=0;
    vfoptions.n_e=0;
    % Algorithm to use:
    vfoptions.solnmethod='purediscretization'; % Currently this does nothing
    vfoptions.divideandconquer=0;
    vfoptions.gridinterplayer=0;
    vfoptions.localsearch=0;
else
    %Check vfoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(vfoptions,'lowmemory')
        vfoptions.lowmemory=0;
    end
    if ~isfield(vfoptions,'verbose')
        vfoptions.verbose=0;
    end
    % Model setup:
    if ~isfield(vfoptions,'exoticpreferences')
        vfoptions.exoticpreferences='None';
    end
    if strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic')
        if ~isfield(vfoptions,'quasi_hyperbolic')
            vfoptions.quasi_hyperbolic='Naive'; % This is the default, alternative is 'Sophisticated'.
        elseif ~strcmp(vfoptions.quasi_hyperbolic,'Naive') && ~strcmp(vfoptions.quasi_hyperbolic,'Sophisticated')
            error('When using Quasi-Hyperbolic discounting vfoptions.quasi_hyperbolic must be either Naive or Sophisticated \n')
        end
    end
    if ~isfield(vfoptions,'experienceasset')
            vfoptions.experienceasset=0;
    end
    % Exogenous shocks
    if ~isfield(vfoptions,'n_semiz')
        vfoptions.n_semiz=0;
    end
    if ~isfield(vfoptions,'n_e')
        vfoptions.n_e=0;
    end
    % Algorithm to use:
    if ~isfield(vfoptions,'solnmethod')
        vfoptions.solnmethod='purediscretization'; % Currently this does nothing
    end
    if ~isfield(vfoptions,'divideandconquer')
        vfoptions.divideandconquer=0;
    end
    if ~isfield(vfoptions,'gridinterplayer')
        vfoptions.gridinterplayer=0;
    elseif vfoptions.gridinterplayer==1
        if ~isfield(vfoptions,'ngridinterp')
            error('When using vfoptions.gridinterplayer=1 you must set vfoptions.ngridinterp')
        end
    end
    if ~isfield(vfoptions,'localsearch')
        vfoptions.localsearch=0;
    % ONLY 0 AND 1 ARE MEANINGFUL HERE. ValueFnOnTransPath_InfHorz reads a THIRD value: it ignores
    % localsearch=1 with a warning, because it has no verification sweep to certify a restricted answer
    % against, and takes localsearch=2 as "force it anyway". A vfoptions struct carrying that 2 can
    % easily reach this command instead -- the test bank hands related structs to both -- and 2 would
    % otherwise fall through every ==1 test below, running an unrestricted search AND skipping the whole
    % localsearch validation block: no nlocalsearch requirement, no grid-size check, none of the
    % refusals. Silently. So it is refused by name.
    elseif vfoptions.localsearch~=0 && vfoptions.localsearch~=1
        error('vfoptions.localsearch must be 0 or 1 here; the value 2 is only meaningful to ValueFnOnTransPath_InfHorz, which uses it to force a restricted search it would otherwise ignore')
    elseif vfoptions.localsearch==1
        if ~isfield(vfoptions,'nlocalsearch')
            error('When using vfoptions.localsearch=1 you must set vfoptions.nlocalsearch')
        end
        % nlocalsearch=0 would make the window a single grid point. Without the grid interpolation
        % layer that is a search over one aprime, and with it there is no second point to put the
        % ngridinterp points between, so the layer would do nothing at all. Neither is a solver.
        if vfoptions.nlocalsearch<1
            error('vfoptions.nlocalsearch must be at least 1')
        end
        % nlocalsearch is the STARTING window. TransitionPath_InfHorz_shooting ratchets it: up by
        % nlocalsearchup whenever the answer sat on a window edge anywhere (excluding the grid's own
        % edges, which are corner solutions rather than a window that is too narrow), and down by
        % nlocalsearchdown otherwise. It resets to nlocalsearch after every standard sweep.
        % Up is larger than down by default because the costs are asymmetric: too narrow means an
        % approximate sweep, recovered only through an extra verification round, while too wide costs
        % only a little speed.
        if ~isfield(vfoptions,'nlocalsearchup')
            vfoptions.nlocalsearchup=2;
        end
        if ~isfield(vfoptions,'nlocalsearchdown')
            vfoptions.nlocalsearchdown=1;
        end
        if vfoptions.nlocalsearchup<1 || vfoptions.nlocalsearchdown<1
            error('vfoptions.nlocalsearchup and vfoptions.nlocalsearchdown must both be at least 1')
        end
        % SHOOTING (GEnewprice=3) and ANDERSON (GEnewprice=2) both carry the reference from one
        % iteration to the next. Anderson does it through AndersonAccelerationTPath, a fork of the
        % accelerator: the shared AndersonAcceleration takes a PURE residual function and serves the
        % stationary general eqm code too, so state could not be threaded through it without changing
        % that contract for a caller which has none.
        % QUASI-NEWTON (GEnewprice=1) is still refused. It perturbs prices to build a Jacobian, and
        % the reference for a perturbed path has to be the BASELINE path's rather than the previous
        % perturbation's, or each column of the Jacobian is computed against a different restriction.
        % That is a separate design question, not plumbing.
        % Without a refusal the unsupported algorithms would run every iteration against the stay-put
        % default reference and never take a verification sweep, and so return a wrong path in
        % silence -- which is the worst thing this option could do.
        if transpathoptions.GEnewprice~=3 && transpathoptions.GEnewprice~=2
            error('vfoptions.localsearch=1 currently requires transpathoptions.GEnewprice=3 (shooting) or 2 (Anderson)')
        end
        % It works with and without z, and with and without e: the reference is indexed by everything the search conditions
        % on, [N_dref,N_a(,N_z)(,N_e)].
        % prod(...)>0 as well as isfield, because this command sets vfoptions.n_e=0 and
        % vfoptions.n_semiz=0 above, so the fields exist on every model and isfield alone would
        % refuse everything. Same idiom as ReturnFnParamNamesFn.
        if isfield(vfoptions,'n_semiz') && prod(vfoptions.n_semiz)>0
            error('vfoptions.localsearch=1 is not implemented with a semi-exogenous state')
        end
        % The experience asset branch of Step1 calls its own single step directly, bypassing the
        % dispatcher, so without this the option would be silently ignored rather than refused
        if vfoptions.experienceasset>=1
            error('vfoptions.localsearch=1 is not implemented with an experience asset')
        end
        % The window slides at the grid ends to stay 2*nlocalsearch+1 points wide, so the grid
        % has to be at least that long
        if n_a(1)<2*vfoptions.nlocalsearch+1
            error('vfoptions.nlocalsearch is too large for the grid: need n_a>=2*nlocalsearch+1')
        end
        % WITH A d, the standard sweeps of the solve become SEED sweeps: unrestricted, but returning
        % a coarse aprime argmax per (d,a,z) so that the next restricted sweep has a window centre
        % for every d and not only the one that sweep chose.
        % SEED SWEEPS HONOUR vfoptions.divideandconquer, which matters because DC is a memory option
        % and the seed sweep is the unrestricted one: with a d and no interpolation layer its return
        % matrix is about 2 GB at N_d=51, N_a=1001, N_z=5, against about 63 MB under DC. A model that
        % needs DC to be solvable at all can therefore still use local search.
        % The RESTRICTED sweeps IGNORE DC, silently, as they ignore vfoptions.lowmemory: a window
        % fits whatever the full sweep needs, and the window IS the restriction, so DC has nothing to
        % add there. They used to REFUSE it, which meant a user who set divideandconquer for the
        % memory reason above hit an error on the first restricted sweep and could not solve at all.
    end
end

if vfoptions.divideandconquer==1
    if ~isfield(vfoptions,'level1n')
        if isscalar(n_a)
            vfoptions.level1n=floor(sqrt(n_a(1)));
            if n_a(1)<5
                error('cannot use vfoptions.divideandconquer=1 with less than 5 points in the a variable (you need to turn off divide-and-conquer, or put more points into the a variable)')
            end
        elseif length(n_a)==2
            vfoptions.level1n=[floor(sqrt(n_a(1))),n_a(2)]; % default DC2A: level1n(2)==n_a(2) triggers DC2A branch
            if n_a(1)<5
                error('cannot use vfoptions.divideandconquer=1 with less than 5 points in the a variable (you need to turn off divide-and-conquer, or put more points into the a variable)')
            end
        end
        if vfoptions.verbose==1
            fprintf('Suggestion: When using vfoptions.divideandconquer it will be faster or slower if you set different values of vfoptions.level1n (for smaller models 7 or 9 is good, but for larger models something 15 or 21 can be better) \n')
        end
    end
end
vfoptions.parallel=2; % GPU, has to be or transpath will already have thrown an error
% The transition path experience asset codes only have DC1 (one standard endogenous state) single steps
if vfoptions.divideandconquer==1 && length(n_a)>2 && vfoptions.experienceasset>=1
    error('On an InfHorz transition path, vfoptions.divideandconquer=1 with an experience asset only allows one standard endogenous state (you have length(n_a)>2, the last being the experience asset)')
end

%% Semi-exogenous states, vfoptions.n_semiz
% The last vfoptions.l_dsemiz decision variables (d2) drive the semiz transitions pi_semiz(semiz,semiz',d2); any others
% are d1. Exogenous states are (semiz,z,e), semiz fastest. Supported on the path for one endogenous state, with/without
% d1, z and e, with plain, divideandconquer, gridinterplayer, and both. Everything else is REFUSED, because the
% substeps that would otherwise be reached know nothing about semiz and would solve a different model.
if prod(vfoptions.n_semiz)>0
    if prod(n_d)==0
        error('Transition paths with semi-exogenous states (vfoptions.n_semiz) require a decision variable: the last vfoptions.l_dsemiz decision variables determine the semiz transitions')
    end
    if length(n_a)>1
        error('Transition paths with semi-exogenous states (vfoptions.n_semiz) only allow a single endogenous state (cannot have length(n_a)>1)')
    end
    if vfoptions.experienceasset>=1
        error('Transition paths with semi-exogenous states (vfoptions.n_semiz) are not yet implemented together with an experience asset')
    end
    if ~strcmp(vfoptions.exoticpreferences,'None')
        error('Transition paths with semi-exogenous states (vfoptions.n_semiz) are not yet implemented with vfoptions.exoticpreferences')
    end
    if vfoptions.localsearch~=0
        error('vfoptions.localsearch=1 is not implemented with a semi-exogenous state')
    end
    if transpathoptions.GEnewprice==1
        % The two methods that build the Jacobian at the stationary eqm call stationary/SSJ machinery that is not
        % given the semiz setup, and the triangular FullJacobian reuses a baseline value fn path built with the
        % non-semiz single step. The other two only call the path solver itself, and so are fine.
        if strcmp(transpathoptions.GEnewprice1.Jacobianmethod,'LudwigSSJ') || strcmp(transpathoptions.GEnewprice1.Jacobianmethod,'LudwigStationary')
            error('transpathoptions.GEnewprice1.Jacobianmethod=''%s'' is not implemented with semi-exogenous states; use ''LudwigPath'' or ''FullJacobian''',transpathoptions.GEnewprice1.Jacobianmethod)
        end
        if strcmp(transpathoptions.GEnewprice1.Jacobianmethod,'FullJacobian') && transpathoptions.GEnewprice1.FullJacobianReuseVpath==1
            error('transpathoptions.GEnewprice1.FullJacobianReuseVpath=1 is not implemented with semi-exogenous states. Set it to 0 to use the plain Jacobian loop')
        end
    end
end

%% Check which simoptions have been used, set all others to defaults
if exist('simoptions','var')==0
    simoptions.verbose=0;
    simoptions.tolerance=10^(-9);
    simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
    % Model setup
    simoptions.experienceasset=0;
    % Algorithm to use
    simoptions.gridinterplayer=0;
else
    %Check vfoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(simoptions,'tolerance')
        simoptions.tolerance=10^(-9);
    end
    if ~isfield(simoptions,'gpusparse')
        simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
    end
    if ~isfield(simoptions,'verbose')
        simoptions.verbose=0;
    end
    % Model setup
    if ~isfield(simoptions,'experienceasset')
        simoptions.experienceasset=0;
    end
    % Algorithm to use
    if ~isfield(simoptions,'gridinterplayer')
        simoptions.gridinterplayer=0;
    elseif simoptions.gridinterplayer==1
        if ~isfield(simoptions,'ngridinterp')
            error('When using simoptions.gridinterplayer=1 you must set simoptions.ngridinterp')
        end
    end
end
simoptions.parallel=2; % GPU, has to be or transpath will already have thrown an error

%% Check the sizes of some of the inputs
N_d=prod(n_d);
% N_a=prod(n_a);
N_z=prod(n_z);

if N_d>0
    if any(size(d_grid)~=[sum(n_d), 1]) && any(size(d_grid)~=[prod(n_d), length(n_d)]) % stacked-column-grid or joint-grid
        fprintf('d_grid is of size: %i by % i, while sum(n_d) is %i \n',size(d_grid,1),size(d_grid,2),sum(n_d))
        error('d_grid is not the correct shape [should be stacked-column of size sum(n_d)-by-1), or a joint-grid of size prod(n_z)-by-length(n_z) ] \n')
    end
end
if any(size(a_grid)~=[sum(n_a), 1])
    fprintf('a_grid is of size: %i by % i, while sum(n_a) is %i \n',size(a_grid,1),size(a_grid,2),sum(n_a))
    error('a_grid is not the correct shape (should be of size sum(n_a)-by-1) \n')
% check z_grid below when converting to z_gridvals
elseif any(size(pi_z)~=[N_z, N_z])
    fprintf('pi is of size: %i by % i, while N_z is %i \n',size(pi_z,1),size(pi_z,2),N_z)
    error('pi is not of size N_z-by-N_z \n')
end
if length(fieldnames(PricePath0))~=length(fieldnames(GeneralEqmEqns))
    fprintf('PricePath has %i prices and GeneralEqmEqns is % i eqns \n',length(fieldnames(PricePath0)), length(fieldnames(GeneralEqmEqns)))
    error('Initial PricePath contains less variables than GeneralEqmEqns (structure) \n')
end

%% Internally PricePath is matrix of size T-by-'number of prices'.
% ParamPath is matrix of size T-by-'number of parameters that change over the transition path'.
[PricePath0,ParamPath,PricePathNames,ParamPathNames,PricePathSizeVec,ParamPathSizeVec]=PricePathParamPath_StructToMatrix(PricePath0,ParamPath,T);

PricePathStruct=struct();

%% Constraints on the prices
% transpathoptions.constrainpositive, constrain0to1 and constrainAtoB (with constrainAtoBlimits.(name)=[A,B]) take
% the names of PricePath prices, with the same meanings as the heteroagentoptions of the same names, and apply to
% every period (and every column of a price that has more than one). The bounds are open: the prices must stay
% strictly inside them.
% They are NOT handled by a change of variables, as the stationary general eqm does. The transition path
% algorithms are not optimizers: their updates are defined in price units (howtoupdate moves a price by a factor
% times its general eqm residual), and a change of variables would change what every update means, even where no
% constraint is anywhere near binding. Instead the algorithm proposes its update as usual, and any (period,price)
% that the update would take past a bound moves only transpathoptions.constraintstepfraction of the way from its
% current value to the bound (a fraction-to-the-boundary rule, as interior-point methods use). Elements that stay
% inside are untouched, so a path whose constraints never bind is computed exactly as without them, and the bound
% is approached geometrically when the solution is near it.
% So there is nothing to choose between a log and a softplus transform here, and constrainpositivemethod (which
% heteroagentoptions has) is ignored.
% transpathoptions.constraintstepfraction is a scalar (the same for every constrained price), or a struct by price name,
% e.g. constraintstepfraction.r=0.25, like constrainAtoBlimits; a constrained price that is not named gets 0.5.
% The bounds are put in transpathoptions.pricepathlowerbound and pricepathupperbound, and the step fractions in
% transpathoptions.constraintstepfractionvec, one entry per column of PricePath (-Inf and Inf, and 0.5, where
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
    % All three algorithms apply the constraints: shooting (GEnewprice=3) and Anderson (=2, both types, with and without
    % local search) cut back each element of the update by constraintstepfraction; quasi-Newton (=1) shortens the
    % whole Newton step by one scalar, so as to keep its direction (see TransitionPath_InfHorz_quasiNewton).
end

%%
% If using GPU make sure all the relevant inputs are GPU arrays (not standard arrays)
pi_z=gpuArray(pi_z);
d_grid=gpuArray(d_grid);
a_grid=gpuArray(a_grid);
z_grid=gpuArray(z_grid);
PricePath0=gpuArray(PricePath0);
ParamPath=gpuArray(ParamPath);
V_final=gpuArray(V_final);
% Tan improvement means we want agent dist on cpu
AgentDist_initial=gather(AgentDist_initial);


%% Check the sizes of some of the inputs
N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(vfoptions.n_e);
% vfoptions.lowmemory=2 loops over both z and e, so it is only possible in models with both z and e
if vfoptions.lowmemory==2 && (N_z==0 || N_e==0)
    error('vfoptions.lowmemory=2 is only possible in models with both z and e (it loops over both), use vfoptions.lowmemory=1')
end
if N_e>0
    % The e shocks are set up from simoptions below (ExogShockSetup_InfHorz_TPath), so if they were only
    % given in vfoptions, copy them across
    if ~isfield(simoptions,'n_e')
        simoptions.n_e=vfoptions.n_e;
        if isfield(vfoptions,'EiidShockFn')
            simoptions.EiidShockFn=vfoptions.EiidShockFn;
        else
            simoptions.e_grid=vfoptions.e_grid;
            simoptions.pi_e=vfoptions.pi_e;
        end
    end
    if vfoptions.experienceasset>=1
        error('Transition paths with an experience asset are not yet implemented with an e variable')
    end
end

if N_d==0
    l_d=0;
else
    l_d=length(n_d);
end
l_a=length(n_a);
l_aprime=l_a;
if vfoptions.experienceasset>=1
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
N_semiz=prod(vfoptions.n_semiz);
if N_semiz==0
    l_semiz=0;
else
    l_semiz=length(vfoptions.n_semiz);
end

%% Implement new way of handling ReturnFn inputs
ReturnFnParamNames=ReturnFnParamNamesFn(ReturnFn,n_d,n_a,n_z,0,vfoptions,Parameters,[PricePathNames(:);ParamPathNames(:)]); % X_tminus1 of a price or ParamPath parameter need not be in Parameters

%% Set up exogenous shock processes
[z_gridvals, pi_z, pi_z_sparse, e_gridvals, pi_e, pi_e_sparse, ze_gridvals, transpathoptions, simoptions]=ExogShockSetup_InfHorz_TPath(n_z,z_grid,pi_z,Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,T,transpathoptions,simoptions,4);
% Convert z and e to joint-grids and transition matrix
% output: z_gridvals, pi_z, e_gridvals, pi_e, transpathoptions,vfoptions,simoptions

% Sets up
% transpathoptions.zpathtrivial=1; % z_gridvals and pi_z are not varying over the path
%                              =0; % they vary over path, so z_gridvals_T and pi_z_T
% transpathoptions.epathtrivial=1; % e_gridvals and pi_e are not varying over the path
%                              =0; % they vary over path, so e_gridvals_T and pi_e_T
% and
% transpathoptions.gridsinGE=1; % grids depend on a GE parameter and so need to be recomputed every iteration
%                           =0; % grids are exogenous
%
% transpathoptions.zepathtrivial=0 when either of zpathtrival and epathtrivial both are zero

%% Set up semi-exogenous states
% The semiz transition depends on the decision d2, so semiz is carried as part of the composite exogenous state
% bothz=(semiz,z) [semiz fastest, e kept separate] in the value function, and (semiz,z,e) in the agent distribution.
% What the substeps need is stashed in vfoptions.setup_semiexo and simoptions.setup_semiexo, so that the solver
% signatures do not change. The substeps route to their SemiExo variants when prod(n_semiz)>0.
if N_semiz>0
    [semiz_gridvals, pi_semiz, transpathoptions, vfoptions]=SemiExogShockSetup_InfHorz_TPath(n_d,d_grid,Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,T,transpathoptions,vfoptions,4);
    % semiz_gridvals [N_semiz,l_semiz] and pi_semiz [N_semiz,N_semiz,N_dsemiz] (gpu); transpathoptions.semizpathtrivial,
    % and transpathoptions.pi_semiz_T [N_semiz,N_semiz,N_dsemiz,T] (gpu) when semizpathtrivial=0
    vfoptions.setup_semiexo.semiz_gridvals=semiz_gridvals;
    vfoptions.setup_semiexo.pi_semiz=pi_semiz;
    simoptions.n_semiz=vfoptions.n_semiz;
    simoptions.l_dsemiz=vfoptions.l_dsemiz;
    simoptions.setup_semiexo=vfoptions.setup_semiexo;
    simoptions.setup_semiexo.pi_semiz=gather(pi_semiz); % agent distribution iteration is performed on cpu
    % Joint grid on (semiz,z,e), semiz fastest, used for AggVars (semiz disguised as part of z)
    if N_z==0 && N_e==0
        simoptions.setup_semiexo.semizze_gridvals=semiz_gridvals;
    else
        N_ze=max(N_z,1)*max(N_e,1);
        simoptions.setup_semiexo.semizze_gridvals=[repmat(semiz_gridvals,N_ze,1),repelem(ze_gridvals,N_semiz,1)];
        if transpathoptions.zepathtrivial==0
            % z and/or e grids vary over the path (the semiz grid cannot): [N_semiz*N_ze,l_semiz+l_z+l_e,T]
            transpathoptions.semizze_gridvals_T=[repmat(semiz_gridvals,N_ze,1,T),repelem(transpathoptions.ze_gridvals_T,N_semiz,1,1)];
        end
    end
else
    if isfield(simoptions,'n_semiz') && prod(simoptions.n_semiz)>0
        error('Transition paths: simoptions.n_semiz is set but vfoptions.n_semiz is not. The semi-exogenous state setup (n_semiz, semiz_grid, SemiExoStateFn or pi_semiz, l_dsemiz) is read from vfoptions')
    end
    simoptions.n_semiz=0;
end

%% If using any non-standard endogenous states, setup for those
[vfoptions,simoptions]=SetupNonStandardEndoStates_InfHorz_TPath(n_d,n_a,d_grid,a_grid,vfoptions,simoptions);

%% Setup for V_final
% Note: I keep Policy as having a first dimension (even if it is just 1)
% With transpathoptions.finaleqm, V_final is [] here: it is computed from the period-T prices in every iteration, by
% TransitionPath_InfHorz_singlepathiter, which puts it in the same shapes as below
if transpathoptions.usefinaleqm==0
    if N_semiz>0 % V keeps the composite bothz=(semiz,z) dimension, e separate
        if N_e==0
            V_final=reshape(V_final,[N_a,N_semiz*max(N_z,1)]);
        else
            V_final=reshape(V_final,[N_a,N_semiz*max(N_z,1),N_e]);
        end
    elseif N_e==0
        if N_z==0
            V_final=reshape(V_final,[N_a,1]);
        else
            V_final=reshape(V_final,[N_a,N_z]);
        end
    else
        if N_z==0
            V_final=reshape(V_final,[N_a,N_e]);
        else
            V_final=reshape(V_final,[N_a,N_z,N_e]);
        end
    end
end

%% Setup for AgentDist_initial
if N_semiz>0 % (a,semiz,z,e), semiz fastest
    AgentDist_initial=reshape(AgentDist_initial,[N_a*N_semiz*max(N_z,1)*max(N_e,1),1]);
elseif N_e==0  % no z, no e
    if N_z==0
        AgentDist_initial=reshape(AgentDist_initial,[N_a,1]);
    else % z, no e
        AgentDist_initial=reshape(AgentDist_initial,[N_a*N_z,1]);
    end
else
    if N_z==0 % no z, e
        AgentDist_initial=reshape(AgentDist_initial,[N_a*N_e,1]);
    else % z & e
        AgentDist_initial=reshape(AgentDist_initial,[N_a*N_z*N_e,1]);
    end
end


%% Change to FnsToEvaluate as cell so that it is not being recomputed all the time
l_daprime=l_d+l_a;
if vfoptions.experienceasset>=1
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
    vfoptions.policyind2val_finegridinput=1; % aprime_gridvals contains the fine grid for the first asset (tells PolicyInd2Val_InfHorz_TPath)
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


%% If using a shooting algorithm, set that up
if transpathoptions.GEnewprice==2 && (~isfield(transpathoptions,'GEnewprice2') || ~isfield(transpathoptions.GEnewprice2,'howtoupdate'))
    % Anderson acceleration accelerates the shooting map, so it needs the same instructions the shooting algorithm does
    error('transpathoptions.GEnewprice=2 (Anderson acceleration) requires transpathoptions.GEnewprice2.howtoupdate (same format as GEnewprice3.howtoupdate)')
end
transpathoptions=setupGEnewprice3_shooting(transpathoptions,GeneralEqmEqns,PricePathNames);


%% Check if using _tminus1 and/or _tplus1 variables.
% The ReturnFn can use _tminus1 (not _tplus1), and the discount factor _tplus1 and _tminus1, of prices and ParamPath parameters
[tplus1priceNames,tminus1priceNames,tminus1AggVarsNames,tminus1paramNames,tplus1pricePathkk,use_tplus1price,use_tminus1price,use_tminus1params,use_tminus1AggVars,tplus1paramNames,~,tplus1paramNamesGE,tplus1AggVarsNames]=inputsFindtplus1tminus1(FnsToEvaluate,GeneralEqmEqns,PricePathNames,ParamPathNames,{},transpathoptions,ReturnFnParamNames,DiscountFactorParamNames);
% The discount factor's _tplus1 of a ParamPath parameter is set by the value fn step (Step1); it travels in
% transpathoptions so that the solvers between here and there do not change.
transpathoptions.tplus1paramNames=tplus1paramNames;
% _tplus1 of a ParamPath parameter in FnsToEvaluate, GeneralEqmEqns or intermediateEqns (set in the forward iteration, by
% TransitionPath_InfHorz_singlepathiter, which reads it from transpathoptions so the solvers in between do not change)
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
% Ludwig's W is built from stationary general eqm solves, which would read a _tminus1/_tplus1 in the ReturnFn or
% discount factor as a fixed parameter rather than moving it with the price
if transpathoptions.GEnewprice==1 && strcmp(transpathoptions.GEnewprice1.Jacobianmethod,'LudwigStationary')
    VFnLagNames=[ReturnFnParamNames(:);DiscountFactorParamNames(:)];
    for pp=1:length(VFnLagNames)
        if (length(VFnLagNames{pp})>8 && strcmp(VFnLagNames{pp}(end-7:end),'_tminus1')) || (length(VFnLagNames{pp})>7 && strcmp(VFnLagNames{pp}(end-6:end),'_tplus1'))
            error('transpathoptions.GEnewprice1.Jacobianmethod=''LudwigStationary'' cannot be used when the ReturnFn or discount factor uses _tminus1 or _tplus1 (found %s); use ''LudwigPath'' or ''FullJacobian'' instead',VFnLagNames{pp})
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
% _tplus1 of an aggregate needs the general eqm conditions of every period evaluated after the forward iteration, which
% updatepert=1 (and so stockvars) does not do: it updates each price inside the loop over t
if ~isempty(transpathoptions.tplus1AggVarsNames) && (transpathoptions.updatepert==1 || use_stockvars==1)
    error('GeneralEqmEqns or intermediateEqns use %s_tplus1 (_tplus1 of an aggregate), which cannot be used with transpathoptions.updatepert=1 or transpathoptions.stockvars (both evaluate the general eqm conditions inside the loop over t, before the next period aggregates exist)',transpathoptions.tplus1AggVarsNames{1})
end

%% transpathoptions.finaleqm: the general eqm conditions of the final stationary eqm, and what it cannot yet be used with
% (see near the top of this command for what it does)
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
    if any(PricePathSizeVec(2,:)-PricePathSizeVec(1,:)>0)
        error('transpathoptions.finaleqm is not yet implemented with prices that have more than one column (email me if you want this)')
    end
    if vfoptions.localsearch==1
        error('transpathoptions.finaleqm is not yet implemented with vfoptions.localsearch=1 (email me if you want this)')
    end
    if vfoptions.experienceasset>=1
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
    for ff=1:length(AggVarNames)
        temp=getAnonymousFnInputNames(FnsToEvaluate.(AggVarNames{ff}));
        for pp=1:length(temp)
            if length(temp{pp})>8 && strcmp(temp{pp}(end-7:end),'_tminus1') && any(strcmp(temp{pp}(1:end-8),AggVarNames))
                error('transpathoptions.finaleqm cannot be used when FnsToEvaluate use _tminus1 of an aggregate (%s uses %s)',AggVarNames{ff},temp{pp})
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
                elseif any(strcmp(basename,AggVarNames))
                    if ~any(strcmp(basename,transpathoptions.finaleqm.tminus1AggVarsNames))
                        transpathoptions.finaleqm.tminus1AggVarsNames{end+1}=basename;
                    end
                else
                    error('transpathoptions.finaleqm.GeneralEqmEqns.%s uses %s, but %s is NEITHER a price, NOR a ParamPath parameter, NOR an aggregate (determined by FnsToEvaluate)',finaleqmEqnNames{gg},temp{pp},basename)
                end
            elseif length(temp{pp})>7 && strcmp(temp{pp}(end-6:end),'_tplus1')
                basename=temp{pp}(1:end-7);
                if ~any(strcmp(basename,PricePathNames)) && ~any(strcmp(basename,ParamPathNames)) && ~any(strcmp(basename,AggVarNames))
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
    temp=setupGEnewprice3_shooting(temp,transpathoptions.finaleqm.GeneralEqmEqns,PricePathNames);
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
    clear temp basename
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


%% If there is entry and exit, then send to relevant command
if isfield(simoptions,'agententryandexit')==1 % isfield(transpathoptions,'agententryandexit')==1
    error('Have not yet implemented transition path for models with entry/exit \n')
end

%%
if transpathoptions.GEnewprice==1 % Damped Newton on the whole price path, Jacobian by brute-force finite differences with Broyden updates
    [PricePath,GEcondnPathmatrix]=TransitionPath_InfHorz_quasiNewton(PricePath0, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, AgentDist_initial, n_d,n_a,n_z,vfoptions.n_e, N_d,N_a,N_z,N_e, l_d,l_aprime,l_a,l_z,l_e, d_gridvals,aprime_gridvals,a_gridvals,a_grid,z_gridvals,e_gridvals,ze_gridvals,pi_z,pi_z_sparse,pi_e, ReturnFn, FnsToEvaluateCell, AggVarNames, FnsToEvaluateParamNames, GEeqnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GeneralEqmEqns, Parameters, DiscountFactorParamNames, ReturnFnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, use_stockvars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, stockvarsNames, stockvarsInPricePathNames, vfoptions, simoptions,transpathoptions);
elseif transpathoptions.GEnewprice==2 % Anderson acceleration of the shooting update
    [PricePath,GEcondnPathmatrix]=TransitionPath_InfHorz_Anderson(PricePath0, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, AgentDist_initial, n_d,n_a,n_z,vfoptions.n_e, N_d,N_a,N_z,N_e, l_d,l_aprime,l_a,l_z,l_e, d_gridvals,aprime_gridvals,a_gridvals,a_grid,z_gridvals,e_gridvals,ze_gridvals,pi_z,pi_z_sparse,pi_e, ReturnFn, FnsToEvaluateCell, AggVarNames, FnsToEvaluateParamNames, GEeqnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, GeneralEqmEqns, Parameters, DiscountFactorParamNames, ReturnFnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, use_stockvars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, stockvarsNames, stockvarsInPricePathNames, vfoptions, simoptions,transpathoptions);
else % the shooting algorithm
    [PricePath,GEcondnPathmatrix]=TransitionPath_InfHorz_shooting(PricePath0, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, AgentDist_initial, n_d,n_a,n_z,vfoptions.n_e, N_d,N_a,N_z,N_e, l_d,l_aprime,l_a,l_z,l_e, d_gridvals,aprime_gridvals,a_gridvals,a_grid,z_gridvals,e_gridvals,ze_gridvals,pi_z,pi_z_sparse,pi_e, ReturnFn, FnsToEvaluateCell, AggVarNames, FnsToEvaluateParamNames, GEeqnNames, GeneralEqmEqnsCell, GeneralEqmEqnParamNames, Parameters, DiscountFactorParamNames, ReturnFnParamNames, use_tminus1price, use_tminus1params, use_tplus1price, use_tminus1AggVars, use_stockvars, tminus1priceNames, tminus1paramNames, tplus1priceNames, tplus1pricePathkk, tminus1AggVarsNames, stockvarsNames, stockvarsInPricePathNames, vfoptions, simoptions,transpathoptions);
end

% Switch to structure for output
% (with transpathoptions.finaleqm, GEcondnPathmatrix has a T-th row, the general eqm conditions of the final eqm, in the
% order of transpathoptions.finaleqm.GeneralEqmEqns; they go in the third output)
for pp=1:length(PricePathNames)
    PricePathStruct.(PricePathNames{pp})=PricePath(:,pp)';
end
for gg=1:length(GEeqnNames)
    GEcondnPath.(GEeqnNames{gg})=GEcondnPathmatrix(1:T-1,gg)';
end

%% The final stationary eqm (transpathoptions.finaleqm): period T of the solved path
% The value fn, agent dist and aggregates at the period-T prices, computed as in TransitionPath_InfHorz_singlepathiter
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
    [FinalEqm.V,FinalEqm.Policy]=ValueFnIter_InfHorz(transpathoptions.finaleqm.Inputs.n_d,transpathoptions.finaleqm.Inputs.n_a,transpathoptions.finaleqm.Inputs.n_z,transpathoptions.finaleqm.Inputs.d_grid,transpathoptions.finaleqm.Inputs.a_grid,transpathoptions.finaleqm.Inputs.z_grid,transpathoptions.finaleqm.Inputs.pi_z,transpathoptions.finaleqm.Inputs.ReturnFn,Parameters_final,transpathoptions.finaleqm.Inputs.DiscountFactorParamNames,[],transpathoptions.finaleqm.vfoptions);
    FinalEqm.StationaryDist=StationaryDist_InfHorz(FinalEqm.Policy,transpathoptions.finaleqm.Inputs.n_d,transpathoptions.finaleqm.Inputs.n_a,transpathoptions.finaleqm.Inputs.n_z,transpathoptions.finaleqm.Inputs.pi_z,transpathoptions.finaleqm.simoptions,Parameters_final);
    FinalEqm.AggVars=EvalFnOnAgentDist_AggVars_InfHorz(FinalEqm.StationaryDist,FinalEqm.Policy,transpathoptions.finaleqm.Inputs.FnsToEvaluate,Parameters_final,[],transpathoptions.finaleqm.Inputs.n_d,transpathoptions.finaleqm.Inputs.n_a,transpathoptions.finaleqm.Inputs.n_z,transpathoptions.finaleqm.Inputs.d_grid,transpathoptions.finaleqm.Inputs.a_grid,transpathoptions.finaleqm.Inputs.z_grid,transpathoptions.finaleqm.simoptions);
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
