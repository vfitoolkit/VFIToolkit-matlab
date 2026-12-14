function varargout=ValueFnIter_InfHorz(n_d,n_a,n_z,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% Solves infinite-horizon value function problems.
% Typically, varargoutput={V,Policy};

V=nan; % Matlab was complaining that V was not assigned

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);

%% Check which vfoptions have been used, set all others to defaults
if ~exist('vfoptions','var')
    disp('No vfoptions given, using defaults')
    % If vfoptions is not given, just use all the defaults
    vfoptions.verbose=0;
    vfoptions.verbose_advice=1; % =1 sounds advisory warnings (e.g. the postGI maxaprimediff advice); set =0 to silence them (e.g. inside general-eqm / transition-path loops)
    vfoptions.tolerance=10^(-9); % Convergence tolerance (for ||V_n - V_{n-1}|| )
    vfoptions.parallel=1+(gpuDeviceCount>0); % GPU where available, otherwise parallel CPU.
    vfoptions.maxiter=10^4; % Can be used to stop the VFI after a finite number of iterations
    % Options relating to how the model is solved (which algorithm)
    vfoptions.solnmethod='purediscretization_refinement'; % if no d variable, will be set to 'purediscretization' below
    vfoptions.divideandconquer=0;
    vfoptions.gridinterplayer=0; % grid interpolation layer
    vfoptions.lowmemory=0;
    % vfoptions.relativevfi is set below, as its default depends on the discount factor
    % Howards improvement: when doing Howards iterations, there are various suboptions.
    % Defaults for Howards are set based on runtimes from CoreInfHorzVFIAlgoTests.m in the VFI Toolkit Test Bank: https://github.com/vfitoolkit/vfitoolkitTests/blob/main/CoreInfHorzTests/with_CoreInfHorzVFIAlgoTests/CoreInfHorzVFIAlgoTests.m
    vfoptions.howardsgreedy=0; % =0 iterated (aka modified-Policy Fn Iteration) or =1 greedy (aka Policy Fn Iteration)
    % First the Howards method. With the grid interpolation layer the sparse matrix version won every
    % model and grid size tried, by 1.1x to 2x, so it is used whenever it exists there (it is
    % implemented for postGI only; the preGI branches all error). Without the grid interpolation
    % layer what matters is N_z rather than the total number of states: the sparse transition matrix
    % has N_a*N_z*N_z non-zeros, so what it buys scales with how much mixing over z there is. Sparse
    % won by 2x to 6x at n_z of 75 and 150 (as long as N_a was at least 500), and was a tie at n_z of
    % 25 or less no matter how big N_a was. Two endogenous state models with N_a over 10000 and a
    % small n_z are still ties, which is what rules out setting this on N_a*N_z.
    if vfoptions.gridinterplayer==1 && vfoptions.preGI==1
        vfoptions.howardssparse=0; % sparse is not implemented for preGI
    elseif vfoptions.gridinterplayer==1
        vfoptions.howardssparse=1; % Do Howards iteration using a sparse matrix (rather than indexing).
    elseif N_z>=50 && N_a>=500
        vfoptions.howardssparse=1;
    else
        vfoptions.howardssparse=0;
    end
    % vfoptions.howards is set below, as its default depends on the discount factor and on vfoptions.relativevfi
    vfoptions.maxhowards=500; % Turn howards off after this many times (just so it cannot cause convergence to fail if thing are going wrong)
    % Different asset types
    vfoptions.endogenousexit=0;
    vfoptions.incrementaltype=0; % (vector indicating endogenous state is an incremental endogenous state variable)
    vfoptions.experienceasset=0;
    vfoptions.inheritanceasset=0;
%     vfoptions.exoticpreferences % default is not to declare it
%     vfoptions.SemiEndogShockFn % default is not to declare it
    % Exogenous shocks
    vfoptions.n_e=0;
    vfoptions.n_semiz=0;
    % Other options
    vfoptions.piz_strictonrowsaddingtoone=0;
    vfoptions.separableReturnFn=0; % advanced option to split ReturnFn into two parts (ReturnFn.R1 and ReturnFn.R2)
    vfoptions.outputkron=0;
    % When calling as a subcommand, the following is used internally
    vfoptions.alreadygridvals=0;
    vfoptions.alreadygridvals_semiexo=0;
else
    % Check vfoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(vfoptions,'verbose')
        vfoptions.verbose=0;
    end
    if ~isfield(vfoptions,'verbose_advice')
        vfoptions.verbose_advice=1;
    end
    if ~isfield(vfoptions,'tolerance')
        vfoptions.tolerance=10^(-9);
    end
    if ~isfield(vfoptions,'parallel')
        vfoptions.parallel=1+(gpuDeviceCount>0); % GPU where available, otherwise parallel CPU.
    end
    if ~isfield(vfoptions,'maxiter')
        vfoptions.maxiter=10^4;
    end
    if ~isfield(vfoptions,'solnmethod')
        vfoptions.solnmethod='purediscretization_refinement'; % if no d variable, will be set to 'purediscretization' below
    end
    if ~isfield(vfoptions,'divideandconquer')
        vfoptions.divideandconquer=0;
    end
    if ~isfield(vfoptions,'gridinterplayer')
        vfoptions.gridinterplayer=0; % grid interpolation layer
    elseif vfoptions.gridinterplayer==1
        if ~isfield(vfoptions,'preGI')
            vfoptions.preGI=0; % post GI is faster
        end
        if ~isfield(vfoptions,'ngridinterp')
            error('When using vfoptions.gridinterplayer=1 you must set vfoptions.ngridinterp')
        end
        % Maximum 'rough grid' change in aprime allowed when solving the fine problem (postGI). The default is the same as
        % in the grid interpolation layer, but set here so that it can be checked against n_a
        % Sophisticated quasi-hyperbolic has NO default: ValueFnIter_InfHorz_QuasiHyperbolic refuses a missing maxaprimediff
        % (a window too narrow for the quasi-hyperbolic policy gap returns a wrong answer with no error), so leave it unset
        if ~isfield(vfoptions,'maxaprimediff') ...
                && ~(isfield(vfoptions,'exoticpreferences') && strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic') && isfield(vfoptions,'quasi_hyperbolic') && strcmp(vfoptions.quasi_hyperbolic,'Sophisticated'))
            if N_d==0 && isscalar(n_a)
                % The small default is only safe when a1prime is the sole choice (see ValueFnIter_InfHorz_GridInterpLayer)
                vfoptions.maxaprimediff=5; % only used for postGI (for vfoptions.preGI=0)
            else
                if n_a(1)<300
                    vfoptions.maxaprimediff=ceil(n_a(1)/5);
                else
                    vfoptions.maxaprimediff=ceil(n_a(1)/10);
                end
                if vfoptions.verbose_advice==1
                    warning('vfoptions.postGI=1 is not guaranteed to converge globally. The default of vfoptions.maxaprimediff is set to a conservatively large value to hopefully achieve global convergence. You can try higher/lower values, and see if the solution is sensitive.')
                end
            end
        end
        % postGI searches the fine grid within a window of 1+2*maxaprimediff points of the first endogenous state, around the rough grid solution, so the window must fit in the grid
        % (only when maxaprimediff is set: for Sophisticated quasi-hyperbolic it may still be missing, and is refused later)
        if isfield(vfoptions,'maxaprimediff') && vfoptions.preGI==0 && n_a(1)<1+2*vfoptions.maxaprimediff
            error('With vfoptions.gridinterplayer=1 (postGI) the fine-grid search window covers 1+2*vfoptions.maxaprimediff=%i points of the first endogenous state, which must fit in n_a(1)=%i: set vfoptions.maxaprimediff to at most floor((n_a(1)-1)/2)=%i',1+2*vfoptions.maxaprimediff,n_a(1),floor((n_a(1)-1)/2))
        end
    end
    if ~isfield(vfoptions,'lowmemory')
        vfoptions.lowmemory=0;
    end
    % vfoptions.relativevfi is set below, as its default depends on the discount factor
    % Howards improvement: when doing Howards iterations, there are various suboptions.
    % Defaults for Howards are set based on runtimes from CoreInfHorzVFIAlgoTests.m in the VFI Toolkit Test Bank: https://github.com/vfitoolkit/vfitoolkitTests/blob/main/CoreInfHorzTests/with_CoreInfHorzVFIAlgoTests/CoreInfHorzVFIAlgoTests.m
    if ~isfield(vfoptions,'howardsgreedy')
        vfoptions.howardsgreedy=0; % =0 iterated (aka modified-Policy Fn Iteration) or =1 greedy (aka Policy Fn Iteration)
        % With the grid interpolation layer there are also =2 and =3, the two HowardMix variants (one endogenous state, no e, no semiz)
    end
    if ~isfield(vfoptions,'howardssparse')
        % First the Howards method. With the grid interpolation layer the sparse matrix version won every
        % model and grid size tried, by 1.1x to 2x, so it is used whenever it exists there (it is
        % implemented for postGI only; the preGI branches all error). Without the grid interpolation
        % layer what matters is N_z rather than the total number of states: the sparse transition matrix
        % has N_a*N_z*N_z non-zeros, so what it buys scales with how much mixing over z there is. Sparse
        % won by 2x to 6x at n_z of 75 and 150 (as long as N_a was at least 500), and was a tie at n_z of
        % 25 or less no matter how big N_a was. Two endogenous state models with N_a over 10000 and a
        % small n_z are still ties, which is what rules out setting this on N_a*N_z.
        if vfoptions.gridinterplayer==1 && vfoptions.preGI==1
            vfoptions.howardssparse=0; % sparse is not implemented for preGI
        elseif vfoptions.gridinterplayer==1
            vfoptions.howardssparse=1; % Do Howards iteration using a sparse matrix (rather than indexing).
        elseif N_z>=50 && N_a>=500
            vfoptions.howardssparse=1;
        else
            vfoptions.howardssparse=0;
        end
    end
    % vfoptions.howards is set below, as its default depends on the discount factor and on vfoptions.relativevfi
    if ~isfield(vfoptions,'maxhowards')
        vfoptions.maxhowards=500; % Turn howards off after this many times (just so it cannot cause convergence to fail if thing are going wrong)
    end
    % Different asset types
    if ~isfield(vfoptions,'endogenousexit')
        vfoptions.endogenousexit=0;
    end
    if ~isfield(vfoptions,'incrementaltype')
        vfoptions.incrementaltype=0; % (vector indicating endogenous state is an incremental endogenous state variable)
    end
    if ~isfield(vfoptions,'experienceasset')
        vfoptions.experienceasset=0;
    end
    if ~isfield(vfoptions,'inheritanceasset')
        vfoptions.inheritanceasset=0;
    end
%     vfoptions.exoticpreferences % default is not to declare it
%     vfoptions.SemiEndogShockFn % default is not to declare it
    % Exogenous shocks
    if ~isfield(vfoptions,'n_e')
        vfoptions.n_e=0;
    end
    if ~isfield(vfoptions,'n_semiz')
        vfoptions.n_semiz=0;
    end
    % Other options
    if ~isfield(vfoptions,'piz_strictonrowsaddingtoone')
        vfoptions.piz_strictonrowsaddingtoone=0;
    end
    if ~isfield(vfoptions,'separableReturnFn')
        vfoptions.separableReturnFn=0; % advanced option to split ReturnFn into two parts (ReturnFn.R1 and ReturnFn.R2)
    end
    if ~isfield(vfoptions,'outputkron')
        vfoptions.outputkron=0;
    end
    % When calling as a subcommand, the following is used internally
    if ~isfield(vfoptions,'alreadygridvals')
        vfoptions.alreadygridvals=0;
    end
    if ~isfield(vfoptions,'alreadygridvals_semiexo')
        vfoptions.alreadygridvals_semiexo=0;
    end
end


%% Defaults that depend on the discount factor: endogenous VFI, and the number of Howards steps
% Plain VFI converges in levels at rate beta, so at high beta it is slow however many Howards steps it takes, while
% endogenous VFI (see the note further down) does not care about the level. Timings from SCAN 3c in CoreInfHorzVFIAlgoTests
% (beta from 0.9 to 0.995, with and without d, with and without the grid interpolation layer, n_z of 7, 21 and 75): the
% best plain VFI over the best endogenous VFI had a median of 0.96 at beta=0.9, 1.15 at 0.95, 1.42 at 0.97, 2.32 at 0.99
% and 4.02 at 0.995, and never fell below 1 from beta=0.97. So endogenous VFI is the default from beta=0.97, wherever it
% is implemented (the same list as is refused below when it is asked for explicitly). That includes Naive quasi-hyperbolic,
% whose continuation value is a standard exponential-discounting VFI (beta, without beta0), solved before its one QH step.
% The best number of Howards steps for plain VFI grows like 1/(1-beta) (about 20 at beta=0.9, 40 at 0.95, 160-640 at
% 0.99), for indexed and sparse Howards alike, and round(2/(1-beta)) was within 9% of the best on average below 0.97.
% For endogenous VFI it barely depends on beta: 40 with indexed Howards, and 80 with sparse Howards (40 and 80 tie on
% average, 80 has the smaller worst case).
% beta here is the product of the discount factors (the largest value of each, if one depends on the exogenous state).
if ~isfield(vfoptions,'relativevfi') || ~isfield(vfoptions,'howards')
    betadefault=1;
    for DFparam_c=1:length(DiscountFactorParamNames)
        betadefault=betadefault*max(gather(Parameters.(DiscountFactorParamNames{DFparam_c})(:)));
    end
    if ~isfield(vfoptions,'relativevfi')
        vfoptions.relativevfi=0;
        if betadefault>=0.97 && vfoptions.parallel==2 ...
                && (~isfield(vfoptions,'exoticpreferences') || isequal(vfoptions.exoticpreferences,0) || strcmp(vfoptions.exoticpreferences,'None') ...
                    || (strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic') && (~isfield(vfoptions,'quasi_hyperbolic') || strcmp(vfoptions.quasi_hyperbolic,'Naive')))) ...
                && vfoptions.endogenousexit==0 && vfoptions.divideandconquer~=2 && vfoptions.separableReturnFn==0 && vfoptions.experienceasset==0 ...
                && vfoptions.inheritanceasset==0 && ~isfield(vfoptions,'SemiEndogShockFn') && ~any(vfoptions.incrementaltype==1) ...
                && any(strcmp(vfoptions.solnmethod,{'purediscretization','purediscretization_refinement'}))
            vfoptions.relativevfi=1;
        end
    end
    if ~isfield(vfoptions,'howards')
        if vfoptions.relativevfi==1
            if vfoptions.howardssparse==1
                vfoptions.howards=80;
            else
                vfoptions.howards=40;
            end
        else
            vfoptions.howards=min(max(round(2/max(1-betadefault,eps)),20),640);
        end
    end
end

% If setting refinement without a d variable, then just shift to standard purediscretization (as refinement only makes sense if there is a d variable)
if strcmp(vfoptions.solnmethod,'purediscretization_refinement')
    if n_d(1)==0
        vfoptions.solnmethod='purediscretization';
    end
    if vfoptions.parallel~=2 % CPU just does the most basic thing
        vfoptions.solnmethod='purediscretization';
    end
end
% Divide-and-conquer with one endogenous state is implemented, but is too slow to be something you would ever want.
% Especially because you cannot refine while doing divideandconquer
if vfoptions.divideandconquer==1 && isscalar(n_a)
    vfoptions.divideandconquer=0;
end


N_e=prod(vfoptions.n_e);
N_semiz=prod(vfoptions.n_semiz);
% vfoptions.lowmemory=2 loops over both z and e, so it is only possible in models with both z and e
if vfoptions.lowmemory==2 && (N_z==0 || N_e==0)
    error('vfoptions.lowmemory=2 is only possible in models with both z and e (it loops over both), use vfoptions.lowmemory=1')
end

%% Report on Setup
if vfoptions.verbose==1
    vfoptions
end

%% iid e is so far only implemented for the GPU purediscretization and purediscretization_refinement, and with the grid interpolation layer for postGI with one endogenous state
if N_e>0
    if vfoptions.parallel<2
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration on the CPU (vfoptions.parallel<2)')
    elseif vfoptions.gridinterplayer==1 && vfoptions.preGI==1
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration with the grid interpolation layer and vfoptions.preGI=1 (only postGI, which is the default)')
    elseif vfoptions.gridinterplayer==1 && vfoptions.howardsgreedy>1
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration with the grid interpolation layer and vfoptions.howardsgreedy=2 or 3 (HowardMix)')
    elseif vfoptions.gridinterplayer==1 && ~isscalar(n_a)
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration with the grid interpolation layer and more than one endogenous state')
    elseif vfoptions.divideandconquer==2
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration with divide-and-conquer (vfoptions.divideandconquer=2)')
    elseif vfoptions.separableReturnFn==1
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration with vfoptions.separableReturnFn=1')
    elseif vfoptions.endogenousexit>=1
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration with vfoptions.endogenousexit')
    elseif isfield(vfoptions,'exoticpreferences') && ~(isequal(vfoptions.exoticpreferences,0) || strcmp(vfoptions.exoticpreferences,'None'))
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration with vfoptions.exoticpreferences')
    elseif vfoptions.experienceasset>=1
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration with vfoptions.experienceasset')
    elseif vfoptions.inheritanceasset==1
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration with vfoptions.inheritanceasset')
    elseif isfield(vfoptions,'SemiEndogShockFn')
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration with vfoptions.SemiEndogShockFn')
    elseif any(vfoptions.incrementaltype==1)
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration with vfoptions.incrementaltype')
    elseif ~any(strcmp(vfoptions.solnmethod,{'purediscretization','purediscretization_refinement'}))
        error('vfoptions.n_e (iid e) is not yet implemented for InfHorz value function iteration with vfoptions.solnmethod=%s (only purediscretization and purediscretization_refinement)',vfoptions.solnmethod)
    end
end

%% Semi-exogenous states are so far only implemented for the GPU purediscretization and purediscretization_refinement (with the grid interpolation layer only postGI)
if N_semiz>0
    if N_d==0
        error('vfoptions.n_semiz (semi-exogenous states) requires a decision variable (the last decision variable(s) determine the semiz transitions)')
    elseif vfoptions.parallel<2
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration on the CPU (vfoptions.parallel<2)')
    elseif vfoptions.gridinterplayer==1 && vfoptions.preGI==1
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with the grid interpolation layer and vfoptions.preGI=1 (only postGI, which is the default)')
    elseif vfoptions.gridinterplayer==1 && vfoptions.howardsgreedy>1
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with the grid interpolation layer and vfoptions.howardsgreedy=2 or 3 (HowardMix)')
    elseif vfoptions.gridinterplayer==1 && ~isscalar(n_a)
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with the grid interpolation layer and more than one endogenous state')
    elseif vfoptions.gridinterplayer==1 && isfield(vfoptions,'postGIrepeat') && vfoptions.postGIrepeat>0
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with the grid interpolation layer and vfoptions.postGIrepeat>0')
    elseif vfoptions.divideandconquer==2
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with divide-and-conquer (vfoptions.divideandconquer=2)')
    elseif vfoptions.separableReturnFn==1
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with vfoptions.separableReturnFn=1')
    elseif vfoptions.endogenousexit>=1
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with vfoptions.endogenousexit')
    elseif isfield(vfoptions,'exoticpreferences') && ~(isequal(vfoptions.exoticpreferences,0) || strcmp(vfoptions.exoticpreferences,'None'))
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with vfoptions.exoticpreferences')
    elseif vfoptions.experienceasset>=1
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with vfoptions.experienceasset')
    elseif vfoptions.inheritanceasset==1
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with vfoptions.inheritanceasset')
    elseif isfield(vfoptions,'SemiEndogShockFn')
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with vfoptions.SemiEndogShockFn')
    elseif any(vfoptions.incrementaltype==1)
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with vfoptions.incrementaltype')
    elseif ~any(strcmp(vfoptions.solnmethod,{'purediscretization','purediscretization_refinement'}))
        error('vfoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz value function iteration with vfoptions.solnmethod=%s (only purediscretization and purediscretization_refinement)',vfoptions.solnmethod)
    end
end

%% Endogenous VFI (Bray, 2019), vfoptions.relativevfi=1
% Adding any function of the exogenous states to V leaves the policy unchanged, and the Bellman operator just carries it
% forward (T(V+c(z))=TV+beta*pi_z*c). So endogenous VFI iterates exactly as VFI does, but stops once the change in V,
% net of a function of the exogenous states, is below the tolerance (the span over the endogenous states, within each
% exogenous state), and then recovers V in levels by solving for that function of the exogenous states. Without z it is
% relative VFI. This only holds when T is additive in V, so not for the exotic preferences or endogenous exit.
if vfoptions.relativevfi==1
    if vfoptions.parallel<2
        error('vfoptions.relativevfi=1 is only implemented on the GPU (vfoptions.parallel=2)')
    elseif isfield(vfoptions,'exoticpreferences') && ~(isequal(vfoptions.exoticpreferences,0) || strcmp(vfoptions.exoticpreferences,'None')) ...
            && ~(strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic') && (~isfield(vfoptions,'quasi_hyperbolic') || strcmp(vfoptions.quasi_hyperbolic,'Naive')))
        % Naive quasi-hyperbolic is fine: its continuation value is a standard exponential-discounting VFI, and endogenous VFI is used for that
        error('vfoptions.relativevfi=1 cannot be used with vfoptions.exoticpreferences, other than Naive quasi-hyperbolic (the Bellman operator is not additive in V, so endogenous VFI does not apply)')
    elseif vfoptions.endogenousexit>=1
        error('vfoptions.relativevfi=1 cannot be used with vfoptions.endogenousexit (the exit value does not shift with V, so endogenous VFI does not apply)')
    elseif vfoptions.divideandconquer==2
        error('vfoptions.relativevfi=1 is not yet implemented with divide-and-conquer (vfoptions.divideandconquer=2)')
    elseif vfoptions.separableReturnFn==1
        error('vfoptions.relativevfi=1 is not yet implemented with vfoptions.separableReturnFn=1')
    elseif vfoptions.experienceasset>=1
        error('vfoptions.relativevfi=1 is not yet implemented with vfoptions.experienceasset')
    elseif vfoptions.inheritanceasset==1
        error('vfoptions.relativevfi=1 is not yet implemented with vfoptions.inheritanceasset')
    elseif isfield(vfoptions,'SemiEndogShockFn')
        error('vfoptions.relativevfi=1 is not yet implemented with vfoptions.SemiEndogShockFn')
    elseif any(vfoptions.incrementaltype==1)
        error('vfoptions.relativevfi=1 is not yet implemented with vfoptions.incrementaltype')
    elseif ~any(strcmp(vfoptions.solnmethod,{'purediscretization','purediscretization_refinement'}))
        error('vfoptions.relativevfi=1 is not yet implemented with vfoptions.solnmethod=%s (only purediscretization and purediscretization_refinement)',vfoptions.solnmethod)
    end
end

%% If using CPU, then go off to dedicated function
if vfoptions.parallel<2 && vfoptions.endogenousexit==2
    error('vfoptions.endogenousexit=2 is only implemented on the gpu (vfoptions.parallel=2)')
end
if vfoptions.parallel<2
    if vfoptions.endogenousexit==1
        [V,Policy,ExitPolicy]=ValueFnIter_InfHorz_CPU(n_d,n_a,n_z,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        varargout={V,Policy,ExitPolicy};
    else
        [V,Policy]=ValueFnIter_InfHorz_CPU(n_d,n_a,n_z,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
        varargout={V,Policy};
    end
    return
end

%% V0 (initial guess)
if N_semiz>0
    if isfield(vfoptions,'V0')
        V0=reshape(gpuArray(vfoptions.V0),[N_a,N_semiz*max(N_z,1),max(N_e,1)]); % (semiz,z,e), semiz varies first
        vfoptions.actualV0=1;
    else
        V0=zeros([N_a,N_semiz*max(N_z,1),max(N_e,1)], 'gpuArray');
        vfoptions.actualV0=0;
    end
elseif N_e==0
    if isfield(vfoptions,'V0')
        V0=reshape(gpuArray(vfoptions.V0),[N_a,max(N_z,1)]); % Note: max(N_z,1) is N_z, or if N_z=0 then it is 1
        vfoptions.actualV0=1;
    else
        V0=zeros([N_a,max(N_z,1)], 'gpuArray');
        vfoptions.actualV0=0; % DC2 has different way of creating initial guess so this will be ignored
    end
else
    if N_z==0
        if isfield(vfoptions,'V0')
            V0=reshape(gpuArray(vfoptions.V0),[N_a,N_e]);
            vfoptions.actualV0=1;
        else
            V0=zeros([N_a,N_e], 'gpuArray');
            vfoptions.actualV0=0;
        end
    else
        if isfield(vfoptions,'V0')
            V0=reshape(gpuArray(vfoptions.V0),[N_a,N_z,N_e]);
            vfoptions.actualV0=1;
        else
            V0=zeros([N_a,N_z,N_e], 'gpuArray');
            vfoptions.actualV0=0;
        end
    end
end

%% Check the sizes of some of the inputs
if strcmp(vfoptions.solnmethod,'purediscretization') || strcmp(vfoptions.solnmethod,'purediscretization_refinement')
    if N_d>0 && ~all(size(d_grid)==[sum(n_d), 1]) && ~all(size(d_grid)==[prod(n_d), length(n_d)]) % if you are using d, then should be stacked-column d_grid or joint-grid d_gridvals
        error('d_grid is not the correct shape (should be of size sum(n_d)-by-1)')
    elseif ~all(size(a_grid)==[sum(n_a), 1])
        error('a_grid is not the correct shape (should be of size sum(n_a)-by-1)')

        % Check z_grid inputs
    elseif isfield(vfoptions,'ExogShockFn')
            % okay
    elseif N_z>0
        if ~all(size(z_grid)==[sum(n_z), 1])
            if all(size(z_grid)==[prod(n_z),length(n_z)])
                % Using joint grids
            else
                error('z_grid is not the correct shape (should be of size sum(n_z)-by-1)')
            end
        elseif ~all(size(pi_z)==[N_z, N_z])
            error('pi is not of size N_z-by-N_z')
        end
    elseif n_z(end)>1 % Ignores this final check if last dimension of n_z is singleton as will cause an error
        if ndims(V0)>2
            if ~all(size(V0)==[n_a,n_z]) % Allow for input to be already transformed into Kronecker form
                error('Starting choice for ValueFn is not of size [n_a,n_z]')
            end
        elseif ~all(size(V0)==[N_a,N_z]) % Allows for possibility that V0 is already in kronecker form
            error('Starting choice for ValueFn is not of size [n_a,n_z]')
        end
    end
end

if N_z>0
    if min(min(pi_z))<0
        error('Problem with pi_z in ValueFnIter_Case1: min(min(pi_z))<0 \n')
    elseif vfoptions.piz_strictonrowsaddingtoone==1
        if max(sum(pi_z,2))~=1 || min(sum(pi_z,2))~=1
            error('Problem with pi_z in ValueFnIter_Case1: rows do not sum to one \n')
        end
    elseif vfoptions.piz_strictonrowsaddingtoone==0
        if max(abs((sum(pi_z,2))-1)) > 10^(-13)
            error('Problem with pi_z in ValueFnIter_Case1: rows do not sum to one \n')
        end
    end
end


if max(vfoptions.incrementaltype)==1
    if ~strcmp(vfoptions.solnmethod,'purediscretization')
        error('Using vfoptions.incrementaltype only works with vfoptions.solnmethod as purediscretization')
    end
end

%% Make sure all the relevant inputs are GPU arrays (not standard arrays)
pi_z=gpuArray(pi_z);
d_grid=gpuArray(d_grid);
a_grid=gpuArray(a_grid);
z_grid=gpuArray(z_grid);
if size(d_grid,2)==1
    d_gridvals=CreateGridvals(n_d,d_grid,1);
else % already d_gridvals
    d_gridvals=d_grid;
end

%% Switch to z_gridvals
if vfoptions.alreadygridvals==0
    [z_gridvals, pi_z, vfoptions]=ExogShockSetup_InfHorz(n_z,z_grid,pi_z,Parameters,vfoptions,3,0);
elseif vfoptions.alreadygridvals==1
    z_gridvals=z_grid;
end
% output: z_gridvals, pi_z, vfoptions.e_gridvals, vfoptions.pi_e

if N_e>0
    if ~all(size(vfoptions.pi_e)==[N_e,1])
        error('vfoptions.pi_e is not of size prod(n_e)-by-1 (it should be a column vector of probabilities)')
    elseif min(vfoptions.pi_e)<0
        error('Problem with vfoptions.pi_e in ValueFnIter_InfHorz: min(pi_e)<0')
    elseif abs(sum(vfoptions.pi_e)-1) > 10^(-13)
        error('Problem with vfoptions.pi_e in ValueFnIter_InfHorz: does not sum to one')
    end
end

%% Semi-exogenous shock gridvals and pi
if vfoptions.alreadygridvals_semiexo==0
    if prod(vfoptions.n_semiz)>0
        vfoptions=SemiExogShockSetup_InfHorz(n_d,d_grid,Parameters,vfoptions,3);
        % output: vfoptions.semiz_gridvals, vfoptions.pi_semiz
    end
end

%% Separable Return Fn
if vfoptions.separableReturnFn==1
    % Split it off here, as messes with ReturnFnParamNames and ReturnFnParamsCell
    [V,Policy]=ValueFnIter_InfHorz_SeparableReturnFn(V0,n_d,n_a,n_z,d_gridvals,a_grid,z_gridvals, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
    varargout={V,Policy};
    return
end

%% Implement new way of handling ReturnFn inputs
if isempty(ReturnFnParamNames)
    ReturnFnParamNames=ReturnFnParamNamesFn(ReturnFn,n_d,n_a,n_z,0,vfoptions,Parameters);
end
% Basic setup: the first inputs of ReturnFn will be (d,aprime,a,z,..) and everything after this is a parameter, so we get the names of all these parameters.
% But this changes if you have e, semiz, or just multiple d, and if you use riskyasset, expasset, etc.
% So figure out which setup we have, and get the relevant ReturnFnParamNames

%% Entry and Exit
if vfoptions.endogenousexit==1
    % ExitPolicy is binary decision to exit (1 is exit, 0 is 'not exit').
    [V, Policy,ExitPolicy]=ValueFnIter_InfHorz_EndogExit(V0, n_d,n_a,n_z,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
    varargout={V,Policy,ExitPolicy};
    return
elseif vfoptions.endogenousexit==2 % Mixture of endogenous and exogenous exit.
    % ExitPolicy is binary decision to exit (1 is exit, 0 is 'not exit').
    % Policy is for those who remain.
    % PolicyWhenExit is current period decisions of those who will exit at end of period.
    [V, Policy, PolicyWhenExit, ExitPolicy]=ValueFnIter_InfHorz_EndogExit2(V0, n_d,n_a,n_z,d_grid,a_grid,z_grid, pi_z, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
    varargout={V,Policy, PolicyWhenExit,ExitPolicy};
    return
end

%% Whitelist check on the exoticpreferences string: an unrecognized name would otherwise fall
% through the whole exotic-preferences dispatch below and silently solve the standard
% (exponential discounting) problem.
if isfield(vfoptions,'exoticpreferences')
    if isnumeric(vfoptions.exoticpreferences) % legacy numeric options: 0 is standard preferences, 3 is discount factor depending on (next period) exogenous state
        if ~isscalar(vfoptions.exoticpreferences) || ~any(vfoptions.exoticpreferences==[0,3])
            error('vfoptions.exoticpreferences is not a recognized option (must be one of None, QuasiHyperbolic, EpsteinZin; or the legacy numeric 0 or 3)')
        end
    elseif ~any(strcmp(vfoptions.exoticpreferences,{'None','QuasiHyperbolic','EpsteinZin'}))
        error(['vfoptions.exoticpreferences=',char(vfoptions.exoticpreferences),' is not a recognized option (must be one of None, QuasiHyperbolic, EpsteinZin; check spelling and capital letters)'])
    end
end

%% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames);
if isfield(vfoptions,'exoticpreferences')
    if vfoptions.exoticpreferences~=3
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames);
        if vfoptions.exoticpreferences==0
            DiscountFactorParamsVec=prod(DiscountFactorParamsVec); % Infinite horizon, so just do this once.
        end
    end
else
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec); % Infinite horizon, so just do this once.
end


%% Exotic Preferences
if isfield(vfoptions,'exoticpreferences')
    if strcmp(vfoptions.exoticpreferences,'None')
        % Just ignore and will then continue on.
    elseif strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic')
        isNaiveQH=~isfield(vfoptions,'quasi_hyperbolic') || strcmp(vfoptions.quasi_hyperbolic,'Naive');
        if isNaiveQH
            [V, Policy, Valt, Policyalt]=ValueFnIter_InfHorz_QuasiHyperbolic(V0, n_d,n_a,n_z,d_gridvals,a_grid,z_gridvals, pi_z, DiscountFactorParamNames, ReturnFn, vfoptions,Parameters,ReturnFnParamNames);
            varargout={V,Policy,Valt,Policyalt};
        else
            [V, Policy, Valt]=ValueFnIter_InfHorz_QuasiHyperbolic(V0, n_d,n_a,n_z,d_gridvals,a_grid,z_gridvals, pi_z, DiscountFactorParamNames, ReturnFn, vfoptions,Parameters,ReturnFnParamNames);
            varargout={V,Policy,Valt};
        end
        return
    elseif strcmp(vfoptions.exoticpreferences,'EpsteinZin')
        [V, Policy]=ValueFnIter_InfHorz_EpsteinZin(V0, n_d,n_a,n_z,d_gridvals,a_grid,z_gridvals, pi_z, DiscountFactorParamNames, ReturnFn, vfoptions,Parameters,ReturnFnParamNames);
        varargout={V,Policy};
        return
    elseif vfoptions.exoticpreferences==3 % Allow the discount factor to depend on the (next period) exogenous state.
        % To implement this, can actually just replace the discount factor by 1, and adjust pi_z appropriately.
        % Note that distinguishing the discount rate and pi_z is important in almost all other contexts. Just not in this one.

        % Create a matrix containing the DiscountFactorParams,
        nDiscFactors=length(DiscountFactorParamNames);
        DiscountFactorParamsMatrix=Parameters.(DiscountFactorParamNames{1});
        if nDiscFactors>1
            for ii=2:nDiscFactors
                DiscountFactorParamsMatrix=DiscountFactorParamsMatrix.*(Parameters.(DiscountFactorParamNames{ii}));
            end
        end
        DiscountFactorParamsMatrix=DiscountFactorParamsMatrix.*ones(N_z,N_z,'gpuArray'); % Make it of size z-by-zprime, so that I can later just assume that it takes this shape
        DiscountFactorParamsMatrix=gpuArray(DiscountFactorParamsMatrix);
        % Set the 'fake discount factor to one.
        DiscountFactorParamsVec=1;
        % Set pi_z to include the state-dependent discount factors
        pi_z=pi_z.*DiscountFactorParamsMatrix;
    end
end





%% Semi-exogenous states
% The transition probabilities of the semi-exogenous states depend on the (last) decision variable(s)
if N_semiz>0
    [V,Policy]=ValueFnIter_InfHorz_SemiExo(V0,n_d,n_a,n_z,d_gridvals,a_grid,z_gridvals,pi_z,ReturnFn,ReturnFnParamsCell,DiscountFactorParamsVec,vfoptions);
    varargout={V,Policy};
    return
end

%% Experience asset
if vfoptions.experienceasset>=1
    % It is simply assumed that the experience asset is the last asset, and that the decision that influences it is the last decision.
    % The InfHorz experience asset divide-and-conquer codes only handle one standard endogenous state
    if vfoptions.divideandconquer==1 && length(n_a)>2
        error('InfHorz cannot yet handle more than one standard endogenous state alongside an experience asset while using divide-and-conquer (you have length(n_a)>2, the last being the experience asset)')
    end

    % Split decision variables into the standard ones and the one relevant to the experience asset
    if isscalar(n_d)
        n_d1=0;
    else
        n_d1=n_d(1:end-1);
    end
    n_d2=n_d(end); % n_d2 is the decision variable that influences next period vale of the experience asset
    d1_grid=d_grid(1:sum(n_d1));
    d2_grid=d_grid(sum(n_d1)+1:end);

    % Split endogenous assets into the standard ones and the experience asset
    if isscalar(n_a)
        n_a1=0;
    else
        n_a1=n_a(1:end-1);
    end
    n_a2=n_a(end); % n_a2 is the experience asset
    a1_grid=a_grid(1:sum(n_a1));
    a2_grid=a_grid(sum(n_a1)+1:end);

    % Now just send all this to the right value fn iteration command
    [V,Policy]=ValueFnIter_InfHorz_ExpAsset(V0,n_d1,n_d2,n_a1,n_a2,n_z, d1_grid , d2_grid, a1_grid, a2_grid, z_gridvals, pi_z, ReturnFn, Parameters, DiscountFactorParamsVec, ReturnFnParamsCell, vfoptions);

    varargout={V,Policy};
    return
end

%% Inheritance asset
if vfoptions.inheritanceasset==1
    % It is simply assumed that the inheritance asset is the last asset, and that the decision that influences it is the last decision.

    % Split decision variables into the standard ones and the one relevant to the experience asset
    if isscalar(n_d)
        n_d1=0;
    else
        n_d1=n_d(1:end-1);
    end
    n_d2=n_d(end); % n_d2 is the decision variable that influences next period vale of the experience asset
    d1_grid=d_grid(1:sum(n_d1));
    d2_grid=d_grid(sum(n_d1)+1:end);

    % Split endogenous assets into the standard ones and the experience asset
    if isscalar(n_a)
        n_a1=0;
    else
        n_a1=n_a(1:end-1);
    end
    n_a2=n_a(end); % n_a2 is the experience asset
    a1_grid=a_grid(1:sum(n_a1));
    a2_grid=a_grid(sum(n_a1)+1:end);

    % Now just send all this to the right value fn iteration command
    [V,Policy]=ValueFnIter_InfHorz_InheritAsset(V0,n_d1,n_d2,n_a1,n_a2,n_z, d1_grid , d2_grid, a1_grid, a2_grid, z_gridvals, pi_z, ReturnFn, Parameters, DiscountFactorParamsVec, ReturnFnParamsCell, vfoptions);

    varargout={V,Policy};
    return
end


%% Semi-endogenous state
% The transition matrix of the exogenous shocks depends on the value of the endogenous state.
if isfield(vfoptions,'SemiEndogShockFn')
    [V,Policy]=ValueFnIter_InfHorz_SemiEndog(V0, n_d, n_a, n_z, d_gridvals, a_grid, z_gridvals, DiscountFactorParamsVec, ReturnFn, vfoptions);
    varargout={V,Policy};
    return
end

%% Detect if using incremental endogenous states and solve this using purediscretization, prior to the main purediscretization routines
if any(vfoptions.incrementaltype==1) && strcmp(vfoptions.solnmethod,'purediscretization')
    % Incremental Endogenous States: aprime either equals a, or one grid point higher (unchanged on incremental increase)
    [VKron,Policy]=ValueFnIter_Case1_Increment(V0,n_d,n_a,n_z,d_grid,a_grid,z_grid,pi_z,ReturnFn,ReturnFnParamsCell,DiscountFactorParamsVec,vfoptions);
end








%% Rest is all just different ways of solving the standard problem

%% Divide-and-conquer
if vfoptions.divideandconquer>=1
    warning('Ignoring Divide-and-Conquer as it just slows everything down in Infinite Horizon problems (set =2 to force using it)')
    if vfoptions.divideandconquer==2 && vfoptions.gridinterplayer==0
        [V,Policy]=ValueFnIter_InfHorz_DivideConquer(V0, n_d, n_a, n_z, d_gridvals, a_grid, z_gridvals, pi_z, ReturnFn, DiscountFactorParamsVec, ReturnFnParamsCell, vfoptions);
        varargout={V,Policy};
        return
    elseif vfoptions.divideandconquer==2 && vfoptions.gridinterplayer==1
        error('Cannot use both Divide-and-Conquer and Grid-Interpolation-Layer together in InfHorz (has not been implemented as DC just slows things down in InfHorz)')
    end
end

%% Grid interpolation layer
if vfoptions.gridinterplayer==1
    [V,Policy]=ValueFnIter_InfHorz_GridInterpLayer(V0, n_d, n_a, n_z, d_gridvals, a_grid, z_gridvals, pi_z, ReturnFn, DiscountFactorParamsVec, ReturnFnParamsCell, vfoptions);
    varargout={V,Policy};
    return
end

%% Pure Discretization
if strcmp(vfoptions.solnmethod,'purediscretization')
    [V,Policy]=ValueFnIter_InfHorz_PureDiscretization(V0,n_d,n_a,n_z,d_gridvals,a_grid,z_gridvals,pi_z,ReturnFn,ReturnFnParamsCell,DiscountFactorParamsVec,vfoptions);
    varargout={V,Policy};
    return
end

%% Refine the decision variable, otherwise is just Pure Discretization
% If we get to refinement then there must be d variable
if strcmp(vfoptions.solnmethod,'purediscretization_refinement')
    % Refinement: Presolve for dstar(aprime,a,z). Then solve value function for just aprime,a,z.
    [V,Policy]=ValueFnIter_InfHorz_Refine(V0,n_d,n_a,n_z,d_gridvals,a_grid,z_gridvals,pi_z,ReturnFn,ReturnFnParamsCell,DiscountFactorParamsVec,vfoptions);
    varargout={V,Policy};
    return
end


end
