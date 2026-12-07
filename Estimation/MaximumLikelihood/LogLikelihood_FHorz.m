function [LogL,LogLi,LogLij,PopDist]=LogLikelihood_FHorz(Data,MeasurementError,jequaloneDist,Policy,FnsToEvaluate,Parameters,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,pi_z,simoptions,estimoptions)
% Log-likelihood of panel data for a finite-horizon (life-cycle) model, evaluated exactly on the model grid.
%
% The model is treated as a hidden Markov model. The latent state is the agent's state on the grid (a,z,e). The transitions are
% those of the solved model (Policy, including the grid interpolation layer lotteries, then pi_z, then pi_e), which is the same
% operation as the agent distribution iteration (with the Tan improvement), here applied to one distribution per individual.
% The observations are FnsToEvaluate (functions of decisions and states) plus measurement error. The likelihood is evaluated with
% the forward algorithm (Hamilton filter): at each age, reweight each individual's distribution over the latent state by the
% probability of what was observed at each grid state (the emission), normalise, and accumulate the log of the normaliser; then
% move the distribution forward one period using the model.
%
% Inputs
%   Data: structure. One field per observed variable, named as in FnsToEvaluate, each an N-by-T matrix (N individuals, T periods),
%         with NaN for missing observations. Plus the age of each observation, either
%           Data.age: N-by-T matrix of ages (model period j, integers 1 to N_j); NaN where the individual is not in the panel
%           Data.agej0: N-by-1 vector, the age in the first column; the T columns are then consecutive ages (columns that
%                       would be after age N_j must be NaN)
%         T=1 (a cross-section) is allowed.
%   MeasurementError: structure, one field per observed variable (the same names as in Data). Each has
%         .distribution: 'normal' (default), 't', 'exact', 'gridlottery', or 'misclassified'
%         .type: 'additive' (default) or 'log' (multiplicative error; only for 'normal' and 't')
%         .sigma: name of a parameter in Parameters, the standard deviation (scale for 't') of the measurement error ('normal', 't')
%         .dof: name of a parameter in Parameters, the degrees of freedom ('t' only)
%         .misclassification: 'uniform' (default), 'matrix', 'frequency' or 'ordered' ('misclassified' only; see below)
%         .misclassprob: name of a parameter in Parameters, the probability p of misreporting ('uniform', 'frequency')
%         .misclassmatrix: name of a parameter in Parameters, the K-by-K (or K-by-K-by-N_j) misclassification matrix E, with
%                  E(k,m)=P(report value k | true value m), so each column sums to one; rows and columns in the order of .values ('matrix')
%         .misclasssigma: name of a parameter in Parameters, the s.d. of the error on the ordered categories ('ordered')
%         .frequencyshares: 'model' (default) or 'data', where the shares of 'frequency' come from ('frequency')
%         .values: (optional, 'misclassified' only) the K possible values of the observed variable; default is every value the
%                  FnToEvaluate takes on the grid at any age, sorted. For 'ordered' they must be in ascending order.
%         .rho, .sigmaAR: (optional, 'normal' and 't' only) names of parameters in Parameters; make the measurement error the
%                  sum of an AR(1) component and the iid component (whose s.d. is .sigma): u'=rho*u+innovation, the innovation of
%                  s.d. sigmaAR. The AR(1) component is discretized (Rouwenhorst, estimoptions.nARpoints points) and becomes an
%                  additional latent Markov state, distributed as its stationary distribution at an individual's first age. With
%                  type='log' it is multiplicative, like the iid component. rho and sigmaAR must be scalars, with |rho|<1.
%                  (The iid component is needed: with the AR(1) component alone the observation would be exactly the model value
%                  plus a grid point, so the likelihood of continuous data would be zero.)
%         Parameters named by sigma, dof, misclassprob and misclasssigma can be scalars or depend on age (1-by-N_j).
%       The distributions:
%         'normal', 't': observed = model value + error ('additive'), or log(observed) = log(model value) + error ('log'; the
%                        density is then that of the observed value, including the 1/observed Jacobian, and is zero at grid
%                        states where the model value is not positive)
%         'exact': the observed value must equal the model value (for discrete-valued observables); emission is one or zero.
%                  The likelihood is zero (LogL=-Inf) for any individual whose observed path the model cannot produce (e.g., a
%                  transition out of an absorbing state, or a choice the policy rules out at every state consistent with the
%                  other observations). With deterministic choices and real data, use 'misclassified' for the choices.
%         'gridlottery': for a variable observed without error whose model values form a grid (e.g., an endogenous state): the
%                        observation is put on the two neighbouring values (among the distinct values the FnToEvaluate takes on
%                        the grid at that age) with linear-interpolation weights, and the emission at a grid state is the weight
%                        of its value. Observations outside the range of model values are put on the nearest end point (with a
%                        warning). This is an approximation.
%         'misclassified': for discrete-valued observables, with K possible values. The observed value is k with probability
%                          E(k,m) when the model value is m, where
%                          'uniform':   E(k,m)=1-p if k=m, p/(K-1) otherwise
%                          'matrix':    E is given (e.g., from a validation study, or built by ParametrizeParamsFn from estimated parameters)
%                          'frequency': E(k,m)=(1-p)*1{k=m}+p*q_k: with probability p the report is drawn from the shares q of the
%                                       values, which do not then distort the shares in the data (as in Keane & Sauer, 2009). The
%                                       shares are those of the model at that age ('model', recomputed at every evaluation) or of
%                                       the data at that age ('data')
%                          'ordered':   errors mostly to neighbouring values: E(k,m)=Phi((c_k-v_m)/sigma)-Phi((c_(k-1)-v_m)/sigma),
%                                       with v the values in ascending order and c the midpoints between them (c_0=-Inf, c_K=Inf)
%   jequaloneDist: the distribution of agents at age j=1 (array, or a function as for StationaryDist_FHorz_Case1)
%   Policy: from ValueFnIter_Case1_FHorz
%   FnsToEvaluate: structure of functions; must contain each observed variable (others are ignored)
%   Parameters, n_d, n_a, n_z, N_j, d_grid, a_grid, z_grid, pi_z, simoptions: as for StationaryDist and EvalFnOnAgentDist
%   estimoptions (optional):
%         .initialcondition: 'model' (default) the latent state at the first age an individual is observed is distributed as the
%                            model agent distribution at that age (from jequaloneDist); 'conditional' uses the same distribution,
%                            but the likelihood is conditional on the first-age observations (the log normaliser of the first
%                            age is left out of LogLi)
%         .nindividualsbatch: number of individuals filtered at once (default: all); smaller uses less GPU memory
%         .nARpoints: number of points in the discretization of each AR(1) measurement error component (must be odd). REQUIRED
%                     when any variable has AR(1) measurement error (there is no default: the right number depends on the model).
%                     The latent state space is multiplied by nARpoints for each variable with AR(1) measurement error. The s.d.
%                     of the iid component should be large relative to the spacing of the AR(1) grid,
%                     2*sqrt(nARpoints-1)*sd_u/(nARpoints-1) with sd_u=sigmaAR/sqrt(1-rho^2); otherwise the measurement error
%                     density is a lumpy mixture of nARpoints bumps and the estimates are biased (a warning says so).
%         .warnARgrid: =1 (default) warn when the iid s.d. is smaller than the AR(1) grid spacing; =0 do not (the estimation
%                      commands set this, and check once at the estimate instead of at every evaluation)
%
% Outputs
%   LogL: the log-likelihood, sum(LogLi)
%   LogLi: N-by-1, the log-likelihood of each individual
%   LogLij: N-by-N_j, the log normaliser of each individual at each age, log p(y_ij | y_i,earlier ages), at the ages from the
%           individual's first to last age (zero at an age within this range with no observations), NaN at other ages.
%           LogLij always includes the first age, also when estimoptions.initialcondition='conditional'.
%   PopDist: the model agent distribution at each age, NOT weighted by the age weights (each age has mass one); same shape
%            as StationaryDist. This is the distribution an individual has at the first age they are observed.
%
% Currently implemented for standard endogenous states (one to four), with or without d, z and e, and the grid interpolation
% layer; for experience assets (simoptions.experienceasset, experienceassetu, experienceassetz, experienceassete,
% experienceassetze, below); and for a risky asset (simoptions.riskyasset, below). Not yet for semi-exogenous states,
% experienceassetsemiz, residual assets, or inheritance assets.
%
% Experience assets (simoptions.experienceasset*=1 or 2, the last 1 or 2 endogenous states are the experience assets a2; only one
% kind at a time): a2'=aprimeFn(d2,a2,...,params), with d2 the last simoptions.l_dexperienceasset* (default 1) decision variables:
%   experienceasset:   aprimeFn(d2,a2)
%   experienceassetu:  aprimeFn(d2,a2,u), with u iid between periods (simoptions.n_u, u_grid, pi_u; the Policy does not depend on u)
%   experienceassetz:  aprimeFn(d2,a2,z), with the current z
%   experienceassete:  aprimeFn(d2,a2,e), with the current e
%   experienceassetze: aprimeFn(d2,a2,z,e)
% (with two experience assets aprimeFn also takes the 'whicha' selector after these). As in the agent distribution, a2' is put on
% the two neighbouring a2 grid points (in each a2 dimension) with linear-interpolation weights, for experienceassetu for each u
% with probability pi_u. Parameters of aprimeFn can be estimated like any other parameter. u_grid and pi_u themselves are fixed inputs (nothing re-discretizes u when a
% parameter changes); to estimate the dispersion of u, give a standardized u (e.g., the nodes and weights of a quadrature for
% N(0,1)) and put the dispersion in aprimeFn, e.g., aprimeFn=@(h,H,u,sigma_u) (H+h)*exp(sigma_u*u-sigma_u^2/2); with u
% N(0,1), exp(sigma_u*u-sigma_u^2/2) is a mean-one lognormal shock.
%
% Risky asset (simoptions.riskyasset=1, the last endogenous state is the risky asset a2; not together with an experience asset):
% a2'=aprimeFn(d2,d3,u,params), with d2 and d3 the decision variables given by simoptions.refine_d=[number of d1, of d2, of d3]
% (required, as for the value function iteration) and u iid between periods (simoptions.n_u, u_grid, pi_u). As in the agent
% distribution, a2' is put on its two neighbouring grid points with linear-interpolation weights, for each u with probability
% pi_u. As for experienceassetu, to estimate the dispersion of u, give a standardized u and put the dispersion in aprimeFn.

%% Options
if ~exist('simoptions','var')
    simoptions=struct();
end
if ~isfield(simoptions,'gridinterplayer')
    simoptions.gridinterplayer=0;
elseif simoptions.gridinterplayer==1
    if ~isfield(simoptions,'ngridinterp')
        error('When using simoptions.gridinterplayer=1 you must set simoptions.ngridinterp (number of points to interpolate for aprime between each consecutive pair of points in a_grid)')
    end
end
if ~isfield(simoptions,'n_e')
    simoptions.n_e=0;
end
if ~isfield(simoptions,'n_semiz')
    simoptions.n_semiz=0;
end
if ~isfield(simoptions,'jequaloneDist_usergrids')
    simoptions.jequaloneDist_usergrids=1;
end
if ~isfield(simoptions,'alreadygridvals')
    simoptions.alreadygridvals=0; % =1 when called from inside an estimation command: z_grid and pi_z are then z_gridvals_J and pi_z_J, and simoptions holds e_gridvals_J and pi_e_J
end
if isfield(simoptions,'jequaloneDistAge')
    if simoptions.jequaloneDistAge~=1
        error('LogLikelihood_FHorz: simoptions.jequaloneDistAge other than 1 is not yet implemented')
    end
end
if ~isfield(simoptions,'experienceasset')
    simoptions.experienceasset=0; % an experience asset (the last simoptions.experienceasset endogenous states, with simoptions.aprimeFn)
end
if ~isfield(simoptions,'l_dexperienceasset')
    simoptions.l_dexperienceasset=1; % the number of decision variables (the last ones) that the experienceasset depends on
end
if ~isfield(simoptions,'experienceassetu')
    simoptions.experienceassetu=0; % an experience asset with an iid shock u (the last simoptions.experienceassetu endogenous states, with simoptions.aprimeFn, n_u, u_grid, pi_u)
end
if ~isfield(simoptions,'l_dexperienceassetu')
    simoptions.l_dexperienceassetu=1; % the number of decision variables (the last ones) that the experienceassetu depends on
end
if ~isfield(simoptions,'experienceassetz')
    simoptions.experienceassetz=0; % an experience asset that depends on the current z (the last simoptions.experienceassetz endogenous states, with simoptions.aprimeFn)
end
if ~isfield(simoptions,'l_dexperienceassetz')
    simoptions.l_dexperienceassetz=1; % the number of decision variables (the last ones) that the experienceassetz depends on
end
if ~isfield(simoptions,'experienceassete')
    simoptions.experienceassete=0; % an experience asset that depends on the current e (the last simoptions.experienceassete endogenous states, with simoptions.aprimeFn)
end
if ~isfield(simoptions,'l_dexperienceassete')
    simoptions.l_dexperienceassete=1; % the number of decision variables (the last ones) that the experienceassete depends on
end
if ~isfield(simoptions,'experienceassetze')
    simoptions.experienceassetze=0; % an experience asset that depends on the current z and e (the last simoptions.experienceassetze endogenous states, with simoptions.aprimeFn)
end
if ~isfield(simoptions,'l_dexperienceassetze')
    simoptions.l_dexperienceassetze=1; % the number of decision variables (the last ones) that the experienceassetze depends on
end
if ~isfield(simoptions,'riskyasset')
    simoptions.riskyasset=0; % a risky asset (the last endogenous state, with simoptions.aprimeFn, refine_d, n_u, u_grid, pi_u)
end
% Things not yet implemented
if prod(simoptions.n_semiz)>0
    error('LogLikelihood_FHorz: semi-exogenous states are not yet implemented')
end
temp={'experienceassetsemiz','residualasset','inheritanceasset'};
for tt=1:length(temp)
    if isfield(simoptions,temp{tt})
        if simoptions.(temp{tt})>=1
            error('LogLikelihood_FHorz: simoptions.%s is not yet implemented',temp{tt})
        end
    end
end
% The experience assets
if (simoptions.experienceasset>=1)+(simoptions.experienceassetu>=1)+(simoptions.experienceassetz>=1)+(simoptions.experienceassete>=1)+(simoptions.experienceassetze>=1)>1
    error('LogLikelihood_FHorz: only one of the experience assets (simoptions.experienceasset, experienceassetu, experienceassetz, experienceassete, experienceassetze) can be used')
end
temp={'experienceasset','experienceassetu','experienceassetz','experienceassete','experienceassetze'};
for tt=1:length(temp)
    if simoptions.(temp{tt})>=1
        if simoptions.(temp{tt})>2
            error('LogLikelihood_FHorz: simoptions.%s can be 1 or 2 (the number of experience assets)',temp{tt})
        end
        if simoptions.(temp{tt})>length(n_a)
            error('LogLikelihood_FHorz: simoptions.%s is more than the number of endogenous states, length(n_a)',temp{tt})
        end
        if length(n_a)-simoptions.(temp{tt})>4
            error('LogLikelihood_FHorz: %s with more than four standard endogenous states is not yet implemented',temp{tt})
        end
        if ~isfield(simoptions,'aprimeFn')
            error('LogLikelihood_FHorz: to use %s you must define simoptions.aprimeFn',temp{tt})
        end
        if simoptions.gridinterplayer==1 && length(n_a)==simoptions.(temp{tt})
            error('LogLikelihood_FHorz: cannot use the grid interpolation layer (simoptions.gridinterplayer=1) with %s when there is no standard endogenous state (as for the value function iteration)',temp{tt})
        end
    end
end
if simoptions.experienceassetu>=1
    temp={'n_u','u_grid','pi_u'};
    for tt=1:length(temp)
        if ~isfield(simoptions,temp{tt})
            error('LogLikelihood_FHorz: to use experienceassetu you must define simoptions.%s',temp{tt})
        end
    end
end
% The risky asset
if simoptions.riskyasset>=1
    if simoptions.riskyasset~=1
        error('LogLikelihood_FHorz: simoptions.riskyasset can only be 0 or 1 (there can only be one risky asset, as for the value function iteration)')
    end
    if (simoptions.experienceasset>=1)+(simoptions.experienceassetu>=1)+(simoptions.experienceassetz>=1)+(simoptions.experienceassete>=1)+(simoptions.experienceassetze>=1)>0
        error('LogLikelihood_FHorz: simoptions.riskyasset cannot be used together with an experience asset')
    end
    temp={'aprimeFn','refine_d','n_u','u_grid','pi_u'};
    for tt=1:length(temp)
        if ~isfield(simoptions,temp{tt})
            error('LogLikelihood_FHorz: to use riskyasset you must define simoptions.%s',temp{tt})
        end
    end
    if prod(n_d)==0
        error('LogLikelihood_FHorz: riskyasset needs decision variables (its aprimeFn depends on d2 and d3)')
    end
    if length(simoptions.refine_d)~=3 || sum(simoptions.refine_d)~=length(n_d) || any(simoptions.refine_d(2:3)==0)
        error('LogLikelihood_FHorz: simoptions.refine_d must be [the number of d1, of d2, of d3], summing to length(n_d), with d2 and d3 not zero (as for the value function iteration)')
    end
    if simoptions.gridinterplayer==1 && isscalar(n_a)
        error('LogLikelihood_FHorz: cannot use the grid interpolation layer (simoptions.gridinterplayer=1) with riskyasset when there is no standard endogenous state (as for the value function iteration)')
    end
end
if (simoptions.experienceassetz>=1 || simoptions.experienceassetze>=1) && prod(n_z)==0
    error('LogLikelihood_FHorz: experienceassetz and experienceassetze need a Markov shock z (n_z is zero)')
end
if (simoptions.experienceassete>=1 || simoptions.experienceassetze>=1) && prod(simoptions.n_e)==0
    error('LogLikelihood_FHorz: experienceassete and experienceassetze need an iid shock e (simoptions.n_e is zero)')
end
if ~exist('estimoptions','var')
    estimoptions=struct();
end
if ~isfield(estimoptions,'initialcondition')
    estimoptions.initialcondition='model';
end
if ~any(strcmp(estimoptions.initialcondition,{'model','conditional'}))
    error('LogLikelihood_FHorz: estimoptions.initialcondition must be ''model'' or ''conditional''')
end
if ~isfield(estimoptions,'nindividualsbatch')
    estimoptions.nindividualsbatch=Inf;
end
if isfield(estimoptions,'nARpoints')
    if mod(estimoptions.nARpoints,2)~=1
        error('LogLikelihood_FHorz: estimoptions.nARpoints must be an odd number')
    end
end
if ~isfield(estimoptions,'warnARgrid')
    estimoptions.warnARgrid=1;
end
exacttolerance=10^(-9); % 'exact' and 'misclassified': observed and model values are treated as equal when they differ by no more than this (relative to max(1,|observed|))

simoptions_vog=simoptions; % the simoptions as the user gave them, for EvalFnOnAgentDist_ValuesOnGrid (before the shock setup below adds to them)

%% Sizes
if prod(n_d)==0
    l_d=0;
else
    l_d=length(n_d);
end
l_a=length(n_a);
N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(simoptions.n_e);
N_zint=max(N_z,1); % internally, no z is treated as a single z with transition probability one
N_eint=max(N_e,1); % internally, no e is treated as a single e with probability one
N_s=N_a*N_zint*N_eint; % number of latent grid states (a,z,e), with a fastest and e slowest

%% The data
ObsNames=fieldnames(Data);
ObsNames=ObsNames(~strcmp(ObsNames,'age') & ~strcmp(ObsNames,'agej0'));
nObs=length(ObsNames);
if nObs==0
    error('LogLikelihood_FHorz: Data contains no observed variables (only age)')
end
[N,T]=size(Data.(ObsNames{1}));
for vv=2:nObs
    if size(Data.(ObsNames{vv}),1)~=N || size(Data.(ObsNames{vv}),2)~=T
        error('LogLikelihood_FHorz: Data.%s is not the same size as Data.%s (every observed variable must be N-by-T)',ObsNames{vv},ObsNames{1})
    end
end
if isfield(Data,'age')
    if isfield(Data,'agej0')
        error('LogLikelihood_FHorz: Data should contain either age or agej0, not both')
    end
    Age=Data.age;
    if size(Age,1)~=N || size(Age,2)~=T
        error('LogLikelihood_FHorz: Data.age must be N-by-T, the same size as the observed variables')
    end
elseif isfield(Data,'agej0')
    if numel(Data.agej0)~=N
        error('LogLikelihood_FHorz: Data.agej0 must be N-by-1')
    end
    Age=gather(reshape(Data.agej0,[N,1]))+(0:1:T-1);
    Age(Age>N_j)=NaN; % periods after the final age (there must be no observations in them, checked below)
else
    error('LogLikelihood_FHorz: Data must contain the ages, either Data.age (N-by-T) or Data.agej0 (N-by-1)')
end
Age=gather(Age);
if any(Age(~isnan(Age))~=round(Age(~isnan(Age)))) || any(Age(~isnan(Age))<1) || any(Age(~isnan(Age))>N_j)
    error('LogLikelihood_FHorz: the ages in Data must be integers from 1 to N_j (or NaN)')
end
if any(all(isnan(Age),2))
    error('LogLikelihood_FHorz: every individual must have at least one age in Data (some rows of the ages are all NaN)')
end
tempAge=sort(Age,2); % NaN sort to the end
if any(any(diff(tempAge,1,2)==0))
    error('LogLikelihood_FHorz: an individual has two observations at the same age in Data')
end
j0=min(Age,[],2); % first age of each individual (min ignores NaN)
jlast=max(Age,[],2); % last age of each individual
% Observations by age: N-by-N_j for each observed variable
[iiind,ttind]=find(~isnan(Age));
ageind=Age(sub2ind([N,T],iiind,ttind));
for vv=1:nObs
    tempdata=gather(Data.(ObsNames{vv}));
    if any(~isnan(tempdata(isnan(Age))))
        error('LogLikelihood_FHorz: Data.%s has observations in periods where the age is NaN',ObsNames{vv})
    end
    ObsByAge.(ObsNames{vv})=NaN(N,N_j);
    ObsByAge.(ObsNames{vv})(sub2ind([N,N_j],iiind,ageind))=tempdata(sub2ind([N,T],iiind,ttind));
end

%% The measurement error
MEnames=fieldnames(MeasurementError);
for vv=1:length(MEnames)
    if ~any(strcmp(MEnames{vv},ObsNames))
        error('LogLikelihood_FHorz: MeasurementError.%s has no corresponding observed variable in Data',MEnames{vv})
    end
end
for vv=1:nObs
    if ~isfield(MeasurementError,ObsNames{vv})
        error('LogLikelihood_FHorz: Data.%s needs a measurement error specification, MeasurementError.%s',ObsNames{vv},ObsNames{vv})
    end
    ME=MeasurementError.(ObsNames{vv});
    if ~isfield(ME,'distribution')
        ME.distribution='normal';
    end
    if ~isfield(ME,'type')
        ME.type='additive';
    end
    if ~any(strcmp(ME.distribution,{'normal','t','exact','gridlottery','misclassified'}))
        error('LogLikelihood_FHorz: MeasurementError.%s.distribution must be one of normal, t, exact, gridlottery, misclassified',ObsNames{vv})
    end
    if ~any(strcmp(ME.type,{'additive','log'}))
        error('LogLikelihood_FHorz: MeasurementError.%s.type must be additive or log',ObsNames{vv})
    end
    if strcmp(ME.type,'log') && ~any(strcmp(ME.distribution,{'normal','t'}))
        error('LogLikelihood_FHorz: MeasurementError.%s.type=''log'' is only possible with the normal and t distributions',ObsNames{vv})
    end
    % The parameters, as 1-by-N_j vectors
    if any(strcmp(ME.distribution,{'normal','t'}))
        tempparamnames={'sigma'};
        if strcmp(ME.distribution,'t')
            tempparamnames={'sigma','dof'};
        end
    elseif strcmp(ME.distribution,'misclassified')
        if ~isfield(ME,'misclassification')
            ME.misclassification='uniform';
        end
        if ~any(strcmp(ME.misclassification,{'uniform','matrix','frequency','ordered'}))
            error('LogLikelihood_FHorz: MeasurementError.%s.misclassification=''%s'' is not one of uniform, matrix, frequency, ordered',ObsNames{vv},ME.misclassification)
        end
        if strcmp(ME.misclassification,'uniform') || strcmp(ME.misclassification,'frequency')
            tempparamnames={'misclassprob'};
        elseif strcmp(ME.misclassification,'ordered')
            tempparamnames={'misclasssigma'};
        else % 'matrix', checked once the values are known (below)
            tempparamnames={};
            if ~isfield(ME,'misclassmatrix')
                error('LogLikelihood_FHorz: MeasurementError.%s.misclassmatrix is required (the name of a parameter in Parameters)',ObsNames{vv})
            end
            if ~isfield(Parameters,ME.misclassmatrix)
                error('LogLikelihood_FHorz: MeasurementError.%s.misclassmatrix is ''%s'', which is not in Parameters',ObsNames{vv},ME.misclassmatrix)
            end
        end
        if strcmp(ME.misclassification,'frequency')
            if ~isfield(ME,'frequencyshares')
                ME.frequencyshares='model';
            end
            if ~any(strcmp(ME.frequencyshares,{'model','data'}))
                error('LogLikelihood_FHorz: MeasurementError.%s.frequencyshares must be ''model'' or ''data''',ObsNames{vv})
            end
        end
    else
        tempparamnames={};
    end
    for pp=1:length(tempparamnames)
        if ~isfield(ME,tempparamnames{pp})
            error('LogLikelihood_FHorz: MeasurementError.%s.%s is required (the name of a parameter in Parameters)',ObsNames{vv},tempparamnames{pp})
        end
        if ~isfield(Parameters,ME.(tempparamnames{pp}))
            error('LogLikelihood_FHorz: MeasurementError.%s.%s is ''%s'', which is not in Parameters',ObsNames{vv},tempparamnames{pp},ME.(tempparamnames{pp}))
        end
        tempval=gather(Parameters.(ME.(tempparamnames{pp})));
        if isscalar(tempval)
            tempval=tempval*ones(1,N_j);
        elseif numel(tempval)==N_j
            tempval=reshape(tempval,[1,N_j]);
        else
            error('LogLikelihood_FHorz: the parameter %s (MeasurementError.%s.%s) must be a scalar or 1-by-N_j',ME.(tempparamnames{pp}),ObsNames{vv},tempparamnames{pp})
        end
        if strcmp(tempparamnames{pp},'misclassprob')
            if any(tempval<0) || any(tempval>1)
                error('LogLikelihood_FHorz: the parameter %s (MeasurementError.%s.misclassprob) must be between 0 and 1',ME.misclassprob,ObsNames{vv})
            end
        elseif any(tempval<=0)
            error('LogLikelihood_FHorz: the parameter %s (MeasurementError.%s.%s) must be positive',ME.(tempparamnames{pp}),ObsNames{vv},tempparamnames{pp})
        end
        MEvals.(ObsNames{vv}).(tempparamnames{pp})=tempval;
    end
    if strcmp(ME.type,'log')
        if any(ObsByAge.(ObsNames{vv})(:)<=0)
            error('LogLikelihood_FHorz: Data.%s has non-positive observations, which are impossible with MeasurementError.%s.type=''log''',ObsNames{vv},ObsNames{vv})
        end
    end
    % AR(1) component of the measurement error
    if isfield(ME,'rho') || isfield(ME,'sigmaAR')
        if ~any(strcmp(ME.distribution,{'normal','t'}))
            error('LogLikelihood_FHorz: MeasurementError.%s has an AR(1) component (rho), which is only possible with the normal and t distributions',ObsNames{vv})
        end
        if ~isfield(ME,'rho') || ~isfield(ME,'sigmaAR')
            error('LogLikelihood_FHorz: MeasurementError.%s with an AR(1) component needs both .rho and .sigmaAR (names of parameters in Parameters)',ObsNames{vv})
        end
        tempparamnames={'rho','sigmaAR'};
        for pp=1:2
            if ~isfield(Parameters,ME.(tempparamnames{pp}))
                error('LogLikelihood_FHorz: MeasurementError.%s.%s is ''%s'', which is not in Parameters',ObsNames{vv},tempparamnames{pp},ME.(tempparamnames{pp}))
            end
            tempval=gather(Parameters.(ME.(tempparamnames{pp})));
            if ~isscalar(tempval)
                error('LogLikelihood_FHorz: the parameter %s (MeasurementError.%s.%s) must be a scalar',ME.(tempparamnames{pp}),ObsNames{vv},tempparamnames{pp})
            end
            MEvals.(ObsNames{vv}).(tempparamnames{pp})=tempval;
        end
        if abs(MEvals.(ObsNames{vv}).rho)>=1
            error('LogLikelihood_FHorz: the parameter %s (MeasurementError.%s.rho) must be strictly between -1 and 1',ME.rho,ObsNames{vv})
        end
        if MEvals.(ObsNames{vv}).sigmaAR<=0
            error('LogLikelihood_FHorz: the parameter %s (MeasurementError.%s.sigmaAR) must be positive',ME.sigmaAR,ObsNames{vv})
        end
    end
    MeasurementError.(ObsNames{vv})=ME;
end

%% The AR(1) measurement error components: discretized, they are additional latent Markov states
% The latent state is (a,z,e,u), with u the joint index of the AR(1) components (the first AR variable fastest), slowest of all.
% N_u=1 when there are none.
ARnames={};
for vv=1:nObs
    if isfield(MeasurementError.(ObsNames{vv}),'rho')
        ARnames{end+1}=ObsNames{vv};
    end
end
nAR=length(ARnames);
if nAR>0 && ~isfield(estimoptions,'nARpoints')
    error('LogLikelihood_FHorz: MeasurementError has an AR(1) component, so you must set estimoptions.nARpoints (the number of points in its discretization, odd; there is no default, as the iid s.d. should be large relative to the spacing of the AR(1) grid)')
end
if nAR==0
    N_u=1;
else
    N_u=estimoptions.nARpoints^nAR;
end
pi_u=1; % transition matrix of the joint AR(1) components
statdist_u=1; % their stationary distribution (the distribution at an individual's first age)
for kk=1:nAR
    [ugrid,pi_ugrid]=discretizeAR1_Rouwenhorst(0,MEvals.(ARnames{kk}).rho,MEvals.(ARnames{kk}).sigmaAR,estimoptions.nARpoints);
    ugrid=gather(ugrid); pi_ugrid=gather(pi_ugrid);
    % the stationary distribution of the Rouwenhorst chain is binomial
    statdist_ugrid=zeros(estimoptions.nARpoints,1);
    for ll=1:estimoptions.nARpoints
        statdist_ugrid(ll)=nchoosek(estimoptions.nARpoints-1,ll-1)/2^(estimoptions.nARpoints-1);
    end
    pi_u=kron(pi_ugrid,pi_u); % earlier AR components index faster
    statdist_u=kron(statdist_ugrid,statdist_u);
    % the value of this component at each joint index u
    MEvals.(ARnames{kk}).uvals=gpuArray(reshape(repmat(repelem(ugrid,estimoptions.nARpoints^(kk-1),1),estimoptions.nARpoints^(nAR-kk),1),[1,N_u]));
    % is the iid component wide enough relative to the AR(1) grid? (otherwise the density is a lumpy mixture of nARpoints bumps)
    ARgridspacing=ugrid(2)-ugrid(1);
    if estimoptions.warnARgrid==1 && min(MEvals.(ARnames{kk}).sigma)<ARgridspacing
        warning('LogLikelihood_FHorz: for %s the s.d. of the iid measurement error (%.4g) is smaller than the spacing of the AR(1) grid (%.4g); the measurement error density is then a lumpy mixture of nARpoints bumps and estimates will be biased: increase estimoptions.nARpoints',ARnames{kk},min(MEvals.(ARnames{kk}).sigma),ARgridspacing)
    end
end
pi_u=gpuArray(pi_u);
statdist_u=gpuArray(statdist_u);
N_sD=N_s*N_u; % size of the latent state including the AR(1) components
if nAR>1 || N_sD>10^6
    warning('LogLikelihood_FHorz: %i variables with AR(1) measurement error multiply the latent state space by %i (to %i states per individual); this can be slow and memory hungry',nAR,N_u,N_sD)
end

%% Model values of the observed variables at every grid state and age
for vv=1:nObs
    if ~isfield(FnsToEvaluate,ObsNames{vv})
        error('LogLikelihood_FHorz: Data.%s has no corresponding FnsToEvaluate.%s',ObsNames{vv},ObsNames{vv})
    end
    FnsToEvaluate_obs.(ObsNames{vv})=FnsToEvaluate.(ObsNames{vv});
end
ValuesOnGrid=EvalFnOnAgentDist_ValuesOnGrid_FHorz_Case1(Policy,FnsToEvaluate_obs,Parameters,[],n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions_vog);
for vv=1:nObs
    ModelValues.(ObsNames{vv})=reshape(ValuesOnGrid.(ObsNames{vv}),[N_s,N_j]);
end
clear ValuesOnGrid
% The K values of each misclassified variable
for vv=1:nObs
    if strcmp(MeasurementError.(ObsNames{vv}).distribution,'misclassified')
        if isfield(MeasurementError.(ObsNames{vv}),'values')
            tempvalues=gpuArray(reshape(MeasurementError.(ObsNames{vv}).values,[],1));
            if numel(unique(tempvalues))<numel(tempvalues)
                error('LogLikelihood_FHorz: MeasurementError.%s.values contains repeated values',ObsNames{vv})
            end
            if any(min(abs(ModelValues.(ObsNames{vv})(:)-tempvalues'),[],2)>exacttolerance*max(1,abs(ModelValues.(ObsNames{vv})(:))))
                error('LogLikelihood_FHorz: FnsToEvaluate.%s takes values on the grid that are not in MeasurementError.%s.values',ObsNames{vv},ObsNames{vv})
            end
        else
            tempvalues=unique(ModelValues.(ObsNames{vv})(:));
        end
        if numel(tempvalues)<2
            error('LogLikelihood_FHorz: MeasurementError.%s is misclassified, which needs at least two possible values (set MeasurementError.%s.values)',ObsNames{vv},ObsNames{vv})
        end
        tempdata=gpuArray(ObsByAge.(ObsNames{vv})(~isnan(ObsByAge.(ObsNames{vv}))));
        if any(min(abs(tempdata-tempvalues'),[],2)>exacttolerance*max(1,abs(tempdata)))
            error('LogLikelihood_FHorz: Data.%s contains values that are not among the possible values of the misclassified variable',ObsNames{vv})
        end
        K=numel(tempvalues);
        MEvals.(ObsNames{vv}).K=K;
        MEvals.(ObsNames{vv}).values=tempvalues;
        ME=MeasurementError.(ObsNames{vv});
        % The misclassification matrix at each age, E(k,m,jj)=P(report value k | true value m) (for 'frequency' with the model's
        % shares it depends on the agent distribution, so it is built at each age during the filtering instead)
        E=zeros(K,K,N_j);
        if strcmp(ME.misclassification,'uniform')
            for jj=1:N_j
                p=MEvals.(ObsNames{vv}).misclassprob(jj);
                E(:,:,jj)=(1-p)*eye(K)+(p/(K-1))*(1-eye(K));
            end
        elseif strcmp(ME.misclassification,'matrix')
            tempE=gather(Parameters.(ME.misclassmatrix));
            if size(tempE,1)~=K || size(tempE,2)~=K || ~(ndims(tempE)==2 || size(tempE,3)==N_j)
                error('LogLikelihood_FHorz: the parameter %s (MeasurementError.%s.misclassmatrix) must be K-by-K or K-by-K-by-N_j, with K=%i the number of values',ME.misclassmatrix,ObsNames{vv},K)
            end
            if any(tempE(:)<0) || any(abs(sum(tempE,1)-1)>10^(-9),'all')
                error('LogLikelihood_FHorz: the parameter %s (MeasurementError.%s.misclassmatrix) must have non-negative entries, and each column must sum to one (E(k,m) is the probability of reporting k when the true value is m)',ME.misclassmatrix,ObsNames{vv})
            end
            if ndims(tempE)==2
                E=repmat(tempE,1,1,N_j);
            else
                E=tempE;
            end
        elseif strcmp(ME.misclassification,'ordered')
            v=gather(tempvalues);
            if any(diff(v)<=0)
                error('LogLikelihood_FHorz: MeasurementError.%s.values must be in ascending order for misclassification=''ordered''',ObsNames{vv})
            end
            c=[-Inf; (v(1:end-1)+v(2:end))/2; Inf]; % cut-points: the midpoints between the values
            for jj=1:N_j
                sg=MEvals.(ObsNames{vv}).misclasssigma(jj);
                E(:,:,jj)=0.5*erfc(-(c(2:end)-v')/(sg*sqrt(2)))-0.5*erfc(-(c(1:end-1)-v')/(sg*sqrt(2))); % Phi((c_k-v_m)/sigma)-Phi((c_(k-1)-v_m)/sigma)
            end
        elseif strcmp(ME.misclassification,'frequency') && strcmp(ME.frequencyshares,'data')
            tempdata=ObsByAge.(ObsNames{vv});
            for jj=1:N_j
                y=tempdata(~isnan(tempdata(:,jj)),jj);
                if isempty(y)
                    continue % nothing observed at this age, so E is never used
                end
                [~,kobs]=min(abs(y-gather(tempvalues)'),[],2);
                q=accumarray(kobs,1,[K,1])/numel(y);
                p=MEvals.(ObsNames{vv}).misclassprob(jj);
                E(:,:,jj)=(1-p)*eye(K)+p*q*ones(1,K);
            end
        end
        MEvals.(ObsNames{vv}).E=gpuArray(E);
    end
end

%% Exogenous shocks
if isa(jequaloneDist,'function_handle')
    % jequaloneDist as a function needs the grids (as in StationaryDist_FHorz_Case1)
    if ~isfield(simoptions,'a_grid')
        error('When using jequaloneDist as a function you must put a_grid into simoptions.a_grid')
    elseif ~isfield(simoptions,'z_grid')
        error('When using jequaloneDist as a function you must put z_grid into simoptions.z_grid')
    end
    [z_gridvals_J, pi_z_J, simoptions]=ExogShockSetup_FHorz(n_z,simoptions.z_grid,pi_z,N_j,Parameters,simoptions,3,simoptions.jequaloneDist_usergrids);
    jequaloneDistFn=jequaloneDist;
    clear jequaloneDist
    temp=getAnonymousFnInputNames(jequaloneDistFn);
    if length(temp)>4 % first 4 are a_grid,z_grid,n_a,n_z
        jequaloneDistFnParamNames={temp{5:end}};
    else
        jequaloneDistFnParamNames={};
    end
    jequaloneParamsCell={};
    for pp=1:length(jequaloneDistFnParamNames)
        jequaloneParamsCell{pp}=Parameters.(jequaloneDistFnParamNames{pp});
    end
    if simoptions.jequaloneDist_usergrids==1
        jequaloneDist=jequaloneDistFn(simoptions.a_grid,simoptions.user_z_grid(:,:,1),n_a,n_z,jequaloneParamsCell{:});
    else
        jequaloneDist=jequaloneDistFn(simoptions.a_grid,z_gridvals_J,n_a,n_z,jequaloneParamsCell{:});
    end
elseif simoptions.alreadygridvals==1
    % Called from inside an estimation command, which has already set up the shocks: pi_z is pi_z_J, and simoptions.pi_e_J is set
    pi_z_J=pi_z;
    z_gridvals_J=z_grid; % (only used by experienceassetz and experienceassetze)
    if N_e>0 && ~isfield(simoptions,'pi_e_J')
        error('LogLikelihood_FHorz: simoptions.alreadygridvals=1 needs simoptions.pi_e_J')
    end
    if (simoptions.experienceassete>=1 || simoptions.experienceassetze>=1) && ~isfield(simoptions,'e_gridvals_J')
        error('LogLikelihood_FHorz: simoptions.alreadygridvals=1 with experienceassete or experienceassetze needs simoptions.e_gridvals_J')
    end
elseif simoptions.experienceassetz>=1 || simoptions.experienceassete>=1 || simoptions.experienceassetze>=1
    % these experience assets take the value of z and/or e, so the grids are needed as well as the transition probabilities
    [z_gridvals_J, pi_z_J, simoptions]=ExogShockSetup_FHorz(n_z,z_grid,pi_z,N_j,Parameters,simoptions,3,0);
else
    [~, pi_z_J, simoptions]=ExogShockSetup_FHorz(n_z,[],pi_z,N_j,Parameters,simoptions,2,0);
end
% size(pi_z_J)=[N_z,N_z,N_j-1], size(simoptions.pi_e_J)=[N_e,N_j]; pi_e_J(:,jj) is the distribution of the e realized in period jj
if N_z==0
    pi_z_J=ones(1,1,N_j-1);
end
pi_z_J=gpuArray(pi_z_J);
if N_e==0
    pi_e_J=ones(1,N_j,'gpuArray');
else
    pi_e_J=gpuArray(simoptions.pi_e_J);
end

jequaloneDist=gpuArray(jequaloneDist);
if abs(sum(jequaloneDist(:))-1)>10^(-9)
    error('The jequaloneDist must be of mass one')
end
jequaloneDist=reshape(jequaloneDist,[N_s,1]);
jequaloneDist=reshape(jequaloneDist*statdist_u',[N_sD,1]); % with AR(1) measurement error components, they start from their stationary distribution

%% Transitions: next period aprime (with the grid interpolation layer lottery), as in StationaryDist_FHorz_Case1
Policy=reshape(Policy,[size(Policy,1),N_a,N_zint*N_eint,N_j]);
expassetbranch=(simoptions.experienceasset>=1 || simoptions.experienceassetu>=1 || simoptions.experienceassetz>=1 || simoptions.experienceassete>=1 || simoptions.experienceassetze>=1 || simoptions.riskyasset>=1); % the experience assets and the risky asset
if expassetbranch==0
    if l_a==1 % one endo state
        Policy_aprime=Policy(l_d+1,:,:,:);
    elseif l_a==2 % two endo states
        Policy_aprime=Policy(l_d+1,:,:,:)+n_a(1)*(Policy(l_d+2,:,:,:)-1);
    elseif l_a==3 % three endo states
        Policy_aprime=Policy(l_d+1,:,:,:)+n_a(1)*(Policy(l_d+2,:,:,:)-1)+n_a(1)*n_a(2)*(Policy(l_d+3,:,:,:)-1);
    elseif l_a==4 % four endo states
        Policy_aprime=Policy(l_d+1,:,:,:)+n_a(1)*(Policy(l_d+2,:,:,:)-1)+n_a(1)*n_a(2)*(Policy(l_d+3,:,:,:)-1)+n_a(1)*n_a(2)*n_a(3)*(Policy(l_d+4,:,:,:)-1);
    else
        error('Not yet implemented standard endogenous states with length(n_a)>4')
    end
    Policy_aprime=shiftdim(Policy_aprime,1); % [N_a,N_ze,N_j]
    if simoptions.gridinterplayer==0
        N_probs=1;
        Policy_aprime=reshape(Policy_aprime,[N_a,N_zint*N_eint,1,N_j]);
        PolicyProbs=ones([N_a,N_zint*N_eint,1,N_j],'gpuArray');
    elseif simoptions.gridinterplayer==1
        N_probs=2;
        Policy_aprime=reshape(Policy_aprime,[N_a,N_zint*N_eint,1,N_j]);
        Policy_aprime=repmat(Policy_aprime,1,1,2,1);
        PolicyProbs=ones([N_a,N_zint*N_eint,2,N_j],'gpuArray');
        % Policy_aprime(:,:,1,:) lower grid point for a1 is unchanged
        Policy_aprime(:,:,2,:)=Policy_aprime(:,:,2,:)+1; % add one to a1, to get upper grid point
        % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
        L2index=Policy(end-1,:,:,:); % L2 index (end-1 because end is L2flag)
        L2flag=Policy(end,:,:,:);
        L2index(L2flag==1)=1;                        % force all weight to lower grid point
        L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
        aprimeProbs_upper=reshape(shiftdim((L2index-1)/(simoptions.ngridinterp+1),1),[N_a,N_zint*N_eint,1,N_j]); % probability of upper grid point
        PolicyProbs(:,:,1,:)=PolicyProbs(:,:,1,:).*(1-aprimeProbs_upper); % lower a1
        PolicyProbs(:,:,2,:)=PolicyProbs(:,:,2,:).*aprimeProbs_upper; % upper a1
    end
else
    % Experience assets (as StationaryDist_FHorz_ExpAsset, _ExpAssetu, _ExpAssetz, _ExpAssete, _ExpAssetze): the last
    % simoptions.experienceasset* endogenous states are a2, with a2'=aprimeFn(d2,a2,...), in general between two grid points of
    % each a2 dimension. So a state goes to the 2^l_a2 corners of the a2 grid around its a2' (with the a1' of the Policy), with the
    % linear-interpolation weights. For experienceassetu the Policy does not depend on u (u is iid between periods), so a state
    % has an a2' for each u, with probability pi_u: N_probs=N_u*2^l_a2 (corner cc, u uu is column (cc-1)*N_u+uu); for the others
    % N_u=1 (z and e are those of the state). With gridinterplayer=1 each column is also split between the lower and upper a1'
    % grid point (N_probs doubles).
    % The risky asset (as StationaryDist_FHorz_RiskyAsset) is the same as experienceassetu with one a2, except that
    % a2'=aprimeFn(d2,d3,u) does not depend on a2, its decision variables are d2 and d3 of simoptions.refine_d, and the lower grid
    % point and weight come from CreateaprimePolicyRiskyAsset.
    % (The names n_uexp, N_uexp, u_gridexp, pi_uexp keep this shock apart from N_u and pi_u, the AR(1) measurement error components.)
    if simoptions.experienceasset>=1
        l_a2=simoptions.experienceasset;
        l_dexp=simoptions.l_dexperienceasset;
        l_fnshock=0; % no shock inputs of aprimeFn after (d2,a2)
        N_uexp=1;
        pi_uexp=1;
    elseif simoptions.experienceassetu>=1
        l_a2=simoptions.experienceassetu;
        l_dexp=simoptions.l_dexperienceassetu;
        n_uexp=simoptions.n_u;
        l_fnshock=length(n_uexp); % the u inputs of aprimeFn, after (d2,a2)
        N_uexp=prod(n_uexp);
        u_gridexp=gpuArray(simoptions.u_grid(:));
        pi_uexp=reshape(gpuArray(simoptions.pi_u(:)),[1,1,N_uexp]);
    elseif simoptions.experienceassetz>=1
        l_a2=simoptions.experienceassetz;
        l_dexp=simoptions.l_dexperienceassetz;
        l_fnshock=length(n_z); % the z inputs of aprimeFn, after (d2,a2)
        N_uexp=1;
        pi_uexp=1;
    elseif simoptions.experienceassete>=1
        l_a2=simoptions.experienceassete;
        l_dexp=simoptions.l_dexperienceassete;
        l_fnshock=length(simoptions.n_e); % the e inputs of aprimeFn, after (d2,a2)
        N_uexp=1;
        pi_uexp=1;
    elseif simoptions.riskyasset>=1
        l_a2=1;
        l_dexp=l_d-simoptions.refine_d(1); % d2 and d3
        n_uexp=simoptions.n_u;
        l_fnshock=length(n_uexp); % the u inputs of aprimeFn, after (d2,d3)
        N_uexp=prod(n_uexp);
        u_gridexp=gpuArray(simoptions.u_grid);
        pi_uexp=reshape(gpuArray(simoptions.pi_u(:)),[1,1,N_uexp]);
    else % experienceassetze
        l_a2=simoptions.experienceassetze;
        l_dexp=simoptions.l_dexperienceassetze;
        l_fnshock=length(n_z)+length(simoptions.n_e); % the z and e inputs of aprimeFn, after (d2,a2)
        N_uexp=1;
        pi_uexp=1;
    end
    if l_a==l_a2
        n_a1=0; % no standard endogenous state
        l_a1=0;
        N_a1=1; % so that the a' index below is just the a2' corner
    else
        n_a1=n_a(1:end-l_a2);
        l_a1=length(n_a1);
        N_a1=prod(n_a1);
    end
    n_a2=n_a(end-l_a2+1:end);
    a2_grid=gpuArray(a_grid(sum(n_a1)+1:end)); % on the gpu, so that the arrayfun of aprimeFn runs on the gpu
    whichisdforexpasset=l_d-l_dexp+1:l_d; % the last l_dexp decision variables
    temp=getAnonymousFnInputNames(simoptions.aprimeFn);
    if simoptions.riskyasset>=1
        nfninputs=l_dexp+l_fnshock; % the first inputs are (d2,d3,u)
    else
        nfninputs=l_dexp+l_a2+l_fnshock+(l_a2>=2); % the first inputs are (d2,a2), then u, z and/or e, plus the 'whicha' selector slot, which aprimeFn only takes when there are two experience assets
    end
    if length(temp)>nfninputs
        aprimeFnParamNames={temp{nfninputs+1:end}};
    else
        aprimeFnParamNames={};
    end
    N_probs=N_uexp*2^l_a2;
    Policy_aprime=ones(N_a,N_zint*N_eint,N_probs,N_j,'gpuArray'); % age N_j is never used (there is no next period); ones so that its index is valid
    PolicyProbs=zeros(N_a,N_zint*N_eint,N_probs,N_j,'gpuArray');
    for jj=1:(N_j-1)
        aprimeFnParamsVec=CreateVectorFromParams(Parameters,aprimeFnParamNames,jj);
        if simoptions.experienceasset>=1
            [aprimeIndexes,aprimeProbs]=CreateaprimePolicyExperienceAsset(Policy(:,:,:,jj),simoptions.aprimeFn,whichisdforexpasset,n_d,n_a1,n_a2,N_zint*N_eint,gpuArray(d_grid),a2_grid,aprimeFnParamsVec);
        elseif simoptions.experienceassetu>=1
            [aprimeIndexes,aprimeProbs]=CreateaprimePolicyExperienceAssetu(Policy(:,:,:,jj),simoptions.aprimeFn,whichisdforexpasset,n_d,n_a1,n_a2,N_zint*N_eint,n_uexp,gpuArray(d_grid),a2_grid,u_gridexp,aprimeFnParamsVec);
        elseif simoptions.experienceassetz>=1
            [aprimeIndexes,aprimeProbs]=CreateaprimePolicyExperienceAssetz(Policy(:,:,:,jj),simoptions.aprimeFn,whichisdforexpasset,n_d,n_a1,n_a2,n_z,0,N_z,N_e,gpuArray(d_grid),a2_grid,gpuArray(z_gridvals_J(:,:,jj)),aprimeFnParamsVec);
        elseif simoptions.experienceassete>=1
            [aprimeIndexes,aprimeProbs]=CreateaprimePolicyExperienceAssete(Policy(:,:,:,jj),simoptions.aprimeFn,whichisdforexpasset,n_d,n_a1,n_a2,simoptions.n_e,0,N_z,N_e,gpuArray(d_grid),a2_grid,gpuArray(simoptions.e_gridvals_J(:,:,jj)),aprimeFnParamsVec);
        elseif simoptions.riskyasset>=1
            [aprimeIndexes,aprimeProbs]=CreateaprimePolicyRiskyAsset(Policy(:,:,:,jj),simoptions.aprimeFn,whichisdforexpasset,n_d,n_a1,n_a2,N_zint*N_eint,n_uexp,gpuArray(d_grid),a2_grid,u_gridexp,aprimeFnParamsVec);
        else % experienceassetze
            [aprimeIndexes,aprimeProbs]=CreateaprimePolicyExperienceAssetze(Policy(:,:,:,jj),simoptions.aprimeFn,whichisdforexpasset,n_d,n_a1,n_a2,n_z,simoptions.n_e,0,N_z,N_e,gpuArray(d_grid),a2_grid,gpuArray(z_gridvals_J(:,:,jj)),gpuArray(simoptions.e_gridvals_J(:,:,jj)),aprimeFnParamsVec);
        end
        % l_a2==1: [N_a,N_ze(,N_u)], the lower a2' grid point and its probability; l_a2==2: [N_a,2,N_ze(,N_u)], the same for each a2 dimension
        % The a1' index of each state, zero-based (the a2' corner adds the rest)
        a1primeoffset=zeros(N_a,N_zint*N_eint,'gpuArray');
        for ii=1:l_a1
            a1primeoffset=a1primeoffset+prod(n_a1(1:ii-1))*(reshape(Policy(l_d+ii,:,:,jj),[N_a,N_zint*N_eint])-1);
        end
        if l_a2==1
            loIdx=reshape(aprimeIndexes,[N_a,N_zint*N_eint,N_uexp]);
            probLo=reshape(aprimeProbs,[N_a,N_zint*N_eint,N_uexp]);
            Policy_aprime(:,:,1:N_uexp,jj)=a1primeoffset+1+N_a1*(loIdx-1);
            Policy_aprime(:,:,N_uexp+1:2*N_uexp,jj)=a1primeoffset+1+N_a1*loIdx;
            PolicyProbs(:,:,1:N_uexp,jj)=probLo.*pi_uexp;
            PolicyProbs(:,:,N_uexp+1:2*N_uexp,jj)=(1-probLo).*pi_uexp;
        else % l_a2==2: the four corners of the a2 grid around (a2_1',a2_2')
            loIdx_1=reshape(aprimeIndexes(:,1,:,:),[N_a,N_zint*N_eint,N_uexp]);
            loIdx_2=reshape(aprimeIndexes(:,2,:,:),[N_a,N_zint*N_eint,N_uexp]);
            prob_1=reshape(aprimeProbs(:,1,:,:),[N_a,N_zint*N_eint,N_uexp]);
            prob_2=reshape(aprimeProbs(:,2,:,:),[N_a,N_zint*N_eint,N_uexp]);
            bits=[0 0; 1 0; 0 1; 1 1];
            for cc=1:4
                a2Kron=(loIdx_1+bits(cc,1))+n_a2(1)*(loIdx_2+bits(cc,2)-1);
                Policy_aprime(:,:,(cc-1)*N_uexp+1:cc*N_uexp,jj)=a1primeoffset+1+N_a1*(a2Kron-1);
                if bits(cc,1)==0
                    p1=prob_1;
                else
                    p1=1-prob_1;
                end
                if bits(cc,2)==0
                    p2=prob_2;
                else
                    p2=1-prob_2;
                end
                PolicyProbs(:,:,(cc-1)*N_uexp+1:cc*N_uexp,jj)=p1.*p2.*pi_uexp;
            end
        end
    end
    if simoptions.gridinterplayer==1
        % each column at the lower a1' grid point and at the one above it (a1 is the fastest index of a'), with the second-layer weights
        % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
        L2index=Policy(end-1,:,:,:); % L2 index (end-1 because end is L2flag)
        L2flag=Policy(end,:,:,:);
        L2index(L2flag==1)=1;                        % force all weight to lower grid point
        L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
        aprimeProbs_upper=reshape(shiftdim((L2index-1)/(simoptions.ngridinterp+1),1),[N_a,N_zint*N_eint,1,N_j]); % probability of upper grid point
        Policy_aprime=cat(3,Policy_aprime,Policy_aprime+1);
        PolicyProbs=cat(3,PolicyProbs.*(1-aprimeProbs_upper),PolicyProbs.*aprimeProbs_upper);
        N_probs=2*N_probs;
    end
end
% Index into (aprime,z) [Tan improvement: z stays where it is, then pi_z, then e is put back in]
Policy_aprimez=Policy_aprime+repmat(N_a*(0:1:N_zint-1),1,N_eint);
Policy_aprimez=gather(reshape(Policy_aprimez,[N_s,N_probs,N_j]));
PolicyProbs=gather(reshape(PolicyProbs,[N_s,N_probs,N_j]));
II2=repmat((1:1:N_s)',1,N_probs);
Gammatranspose_J=cell(N_j-1,1);
for jj=1:(N_j-1)
    Gammatranspose_J{jj}=gpuArray(sparse(Policy_aprimez(:,:,jj),II2,PolicyProbs(:,:,jj),N_a*N_zint,N_s)); % Note: sparse() will accumulate at repeated indices
end
clear Policy_aprime Policy_aprimez PolicyProbs

%% Forward algorithm
LogLij=NaN(N,N_j);
PopDist=zeros(N_s,N_j,'gpuArray');
nclamped=0; % gridlottery observations outside the range of model values
if isinf(estimoptions.nindividualsbatch)
    nbatch=1;
    batchsize=N;
else
    batchsize=estimoptions.nindividualsbatch;
    nbatch=ceil(N/batchsize);
end
for bb=1:nbatch
    batchinds=((bb-1)*batchsize+1):min(bb*batchsize,N);
    j0_b=j0(batchinds);
    jlast_b=jlast(batchinds);
    % D: column 1 is the population (no observations), columns 2:end are the individuals currently in the panel
    D=jequaloneDist;
    colid=zeros(0,1); % position within batchinds of the individual in each column 2:end
    for jj=1:N_j
        if bb==1
            PopDist(:,jj)=sum(reshape(D(:,1),[N_s,N_u]),2); % (summing out the AR(1) measurement error components)
        end
        % Individuals whose first age is jj enter with the population distribution
        newi=find(j0_b==jj);
        if ~isempty(newi)
            D=[D,repmat(D(:,1),1,numel(newi))];
            colid=[colid;newi];
        end
        ncol=numel(colid);
        if ncol>0
            % Log emission: log p(observations at age jj | latent grid state), summed over the observed variables
            logE=zeros(N_sD,ncol,'gpuArray');
            for vv=1:nObs
                y=gpuArray(reshape(ObsByAge.(ObsNames{vv})(batchinds(colid),jj),[1,ncol]));
                obsd=~isnan(y);
                if ~any(obsd)
                    continue
                end
                m=ModelValues.(ObsNames{vv})(:,jj); % [N_s,1]
                ME=MeasurementError.(ObsNames{vv});
                if N_u>1
                    % The latent state includes the AR(1) measurement error components: for a variable with one, the effective model
                    % value includes it (added, or multiplied as exp(u) with type='log'); for the others it is the same at every u
                    if isfield(ME,'rho')
                        if strcmp(ME.type,'additive')
                            m=reshape(m+MEvals.(ObsNames{vv}).uvals,[N_sD,1]);
                        else
                            m=reshape(m.*exp(MEvals.(ObsNames{vv}).uvals),[N_sD,1]);
                        end
                    else
                        m=repmat(m,N_u,1);
                    end
                end
                if strcmp(ME.distribution,'normal') || strcmp(ME.distribution,'t')
                    sigma=MEvals.(ObsNames{vv}).sigma(jj);
                    if strcmp(ME.type,'additive')
                        r=(y-m)/sigma;
                        logJacobian=0;
                    else % 'log'
                        mpos=m;
                        mpos(m<=0)=NaN; % multiplicative error cannot generate a positive observation from a non-positive model value
                        r=(log(y)-log(mpos))/sigma;
                        logJacobian=log(y);
                    end
                    if strcmp(ME.distribution,'normal')
                        logEv=-0.5*r.^2-log(sqrt(2*pi)*sigma)-logJacobian;
                    else % 't'
                        nu=MEvals.(ObsNames{vv}).dof(jj);
                        logEv=gammaln((nu+1)/2)-gammaln(nu/2)-0.5*log(nu*pi)-log(sigma)-((nu+1)/2)*log(1+r.^2/nu)-logJacobian;
                    end
                    if strcmp(ME.type,'log')
                        logEv(isnan(logEv) & ~isnan(y) & isnan(mpos))=-Inf;
                    end
                elseif strcmp(ME.distribution,'exact')
                    logEv=zeros(N_sD,ncol,'gpuArray');
                    logEv(abs(y-m)>exacttolerance*max(1,abs(y)))=-Inf;
                elseif strcmp(ME.distribution,'misclassified')
                    K=MEvals.(ObsNames{vv}).K;
                    vals=MEvals.(ObsNames{vv}).values; % [K,1]
                    [~,mcat]=min(abs(m-vals'),[],2); % [N_sD,1]: the value of the model at each latent state, as an index into vals
                    [~,kobs]=min(abs(y'-vals'),[],2); % [ncol,1]: the observed value as an index into vals (unobserved get an arbitrary index, overwritten below)
                    if strcmp(ME.misclassification,'frequency') && strcmp(ME.frequencyshares,'model')
                        % the shares of the values in the model at this age (the population column, which has no observations)
                        q=sum(D(:,1).*(mcat==(1:1:K)),1)'; % [K,1]
                        p=MEvals.(ObsNames{vv}).misclassprob(jj);
                        E=(1-p)*eye(K,'gpuArray')+p*q*ones(1,K,'gpuArray');
                    else
                        E=MEvals.(ObsNames{vv}).E(:,:,jj);
                    end
                    logEv=log(E(kobs'+K*(mcat-1))); % [N_sD,ncol]: log E(observed value, model value)
                elseif strcmp(ME.distribution,'gridlottery')
                    vals=unique(m); % sorted distinct model values at this age
                    K=numel(vals);
                    if K==1
                        logEv=zeros(N_sD,ncol,'gpuArray');
                        nclamped=nclamped+sum(y(obsd)~=vals);
                    else
                        idx=interp1(vals,gpuArray((1:1:K)'),y,'linear'); % fractional position of y among the values (NaN outside)
                        nclamped=nclamped+sum(obsd & (y<vals(1) | y>vals(K)));
                        idx(obsd & y<vals(1))=1;
                        idx(obsd & y>vals(K))=K;
                        idx(~obsd)=1;
                        klow=min(floor(idx),K-1);
                        wup=idx-klow;
                        Ev=(m==reshape(vals(klow),[1,ncol])).*(1-wup)+(m==reshape(vals(klow+1),[1,ncol])).*wup;
                        logEv=log(Ev);
                    end
                end
                logEv(:,~obsd)=0;
                logE=logE+logEv;
            end
            % Normalise (in logs, relative to the largest emission on the support of each individual's distribution, to avoid underflow)
            Dind=D(:,2:end);
            logEsupport=logE;
            logEsupport(Dind<=0)=-Inf;
            c=max(logEsupport,[],1); % [1,ncol]
            cfinite=c;
            cfinite(~isfinite(c))=0;
            Joint=Dind.*exp(logE-cfinite);
            Joint(Dind<=0)=0; % so that exp(-Inf+Inf) never enters
            Lnorm=sum(Joint,1);
            templogL=log(Lnorm)+cfinite;
            templogL(c==-Inf)=-Inf; % no grid state with positive probability can generate the observations
            LogLij(batchinds(colid),jj)=gather(templogL');
            zz=(Lnorm==0 | ~isfinite(templogL));
            Joint(:,zz)=Dind(:,zz); % these individuals have zero likelihood; keep their prior so that nothing becomes NaN
            Lnorm(zz)=1;
            D(:,2:end)=Joint./Lnorm;
        end
        % Individuals whose last age is jj leave
        if ncol>0
            leave=(jlast_b(colid)==jj);
            if any(leave)
                D(:,[false;leave])=[];
                colid(leave)=[];
            end
        end
        if jj==N_j
            break
        end
        if isempty(colid) && ~any(j0_b>jj) && bb>1
            break % nobody left in this batch (the first batch keeps going, to fill in PopDist)
        end
        % Move forward to age jj+1
        ncolsD=size(D,2);
        ncols=ncolsD*N_u; % the model transition does not depend on the AR(1) measurement error components, so each u is treated as another column
        D=reshape(D,[N_s,ncols]);
        D=Gammatranspose_J{jj}*D; % [N_a*N_z,ncols]: aprime (and z stays where it is)
        D=reshape(permute(reshape(D,[N_a,N_zint,ncols]),[1,3,2]),[N_a*ncols,N_zint])*pi_z_J(:,:,jj); % z to zprime
        D=reshape(permute(reshape(D,[N_a,ncols,N_zint]),[1,3,2]),[N_a*N_zint,1,ncols]);
        D=reshape(D.*reshape(pi_e_J(:,jj+1),[1,N_eint]),[N_s,ncols]); % put e back in: pi_e_J(:,jj+1) is the distribution of the e realized in period jj+1
        if N_u>1 % the AR(1) measurement error components to their next values
            D=reshape(permute(reshape(D,[N_s,N_u,ncolsD]),[1,3,2]),[N_s*ncolsD,N_u])*pi_u;
            D=reshape(permute(reshape(D,[N_s,ncolsD,N_u]),[1,3,2]),[N_sD,ncolsD]);
        end
    end
end

if nclamped>0
    warning('LogLikelihood_FHorz: %i gridlottery observations were outside the range of the model values and were put on the nearest end point',nclamped)
end

%% Individual and total log-likelihood
LogLij_sum=LogLij;
if strcmp(estimoptions.initialcondition,'conditional')
    LogLij_sum(sub2ind([N,N_j],(1:1:N)',j0))=NaN; % leave out the first age
end
LogLij_sum(isnan(LogLij_sum))=0;
LogLi=sum(LogLij_sum,2);
LogL=sum(LogLi);

%% PopDist in the same shape as StationaryDist
if N_z==0 && N_e==0
    PopDist=reshape(PopDist,[n_a,N_j]);
elseif N_e==0
    PopDist=reshape(PopDist,[n_a,n_z,N_j]);
elseif N_z==0
    PopDist=reshape(PopDist,[n_a,simoptions.n_e,N_j]);
else
    PopDist=reshape(PopDist,[n_a,n_z,simoptions.n_e,N_j]);
end

end
