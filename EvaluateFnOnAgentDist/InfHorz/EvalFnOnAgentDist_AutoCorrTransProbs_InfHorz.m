function CorrTransProbs=EvalFnOnAgentDist_AutoCorrTransProbs_InfHorz(StationaryDist, Policy, FnsToEvaluate, Parameters, FnsToEvaluateParamNames, n_d, n_a, n_z, d_grid, a_grid, z_grid, pi_z, simoptions)
% Returns stats on (auto) correlation and transition probabilities
% You must input the names for the FnsToEvaluate that you want the transition probabilities for (by default it won't do any)
% Done as simoptions.transprobs
%
% simoptions optional inputs
%   simoptions.timehorizons=[2,5]: also the K-period auto-covariance/-correlation (and transition probabilities, if
%                                   requested), reported under CorrTransProbs.(fnname).tperiodsK (the 1-period is always computed)
%   simoptions.transprobquantiles=5: transition probabilities between quantile bins instead of between unique values
%   simoptions.n_e, e_grid, pi_e: an iid e shock (kept apart from the markov z throughout)
%   simoptions.inheritanceasset=1, with simoptions.aprimeFn, a_grid, d_grid, z_grid: an inheritance asset (the last
%                                   endogenous state, a'=aprimeFn(d,z,zprime,...)); not with n_e, n_semiz or gridinterplayer
%
% Outputs:
% Mean (as it has to be calculated anyway as an intermediate step to correlation)
% StdDeviation (as it has to be calculated anyway as an intermediate step to correlation)
% AutoCovariance
% AutoCorrelation
% TransitionProbs (optional)
%
% simoptions.conditionalrestrictions (structure of functions, same form as FnsToEvaluate, returning 0/1): everything also
% conditional on each restriction, under CorrTransProbs.(restrictionname). The Mean and StdDeviation are over those that
% satisfy the restriction, and the auto-covariance at horizon k is over those that satisfy it both now and k periods later
% (the 'pairs'), as in EvalFnOnAgentDist_AutoCorrTransProbs_FHorz:
%   .RestrictedSampleMass   the mass that satisfies the restriction
%   .(fnname).Mean, .StdDeviation   over those that satisfy the restriction
%   .(fnname).AutoCovariance, .AutoCorrelation   over the pairs, centered on the pair means (the covariance/correlation of the pair population)
%   .(fnname).PairMass   the mass of the pairs (an agent counts if it satisfies the restriction now and will k periods later)
%   .(fnname).PairMean_t, .PairMean_tplusk, .PairStdDeviation_t, .PairStdDeviation_tplusk   the means/std devs of x_t and x_{t+k}
%                    in the pair population
%   and the same under .(fnname).tperiodsK for each K in simoptions.timehorizons.
% A restriction of zero mass gives a warning, NaN (and a PairMass of zero). TransitionProbs are not computed under conditional
% restrictions.
%
% simoptions.whichcombos ([numFnsToEvaluate, 1+number of conditional restrictions] of zeros/ones) selects which (fn, restriction)
% combinations are computed; see the whichcombos section below.

%%
if ~exist('simoptions','var')
    % If simoptions is not given, just use all the defaults
    simoptions.transprobs=zeros(length(fieldnames(FnsToEvaluate)),1); % which variables to calculate transition probabilities for (input as cell of FnsToEval names)
    simoptions.timehorizons=[]; % calculate the correlation and trans prob at these time horizons in addition to the one-period ones (can be a vector, e.g. [5,10] calculates the 1, 5 and 10 period correlations and transition probabilities; the 1 period is always calculated regardless)
    simoptions.transprobquantiles=[]; % e.g., =5 will calculate the transition probabilities for quintiles
    % Model solution
    simoptions.gridinterplayer=0;
    % Model setup
    simoptions.experienceasset=0;
    simoptions.experienceassetz=0;
    simoptions.experienceassete=0;
    simoptions.experienceassetze=0;
    simoptions.inheritanceasset=0;
    simoptions.n_e=0;
    simoptions.warnzerorestrictedmass=2; % =2 (default) warns when a conditional restriction has zero mass; =1 silences the per-type warnings but the PType commands still warn once at the population level; =0 silences both (the calibration/estimation commands default to 0)
    simoptions.n_semiz=0;
else
    % Check simoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(simoptions,'transprobs')
        simoptions.transprobs=zeros(length(fieldnames(FnsToEvaluate)),1); % which variables to calculate transition probabilities for (input as cell of FnsToEval names)
    end
    if ~isfield(simoptions,'timehorizons')
        simoptions.timehorizons=[]; % calculate the correlation and trans prob at these time horizons in addition to the one-period ones (can be a vector, e.g. [5,10] calculates the 1, 5 and 10 period correlations and transition probabilities; the 1 period is always calculated regardless)
    end
    if ~isfield(simoptions,'transprobquantiles')
        simoptions.transprobquantiles=[]; % e.g., =5 will calculate the transition probabilities for quintiles
    end
    % Model solution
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
    if ~isfield(simoptions,'experienceassete')
        simoptions.experienceassete=0;
    end
    if ~isfield(simoptions,'experienceassetze')
        simoptions.experienceassetze=0;
    end
    if ~isfield(simoptions,'inheritanceasset')
        simoptions.inheritanceasset=0;
    end
    if ~isfield(simoptions,'n_e')
        simoptions.n_e=0;
    end
    if ~isfield(simoptions,'warnzerorestrictedmass')
        simoptions.warnzerorestrictedmass=2; % =2 (default) warns when a conditional restriction has zero mass; =1 silences the per-type warnings but the PType commands still warn once at the population level; =0 silences both (the calibration/estimation commands default to 0)
    end
    if ~isfield(simoptions,'n_semiz')
        simoptions.n_semiz=0;
    end
end

%% Inheritance asset: refuse what is not supported, and require what the branch below reads
% (a' depends on (d,z,zprime) through simoptions.aprimeFn, as in StationaryDist_InfHorz_InheritAsset)
if simoptions.inheritanceasset==1
    if prod(simoptions.n_e)>0
        error('EvalFnOnAgentDist_AutoCorrTransProbs_InfHorz: simoptions.n_e (iid e) is not supported with simoptions.inheritanceasset')
    end
    if prod(simoptions.n_semiz)>0
        error('EvalFnOnAgentDist_AutoCorrTransProbs_InfHorz: simoptions.n_semiz (semi-exogenous states) is not supported with simoptions.inheritanceasset')
    end
    if simoptions.gridinterplayer==1
        error('EvalFnOnAgentDist_AutoCorrTransProbs_InfHorz: simoptions.gridinterplayer is not supported with simoptions.inheritanceasset')
    end
    if prod(n_z)==0
        error('EvalFnOnAgentDist_AutoCorrTransProbs_InfHorz: simoptions.inheritanceasset requires z (aprimeFn takes (d,z,zprime))')
    end
    if length(n_a)>3
        error('EvalFnOnAgentDist_AutoCorrTransProbs_InfHorz: simoptions.inheritanceasset is not implemented with length(n_a)>3')
    end
    if ~isfield(simoptions,'aprimeFn')
        error('To use an inheritance asset you must define simoptions.aprimeFn')
    end
    if ~isfield(simoptions,'a_grid')
        error('To use an inheritance asset you must define simoptions.a_grid')
    end
    if ~isfield(simoptions,'d_grid')
        error('To use an inheritance asset you must define simoptions.d_grid')
    end
    if ~isfield(simoptions,'z_grid')
        error('To use an inheritance asset you must define simoptions.z_grid')
    end
end

N_d=prod(n_d);
N_a=prod(n_a);

if N_d==0
    l_d=0;
else
    l_d=length(n_d);
end
l_a=length(n_a);

a_gridvals=CreateGridvals(n_a,a_grid,1);
N_semiz=prod(simoptions.n_semiz);
if N_semiz>0
    if N_d==0
        error('simoptions.n_semiz (semi-exogenous states) requires a decision variable (the last decision variable(s) determine the semiz transitions)')
    end
    simoptions=SemiExogShockSetup_InfHorz(n_d,d_grid,Parameters,simoptions,3);
    % output: simoptions.semiz_gridvals, simoptions.pi_semiz, simoptions.l_dsemiz
end

%% Exogenous shocks: the markov z and the iid e are kept apart throughout (as in the FHorz command)
% The functions are evaluated on the combined (z,e) grid built here (z varies first, then e), while the push below
% applies pi_z to the z index and pi_e to the e index separately. [This command used to fold e into z with
% CreateGridvals_FnsToEvaluate_InfHorz and then recover the split from quantities captured before the fold.]
N_z=prod(n_z);
N_e=prod(simoptions.n_e);
[z_gridvals, pi_z, simoptions]=ExogShockSetup_InfHorz(n_z,z_grid,pi_z,Parameters,simoptions,3,0); % also gives simoptions.e_gridvals and simoptions.pi_e
if N_e==0
    n_ze=n_z;
    ze_gridvals=z_gridvals;
else
    if N_z==0
        n_ze=simoptions.n_e;
        ze_gridvals=simoptions.e_gridvals;
    else
        n_ze=[n_z,simoptions.n_e];
        ze_gridvals=[repmat(z_gridvals,N_e,1),repelem(simoptions.e_gridvals,N_z,1)];
    end
end
if N_semiz>0
    % semiz is put in front of (z,e) (semiz varies first), the functions are evaluated on (a,semiz,z,e)
    if prod(n_ze)==0
        n_ze=simoptions.n_semiz;
        ze_gridvals=simoptions.semiz_gridvals;
    else
        ze_gridvals=[repmat(simoptions.semiz_gridvals,prod(n_ze),1),repelem(ze_gridvals,N_semiz,1)];
        n_ze=[simoptions.n_semiz,n_ze];
    end
end
N_ze=prod(n_ze);
if N_ze==0
    l_ze=0;
else
    l_ze=length(n_ze);
end
N_ze_reshape=max(N_ze,1); % so that N_a*N_ze_reshape is the number of states whether or not there are shocks
N_states=N_a*N_ze_reshape;

CorrTransProbs=struct();

%%
StationaryDist=reshape(StationaryDist,[N_states,1]);

% Make sure things are on the gpu (they should already be)
StationaryDist=gpuArray(StationaryDist);
Policy=gpuArray(Policy);

% Switch to PolicyValues, and permute
PolicyValues=PolicyInd2Val_InfHorz(Policy,n_d,n_a,n_z,d_grid,a_grid,simoptions); % PolicyInd2Val_InfHorz handles simoptions.n_e itself
if N_ze==0
    PolicyValuesPermute=permute(reshape(PolicyValues,[size(PolicyValues,1),N_a]),[2,1]); %[N_a,l_d+l_a]
else
    PolicyValuesPermute=permute(reshape(PolicyValues,[size(PolicyValues,1),N_a,N_ze]),[2,3,1]); %[N_a,N_ze,l_d+l_a]
end
l_daprime=size(PolicyValues,1);

%% Implement new way of handling FnsToEvaluate
if isstruct(FnsToEvaluate)
    FnsToEvaluate_copy=FnsToEvaluate; % keep a copy in case needed for conditional restrictions
    FnsToEvaluateStruct=1;
    clear FnsToEvaluateParamNames
    FnsToEvalNames=fieldnames(FnsToEvaluate);
    for ff=1:length(FnsToEvalNames)
        temp=getAnonymousFnInputNames(FnsToEvaluate.(FnsToEvalNames{ff}));
        if length(temp)>(l_daprime+l_a+l_ze)
            FnsToEvaluateParamNames(ff).Names={temp{l_daprime+l_a+l_ze+1:end}}; % the first inputs will always be (d,aprime,a,z,e)
        else
            FnsToEvaluateParamNames(ff).Names={};
        end
        FnsToEvaluate2{ff}=FnsToEvaluate.(FnsToEvalNames{ff});
    end
    FnsToEvaluate=FnsToEvaluate2;
else
    FnsToEvaluateStruct=0;
end

%% Conditional restrictions: evaluate each restriction on the grid (0/1)
% RestrictionValues(:,rr) is 1 on the states that satisfy restriction rr.
useCondlRest=0;
if isfield(simoptions,'conditionalrestrictions')
    useCondlRest=1;
    CondlRestnFnNames=fieldnames(simoptions.conditionalrestrictions);
    RestrictionValues=false(N_states,length(CondlRestnFnNames),'gpuArray'); % logical masks, on the gpu (where the measures are propagated)
    for rr=1:length(CondlRestnFnNames)
        CondlRestnFn=simoptions.conditionalrestrictions.(CondlRestnFnNames{rr});
        temp=getAnonymousFnInputNames(CondlRestnFn);
        if length(temp)>(l_daprime+l_a+l_ze)
            CondlRestnFnParamNames={temp{l_daprime+l_a+l_ze+1:end}}; % the first inputs will always be (d,aprime,a,z,e)
        else
            CondlRestnFnParamNames={};
        end
        CondlRestnFnParamsCell=CreateCellFromParams(Parameters,CondlRestnFnParamNames);
        RestrictionValues(:,rr)=reshape(logical(EvalFnOnAgentDist_Grid(CondlRestnFn,CondlRestnFnParamsCell,PolicyValuesPermute,l_daprime,n_a,n_ze,a_gridvals,ze_gridvals)),[N_states,1]);
        CorrTransProbs.(CondlRestnFnNames{rr}).RestrictedSampleMass=sum(StationaryDist.*RestrictionValues(:,rr));
        if CorrTransProbs.(CondlRestnFnNames{rr}).RestrictedSampleMass==0 && simoptions.warnzerorestrictedmass==2
            warning('One of the conditional restrictions evaluates to a zero mass')
            fprintf(['Specifically, the restriction called ',CondlRestnFnNames{rr},' has a restricted sample that is of zero mass \n'])
        end
    end
end

%% Convert simoptions.transprobs from names to 0-1
if iscell(simoptions.transprobs)
    temp=simoptions.transprobs;
    simoptions.transprobs=zeros(length(FnsToEvalNames),1);
    for ff=1:length(FnsToEvalNames)
        if any(strcmp(temp,FnsToEvalNames{ff}))
            simoptions.transprobs(ff)=1;
        end
    end
end

%% simoptions.whichcombos: which (fn, restriction) combinations to compute
% [numFnsToEvaluate, 1+number of conditional restrictions] of zeros/ones ([numFnsToEvaluate,1] without restrictions): page 1 is the
% unrestricted outputs (Mean, StdDeviation, the auto-covariances/-correlations at every horizon, TransitionProbs if requested), pages
% 2:end the restrictions in the fieldnames order of simoptions.conditionalrestrictions (all their outputs, every horizon). Ones are
% computed, zeros skipped: a skipped (fn, page) has no output fields at all, and a function with nothing selected on any page is not
% evaluated. RestrictedSampleMass is always filled. Default all ones. A vector of length numFnsToEvaluate with restrictions is applied
% to every page. (As EvalFnOnAgentDist_AutoCorrTransProbs_FHorz, without its start-age dimension.)
if useCondlRest==1
    nwhichpages=1+length(CondlRestnFnNames);
else
    nwhichpages=1;
end
numFnsToEvaluate=length(FnsToEvalNames);
if ~isfield(simoptions,'whichcombos')
    whichcombos=ones(numFnsToEvaluate,nwhichpages); % whichcombos here is [nFns, 1+nRestr]
else
    whichcombos=simoptions.whichcombos;
    if ~(isnumeric(whichcombos) || islogical(whichcombos)) || any(whichcombos(:)~=0 & whichcombos(:)~=1)
        error('simoptions.whichcombos must contain only zeros and ones')
    end
    if isvector(whichcombos) && numel(whichcombos)==numFnsToEvaluate
        whichcombos=repmat(whichcombos(:),[1,nwhichpages]); % one entry per function: apply to every page
    end
    if ~isequal(size(whichcombos),[numFnsToEvaluate,nwhichpages])
        error(['simoptions.whichcombos must be of size [',num2str(numFnsToEvaluate),',',num2str(nwhichpages),'] (number of FnsToEvaluate, 1+number of conditional restrictions)'])
    end
    whichcombos=double(whichcombos);
end

%% The computation: never form the transition matrix
% Cov(x_t,x_{t+k}) is the centered signed measure (dist.*(x-mean)) pushed k periods forward and then integrated against
% x. The push is the two-step of Tan (2020, Economics Letters) that the stationary distribution iteration uses: the
% policy step (Gammatranspose, a sparse N_a*N_z by N_a*N_z*N_e matrix with one nonzero per state, or two with the grid
% interpolation weights), then the shock step (times pi_z, then pi_e along a new dimension, which is kron(pi_e,.) without
% forming the kron). The policy step is a sparse gpuArray, built from the gpu policy indexes, and everything is pushed on
% the gpu: the measures of every function of a chunk of functions (the unrestricted centered measure and the three
% measures of each conditional restriction) are the columns of one matrix that goes through each step in one product;
% the transition probabilities between value bins push each origin bin's mass the same way, in blocks of 64 bins.
N_zr=max(N_z,1);
N_er=max(N_e,1);
N_semizr=max(N_semiz,1);
Policy=reshape(Policy,[size(Policy,1),N_a,N_ze_reshape]);
if simoptions.inheritanceasset==1
    % With an inheritance asset Policy holds d (and a1prime when there are other assets, the
    % inheritance asset is the last); a2prime is simoptions.aprimeFn(d2,z,zprime,...), so a' depends on
    % z' and the policy step and the shock step cannot be separated. Gammatranspose is instead the
    % whole one-period kernel from (a,z) to (a',z'): weight pi_z(z,z')*prob at the lower a2' point
    % and pi_z(z,z')*(1-prob) at the upper one, and the z step below is skipped. [The transition is
    % built as in StationaryDist_InfHorz_InheritAsset.] No e, semiz or grid interpolation layer
    % (refused at the top).
    if isscalar(n_a)
        n_a1=0;
        N_a1=1; % the step in the combined a index from one a2 point to the next
    else
        n_a1=n_a(1:end-1);
        N_a1=prod(n_a1);
    end
    n_a2=n_a(end); % the inheritance asset
    a2_grid=simoptions.a_grid(sum(n_a1)+1:end);
    l_z=length(n_z);
    % aprimeFnParamNames are the inputs after (d2,z,zprime)
    temp=getAnonymousFnInputNames(simoptions.aprimeFn);
    if length(temp)>(1+2*l_z)
        aprimeFnParamNames={temp{1+2*l_z+1:end}};
    else
        aprimeFnParamNames={};
    end
    aprimeFnParamsVec=CreateVectorFromParams(Parameters,aprimeFnParamNames);
    z_gridvals_inherit=CreateGridvals(n_z,simoptions.z_grid,1);
    whichisdforinheritasset=length(n_d); % the decision variable that determines the inheritance asset is the last one
    [a2primeIndexes,a2primeProbs]=CreateaprimePolicyInheritanceAsset(Policy,simoptions.aprimeFn,whichisdforinheritasset,n_d,n_a1,n_a2,n_z,n_z,gpuArray(simoptions.d_grid),a2_grid,gpuArray(z_gridvals_inherit),gpuArray(z_gridvals_inherit),aprimeFnParamsVec);
    % a2primeIndexes is the lower a2' point and a2primeProbs its probability, both [N_a,N_z,N_zprime]
    if l_a==1 % just the inheritance asset
        Policy_aprimelower=a2primeIndexes;
    elseif l_a==2 % one other asset, then the inheritance asset
        Policy_aprimelower=reshape(Policy(l_d+1,:,:),[N_a,N_z])+n_a(1)*(a2primeIndexes-1);
    elseif l_a==3 % two other assets, then the inheritance asset
        Policy_aprimelower=reshape(Policy(l_d+1,:,:),[N_a,N_z])+n_a(1)*(reshape(Policy(l_d+2,:,:),[N_a,N_z])-1)+n_a(1)*n_a(2)*(a2primeIndexes-1);
    end
    % the upper a2' point is one a2 step up, which in the combined a index is N_a1
    rowlower=Policy_aprimelower+N_a*shiftdim(gpuArray(0:1:N_z-1),-1); % [N_a,N_z,N_zprime], index of (a',z')
    colindex=repmat(gpuArray(reshape((1:1:N_states)',[N_a,N_z])),1,1,N_z); % [N_a,N_z,N_zprime], index of (a,z)
    problower=shiftdim(gpuArray(pi_z),-1).*a2primeProbs; % [N_a,N_z,N_zprime], pi_z(z,zprime)*prob
    probupper=shiftdim(gpuArray(pi_z),-1).*(1-a2primeProbs);
    Gammatranspose=sparse([reshape(rowlower,[],1);reshape(rowlower+N_a1,[],1)],[reshape(colindex,[],1);reshape(colindex,[],1)],[reshape(problower,[],1);reshape(probupper,[],1)],N_a*N_z,N_states); % sparse gpuArray (sparse() drops the zero probabilities)
else
if l_a==1
    Policy_aprime=shiftdim(Policy(l_d+1,:,:),1);
elseif l_a==2
    Policy_aprime=shiftdim(Policy(l_d+1,:,:)+n_a(1)*(Policy(l_d+2,:,:)-1),1);
elseif l_a==3
    Policy_aprime=shiftdim(Policy(l_d+1,:,:)+n_a(1)*(Policy(l_d+2,:,:)-1)+n_a(1)*n_a(2)*(Policy(l_d+3,:,:)-1),1);
elseif l_a==4
    Policy_aprime=shiftdim(Policy(l_d+1,:,:)+n_a(1)*(Policy(l_d+2,:,:)-1)+n_a(1)*n_a(2)*(Policy(l_d+3,:,:)-1)+n_a(1)*n_a(2)*n_a(3)*(Policy(l_d+4,:,:)-1),1);
else
    error('EvalFnOnAgentDist_AutoCorrTransProbs_InfHorz cannot handle length(n_a)>4, contact me if you need this')
end
if N_semiz>0
    % With semiz the policy step goes from (a,semiz,z,e) to (a',semiz',z), with probabilities pi_semiz(semiz,semizprime,dsemiz)
    % at the policy dsemiz (the last simoptions.l_dsemiz decision variables), and the z and e steps follow as without semiz.
    % [As StationaryDist_InfHorz_SemiExo_raw, _e_raw and _GI_raw.] 
    l_dsemiz=simoptions.l_dsemiz;
    n_dsemiz=n_d(end-l_dsemiz+1:end);
    Policy_dsemiz=reshape(Policy(l_d-l_dsemiz+1,:,:),[N_states,1]);
    for ii=2:l_dsemiz
        Policy_dsemiz=Policy_dsemiz+prod(n_dsemiz(1:ii-1))*(reshape(Policy(l_d-l_dsemiz+ii,:,:),[N_states,1])-1);
    end
    semizind=gpuArray(repmat(repelem((1:1:N_semiz)',N_a,1),N_zr*N_er,1)); % semiz of each state (a,semiz,z,e)
    zind=gpuArray(repmat(repelem((1:1:N_zr)',N_a*N_semiz,1),N_er,1)); % z of each state (a,semiz,z,e)
    pi_semiz=gpuArray(simoptions.pi_semiz);
    semiztransitions=pi_semiz(semizind+N_semiz*gpuArray(0:1:N_semiz-1)+N_semiz*N_semiz*(Policy_dsemiz-1)); % [N_states,N_semiz], pi_semiz(semiz,semizprime,dsemiz) at the policy dsemiz
    Policy_aprimesemizz=reshape(Policy_aprime,[N_states,1])+N_a*gpuArray(0:1:N_semiz-1)+N_a*N_semiz*(zind-1); % [N_states,N_semiz], index of (a',semiz',z)
    if simoptions.gridinterplayer==0
        Gammatranspose=sparse(reshape(Policy_aprimesemizz,[],1),gpuArray(repmat((1:1:N_states)',N_semiz,1)),reshape(semiztransitions,[],1),N_a*N_semiz*N_zr,N_states); % sparse gpuArray (sparse() drops the zero probabilities)
    elseif simoptions.gridinterplayer==1
        % two a' points per state: the lower grid point and the one above it, with the second-layer weights, each with every semiz'
        L2index=Policy(end-1,:,:); % L2 index (end-1 because end is L2flag)
        L2flag=Policy(end,:,:);
        L2index(L2flag==1)=1;                        % force all weight to lower grid point
        L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
        probupper=reshape((L2index-1)/(simoptions.ngridinterp+1),[],1); % [N_states,1]: probability of the upper grid point
        Gammatranspose=sparse([reshape(Policy_aprimesemizz,[],1);reshape(Policy_aprimesemizz,[],1)+1],gpuArray(repmat((1:1:N_states)',2*N_semiz,1)),[reshape((1-probupper).*semiztransitions,[],1);reshape(probupper.*semiztransitions,[],1)],N_a*N_semiz*N_zr,N_states); % sparse gpuArray
    end
else
% Policy_aprime is [N_a,N_ze_reshape]; add the markov-z index of each (z,e) column (z varies first) to get the index into (a',z)
zindex=N_a*repmat(gpuArray(0:1:N_zr-1),1,N_er);
Policy_aprimez=Policy_aprime+zindex; % [N_a,N_ze_reshape], on the gpu
if simoptions.gridinterplayer==0
    Gammatranspose=sparse(reshape(Policy_aprimez,[],1),gpuArray((1:1:N_states)'),ones(N_states,1,'gpuArray'),N_a*N_zr,N_states); % sparse gpuArray
elseif simoptions.gridinterplayer==1
    % two a' points per state: the lower grid point and the one above it, with the second-layer weights
    L2index=Policy(end-1,:,:); % L2 index (end-1 because end is L2flag)
    L2flag=Policy(end,:,:);
    L2index(L2flag==1)=1;                        % force all weight to lower grid point
    L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
    probupper=reshape((L2index-1)/(simoptions.ngridinterp+1),[],1); % [N_states,1]: probability of the upper grid point
    Gammatranspose=sparse([reshape(Policy_aprimez,[],1);reshape(Policy_aprimez,[],1)+1],gpuArray(repmat((1:1:N_states)',2,1)),[1-probupper;probupper],N_a*N_zr,N_states); % sparse gpuArray
end
end
end % simoptions.inheritanceasset
if N_z>0
    pi_z_gpu=gpuArray(pi_z);
end
if N_e>0
    pi_e_gpu=gpuArray(reshape(simoptions.pi_e,[1,N_er]));
end
if ~isempty(simoptions.timehorizons)
    maxhorizon=max([1,simoptions.timehorizons(:)']);
else
    maxhorizon=1;
end
reported=false(1,maxhorizon); % the horizons that are reported: 1 and simoptions.timehorizons
reported(1)=true;
for kk=2:maxhorizon
    if any(simoptions.timehorizons==kk)
        reported(kk)=true;
    end
end
if useCondlRest==1
    nRestr=length(CondlRestnFnNames);
else
    nRestr=0;
end

%% The outputs, for every function (NaN where not computed; PairMass zero)
meanV=nan(numFnsToEvaluate,1,'gpuArray');
stddevV=nan(numFnsToEvaluate,1,'gpuArray');
Covar=nan(numFnsToEvaluate,maxhorizon,'gpuArray');
Corr=nan(numFnsToEvaluate,maxhorizon,'gpuArray');
if nRestr>0
    MeanR=nan(numFnsToEvaluate,nRestr,'gpuArray');
    StdDevR=nan(numFnsToEvaluate,nRestr,'gpuArray');
    PairMass=zeros(numFnsToEvaluate,nRestr,maxhorizon,'gpuArray');
    PairMean_t=nan(numFnsToEvaluate,nRestr,maxhorizon,'gpuArray');
    PairMean_tplusk=nan(numFnsToEvaluate,nRestr,maxhorizon,'gpuArray');
    PairStdDev_t=nan(numFnsToEvaluate,nRestr,maxhorizon,'gpuArray');
    PairStdDev_tplusk=nan(numFnsToEvaluate,nRestr,maxhorizon,'gpuArray');
    AutoCovR=nan(numFnsToEvaluate,nRestr,maxhorizon,'gpuArray');
    AutoCorrR=nan(numFnsToEvaluate,nRestr,maxhorizon,'gpuArray');
end
P_v_cell=cell(numFnsToEvaluate,1); % the transition probabilities (n_fvals x n_fvals x maxhorizon) of the functions that request them

%% The computation, in chunks of functions
% A function that no (fn, page) combination of simoptions.whichcombos selects is not evaluated at all. The measures of a function
% are one unrestricted column and three per restriction; the chunk of functions pushed together is sized so that these take at
% most about 1 GB of gpu memory (one chunk in all but huge models).
fnwanted=find(reshape(any(whichcombos,2),[1,numFnsToEvaluate])); % the functions with some combination wanted, as a row
colsperfn=1+3*nRestr;
maxfnchunk=max(1,floor(1e9/(8*N_states*colsperfn)));
for fc=1:maxfnchunk:length(fnwanted)
    ffs=fnwanted(fc:min(fc+maxfnchunk-1,length(fnwanted))); % the functions of this chunk, as indexes into FnsToEvalNames
    nf=length(ffs);
    % The values of the chunk's functions on the grid
    Values_chunk=zeros(N_states,nf,'gpuArray');
    for fi=1:nf
        ff=ffs(fi);
        FnToEvaluateParamsCell=CreateCellFromParams(Parameters,FnsToEvaluateParamNames(ff).Names);
        Values=EvalFnOnAgentDist_Grid(FnsToEvaluate{ff}, FnToEvaluateParamsCell,PolicyValuesPermute,l_daprime,n_a,n_ze,a_gridvals,ze_gridvals);
        Values_chunk(:,fi)=reshape(Values,[N_states,1]);
    end
    % The measures to push, as the columns of one matrix, built for every function of the chunk at once: column colU(fi) is
    % the centered measure dist.*Xc of function fi (when its unrestricted outputs are wanted), columns colR(fi,rr),+1,+2 are
    % the restricted mass m, m.*Xc and m.*Xc.^2 of restriction rr (when wanted and of positive mass; Xc centered on the
    % restricted mean). The means and standard deviations are one reduction over the chunk's columns each.
    meanV_chunk=sum(StationaryDist.*Values_chunk,1); % 1 x nf
    Xc_chunk=Values_chunk-meanV_chunk; % N_states x nf, centered on the unrestricted means
    stddevV_chunk=sqrt(sum(StationaryDist.*Xc_chunk.^2,1)); % 1 x nf
    wantU=(whichcombos(ffs,1)==1); % nf x 1: the functions whose unrestricted outputs are wanted
    meanV(ffs(wantU))=reshape(meanV_chunk(wantU),[],1);
    stddevV(ffs(wantU))=reshape(stddevV_chunk(wantU),[],1);
    cols=zeros(N_states,nf*colsperfn,'gpuArray');
    ncols=0;
    colU=zeros(nf,1);
    colR=zeros(nf,nRestr);
    if any(wantU)
        nU=sum(wantU);
        cols(:,1:nU)=StationaryDist.*Xc_chunk(:,wantU); % the signed measures, one column per wanted function
        colU(wantU)=1:nU;
        ncols=nU;
    end
    % Conditional restrictions: the Mean/StdDeviation over those satisfying the restriction, and the measures of the pairs
    % that satisfy it now and k periods later. [E_pair[(x_t-c)(x_{t+k}-mu_y)] is the pair covariance for ANY constant c,
    % since E_pair[x_{t+k}-mu_y]=0, so centering x_t on the restricted mean rather than on the (not yet known) pair mean
    % is exact.]
    XcR_chunk=cell(nRestr,1); % the values centered on each restriction's mean, N_states x nf (only when the restriction has mass)
    for rr=1:nRestr
        wantR=(whichcombos(ffs,1+rr)==1); % nf x 1: the functions for which this restriction is wanted
        if ~any(wantR)
            continue
        end
        mr=StationaryDist.*RestrictionValues(:,rr); % restricted mass (not normalized)
        massr=sum(mr);
        if massr>0
            MeanR_chunk=sum(mr.*Values_chunk,1)/massr; % 1 x nf
            XcR_chunk{rr}=Values_chunk-MeanR_chunk;
            StdDevR_chunk=sqrt(sum(mr.*XcR_chunk{rr}.^2,1)/massr);
            MeanR(ffs(wantR),rr)=reshape(MeanR_chunk(wantR),[],1);
            StdDevR(ffs(wantR),rr)=reshape(StdDevR_chunk(wantR),[],1);
            nR=sum(wantR);
            cols(:,ncols+1:3:ncols+3*nR-2)=mr.*ones(1,nR,'gpuArray');
            cols(:,ncols+2:3:ncols+3*nR-1)=mr.*XcR_chunk{rr}(:,wantR);
            cols(:,ncols+3:3:ncols+3*nR)=mr.*XcR_chunk{rr}(:,wantR).^2;
            colR(wantR,rr)=ncols+1:3:ncols+3*nR-2;
            ncols=ncols+3*nR;
        end
    end
    propagated=cols(:,1:ncols); % the measures, pushed k periods forward below
    for kk=1:maxhorizon
        if ncols>0
            % Tan step: one period forward, all the measures as columns
            temp=Gammatranspose*propagated; % policy step: now over (a',z) [with an inheritance asset, the whole step: now over (a',z')]
            if N_z>0 && simoptions.inheritanceasset==0
                temp=reshape(pagemtimes(reshape(temp,[N_a*N_semizr,N_zr,ncols]),pi_z_gpu),[N_a*N_semizr*N_zr,ncols]); % z step, every column at once
            end
            if N_e>0
                temp=reshape(reshape(temp,[N_a*N_semizr*N_zr,1,ncols]).*pi_e_gpu,[N_states,ncols]); % e step: e is the slowest index of the states (the layout of kron(pi_e,.))
            end
            propagated=temp;
        end
        if ~reported(kk)
            continue % a horizon that is not reported
        end
        % Read-outs at this horizon, every function at once (one reduction per statistic)
        if any(wantU)
            % Correlation(x,y)=Cov(x,y)/(stddev(x)*stddev(y)), with Cov(x_t,x_{t+k}) from the centered measure pushed k periods
            CovU=sum(propagated(:,colU(wantU)).*Xc_chunk(:,wantU),1); % 1 x nU
            Covar(ffs(wantU),kk)=reshape(CovU,[],1);
            Corr(ffs(wantU),kk)=reshape(CovU./(stddevV_chunk(wantU).*stddevV_chunk(wantU)),[],1);
        end
        for rr=1:nRestr
            fis=find(colR(:,rr)>0); % the chunk's functions with pair measures for this restriction
            if isempty(fis)
                continue
            end
            c1=colR(fis,rr)';
            P1=propagated(:,c1).*RestrictionValues(:,rr); % the pairs: those who satisfy the restriction k periods later too (mass)
            P2=propagated(:,c1+1).*RestrictionValues(:,rr); % mass.*Xc
            P3=propagated(:,c1+2).*RestrictionValues(:,rr); % mass.*Xc.^2
            Vf=Values_chunk(:,fis);
            pm=sum(P1,1); % 1 x numel(fis): the pair masses
            PairMass(ffs(fis),rr,kk)=reshape(pm,[],1);
            d1=sum(P2,1)./pm; % pair mean of x_t, minus MeanR
            muy=sum(P1.*Vf,1)./pm; % pair mean of x_{t+k}
            varx=sum(P3,1)./pm-d1.^2;
            vary=sum(P1.*(Vf-muy).^2,1)./pm;
            covxy=sum(P2.*(Vf-muy),1)./pm;
            sdx=sqrt(max(varx,0));
            sdy=sqrt(vary);
            haspm=gather(pm>0); % the outputs of a pair population of zero mass stay NaN (PairMass zero)
            PairMean_t(ffs(fis(haspm)),rr,kk)=MeanR(ffs(fis(haspm)),rr)+reshape(d1(haspm),[],1);
            PairMean_tplusk(ffs(fis(haspm)),rr,kk)=reshape(muy(haspm),[],1);
            PairStdDev_t(ffs(fis(haspm)),rr,kk)=reshape(sdx(haspm),[],1);
            PairStdDev_tplusk(ffs(fis(haspm)),rr,kk)=reshape(sdy(haspm),[],1);
            AutoCovR(ffs(fis(haspm)),rr,kk)=reshape(covxy(haspm),[],1);
            hasdenom=haspm & gather(sdx.*sdy>1e-15);
            AutoCorrR(ffs(fis(hasdenom)),rr,kk)=reshape(covxy(hasdenom)./(sdx(hasdenom).*sdy(hasdenom)),[],1);
        end
    end

    %% Transition probabilities between value bins (horizon 1 and simoptions.timehorizons): each origin bin's mass is
    % pushed forward (origin bins as columns, in blocks of 64, on the gpu) and binned by the function's value; row b is the
    % destination distribution of origin bin b, so rows sum to one (NaN where the origin bin has no mass)
    for fi=1:nf
        ff=ffs(fi);
        if simoptions.transprobs(ff)==1 && whichcombos(ff,1)==1
            Values=Values_chunk(:,fi);
            if isempty(simoptions.transprobquantiles)
                [~,~,indexes]=unique(gather(Values));
                n_fvals=max(indexes); % number of unique values of the FnsToEvaluate{ff}
            else
                % Convert from values into quantile indexes
                [SortedValues,sortindex]=sort(Values);
                SortedDist=StationaryDist(sortindex);
                CumSortedDist=cumsum(SortedDist);
                quantilecutoffs=nan(simoptions.transprobquantiles-1,1,'gpuArray');
                for qq=1:simoptions.transprobquantiles-1
                    [~,qqind]=max(CumSortedDist>qq*1/simoptions.transprobquantiles);
                    quantilecutoffs(qq)=SortedValues(qqind);
                end
                quantilesindicator=zeros(size(Values),'gpuArray');
                quantilesindicator(Values<=quantilecutoffs(1))=1;
                for qq=2:simoptions.transprobquantiles-1
                    quantilesindicator(logical((Values>quantilecutoffs(qq-1)).*(Values<=quantilecutoffs(qq))))=qq;
                end
                quantilesindicator(Values>quantilecutoffs(end))=simoptions.transprobquantiles;
                indexes=gather(quantilesindicator);
                n_fvals=simoptions.transprobquantiles;
            end
            dist_cpu=gather(StationaryDist);
            massPerBin=accumarray(indexes,dist_cpu,[n_fvals,1]);
            S_dest=sparse(gpuArray((1:1:N_states)'),gpuArray(indexes),ones(N_states,1,'gpuArray'),N_states,n_fvals); % destination bin indicator (the same bins at every horizon), sparse gpuArray
            P_v=zeros(n_fvals,n_fvals,maxhorizon); % the third index is the horizon (only 1 and simoptions.timehorizons are filled)
            for b1=1:64:n_fvals
                b2=min(b1+63,n_fvals);
                inblock=find(indexes>=b1 & indexes<=b2);
                temp=zeros(N_states,b2-b1+1,'gpuArray'); % the origin bins' masses, one column each
                temp(gpuArray(inblock+N_states*(indexes(inblock)-b1)))=gpuArray(dist_cpu(inblock));
                for kk=1:maxhorizon
                    temp=Gammatranspose*temp; % [with an inheritance asset, the whole step to (a',z')]
                    if N_z>0 && simoptions.inheritanceasset==0
                        temp=reshape(pagemtimes(reshape(temp,[N_a*N_semizr,N_zr,b2-b1+1]),pi_z_gpu),[N_a*N_semizr*N_zr,b2-b1+1]);
                    end
                    if N_e>0
                        temp=reshape(reshape(temp,[N_a*N_semizr*N_zr,1,b2-b1+1]).*pi_e_gpu,[N_states,b2-b1+1]);
                    end
                    if reported(kk)
                        P_v(b1:b2,:,kk)=gather((S_dest'*temp)')./massPerBin(b1:b2);
                    end
                end
            end
            P_v_cell{ff}=P_v;
        end
    end
end

%% Report, function by function in the order of FnsToEvaluate
for ff=1:numFnsToEvaluate
    fn=FnsToEvalNames{ff};
    if ~any(whichcombos(ff,:)) % no combination of this function is wanted
        continue
    end
    if whichcombos(ff,1)==1
        CorrTransProbs.(fn).Mean=meanV(ff);
        CorrTransProbs.(fn).StdDeviation=stddevV(ff);
        CorrTransProbs.(fn).AutoCovariance=Covar(ff,1);
        CorrTransProbs.(fn).AutoCorrelation=Corr(ff,1);
        for kk=2:maxhorizon
            if reported(kk)
                CorrTransProbs.(fn).(['tperiods',num2str(kk)]).AutoCovariance=Covar(ff,kk);
                CorrTransProbs.(fn).(['tperiods',num2str(kk)]).AutoCorrelation=Corr(ff,kk);
            end
        end
    end
    for rr=1:nRestr
        if whichcombos(ff,1+rr)==0 % this restriction is not wanted for this function
            continue
        end
        rname=CondlRestnFnNames{rr};
        CorrTransProbs.(rname).(fn).Mean=MeanR(ff,rr);
        CorrTransProbs.(rname).(fn).StdDeviation=StdDevR(ff,rr);
        CorrTransProbs.(rname).(fn).AutoCovariance=AutoCovR(ff,rr,1);
        CorrTransProbs.(rname).(fn).AutoCorrelation=AutoCorrR(ff,rr,1);
        CorrTransProbs.(rname).(fn).PairMass=PairMass(ff,rr,1);
        CorrTransProbs.(rname).(fn).PairMean_t=PairMean_t(ff,rr,1);
        CorrTransProbs.(rname).(fn).PairMean_tplusk=PairMean_tplusk(ff,rr,1);
        CorrTransProbs.(rname).(fn).PairStdDeviation_t=PairStdDev_t(ff,rr,1);
        CorrTransProbs.(rname).(fn).PairStdDeviation_tplusk=PairStdDev_tplusk(ff,rr,1);
        for kk=2:maxhorizon
            if reported(kk)
                CorrTransProbs.(rname).(fn).(['tperiods',num2str(kk)]).AutoCovariance=AutoCovR(ff,rr,kk);
                CorrTransProbs.(rname).(fn).(['tperiods',num2str(kk)]).AutoCorrelation=AutoCorrR(ff,rr,kk);
                CorrTransProbs.(rname).(fn).(['tperiods',num2str(kk)]).PairMass=PairMass(ff,rr,kk);
                CorrTransProbs.(rname).(fn).(['tperiods',num2str(kk)]).PairMean_t=PairMean_t(ff,rr,kk);
                CorrTransProbs.(rname).(fn).(['tperiods',num2str(kk)]).PairMean_tplusk=PairMean_tplusk(ff,rr,kk);
                CorrTransProbs.(rname).(fn).(['tperiods',num2str(kk)]).PairStdDeviation_t=PairStdDev_t(ff,rr,kk);
                CorrTransProbs.(rname).(fn).(['tperiods',num2str(kk)]).PairStdDeviation_tplusk=PairStdDev_tplusk(ff,rr,kk);
            end
        end
    end
    if simoptions.transprobs(ff)==1 && whichcombos(ff,1)==1
        CorrTransProbs.(fn).TransitionProbs=P_v_cell{ff}(:,:,1);
        for kk=2:maxhorizon
            if reported(kk)
                CorrTransProbs.(fn).(['tperiods',num2str(kk)]).TransitionProbs=P_v_cell{ff}(:,:,kk);
            end
        end
    end
end

end
