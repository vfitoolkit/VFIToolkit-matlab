function AgentDistPath=AgentDistOnTransPath_Case1_FHorz(AgentDist_initial, jequaloneDist, PricePath, ParamPath, PolicyPath, AgeWeightsParamNames,n_d,n_a,n_z,N_j,pi_z, T,Parameters, transpathoptions, simoptions)
% Note: PricePath also gives the age weights, when they are a price (N_j-by-T PricePath)
% jequalOneDist can be a jequalOneDistPath

%% Check which transpathoptions have been used, set all others to defaults
if exist('transpathoptions','var')==0
    disp('No transpathoptions given, using defaults')
    %If transpathoptions is not given, just use all the defaults
    transpathoptions.verbose=0;
else
    %Check transpathoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(transpathoptions,'verbose')
        transpathoptions.verbose=0;
    end
end

%% Check which simoptions have been used, set all others to defaults
if exist('simoptions','var')==0
    simoptions.verbose=0;
    simoptions.fastOLG=1; % parallel over j, faster but uses more memory
    simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
    simoptions.gridinterplayer=0;
    % Model setup
    simoptions.experienceasset=0;
    simoptions.experienceassetz=0;
    % Exogenous shocks
    simoptions.n_e=0;
    simoptions.n_semiz=0;
else
    % Check simoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(simoptions,'verbose')
        simoptions.verbose=0;
    end
    if ~isfield(simoptions,'gpusparse')
        simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
    end
    if ~isfield(simoptions,'fastOLG')
        if isfield(transpathoptions,'fastOLG')
            % transpathoptions.fastOLG=2 is about the value fn sweeps of TransitionPath_Case1_FHorz (fastOLG for
            % the local search sweeps, slowOLG for the full ones); for the agent distribution it means fastOLG
            simoptions.fastOLG=min(transpathoptions.fastOLG,1);
        else
            simoptions.fastOLG=1; % parallel over j, faster but uses more memory
        end
    end
    if ~isfield(simoptions,'gridinterplayer')
        simoptions.gridinterplayer=0;
    elseif simoptions.gridinterplayer==1
        if ~isfield(simoptions,'ngridinterp')
            error('You have simoptions.gridinterplayer, so must also set simoptions.ngridinterp')
        end
    end
    % Model setup
    if ~isfield(simoptions,'experienceasset')
        simoptions.experienceasset=0;
    end
    if ~isfield(simoptions,'experienceassetz')
        simoptions.experienceassetz=0;
    end
    % Exogenous shocks
    if ~isfield(simoptions,'n_e')
        simoptions.n_e=0;
    end
    if ~isfield(simoptions,'n_semiz')
        simoptions.n_semiz=0;
    end
end

% ExogShockSetup_FHorz_TPath reads transpathoptions.fastOLG (to shape pi_z_J_sim etc.); for the agent distribution this is the
% same switch as simoptions.fastOLG (which was set from transpathoptions.fastOLG above when that was given)
transpathoptions.fastOLG=simoptions.fastOLG;

%% Combinations that are not implemented on a transition path
% These must error rather than fall through: the dispatches below key off
% simoptions.experienceasset/experienceassetz and simoptions.n_semiz only, so anything
% else silently reaches the standard-endogenous-state code and returns the wrong dist.
if ~isfield(simoptions,'riskyasset')
    simoptions.riskyasset=0;
elseif simoptions.riskyasset>=1
    error('simoptions.riskyasset is not yet implemented on a transition path (email me if you want this)')
end
if ~isfield(simoptions,'residualasset')
    simoptions.residualasset=0;
elseif simoptions.residualasset>=1
    error('simoptions.residualasset is not yet implemented on a transition path (email me if you want this)')
end
if prod(simoptions.n_semiz)>0 && (simoptions.experienceasset>=1 || simoptions.experienceassetz>=1)
    error('experienceasset (or experienceassetz) together with a semi-exogenous state is not yet implemented on a transition path (email me if you want this)')
end

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);
n_e=simoptions.n_e;
N_e=prod(n_e);

if N_z==0
    if N_e==0
        N_ze=0;
    else
        N_ze=N_e;
    end
else
    if N_e==0
        N_ze=N_z;
    else
        N_ze=N_z*N_e;
    end
end

%% Internally PricePath is matrix of size T-by-'number of prices'.
% ParamPath is matrix of size T-by-'number of parameters that change over the transition path'.
[PricePath,ParamPath,PricePathNames,ParamPathNames,PricePathSizeVec,ParamPathSizeVec]=PricePathParamPath_FHorz_StructToMatrix(PricePath,ParamPath,N_j,T);

%%
% Make sure all the relevant inputs are GPU arrays (not standard arrays)
AgentDist_initial=gpuArray(AgentDist_initial);

%%
if transpathoptions.verbose==1
    transpathoptions
end


%% Get the age weights, check if they depend on path, and make sure they are the right shape
% It is assumed there is only one Age Weight Parameter (name))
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
% Check PricePath too: the age weights can be a price (TransitionPath_Case1_FHorz solves for them along with the
% other prices). Here the path is given, so they are used exactly as if they were on the ParamPath.
temp=strcmp(PricePathNames,AgeWeightsParamNames{1});
if any(temp)
    transpathoptions.ageweightstrivial=0; % AgeWeights vary over the transition
    [~,kk]=max(temp); % Get index for the AgeWeightsParamNames{1} in PricePathNames
    % Create AgeWeights_T
    AgeWeights_T=PricePath(:,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk))'; % N_j-by-T
end
AgeWeights_path1=AgeWeights_T(:,1); % period 1 of the age weights, kept for the check against the initial agent distribution (AgeWeights_T is reshaped below)


%% Set up exogenous shock processes
[~, pi_z_J, pi_z_J_sim, ~, pi_e_J, pi_e_J_sim, ~, transpathoptions, simoptions]=ExogShockSetup_FHorz_TPath(n_z,[],pi_z,N_a,N_j,T,Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,transpathoptions,simoptions,2);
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

%% Semi-exogenous states get their own subfunction
% Note: called before the (non-semiz) reshapes of AgentDist_initial/jequaloneDist/PolicyPath (those do not know about the semiz dimension; the subfunction does its own reshaping)
if prod(simoptions.n_semiz)>0
    AgentDistPath=AgentDistOnTransPath_FHorz_SemiExo(AgentDist_initial, jequaloneDist, PolicyPath, AgeWeights, AgeWeights_T, n_d, n_a, n_z, n_e, N_j, pi_z_J, pi_z_J_sim, pi_e_J, pi_e_J_sim, T, Parameters, PricePathNames, ParamPath, ParamPathNames, ParamPathSizeVec, transpathoptions, simoptions);
    return
end

%% Setup for AgentDist_initial (includes a check that if AgeWeights do not change over the transition then they should match the initial agent distribution)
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
    warning('AgentDistOnTransPath_Case1_FHorz: the age weights in period 1 of the ParamPath (%s) differ from those implicit in the initial agent distribution, by up to %g. Period 1 uses the ParamPath ones; the initial distribution is only used within each age.',AgeWeightsParamNames{1},max(abs(AgeWeights_initial(:)-AgeWeights_path1)))
end


%%
N_probs=1; % Not using N_probs
if simoptions.gridinterplayer==1
    N_probs=N_probs*2;
end
if simoptions.experienceasset>=1 || simoptions.experienceassetz>=1
    N_probs=N_probs*2;
end

l_a=length(n_a);
if N_d==0
    l_d=0;
else
    l_d=length(n_d);
end
l_aprime=l_a;
if simoptions.experienceasset>=1 || simoptions.experienceassetz>=1
    l_aprime=l_aprime-1;
end

%% Reorganize PolicyPath to get just what we need, and in the shape needed
if N_e==0
    if N_z==0
        PolicyPath=reshape(PolicyPath, [size(PolicyPath,1),N_a,N_j,T]);
    else
        PolicyPath=reshape(PolicyPath, [size(PolicyPath,1),N_a,N_z,N_j,T]);
    end
else
    if N_z==0
        PolicyPath=reshape(PolicyPath, [size(PolicyPath,1),N_a,N_e,N_j,T]);
    else
        PolicyPath=reshape(PolicyPath, [size(PolicyPath,1),N_a,N_z*N_e,N_j,T]);
    end
end

n_aprime=n_a;
if simoptions.experienceasset>=1 || simoptions.experienceassetz>=1
    if ~isfield(simoptions,'l_dexperienceasset')
        simoptions.l_dexperienceasset=1;
    end
    n_aprime=n_aprime(1:end-1);
    n_a1=n_a(1:end-1);
    n_a2=n_a(end);
    N_a1=prod(n_a1);
    n_d2=n_d(end-simoptions.l_dexperienceasset+1:end);

    a2_grid=simoptions.a_grid(sum(n_a1)+1:end);

    if ~isfield(simoptions,'aprimeFn')
        error('To use an experience asset you must define simoptions.aprimeFn')
    end

    % aprimeFnParamNames in same fashion
    l_d2=length(n_d2);
    l_a2=length(n_a2);
    temp=getAnonymousFnInputNames(simoptions.aprimeFn);
    if simoptions.experienceassetz>=1
        l_z=length(n_z);
        if length(temp)>(l_d2+l_a2+l_z)
            aprimeFnParamNames={temp{l_d2+l_a2+l_z+1:end}}; % the first inputs will always be (d2,a2,z)
        else
            aprimeFnParamNames={};
        end
        % experienceassetz: aprimeFn depends on z, so we need z_gridvals_J
        if N_z==0
            error('experienceassetz requires a markov shock z (the aprimeFn depends on z); cannot use experienceassetz without z')
        end
        if ~isfield(simoptions,'z_grid')
            error('To use experienceassetz you must provide simoptions.z_grid (needed to evaluate the aprimeFn)')
        end
        % The z grid in every period, as the aprimeFn is evaluated on it. simoptions.z_grid may vary over the path (a T
        % dimension, or an ExogShockFn that depends on a ParamPath parameter), so use the transition-path shock setup,
        % for the grid only and in the fastOLG=0 form. (The setup above was given z_grid=[], as the agent dist only
        % needs pi_z, so its zpathtrivial says nothing about the grid.)
        tempoptions=struct(); % minimal options: we only want z_gridvals_J (gridpiboth=1 skips pi_z, and no n_e field means e is skipped)
        tempoptions.fastOLG=0;
        if isfield(simoptions,'ExogShockFn')
            tempoptions.ExogShockFn=simoptions.ExogShockFn;
        end
        temptranspathoptions=transpathoptions;
        temptranspathoptions.fastOLG=0;
        [z_gridvals_J_expassetz,~,~,~,~,~,~,transpathoptions_expassetz]=ExogShockSetup_FHorz_TPath(n_z,simoptions.z_grid,[],N_a,N_j,T,Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,temptranspathoptions,tempoptions,1); % [N_z,l_z,N_j], the period-1 grid when it varies
    else
        if length(temp)>(l_d2+l_a2)
            aprimeFnParamNames={temp{l_d2+l_a2+1:end}}; % the first inputs will always be (d2,a2)
        else
            aprimeFnParamNames={};
        end
    end


    whichisdforexpasset=length(n_d)-simoptions.l_dexperienceasset+1:length(n_d);  % is just saying which is the decision variable that influences the experience asset (it is the 'last' decision variable)
end

%% PolicyPath in the forms the agent dist iteration needs, built one period at a time
% Create versions of PolicyPath which only track aprime and have j=1:N_j-1 as we don't use N_j to iterate agent dist
% (there is no N_j+1): PolicyaprimePath for slowOLG, PolicyaprimezPath with z, and for fastOLG PolicyaprimejPath,
% PolicyaprimejzPath with z; when using grid interpolation layer (or an experience asset) also PolicyProbsPath.
% Each period's slice is built from that period of PolicyPath and stored, so no operation is ever done on a whole-path
% array (a single permute of a whole-path gpuArray of 12 GB was seen to return zeros). Sizes: slowOLG [N_a*N_ze,N_j-1,T],
% or [N_a*N_ze,N_j-1,N_probs,T]; fastOLG [N_a*(N_j-1)*N_ze,T], or [N_a*(N_j-1)*N_ze,N_probs,T]; as the iterations
% below read them.
N_zecomb=max(N_z,1)*max(N_e,1);
if simoptions.fastOLG==0
    if N_probs==1
        Policyaprime_size=[N_a*N_zecomb,N_j-1,T];
    else
        Policyaprime_size=[N_a*N_zecomb,N_j-1,N_probs,T];
    end
else
    if N_probs==1
        Policyaprime_size=[N_a*(N_j-1)*N_zecomb,T];
    else
        Policyaprime_size=[N_a*(N_j-1)*N_zecomb,N_probs,T];
    end
end
if N_z==0
    if simoptions.fastOLG==0
        PolicyaprimePath=zeros(Policyaprime_size,'gpuArray');
    else
        PolicyaprimejPath=zeros(Policyaprime_size,'gpuArray');
    end
else
    if simoptions.fastOLG==0
        PolicyaprimezPath=zeros(Policyaprime_size,'gpuArray');
    else
        PolicyaprimejzPath=zeros(Policyaprime_size,'gpuArray');
    end
end
if N_probs>1
    PolicyProbsPath=zeros(Policyaprime_size,'gpuArray');
end
slicePolicy=repmat({':'},1,3+(N_z>0 || N_e>0)); % PolicyPath is [l_daprime,N_a,(N_ze,)N_j,T]

for tt=1:T
    PolicyPath_tt=PolicyPath(slicePolicy{:},tt);
    clear PolicyProbs_tt % below it is (re)created from nothing, as the whole-path PolicyProbsPath was

    if simoptions.experienceasset>=1 || simoptions.experienceassetz>=1
        % the aprimeFn parameters in this period (they can be on the price or parameter path)
        for kk=1:length(PricePathNames)
            Parameters.(PricePathNames{kk})=PricePath(tt,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
        end
        for kk=1:length(ParamPathNames)
            Parameters.(ParamPathNames{kk})=ParamPath(tt,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
        end
        aprimeFnParamsVec=CreateAgeMatrixFromParams(Parameters,aprimeFnParamNames,N_j);
        % [N_j,number of params]
        if N_e==0 && N_z==0
            [a2primeIndexes, a2primeProbs]=CreateaprimePolicyExperienceAsset_J(PolicyPath_tt,simoptions.aprimeFn, whichisdforexpasset, n_d, n_a1,n_a2, N_ze, N_j, simoptions.d_grid, a2_grid, aprimeFnParamsVec,0);
            % Note: a2primeIndexes and a2primeProbs are both [N_a,N_j]
            % Note: a2primeIndexes is always the 'lower' point (the upper points are just aprimeIndexes+1), and the a2primeProbs are the probability of this lower point (prob of upper point is just 1 minus this).
            a2primeIndexes_tt=zeros(N_a,N_j-1,'gpuArray');
            a2primeProbs_tt=zeros(N_a,N_j-1,'gpuArray');
            a2primeIndexes_tt(:,:)=a2primeIndexes(:,1:end-1);
            a2primeProbs_tt(:,:)=a2primeProbs(:,1:end-1);
            a2primeIndexes_tt=reshape(a2primeIndexes_tt,[N_a,N_j-1,1,1]);
            a2primeIndexes_tt=repmat(a2primeIndexes_tt,1,1,2,1);
            a2primeIndexes_tt(:,:,2,:)=a2primeIndexes_tt(:,:,2,:)+1; % upper index
            a2primeProbs_tt=reshape(a2primeProbs_tt,[N_a,N_j-1,1,1]);
            a2primeProbs_tt=repmat(a2primeProbs_tt,1,1,2,1);
            a2primeProbs_tt(:,:,2,:)=1-a2primeProbs_tt(:,:,2,:); % upper prob
            if simoptions.fastOLG==1
                a2primeIndexes_tt=reshape(a2primeIndexes_tt,[N_a*(N_j-1),2,1]);
                a2primeProbs_tt=reshape(a2primeProbs_tt,[N_a*(N_j-1),2,1]);
            end
        else
            if simoptions.experienceassetz>=1
                if transpathoptions_expassetz.zpathtrivial==0
                    z_gridvals_J_expassetz=transpathoptions_expassetz.z_gridvals_J_T(:,:,:,tt); % this period's z grid [N_z,l_z,N_j]
                end
                [a2primeIndexes, a2primeProbs]=CreateaprimePolicyExperienceAssetz_J(PolicyPath_tt,simoptions.aprimeFn, whichisdforexpasset, n_d, n_a1,n_a2, n_z, 0,N_z,N_e, N_j, simoptions.d_grid, a2_grid, z_gridvals_J_expassetz, aprimeFnParamsVec,0);
            else
                [a2primeIndexes, a2primeProbs]=CreateaprimePolicyExperienceAsset_J(PolicyPath_tt,simoptions.aprimeFn, whichisdforexpasset, n_d, n_a1,n_a2, N_ze, N_j, simoptions.d_grid, a2_grid, aprimeFnParamsVec,0);
            end
            % Note: a2primeIndexes and a2primeProbs are both [N_a,N_z,N_j]
            % Note: a2primeIndexes is always the 'lower' point (the upper points are just aprimeIndexes+1), and the a2primeProbs are the probability of this lower point (prob of upper point is just 1 minus this).
            a2primeIndexes_tt=zeros(N_a,N_ze,N_j-1,'gpuArray');
            a2primeProbs_tt=zeros(N_a,N_ze,N_j-1,'gpuArray');
            a2primeIndexes_tt(:,:,:)=a2primeIndexes(:,:,1:end-1);
            a2primeProbs_tt(:,:,:)=a2primeProbs(:,:,1:end-1);
            a2primeIndexes_tt=reshape(a2primeIndexes_tt,[N_a,N_ze,N_j-1,1,1]);
            a2primeIndexes_tt=repmat(a2primeIndexes_tt,1,1,1,2,1);
            a2primeIndexes_tt(:,:,:,2,:)=a2primeIndexes_tt(:,:,:,2,:)+1; % upper index
            a2primeProbs_tt=reshape(a2primeProbs_tt,[N_a,N_ze,N_j-1,1,1]);
            a2primeProbs_tt=repmat(a2primeProbs_tt,1,1,1,2,1);
            a2primeProbs_tt(:,:,:,2,:)=1-a2primeProbs_tt(:,:,:,2,:); % upper prob
            if simoptions.fastOLG==0
                a2primeIndexes_tt=reshape(a2primeIndexes_tt,[N_a*N_ze,N_j-1,2,1]);
                a2primeProbs_tt=reshape(a2primeProbs_tt,[N_a*N_ze,N_j-1,2,1]);
            elseif simoptions.fastOLG==1
                a2primeIndexes_tt=reshape(permute(a2primeIndexes_tt,[1,3,2,4,5]),[N_a*(N_j-1)*N_ze,2,1]);
                a2primeProbs_tt=reshape(permute(a2primeProbs_tt,[1,3,2,4,5]),[N_a*(N_j-1)*N_ze,2,1]);
            end
        end
    end

    if N_e==0
        if N_z==0 % no z, no e
            % Create version of PolicyPath called Policyaprime_tt, which only tracks aprime and has j=1:N_j-1 as we don't use N_j to iterate agent dist (there is no N_j+1)
            % For fastOLG we use Policyaprimej_tt, if there is z then Policyaprimejz_tt
            % When using grid interpolation layer also PolicyProbs_tt
            if isscalar(n_aprime)
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,1:N_j-1,:),[N_a,N_j-1,1]); % aprime index
            elseif length(n_aprime)==2
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,1:N_j-1,:)+n_aprime(1)*(PolicyPath_tt(l_d+2,:,1:N_j-1,:)-1),[N_a,N_j-1,1]);
            elseif length(n_aprime)==3
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,1:N_j-1,:)+n_aprime(1)*(PolicyPath_tt(l_d+2,:,1:N_j-1,:)-1)+n_aprime(1)*n_aprime(2)*(PolicyPath_tt(l_d+3,:,1:N_j-1,:)-1),[N_a,N_j-1,1]);
            elseif length(n_aprime)==4
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,1:N_j-1,:)+n_aprime(1)*(PolicyPath_tt(l_d+2,:,1:N_j-1,:)-1)+n_aprime(1)*n_aprime(2)*(PolicyPath_tt(l_d+3,:,1:N_j-1,:)-1)+n_aprime(1)*n_aprime(2)*n_aprime(3)*(PolicyPath_tt(l_d+4,:,1:N_j-1,:)-1),[N_a,N_j-1,1]);
            end
            if simoptions.fastOLG==0
                % Policyaprime_tt=Policyaprime_tt;
                if simoptions.gridinterplayer==1
                    % Grid interpolation layer: Policyaprime_tt becomes [N_a,N_j-1,2], the lower and upper grid index, with
                    % PolicyProbs_tt [N_a,N_j-1,2] their probabilities (as for fastOLG=1, but along the third dimension)
                    L2index=reshape(PolicyPath_tt(l_d+l_aprime+1,:,1:N_j-1,:),[N_a,N_j-1,1,1]);
                    % Override L2index at -Inf-neighbour cases (flag is always present under GI)
                    L2flag=reshape(PolicyPath_tt(l_d+l_aprime+2,:,1:N_j-1,:),[N_a,N_j-1,1,1]);
                    L2index(L2flag==1)=1;
                    L2index(L2flag==3)=1+simoptions.ngridinterp+1;
                    Policyaprime_tt=repmat(reshape(Policyaprime_tt,[N_a,N_j-1,1,1]),1,1,2,1); % lower grid index, and a copy that will be the upper grid index
                    Policyaprime_tt(:,:,2,:)=Policyaprime_tt(:,:,2,:)+1; % upper grid index
                    PolicyProbs_tt=zeros(N_a,N_j-1,2,1,'gpuArray');
                    PolicyProbs_tt(:,:,2,:)=(L2index-1)/(1+simoptions.ngridinterp); % probability of upper grid point
                    PolicyProbs_tt(:,:,1,:)=1-PolicyProbs_tt(:,:,2,:); % probability of lower grid point
                end
            elseif simoptions.fastOLG==1
                Policyaprime_tt=reshape(permute(reshape(Policyaprime_tt,[N_a,N_j-1,1]),[1,2,3]),[N_a*(N_j-1),1]);
                Policyaprimej_tt=Policyaprime_tt+repelem(N_a*gpuArray(0:1:(N_j-1)-1)',N_a,1);
                if simoptions.gridinterplayer==1
                    L2index=reshape(PolicyPath_tt(l_d+l_aprime+1,:,1:N_j-1,:),[1,N_a,N_j-1,1]); % PolicyPath is of size [l_d+l_aprime+1,N_a,N_j,T]
                    L2index=reshape(permute(L2index,[2,3,1,4]),[N_a*(N_j-1),1,1]);
                    % Override L2index at -Inf-neighbour cases (flag is always present under GI)
                    L2flag=reshape(PolicyPath_tt(l_d+l_aprime+2,:,1:N_j-1,:),[1,N_a,N_j-1,1]);
                    L2flag=reshape(permute(L2flag,[2,3,1,4]),[N_a*(N_j-1),1,1]);
                    L2index(L2flag==1)=1;
                    L2index(L2flag==3)=1+simoptions.ngridinterp+1;
                    Policyaprimej_tt=reshape(Policyaprimej_tt,[N_a*(N_j-1),1,1]); % reinterpret this as lower grid index
                    Policyaprimej_tt=repelem(Policyaprimej_tt,1,2,1); % create copy that will be the upper grid index
                    Policyaprimej_tt(:,2,:)=Policyaprimej_tt(:,2,:)+1; % upper grid index
                    PolicyProbs_tt(:,2,:)=L2index; % L2 index
                    PolicyProbs_tt(:,2,:)=(PolicyProbs_tt(:,2,:)-1)/(1+simoptions.ngridinterp); % probability of upper grid point
                    PolicyProbs_tt(:,1,:)=1-PolicyProbs_tt(:,2,:); % probability of lower grid point
                end
            end
            if simoptions.experienceasset>=1 || simoptions.experienceassetz>=1
                if simoptions.fastOLG==0
                    if simoptions.gridinterplayer==1
                        Policyaprime_tt=repmat(Policyaprime_tt,1,1,2,1)+repelem(N_a1*(a2primeIndexes_tt-1),1,1,2,1);
                        PolicyProbs_tt=repmat(PolicyProbs_tt,1,1,2,1).*repelem(a2primeProbs_tt,1,1,2,1);
                    else
                        Policyaprime_tt=reshape(Policyaprime_tt,[N_a,(N_j-1),1,1])+N_a1*(a2primeIndexes_tt-1);
                        PolicyProbs_tt=a2primeProbs_tt;
                    end
                elseif simoptions.fastOLG==1
                    if simoptions.gridinterplayer==1
                        Policyaprimej_tt=repmat(Policyaprimej_tt,1,2,1)+repelem(N_a1*(a2primeIndexes_tt-1),1,2,1);
                        PolicyProbs_tt=repmat(PolicyProbs_tt,1,2,1).*repelem(a2primeProbs_tt,1,2,1);
                    else
                        Policyaprimej_tt=reshape(Policyaprimej_tt,[N_a*(N_j-1),1,1])+N_a1*(a2primeIndexes_tt-1);
                        PolicyProbs_tt=a2primeProbs_tt;
                    end
                end
            end
        else % z, no e
            % Create version of PolicyPath called Policyaprime_tt, which only tracks aprime and has j=1:N_j-1 as we don't use N_j to iterate agent dist (there is no N_j+1)
            % For fastOLG we use Policyaprimej_tt, if there is z then Policyaprimejz_tt
            % When using grid interpolation layer also PolicyProbs_tt
            if isscalar(n_aprime)
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,1:N_j-1,:),[N_a*N_z,N_j-1,1]); % aprime index
            elseif length(n_aprime)==2
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,1:N_j-1,:)+n_aprime(1)*(PolicyPath_tt(l_d+2,:,:,1:N_j-1,:)-1),[N_a*N_z,N_j-1,1]);
            elseif length(n_aprime)==3
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,1:N_j-1,:)+n_aprime(1)*(PolicyPath_tt(l_d+2,:,:,1:N_j-1,:)-1)+n_aprime(1)*n_aprime(2)*(PolicyPath_tt(l_d+3,:,:,1:N_j-1,:)-1),[N_a*N_z,N_j-1,1]);
            elseif length(n_aprime)==4
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,1:N_j-1,:)+n_aprime(1)*(PolicyPath_tt(l_d+2,:,:,1:N_j-1,:)-1)+n_aprime(1)*n_aprime(2)*(PolicyPath_tt(l_d+3,:,:,1:N_j-1,:)-1)+n_aprime(1)*n_aprime(2)*n_aprime(3)*(PolicyPath_tt(l_d+4,:,:,1:N_j-1,:)-1),[N_a*N_z,N_j-1,1]);
            end
            if simoptions.fastOLG==0
                Policyaprimez_tt=Policyaprime_tt+repelem(N_a*gpuArray(0:1:N_z-1)',N_a,1);
                if simoptions.gridinterplayer==1
                    % Grid interpolation layer: Policyaprimez_tt becomes [N_a*N_z,N_j-1,2], the lower and upper grid index, with
                    % PolicyProbs_tt [N_a*N_z,N_j-1,2] their probabilities (as for fastOLG=1, but along the third dimension)
                    L2index=reshape(PolicyPath_tt(l_d+l_aprime+1,:,:,1:N_j-1,:),[N_a*N_z,N_j-1,1,1]);
                    % Override L2index at -Inf-neighbour cases (flag is always present under GI)
                    L2flag=reshape(PolicyPath_tt(l_d+l_aprime+2,:,:,1:N_j-1,:),[N_a*N_z,N_j-1,1,1]);
                    L2index(L2flag==1)=1;
                    L2index(L2flag==3)=1+simoptions.ngridinterp+1;
                    Policyaprimez_tt=repmat(reshape(Policyaprimez_tt,[N_a*N_z,N_j-1,1,1]),1,1,2,1); % lower grid index, and a copy that will be the upper grid index
                    Policyaprimez_tt(:,:,2,:)=Policyaprimez_tt(:,:,2,:)+1; % upper grid index
                    PolicyProbs_tt=zeros(N_a*N_z,N_j-1,2,1,'gpuArray');
                    PolicyProbs_tt(:,:,2,:)=(L2index-1)/(1+simoptions.ngridinterp); % probability of upper grid point
                    PolicyProbs_tt(:,:,1,:)=1-PolicyProbs_tt(:,:,2,:); % probability of lower grid point
                end
            elseif simoptions.fastOLG==1
                Policyaprime_tt=reshape(permute(reshape(Policyaprime_tt,[N_a,N_z,N_j-1,1]),[1,3,2,4]),[N_a*(N_j-1)*N_z,1]);
                Policyaprimejz_tt=Policyaprime_tt+repelem(N_a*gpuArray(0:1:(N_j-1)*N_z-1)',N_a,1);
                if simoptions.gridinterplayer==1
                    L2index=reshape(PolicyPath_tt(l_d+l_aprime+1,:,:,1:N_j-1,:),[1,N_a,N_z,N_j-1,1]); % PolicyPath is of size [l_d+l_aprime+1,N_a,N_z,N_j,T]
                    L2index=reshape(permute(L2index,[2,4,3,1,5]),[N_a*(N_j-1)*N_z,1,1]);
                    % Override L2index at -Inf-neighbour cases (flag is always present under GI)
                    L2flag=reshape(PolicyPath_tt(l_d+l_aprime+2,:,:,1:N_j-1,:),[1,N_a,N_z,N_j-1,1]);
                    L2flag=reshape(permute(L2flag,[2,4,3,1,5]),[N_a*(N_j-1)*N_z,1,1]);
                    L2index(L2flag==1)=1;
                    L2index(L2flag==3)=1+simoptions.ngridinterp+1;
                    Policyaprimejz_tt=reshape(Policyaprimejz_tt,[N_a*(N_j-1)*N_z,1,1]); % reinterpret this as lower grid index
                    Policyaprimejz_tt=repelem(Policyaprimejz_tt,1,2,1); % create copy that will be the upper grid index
                    Policyaprimejz_tt(:,2,:)=Policyaprimejz_tt(:,2,:)+1; % upper grid index
                    PolicyProbs_tt(:,2,:)=L2index; % L2 index
                    PolicyProbs_tt(:,2,:)=(PolicyProbs_tt(:,2,:)-1)/(1+simoptions.ngridinterp); % probability of upper grid point
                    PolicyProbs_tt(:,1,:)=1-PolicyProbs_tt(:,2,:); % probability of lower grid point
                end
            end
            if simoptions.experienceasset>=1 || simoptions.experienceassetz>=1
                if simoptions.fastOLG==0
                    if simoptions.gridinterplayer==1
                        Policyaprimez_tt=repmat(Policyaprimez_tt,1,1,2,1)+repelem(N_a1*(a2primeIndexes_tt-1),1,1,2,1);
                        PolicyProbs_tt=repmat(PolicyProbs_tt,1,1,2,1).*repelem(a2primeProbs_tt,1,1,2,1);
                    else
                        Policyaprimez_tt=reshape(Policyaprimez_tt,[N_a*N_z,(N_j-1),1,1])+N_a1*(a2primeIndexes_tt-1);
                        PolicyProbs_tt=a2primeProbs_tt;
                    end
                elseif simoptions.fastOLG==1
                    if simoptions.gridinterplayer==1
                        Policyaprimejz_tt=repmat(Policyaprimejz_tt,1,2,1)+repelem(N_a1*(a2primeIndexes_tt-1),1,2,1);
                        PolicyProbs_tt=repmat(PolicyProbs_tt,1,2,1).*repelem(a2primeProbs_tt,1,2,1);
                    else
                        Policyaprimejz_tt=reshape(Policyaprimejz_tt,[N_a*(N_j-1)*N_z,1,1])+N_a1*(a2primeIndexes_tt-1);
                        PolicyProbs_tt=a2primeProbs_tt;
                    end
                end
            end
        end
    else
        if N_z==0 % no z, e
            % Create version of PolicyPath called Policyaprime_tt, which only tracks aprime and has j=1:N_j-1 as we don't use N_j to iterate agent dist (there is no N_j+1)
            % For fastOLG we use Policyaprimej_tt, if there is z then Policyaprimejz_tt
            % When using grid interpolation layer also PolicyProbs_tt
            if isscalar(n_aprime)
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,1:N_j-1,:),[N_a*N_e,N_j-1,1]); % aprime index
            elseif length(n_aprime)==2
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,1:N_j-1,:)+n_aprime(1)*(PolicyPath_tt(l_d+2,:,:,1:N_j-1,:)-1),[N_a*N_e,N_j-1,1]);
            elseif length(n_aprime)==3
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,1:N_j-1,:)+n_aprime(1)*(PolicyPath_tt(l_d+2,:,:,1:N_j-1,:)-1)+n_aprime(1)*n_aprime(2)*(PolicyPath_tt(l_d+3,:,:,1:N_j-1,:)-1),[N_a*N_e,N_j-1,1]);
            elseif length(n_aprime)==4
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,1:N_j-1,:)+n_aprime(1)*(PolicyPath_tt(l_d+2,:,:,1:N_j-1,:)-1)+n_aprime(1)*n_aprime(2)*(PolicyPath_tt(l_d+3,:,:,1:N_j-1,:)-1)+n_aprime(1)*n_aprime(2)*n_aprime(3)*(PolicyPath_tt(l_d+4,:,:,1:N_j-1,:)-1),[N_a*N_e,N_j-1,1]);
            end
            if simoptions.fastOLG==0
                % Policyaprime_tt=Policyaprime_tt;
                if simoptions.gridinterplayer==1
                    % Grid interpolation layer: Policyaprime_tt becomes [N_a*N_e,N_j-1,2], the lower and upper grid index, with
                    % PolicyProbs_tt [N_a*N_e,N_j-1,2] their probabilities (as for fastOLG=1, but along the third dimension)
                    L2index=reshape(PolicyPath_tt(l_d+l_aprime+1,:,:,1:N_j-1,:),[N_a*N_e,N_j-1,1,1]);
                    % Override L2index at -Inf-neighbour cases (flag is always present under GI)
                    L2flag=reshape(PolicyPath_tt(l_d+l_aprime+2,:,:,1:N_j-1,:),[N_a*N_e,N_j-1,1,1]);
                    L2index(L2flag==1)=1;
                    L2index(L2flag==3)=1+simoptions.ngridinterp+1;
                    Policyaprime_tt=repmat(reshape(Policyaprime_tt,[N_a*N_e,N_j-1,1,1]),1,1,2,1); % lower grid index, and a copy that will be the upper grid index
                    Policyaprime_tt(:,:,2,:)=Policyaprime_tt(:,:,2,:)+1; % upper grid index
                    PolicyProbs_tt=zeros(N_a*N_e,N_j-1,2,1,'gpuArray');
                    PolicyProbs_tt(:,:,2,:)=(L2index-1)/(1+simoptions.ngridinterp); % probability of upper grid point
                    PolicyProbs_tt(:,:,1,:)=1-PolicyProbs_tt(:,:,2,:); % probability of lower grid point
                end
            elseif simoptions.fastOLG==1
                Policyaprime_tt=reshape(permute(reshape(Policyaprime_tt,[N_a,N_e,N_j-1,1]),[1,3,2,4]),[N_a*(N_j-1)*N_e,1]);
                Policyaprimej_tt=Policyaprime_tt+repmat(repelem(N_a*gpuArray(0:1:(N_j-1)-1)',N_a,1),N_e,1);
                if simoptions.gridinterplayer==1
                    L2index=reshape(PolicyPath_tt(l_d+l_aprime+1,:,:,1:N_j-1,:),[1,N_a,N_e,N_j-1,1]); % PolicyPath is of size [l_d+l_aprime+1,N_a,N_e,N_j,T]
                    L2index=reshape(permute(L2index,[2,4,3,1,5]),[N_a*(N_j-1)*N_e,1,1]);
                    % Override L2index at -Inf-neighbour cases (flag is always present under GI)
                    L2flag=reshape(PolicyPath_tt(l_d+l_aprime+2,:,:,1:N_j-1,:),[1,N_a,N_e,N_j-1,1]);
                    L2flag=reshape(permute(L2flag,[2,4,3,1,5]),[N_a*(N_j-1)*N_e,1,1]);
                    L2index(L2flag==1)=1;
                    L2index(L2flag==3)=1+simoptions.ngridinterp+1;
                    Policyaprimej_tt=reshape(Policyaprimej_tt,[N_a*(N_j-1)*N_e,1,1]); % reinterpret this as lower grid index
                    Policyaprimej_tt=repelem(Policyaprimej_tt,1,2,1); % create copy that will be the upper grid index
                    Policyaprimej_tt(:,2,:)=Policyaprimej_tt(:,2,:)+1; % upper grid index
                    PolicyProbs_tt(:,2,:)=L2index; % L2 index
                    PolicyProbs_tt(:,2,:)=(PolicyProbs_tt(:,2,:)-1)/(1+simoptions.ngridinterp); % probability of upper grid point
                    PolicyProbs_tt(:,1,:)=1-PolicyProbs_tt(:,2,:); % probability of lower grid point
                end
            end
            if simoptions.experienceasset>=1 || simoptions.experienceassetz>=1
                if simoptions.fastOLG==0
                    if simoptions.gridinterplayer==1
                        Policyaprime_tt=repmat(Policyaprime_tt,1,1,2,1)+repelem(N_a1*(a2primeIndexes_tt-1),1,1,2,1);
                        PolicyProbs_tt=repmat(PolicyProbs_tt,1,1,2,1).*repelem(a2primeProbs_tt,1,1,2,1);
                    else
                        Policyaprime_tt=reshape(Policyaprime_tt,[N_a*N_e,(N_j-1),1,1])+N_a1*(a2primeIndexes_tt-1);
                        PolicyProbs_tt=a2primeProbs_tt;
                    end
                elseif simoptions.fastOLG==1
                    if simoptions.gridinterplayer==1
                        Policyaprimej_tt=repmat(Policyaprimej_tt,1,2,1)+repelem(N_a1*(a2primeIndexes_tt-1),1,2,1);
                        PolicyProbs_tt=repmat(PolicyProbs_tt,1,2,1).*repelem(a2primeProbs_tt,1,2,1);
                    else
                        Policyaprimej_tt=reshape(Policyaprimej_tt,[N_a*(N_j-1)*N_e,1,1])+N_a1*(a2primeIndexes_tt-1);
                        PolicyProbs_tt=a2primeProbs_tt;
                    end
                end
            end
        else % z, e
            % Create version of PolicyPath called Policyaprime_tt, which only tracks aprime and has j=1:N_j-1 as we don't use N_j to iterate agent dist (there is no N_j+1)
            % For fastOLG we use Policyaprimej_tt, if there is z then Policyaprimejz_tt
            % When using grid interpolation layer also PolicyProbs_tt
            if isscalar(n_aprime)
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,1:N_j-1,:),[N_a*N_z*N_e,N_j-1,1]); % aprime index
            elseif length(n_aprime)==2
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,1:N_j-1,:)+n_aprime(1)*(PolicyPath_tt(l_d+2,:,:,1:N_j-1,:)-1),[N_a*N_z*N_e,N_j-1,1]);
            elseif length(n_aprime)==3
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,1:N_j-1,:)+n_aprime(1)*(PolicyPath_tt(l_d+2,:,:,1:N_j-1,:)-1)+n_aprime(1)*n_aprime(2)*(PolicyPath_tt(l_d+3,:,:,1:N_j-1,:)-1),[N_a*N_z*N_e,N_j-1,1]);
            elseif length(n_aprime)==4
                Policyaprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,1:N_j-1,:)+n_aprime(1)*(PolicyPath_tt(l_d+2,:,:,1:N_j-1,:)-1)+n_aprime(1)*n_aprime(2)*(PolicyPath_tt(l_d+3,:,:,1:N_j-1,:)-1)+n_aprime(1)*n_aprime(2)*n_aprime(3)*(PolicyPath_tt(l_d+4,:,:,1:N_j-1,:)-1),[N_a*N_z*N_e,N_j-1,1]);
            end
            if simoptions.fastOLG==0
                Policyaprimez_tt=Policyaprime_tt+repmat(repelem(N_a*gpuArray(0:1:N_z-1)',N_a,1),N_e,1);
                if simoptions.gridinterplayer==1
                    % Grid interpolation layer: Policyaprimez_tt becomes [N_a*N_z*N_e,N_j-1,2], the lower and upper grid index, with
                    % PolicyProbs_tt [N_a*N_z*N_e,N_j-1,2] their probabilities (as for fastOLG=1, but along the third dimension)
                    L2index=reshape(PolicyPath_tt(l_d+l_aprime+1,:,:,1:N_j-1,:),[N_a*N_z*N_e,N_j-1,1,1]);
                    % Override L2index at -Inf-neighbour cases (flag is always present under GI)
                    L2flag=reshape(PolicyPath_tt(l_d+l_aprime+2,:,:,1:N_j-1,:),[N_a*N_z*N_e,N_j-1,1,1]);
                    L2index(L2flag==1)=1;
                    L2index(L2flag==3)=1+simoptions.ngridinterp+1;
                    Policyaprimez_tt=repmat(reshape(Policyaprimez_tt,[N_a*N_z*N_e,N_j-1,1,1]),1,1,2,1); % lower grid index, and a copy that will be the upper grid index
                    Policyaprimez_tt(:,:,2,:)=Policyaprimez_tt(:,:,2,:)+1; % upper grid index
                    PolicyProbs_tt=zeros(N_a*N_z*N_e,N_j-1,2,1,'gpuArray');
                    PolicyProbs_tt(:,:,2,:)=(L2index-1)/(1+simoptions.ngridinterp); % probability of upper grid point
                    PolicyProbs_tt(:,:,1,:)=1-PolicyProbs_tt(:,:,2,:); % probability of lower grid point
                end
            elseif simoptions.fastOLG==1
                Policyaprime_tt=reshape(permute(reshape(Policyaprime_tt,[N_a,N_z*N_e,N_j-1,1]),[1,3,2,4]),[N_a*(N_j-1)*N_z*N_e,1]);
                Policyaprimejz_tt=Policyaprime_tt+repmat(repelem(N_a*gpuArray(0:1:(N_j-1)*N_z-1)',N_a,1),N_e,1);
                if simoptions.gridinterplayer==1
                    L2index=reshape(PolicyPath_tt(l_d+l_aprime+1,:,:,1:N_j-1,:),[1,N_a,N_z*N_e,N_j-1,1]); % PolicyPath is of size [l_d+l_aprime+1,N_a,N_z,N_e,N_j,T]
                    L2index=reshape(permute(L2index,[2,4,3,1,5]),[N_a*(N_j-1)*N_z*N_e,1,1]);
                    % Override L2index at -Inf-neighbour cases (flag is always present under GI)
                    L2flag=reshape(PolicyPath_tt(l_d+l_aprime+2,:,:,1:N_j-1,:),[1,N_a,N_z*N_e,N_j-1,1]);
                    L2flag=reshape(permute(L2flag,[2,4,3,1,5]),[N_a*(N_j-1)*N_z*N_e,1,1]);
                    L2index(L2flag==1)=1;
                    L2index(L2flag==3)=1+simoptions.ngridinterp+1;
                    Policyaprimejz_tt=reshape(Policyaprimejz_tt,[N_a*(N_j-1)*N_z*N_e,1,1]); % reinterpret this as lower grid index
                    Policyaprimejz_tt=repelem(Policyaprimejz_tt,1,2,1); % create copy that will be the upper grid index
                    Policyaprimejz_tt(:,2,:)=Policyaprimejz_tt(:,2,:)+1; % upper grid index
                    PolicyProbs_tt(:,2,:)=L2index; % L2 index
                    PolicyProbs_tt(:,2,:)=(PolicyProbs_tt(:,2,:)-1)/(1+simoptions.ngridinterp); % probability of upper grid point
                    PolicyProbs_tt(:,1,:)=1-PolicyProbs_tt(:,2,:); % probability of lower grid point
                end
            end
            if simoptions.experienceasset>=1 || simoptions.experienceassetz>=1
                if simoptions.fastOLG==0
                    if simoptions.gridinterplayer==1
                        Policyaprimez_tt=repmat(Policyaprimez_tt,1,1,2,1)+repelem(N_a1*(a2primeIndexes_tt-1),1,1,2,1);
                        PolicyProbs_tt=repmat(PolicyProbs_tt,1,1,2,1).*repelem(a2primeProbs_tt,1,1,2,1);
                    else
                        Policyaprimez_tt=reshape(Policyaprimez_tt,[N_a*N_z*N_e,(N_j-1),1,1])+N_a1*(a2primeIndexes_tt-1);
                        PolicyProbs_tt=a2primeProbs_tt;
                    end
                elseif simoptions.fastOLG==1
                    if simoptions.gridinterplayer==1
                        Policyaprimejz_tt=repmat(Policyaprimejz_tt,1,2,1)+repelem(N_a1*(a2primeIndexes_tt-1),1,2,1);
                        PolicyProbs_tt=repmat(PolicyProbs_tt,1,2,1).*repelem(a2primeProbs_tt,1,2,1);
                    else
                        Policyaprimejz_tt=reshape(Policyaprimejz_tt,[N_a*(N_j-1)*N_z*N_e,1,1])+N_a1*(a2primeIndexes_tt-1);
                        PolicyProbs_tt=a2primeProbs_tt;
                    end
                end
            end
        end
    end

    % Store this period
    if N_z==0
        if simoptions.fastOLG==0
            if N_probs==1
                PolicyaprimePath(:,:,tt)=Policyaprime_tt;
            else
                PolicyaprimePath(:,:,:,tt)=Policyaprime_tt;
            end
        else
            if N_probs==1
                PolicyaprimejPath(:,tt)=Policyaprimej_tt;
            else
                PolicyaprimejPath(:,:,tt)=Policyaprimej_tt;
            end
        end
    else
        if simoptions.fastOLG==0
            if N_probs==1
                PolicyaprimezPath(:,:,tt)=Policyaprimez_tt;
            else
                PolicyaprimezPath(:,:,:,tt)=Policyaprimez_tt;
            end
        else
            if N_probs==1
                PolicyaprimejzPath(:,tt)=Policyaprimejz_tt;
            else
                PolicyaprimejzPath(:,:,tt)=Policyaprimejz_tt;
            end
        end
    end
    if N_probs>1
        if simoptions.fastOLG==0
            PolicyProbsPath(:,:,:,tt)=PolicyProbs_tt;
        else
            PolicyProbsPath(:,:,tt)=PolicyProbs_tt;
        end
    end
end

clear a2primeIndexes_tt a2primeProbs_tt PolicyPath PolicyPath_tt L2index L2flag Policyaprime_tt Policyaprimez_tt Policyaprimej_tt Policyaprimejz_tt PolicyProbs_tt % Free up some memory

%% Check if jequalOneDistPath is a path or not (and reshape appropriately)
jequaloneDist=gpuArray(jequaloneDist);
temp=size(jequaloneDist);
% Note: simoptions.fastOLG is handled via 'justfirstj', rather than via shape of jequalOneDist
if temp(end)==T % jequalOneDist depends on T
    transpathoptions.trivialjequalonedist=0;
    if N_z==0 && N_e==0
        jequaloneDist=reshape(jequaloneDist,[N_a,T]);
    else
        jequaloneDist=reshape(jequaloneDist,[N_a*N_ze,T]);
    end
else
    transpathoptions.trivialjequalonedist=1;
    if N_z==0 && N_e==0
        jequaloneDist=reshape(jequaloneDist,[N_a,1]);
    else
        jequaloneDist=reshape(jequaloneDist,[N_a*N_ze,1]);
    end
end

if transpathoptions.trivialjequalonedist==0
    jequalOneDist_T=jequaloneDist;
    jequaloneDist=jequalOneDist_T(:,1);
end


%% Remove the age weights, do all the iterations, then put the age weights back in at the end. (faster as saves putting weights in and then removing them T times)

%% Because of the need to drop j=N_j (exceptlastj) before each agent dist iteration and then put j=1 (justfirstj) after each iteration I keep the AgentDist on gpu, and then use sparse(gather()) and gpuArray(full()) before and after

%% Do the AgentDistPath calculations
if N_probs==1 % Not using N_probs
    if N_e==0
        if N_z==0 % no z, no e
            if simoptions.fastOLG==0
                %% fastOLG=0, no z, no e
                II1=1:1:N_a;
                II2=ones(N_a,1);
                AgentDistPath=zeros(N_a,N_j,T,'gpuArray');
                AgentDist=AgentDist_initial./AgeWeights_initial; % remove age weights
                AgentDistPath(:,:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprime=PolicyaprimePath(:,:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_noz_raw(AgentDist,Policy_aprime,N_a,N_j,II1,II2,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*shiftdim(AgeWeights_T,-1); % put in the age weights
            else
                %% fastOLG=1, no z, no e
                II1=1:1:N_a*(N_j-1);
                II2=ones(N_a*(N_j-1),1);
                AgentDistPath=zeros(N_a*N_j,T,'gpuArray');
                AgentDist=AgentDist_initial./repelem(AgeWeights_initial',N_a,1); % remove age weights
                AgentDistPath(:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprimej=PolicyaprimejPath(:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_noz_raw(AgentDist,Policy_aprimej,N_a,N_j,II1,II2,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*repelem(AgeWeights_T,N_a,1); % put in the age weights
            end

        else % z, no e
            if simoptions.fastOLG==0
                %% fastOLG=0, z, no e
                II1=1:1:N_a*N_z;
                II2=ones(N_a*N_z,1);
                AgentDistPath=zeros(N_a*N_z,N_j,T,'gpuArray');
                AgentDist=AgentDist_initial./AgeWeights_initial; % remove age weights
                AgentDistPath(:,:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.zpathtrivial==0
                        pi_z_J=transpathoptions.pi_z_J_T(:,:,:,tt);
                    end
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprimez=PolicyaprimezPath(:,:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_raw(AgentDist,Policy_aprimez,N_a,N_z,N_j,pi_z_J,II1,II2,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*shiftdim(AgeWeights_T,-1); % put in the age weights
            else
                %% fastOLG=1, z, no e
                % AgentDist is [N_a*N_j*N_z,1]
                II1=1:1:N_a*(N_j-1)*N_z;
                II2=ones(N_a*(N_j-1)*N_z,1);
                % Put the agent dist iteration inputs on the device simoptions.gpusparse uses, once, rather than every period
                if simoptions.gpusparse==1 % sparse gpu matrices
                    II1=gpuArray(II1');
                    II2=gpuArray(II2);
                    pi_z_J_sim=gpuArray(pi_z_J_sim); % cpu sparse becomes gpu sparse [if transpathoptions.zpathtrivial==0 the raw does this every period]
                elseif simoptions.gpusparse==2 % full gpu matrices
                    II1=gpuArray(II1');
                    II2=gpuArray(II2);
                    pi_z_J_sim=full(gpuArray(pi_z_J_sim)); % [if transpathoptions.zpathtrivial==0 the raw does this every period]
                end
                exceptlastj=repmat((1:1:N_a)',(N_j-1)*N_z,1)+repmat(repelem(N_a*(0:1:N_j-2)',N_a,1),N_z,1)+repelem(N_a*N_j*(0:1:N_z-1)',N_a*(N_j-1),1);
                exceptfirstj=repmat((1:1:N_a)',(N_j-1)*N_z,1)+repmat(repelem(N_a*(1:1:N_j-1)',N_a,1),N_z,1)+repelem(N_a*N_j*(0:1:N_z-1)',N_a*(N_j-1),1);
                justfirstj=repmat((1:1:N_a)',N_z,1)+N_a*N_j*repelem((0:1:N_z-1)',N_a,1);
                AgentDistPath=zeros(N_a*N_j*N_z,T,'gpuArray');
                AgentDist=AgentDist_initial./repmat(repelem(AgeWeights_initial',N_a,1),N_z,1); % remove age weights
                AgentDistPath(:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.zpathtrivial==0
                        pi_z_J_sim=transpathoptions.pi_z_J_sim_T{tt};
                    end
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprimejz=PolicyaprimejzPath(:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_raw(AgentDist,Policy_aprimejz,N_a,N_z,N_j,pi_z_J_sim,II1,II2,exceptlastj,exceptfirstj,justfirstj,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*repmat(repelem(AgeWeights_T,N_a,1),N_z,1); % put in the age weights
            end
        end
    else
        if N_z==0 % no z, e
            if simoptions.fastOLG==0
                %% fastOLG=0, no z, e
                II1=1:1:N_a*N_e;
                II2=ones(N_a*N_e,1);
                AgentDistPath=zeros(N_a*N_e,N_j,T,'gpuArray');
                AgentDist=AgentDist_initial./AgeWeights_initial; % remove age weights
                AgentDistPath(:,:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.epathtrivial==0
                        pi_e_J=transpathoptions.pi_e_J_T(:,:,tt);
                    end
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprime=PolicyaprimePath(:,:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_noz_e_raw(AgentDist,Policy_aprime,N_a,N_e,N_j,pi_e_J,II1,II2,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*shiftdim(AgeWeights_T,-1); % put in the age weights
            else
                %% fastOLG=1, no z, e
                % AgentDist is [N_a*N_j,N_e,1]
                II1=1:1:N_a*(N_j-1)*N_e;
                II2=ones(N_a*(N_j-1)*N_e,1);
                exceptlastj=repmat((1:1:N_a)',(N_j-1)*N_e,1)+repmat(repelem(N_a*(0:1:N_j-2)',N_a,1),N_e,1)+repelem(N_a*N_j*(0:1:N_e-1)',N_a*(N_j-1),1);
                exceptfirstj=repmat((1:1:N_a)',(N_j-1)*N_e,1)+repmat(repelem(N_a*(1:1:N_j-1)',N_a,1),N_e,1)+repelem(N_a*N_j*(0:1:N_e-1)',N_a*(N_j-1),1);
                justfirstj=repmat((1:1:N_a)',N_e,1)+N_a*N_j*repelem((0:1:N_e-1)',N_a,1);
                AgentDistPath=zeros(N_a*N_j,N_e,T,'gpuArray');
                AgentDist=AgentDist_initial./repelem(AgeWeights_initial',N_a,1); % remove age weights
                AgentDistPath(:,:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.epathtrivial==0
                        pi_e_J_sim=transpathoptions.pi_e_J_sim_T(:,:,tt); % [N_a*(N_j-1),N_e,T] (this indexed it (:,:,:,tt), out of range for tt>1)
                    end
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprimej=PolicyaprimejPath(:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_noz_e_raw(AgentDist,Policy_aprimej,N_a,N_e,N_j,pi_e_J_sim,II1,II2,exceptlastj,exceptfirstj,justfirstj,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*repelem(reshape(AgeWeights_T,[N_j,1,T]),N_a,1); % put in the age weights
            end

        else % z and e
            if simoptions.fastOLG==0
                %% fastOLG=0, z, e
                II1=1:1:N_a*N_z*N_e;
                II2=ones(N_a*N_z*N_e,1);
                AgentDistPath=zeros(N_a*N_z*N_e,N_j,T,'gpuArray'); % Whether or not using simoptions.fastOLG
                AgentDist=AgentDist_initial./AgeWeights_initial; % remove age weights
                AgentDistPath(:,:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.zpathtrivial==0
                        pi_z_J=transpathoptions.pi_z_J_T(:,:,:,tt);
                    end
                    if transpathoptions.epathtrivial==0
                        pi_e_J=transpathoptions.pi_e_J_T(:,:,tt); % [N_e,N_j] (this set simoptions.pi_e_J, which the raw never reads, so the path used the period-1 pi_e throughout)
                    end
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprimez=PolicyaprimezPath(:,:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_e_raw(AgentDist,Policy_aprimez,N_a,N_z,N_e,N_j,pi_z_J,pi_e_J,II1,II2,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*shiftdim(AgeWeights_T,-1); % put in the age weights
            else
                %% fastOLG=1, z, e
                II1=1:1:N_a*(N_j-1)*N_z*N_e;
                II2=ones(N_a*(N_j-1)*N_z*N_e,1);
                exceptlastj=repmat((1:1:N_a)',(N_j-1)*N_z*N_e,1)+repmat(repelem(N_a*(0:1:N_j-2)',N_a,1),N_z*N_e,1)+repelem(N_a*N_j*(0:1:N_z*N_e-1)',N_a*(N_j-1),1);
                exceptfirstj=repmat((1:1:N_a)',(N_j-1)*N_z*N_e,1)+repmat(repelem(N_a*(1:1:N_j-1)',N_a,1),N_z*N_e,1)+repelem(N_a*N_j*(0:1:N_z*N_e-1)',N_a*(N_j-1),1);
                justfirstj=repmat((1:1:N_a)',N_z*N_e,1)+repelem(N_a*N_j*(0:1:N_z*N_e-1)',N_a,1);
                AgentDistPath=zeros(N_a*N_j*N_z,N_e,T,'gpuArray'); % Whether or not using simoptions.fastOLG
                AgentDist=AgentDist_initial./repmat(repelem(AgeWeights_initial',N_a,1),N_z,1); % remove age weights
                AgentDistPath(:,:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.zpathtrivial==0
                        pi_z_J_sim=transpathoptions.pi_z_J_sim_T{tt};
                    end
                    if transpathoptions.epathtrivial==0
                        pi_e_J_sim=transpathoptions.pi_e_J_sim_T(:,:,tt);
                    end
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprimejz=PolicyaprimejzPath(:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_e_raw(AgentDist,Policy_aprimejz,N_a,N_z,N_e,N_j,pi_z_J_sim,pi_e_J_sim,II1,II2,exceptlastj,exceptfirstj,justfirstj,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*repmat(repelem(reshape(AgeWeights_T,[N_j,1,T]),N_a,1),N_z,1); % put in the age weights
            end
        end
    end


else
    %% N_probs>1
    if N_e==0
        if N_z==0 % no z, no e
            if simoptions.fastOLG==0
                %% fastOLG=0, no z, no e, N_probs
                II1=repelem((1:1:N_a)',1,N_probs);
                AgentDistPath=zeros(N_a,N_j,T,'gpuArray');
                AgentDist=AgentDist_initial./AgeWeights_initial; % remove age weights
                AgentDistPath(:,:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprime=PolicyaprimePath(:,:,:,tt);
                    PolicyProbs=PolicyProbsPath(:,:,:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_noz_raw(AgentDist,Policy_aprime,PolicyProbs,N_a,N_j,II1,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*shiftdim(AgeWeights_T,-1); % put in the age weights
            else
                %% fastOLG=1, no z, no e, N_probs
                II=repelem((1:1:N_a*(N_j-1))',1,N_probs);
                AgentDistPath=zeros(N_a*N_j,T,'gpuArray');
                AgentDist=AgentDist_initial./repelem(AgeWeights_initial',N_a,1); % remove age weights
                AgentDistPath(:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprimej=PolicyaprimejPath(:,:,tt);
                    PolicyProbs=PolicyProbsPath(:,:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_noz_raw(AgentDist,Policy_aprimej,PolicyProbs,N_a,N_j,II,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*repelem(AgeWeights_T,N_a,1); % put in the age weights
            end

        else % z, no e
            if simoptions.fastOLG==0
                %% fastOLG=0, z, no e, N_probs
                II1=repelem((1:1:N_a*N_z)',1,N_probs);
                AgentDistPath=zeros(N_a*N_z,N_j,T,'gpuArray');
                AgentDist=AgentDist_initial./AgeWeights_initial; % remove age weights
                AgentDistPath(:,:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.zpathtrivial==0
                        pi_z_J=transpathoptions.pi_z_J_T(:,:,:,tt);
                    end
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprimez=PolicyaprimezPath(:,:,:,tt);
                    PolicyProbs=PolicyProbsPath(:,:,:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_raw(AgentDist,Policy_aprimez,PolicyProbs,N_a,N_z,N_j,pi_z_J,II1,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*shiftdim(AgeWeights_T,-1); % put in the age weights
            else
                %% fastOLG=1, z, no e, N_probs
                % AgentDist is [N_a*N_j*N_z,1]
                II=repelem((1:1:N_a*(N_j-1)*N_z)',1,N_probs);
                exceptlastj=repmat((1:1:N_a)',(N_j-1)*N_z,1)+repmat(repelem(N_a*(0:1:N_j-2)',N_a,1),N_z,1)+repelem(N_a*N_j*(0:1:N_z-1)',N_a*(N_j-1),1);
                exceptfirstj=repmat((1:1:N_a)',(N_j-1)*N_z,1)+repmat(repelem(N_a*(1:1:N_j-1)',N_a,1),N_z,1)+repelem(N_a*N_j*(0:1:N_z-1)',N_a*(N_j-1),1);
                justfirstj=repmat((1:1:N_a)',N_z,1)+N_a*N_j*repelem((0:1:N_z-1)',N_a,1);
                AgentDistPath=zeros(N_a*N_j*N_z,T,'gpuArray');
                AgentDist=AgentDist_initial./repmat(repelem(AgeWeights_initial',N_a,1),N_z,1); % remove age weights
                AgentDistPath(:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.zpathtrivial==0
                        pi_z_J_sim=transpathoptions.pi_z_J_sim_T{tt};
                    end
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprimejz=PolicyaprimejzPath(:,:,tt);
                    PolicyProbs=PolicyProbsPath(:,:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_raw(AgentDist,Policy_aprimejz,PolicyProbs,N_a,N_z,N_j,pi_z_J_sim,II,exceptlastj,exceptfirstj,justfirstj,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*repmat(repelem(AgeWeights_T,N_a,1),N_z,1); % put in the age weights
            end

        end
    else
        if N_z==0 % no z, e
            if simoptions.fastOLG==0
                %% fastOLG=0, no z, e, N_probs
                II1=repelem((1:1:N_a*N_e)',1,N_probs);
                AgentDistPath=zeros(N_a*N_e,N_j,T,'gpuArray');
                AgentDist=AgentDist_initial./AgeWeights_initial; % remove age weights
                AgentDistPath(:,:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.epathtrivial==0
                        pi_e_J=transpathoptions.pi_e_J_T(:,:,tt);
                    end
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprime=PolicyaprimePath(:,:,:,tt);
                    PolicyProbs=PolicyProbsPath(:,:,:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_noz_e_raw(AgentDist,Policy_aprime,PolicyProbs,N_a,N_e,N_j,pi_e_J,II1,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*shiftdim(AgeWeights_T,-1); % put in the age weights                  %% fastOLG=0, no z, e
            else
                %% fastOLG=1, no z, e, N_probs
                II=repelem((1:1:N_a*(N_j-1)*N_e)',1,N_probs);
                exceptlastj=repmat((1:1:N_a)',(N_j-1)*N_e,1)+repmat(repelem(N_a*(0:1:N_j-2)',N_a,1),N_e,1)+repelem(N_a*N_j*(0:1:N_e-1)',N_a*(N_j-1),1);
                exceptfirstj=repmat((1:1:N_a)',(N_j-1)*N_e,1)+repmat(repelem(N_a*(1:1:N_j-1)',N_a,1),N_e,1)+repelem(N_a*N_j*(0:1:N_e-1)',N_a*(N_j-1),1);
                justfirstj=repmat((1:1:N_a)',N_e,1)+N_a*N_j*repelem((0:1:N_e-1)',N_a,1);
                AgentDistPath=zeros(N_a*N_j,N_e,T,'gpuArray'); % Whether or not using simoptions.fastOLG
                AgentDist=AgentDist_initial./repelem(AgeWeights_initial',N_a,1); % remove age weights
                AgentDistPath(:,:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.epathtrivial==0
                        pi_e_J_sim=transpathoptions.pi_e_J_sim_T(:,:,tt);
                    end
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprimej=PolicyaprimejPath(:,:,tt);
                    PolicyProbs=PolicyProbsPath(:,:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_noz_e_raw(AgentDist,Policy_aprimej,PolicyProbs,N_a,N_e,N_j,pi_e_J_sim,II,exceptlastj,exceptfirstj,justfirstj,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*repelem(reshape(AgeWeights_T,[N_j,1,T]),N_a,1); % put in the age weights
            end

        else % z and e
            if simoptions.fastOLG==0
                %% fastOLG=0, z, e, N_probs
                II1=repelem((1:1:N_a*N_z*N_e)',1,N_probs);
                AgentDistPath=zeros(N_a*N_z*N_e,N_j,T,'gpuArray'); % Whether or not using simoptions.fastOLG
                AgentDist=AgentDist_initial./AgeWeights_initial; % remove age weights
                AgentDistPath(:,:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.zpathtrivial==0
                        pi_z_J=transpathoptions.pi_z_J_T(:,:,:,tt);
                    end
                    if transpathoptions.epathtrivial==0
                        pi_e_J=transpathoptions.pi_e_J_T(:,:,tt); % [N_e,N_j] (this set simoptions.pi_e_J, which the raw never reads, so the path used the period-1 pi_e throughout)
                    end
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprimez=PolicyaprimezPath(:,:,:,tt);
                    PolicyProbs=PolicyProbsPath(:,:,:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_e_raw(AgentDist,Policy_aprimez,PolicyProbs,N_a,N_z,N_e,N_j,pi_z_J,pi_e_J,II1,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*shiftdim(AgeWeights_T,-1); % put in the age weights
            else
                %% fastOLG=1, z, e, N_probs
                II=repelem((1:1:N_a*(N_j-1)*N_z*N_e)',1,N_probs);
                exceptlastj=repmat((1:1:N_a)',(N_j-1)*N_z*N_e,1)+repmat(repelem(N_a*(0:1:N_j-2)',N_a,1),N_z*N_e,1)+repelem(N_a*N_j*(0:1:N_z*N_e-1)',N_a*(N_j-1),1);
                exceptfirstj=repmat((1:1:N_a)',(N_j-1)*N_z*N_e,1)+repmat(repelem(N_a*(1:1:N_j-1)',N_a,1),N_z*N_e,1)+repelem(N_a*N_j*(0:1:N_z*N_e-1)',N_a*(N_j-1),1);
                justfirstj=repmat((1:1:N_a)',N_z*N_e,1)+N_a*N_j*repelem((0:1:N_z*N_e-1)',N_a,1);
                AgentDistPath=zeros(N_a*N_j*N_z,N_e,T,'gpuArray'); % Whether or not using simoptions.fastOLG
                AgentDist=AgentDist_initial./repmat(repelem(AgeWeights_initial',N_a,1),N_z,1); % remove age weights
                AgentDistPath(:,:,1)=AgentDist;
                for tt=1:T-1
                    if transpathoptions.zpathtrivial==0
                        pi_z_J_sim=transpathoptions.pi_z_J_sim_T{tt};
                    end
                    if transpathoptions.epathtrivial==0
                        pi_e_J_sim=transpathoptions.pi_e_J_sim_T(:,:,tt);
                    end
                    if transpathoptions.trivialjequalonedist==0
                        jequaloneDist=jequalOneDist_T(:,tt+1); % Note: t+1 as we are about to create the next period AgentDist
                    end
                    % Get the current optimal policy
                    Policy_aprimejz=PolicyaprimejzPath(:,:,tt);
                    PolicyProbs=PolicyProbsPath(:,:,tt);
                    AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_e_raw(AgentDist,Policy_aprimejz,PolicyProbs,N_a,N_z,N_e,N_j,pi_z_J_sim,pi_e_J_sim,II,exceptlastj,exceptfirstj,justfirstj,jequaloneDist,simoptions.gpusparse);
                    AgentDistPath(:,:,tt+1)=AgentDist;
                end
                AgentDistPath=AgentDistPath.*repmat(repelem(reshape(AgeWeights_T,[N_j,1,T]),N_a,1),N_z,1); % put in the age weights
            end
        end
    end
end


%%
if N_e==0
    if N_z==0
        AgentDistPath=reshape(AgentDistPath,[n_a,N_j,T]);
    else
        if simoptions.fastOLG==1
            % from (a,j,z) to (a,z,j), one period at a time (a single permute of a whole-path gpuArray of 12 GB was seen
            % to return zeros)
            AgentDistPath=reshape(AgentDistPath,[N_a,N_j,N_z,T]);
            AgentDistPathStd=zeros(N_a,N_z,N_j,T,'gpuArray');
            for tt=1:T
                AgentDistPathStd(:,:,:,tt)=permute(AgentDistPath(:,:,:,tt),[1,3,2]);
            end
            AgentDistPath=AgentDistPathStd;
            clear AgentDistPathStd
        end
        AgentDistPath=reshape(AgentDistPath,[n_a,n_z,N_j,T]);
    end
else
    if N_z==0
        if simoptions.fastOLG==1
            % from (a,j,e) to (a,e,j), one period at a time (a single permute of a whole-path gpuArray of 12 GB was seen
            % to return zeros)
            AgentDistPath=reshape(AgentDistPath,[N_a,N_j,N_e,T]);
            AgentDistPathStd=zeros(N_a,N_e,N_j,T,'gpuArray');
            for tt=1:T
                AgentDistPathStd(:,:,:,tt)=permute(AgentDistPath(:,:,:,tt),[1,3,2]);
            end
            AgentDistPath=AgentDistPathStd;
            clear AgentDistPathStd
        end
        AgentDistPath=reshape(AgentDistPath,[n_a,n_e,N_j,T]);
    else
        if simoptions.fastOLG==1
            % from (a,j,z,e) to (a,z,e,j), one period at a time (a single permute of a whole-path gpuArray of 12 GB was
            % seen to return zeros)
            AgentDistPath=reshape(AgentDistPath,[N_a,N_j,N_z,N_e,T]);
            AgentDistPathStd=zeros(N_a,N_z,N_e,N_j,T,'gpuArray');
            for tt=1:T
                AgentDistPathStd(:,:,:,:,tt)=permute(AgentDistPath(:,:,:,:,tt),[1,3,4,2]);
            end
            AgentDistPath=AgentDistPathStd;
            clear AgentDistPathStd
        end
        AgentDistPath=reshape(AgentDistPath,[n_a,n_z,n_e,N_j,T]);
    end
end


end
