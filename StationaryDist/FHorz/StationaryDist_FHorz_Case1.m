function StationaryDist=StationaryDist_FHorz_Case1(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,pi_z,Parameters,simoptions)
%% Finite Horizon agent distribution. Solves using iteration (implemented with the Tan improvement).
% jequaloneDist is the distribution of agents in period j=1.
% (or in period j=simoptions.jequaloneDistAge if that is set; then there is no mass at earlier ages)

if exist('simoptions','var')==0
    simoptions.gridinterplayer=0; % =1 Policy interpolates between grid points (must match vfoptions.interpgridlayer)
    % Alternative endo states
    simoptions.experienceasset=0;
    simoptions.experienceassetu=0;
    simoptions.experienceassete=0;
    simoptions.experienceassetz=0;
    simoptions.experienceassetze=0;
    simoptions.experienceassetsemiz=0;
    simoptions.riskyasset=0;
    simoptions.residualasset=0;
    % Exogenous shocks
    simoptions.n_e=0;
    simoptions.n_semiz=0;
    % Things that are really just for internal usage
    simoptions.parallel=1+(gpuDeviceCount>0);
    simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
    simoptions.outputkron=0; % If 1 then leave output in Kron form
    simoptions.alreadygridvals=0; % =1 when calling as a subcommand
    simoptions.alreadygridvals_semiexo=0; % =1 when calling as a subcommand
    simoptions.jequaloneDist_usergrids=1; % =1: pass jequaloneDist (as a function) the z_grid in the form the user input; =0: pass the internal joint-grid form
                                          % Note: default is 1 here, the opposite of CustomModelStats_usergrids, as jequaloneDist functions are written against the user's own grid
    simoptions.jequaloneDistAge=1; % jequaloneDist is the distribution at this age (=1 is the standard first period)
    simoptions.lastDistAge=N_j; % the distribution is only computed up to this age (zero mass after it); used by the withCohorts estimation to stop a cohort at its last targeted age
    simoptions.agemass_withCohort=[]; % non-empty when the age weights are cohort masses (set by the withCohorts estimation), so they need not sum to one
else
    %Check simoptions for missing fields, if there are some fill them with the defaults
    if ~isfield(simoptions,'gridinterplayer')
        simoptions.gridinterplayer=0; % =1 Policy interpolates between grid points (must match vfoptions.interpgridlayer)
    elseif simoptions.gridinterplayer==1
        if ~isfield(simoptions,'ngridinterp')
            error('When using simoptions.gridinterplayer=1 you must set simoptions.ngridinterp (number of points to interpolate for aprime between each consecutive pair of points in a_grid)')
        end
    end
    % Alternative endo states
    if ~isfield(simoptions,'experienceasset')
        simoptions.experienceasset=0;
    end
    if ~isfield(simoptions,'experienceassetu')
        simoptions.experienceassetu=0;
    end
    if ~isfield(simoptions,'experienceassete')
        simoptions.experienceassete=0;
    end
    if ~isfield(simoptions,'experienceassetz')
        simoptions.experienceassetz=0;
    end
    if ~isfield(simoptions,'experienceassetze')
        simoptions.experienceassetze=0;
    end
    if ~isfield(simoptions,'experienceassetsemiz')
        simoptions.experienceassetsemiz=0;
    end
    if ~isfield(simoptions,'riskyasset')
        simoptions.riskyasset=0;
    end
    if ~isfield(simoptions,'residualasset')
        simoptions.residualasset=0;
    end
    % Exogenous shocks
    if ~isfield(simoptions,'n_e')
        simoptions.n_e=0;
    end
    if ~isfield(simoptions,'n_semiz')
        simoptions.n_semiz=0;
    end
    % Things that are really just for internal usage
    if ~isfield(simoptions,'parallel')
        simoptions.parallel=1+(gpuDeviceCount>0);
    end
    if ~isfield(simoptions,'gpusparse')
        simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
    end
    if ~isfield(simoptions,'outputkron')
        simoptions.outputkron=0; % If 1 then leave output in Kron form
    end
    if ~isfield(simoptions,'alreadygridvals')
        simoptions.alreadygridvals=0; % =1 when calling as a subcommand
    end
    if ~isfield(simoptions,'jequaloneDist_usergrids')
        simoptions.jequaloneDist_usergrids=1; % =1: pass jequaloneDist (as a function) the z_grid in the form the user input; =0: pass the internal joint-grid form
    end
    if ~isfield(simoptions,'alreadygridvals_semiexo')
        simoptions.alreadygridvals_semiexo=0; % =1 when calling as a subcommand
    end
    if ~isfield(simoptions,'jequaloneDistAge')
        simoptions.jequaloneDistAge=1; % jequaloneDist is the distribution at this age (=1 is the standard first period)
    end
    if ~isfield(simoptions,'lastDistAge')
        simoptions.lastDistAge=N_j; % the distribution is only computed up to this age (zero mass after it); used by the withCohorts estimation to stop a cohort at its last targeted age
    end
    if ~isfield(simoptions,'agemass_withCohort')
        simoptions.agemass_withCohort=[]; % non-empty when the age weights are cohort masses (set by the withCohorts estimation), so they need not sum to one
    end
    % Some options require certain other inputs, and these have to be on the GPU
    if isfield(simoptions,'d_grid')
        simoptions.d_grid=gpuArray(simoptions.d_grid);
    elseif simoptions.experienceasset>=1 || simoptions.experienceassetz>=1 || simoptions.experienceassete>=1 || simoptions.experienceassetze>=1 || simoptions.experienceassetu>=1 || simoptions.experienceassetsemiz>=1
        error('When using any kind of experience asset you must set simoptions.d_grid')
    elseif simoptions.riskyasset==1
        error('When using a risky asset you must set simoptions.d_grid')
    elseif simoptions.residualasset>=1 && n_d(1)>0
        error('When using a residual asset you must set simoptions.d_grid')
    end
    if isfield(simoptions,'a_grid')
        simoptions.a_grid=gpuArray(simoptions.a_grid);
    elseif simoptions.experienceasset>=1 || simoptions.experienceassetz>=1 || simoptions.experienceassete>=1 || simoptions.experienceassetze>=1 || simoptions.experienceassetu>=1 || simoptions.experienceassetsemiz>=1
        error('When using any kind of experience asset you must set simoptions.a_grid')
    end
    if isfield(simoptions,'z_grid')
        simoptions.z_grid=gpuArray(simoptions.z_grid);
    elseif simoptions.experienceassetz>=1
        error('When using experienceassetz you must set simoptions.z_grid')
    elseif simoptions.experienceassetze>=1
        error('When using experienceassetze you must set simoptions.z_grid')
    elseif simoptions.residualasset>=1
        if n_z(1)>0
            error('When using a residual asset you must set simoptions.z_grid')
        else
            z_gridvals_J=[];
        end
    end
end

if simoptions.gpusparse>0 && simoptions.parallel~=2
    error('simoptions.gpusparse=1 or =2 puts the agent distribution iteration on the gpu, so requires simoptions.parallel=2 (a gpu)')
end

%% Check for the age weights parameter, and make sure it is a row vector
if size(Parameters.(AgeWeightParamNames{1}),2)==1 % Seems like column vector
    Parameters.(AgeWeightParamNames{1})=Parameters.(AgeWeightParamNames{1})';
    % Note: assumed there is only one AgeWeightParamNames
end
% And check that the age weights sum to one (not when the initial distribution is for an age other than j=1,
% nor when the age weights are cohort masses, as then they are not expected to sum to one)
if simoptions.jequaloneDistAge==1 && isempty(simoptions.agemass_withCohort)
    if abs((sum(Parameters.(AgeWeightParamNames{1}))-1))>10^(-15)
        warning('StationaryDist: The age-weights do not sum to one')
    end
end

%%
if simoptions.parallel<2
   % CPU can be used, but only for the basics. Is kept separate here so that the rest of the codes can just assume you have GPU and work with it.
   StationaryDist=StationaryDist_FHorz_CPU(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,pi_z,Parameters,simoptions);
   return
end

%% Exogenous shock grids
if simoptions.alreadygridvals==0
    if isfield(simoptions,'z_grid')
        % things like experienceassetz and experienceassetze require z_gridvals_J
        % simoptions.experienceassete does not require z_gridvals_J, but we do need to build simoptions.e_gridvals_J
        [z_gridvals_J, pi_z_J, simoptions]=ExogShockSetup_FHorz(n_z,simoptions.z_grid,pi_z,N_j,Parameters,simoptions,3,simoptions.jequaloneDist_usergrids); % KeepOriginalGrid, so that jequaloneDist as a function can be given the user's own z_grid
    elseif simoptions.experienceassete>=1
        % Only pi_z_J for any z in the model [and we don't have simoptions.z_grid, so cannot just create even though we don't need)
        [~, pi_z_J, simoptions]=ExogShockSetup_FHorz(n_z,[],pi_z,N_j,Parameters,simoptions,2,0);
        % But need both for e
        [~, ~, simoptions]=ExogShockSetup_FHorz(0,[],pi_z,N_j,Parameters,simoptions,3,0);
    else
        % This is the default
        % Internally, only ever use age-dependent joint-grids (makes all the code much easier to write)
        [~, pi_z_J, simoptions]=ExogShockSetup_FHorz(n_z,[],pi_z,N_j,Parameters,simoptions,2,0);
        % note: output z_gridvals_J, pi_z_J, and simoptions.e_gridvals_J, simoptions.pi_e_J
        %
        % size(z_gridvals_J)=[prod(n_z),length(n_z),N_j]
        % size(pi_z_J)=[prod(n_z),prod(n_z),N_j-1], last dim is N_j if vfoptions.V_Jplus1 is used
        % size(e_gridvals_J)=[prod(n_e),length(n_e),N_j]
        % size(pi_e_J)=[prod(n_e),N_j], last dim is N_j+1 if vfoptions.V_Jplus1 is used
        % If no z, then z_gridvals_J=[] and pi_z_J=[]
        % If no e, then e_gridvals_J=[] and pi_e_J=[]
    end
elseif simoptions.alreadygridvals==1
    if isfield(simoptions,'z_grid')
        z_gridvals_J=simoptions.z_grid;
    end
    pi_z_J=pi_z;
end

%% Semi-exogenous shock gridvals and pi
N_semiz=prod(simoptions.n_semiz);
if simoptions.alreadygridvals_semiexo==0
    if N_semiz>0
        % Internally, only ever use age-dependent joint-grids (makes all the code much easier to write)
        if simoptions.experienceassetsemiz>=1 || simoptions.residualasset>=1
            % experienceassetsemiz drives the asset off semiz, so the agent-dist side needs semiz_gridvals_J (flag=3 builds it);
            % residualasset evaluates rprimeFn(d,a1prime,a1,semiz,...), so it needs semiz_gridvals_J too;
            % gather pi_semiz_J back to cpu (as flag=2 would) since the dist iteration runs on cpu
            simoptions=SemiExogShockSetup_FHorz(n_d,N_j,simoptions.d_grid,Parameters,simoptions,3);
            simoptions.pi_semiz_J=gather(simoptions.pi_semiz_J);
        else
            simoptions=SemiExogShockSetup_FHorz(n_d,N_j,simoptions.d_grid,Parameters,simoptions,2);
        end
        % output: simoptions.semiz_gridvals_J, simoptions.pi_semiz_J
        % size(semiz_gridvals_J)=[prod(n_z),length(n_z),N_j]
        % size(pi_semiz_J)=[prod(n_semiz),prod(n_semiz),prod(n_dsemiz),N_j]
        % If no semiz, then simoptions just does not contain these field
    end
end

%% If age one distribution is input as a function, then evaluate it
% Note: we might need to update z_grid based on ExogShockFn, so this has to come after the pi_z section
if isa(jequaloneDist, 'function_handle')
    jequaloneDistFn=jequaloneDist;
    clear jequaloneDist
    % figure out any parameters
    temp=getAnonymousFnInputNames(jequaloneDistFn);
    if length(temp)>4 % first 4 are a_grid,z_grid,n_a,n_z
        jequaloneDistFnParamNames={temp{5:end}}; % the first inputs will always be (a_grid,z_grid,n_a,n_z,...)
    else
        jequaloneDistFnParamNames={};
    end
    jequaloneParamsCell={};
    for pp=1:length(jequaloneDistFnParamNames)
        jequaloneParamsCell{pp}=Parameters.(jequaloneDistFnParamNames{pp});
    end
    % make sure a_grid and z_grid have been put in simoptions
    if ~isfield(simoptions,'a_grid')
        error('When using jequaloneDist as a function you must put a_grid into simoptions.a_grid')
    elseif ~isfield(simoptions,'z_grid')
        error('When using jequaloneDist as a function you must put z_grid into simoptions.z_grid')
    end

    if simoptions.jequaloneDist_usergrids==1
        % Give jequaloneDist the z_grid in the form the user input, at age j=1 (which is the age jequaloneDist is for)
        if ~isfield(simoptions,'user_z_grid')
            error('When using simoptions.jequaloneDist_usergrids=1 the user z_grid must be in simoptions.user_z_grid (it is created by ExogShockSetup_FHorz with KeepOriginalGrid=1)')
        end
        jequaloneDist=jequaloneDistFn(simoptions.a_grid,simoptions.user_z_grid(:,:,1),n_a,n_z,jequaloneParamsCell{:});
    else
        jequaloneDist=jequaloneDistFn(simoptions.a_grid,z_gridvals_J,n_a,n_z,jequaloneParamsCell{:});
    end
end

% Check that the age one distribution is of mass one
if abs(sum(jequaloneDist(:))-1)>10^(-9)
    error('The jequaloneDist must be of mass one')
end

%% If jequaloneDist is for an age other than j=1, or the distribution is only wanted up to an age before N_j
if simoptions.lastDistAge<simoptions.jequaloneDistAge || simoptions.lastDistAge>N_j
    error('simoptions.lastDistAge must be between simoptions.jequaloneDistAge and N_j')
end
if simoptions.jequaloneDistAge>1 || simoptions.lastDistAge<N_j
    if exist('z_gridvals_J','var')
        simoptions.z_gridvals_J=z_gridvals_J; % StationaryDist_FHorz_altj0 needs to slice it by age
    end
    StationaryDist=StationaryDist_FHorz_altj0(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,pi_z_J,Parameters,simoptions);
    return
end

%%
if N_semiz>0
    if ~isfield(simoptions,'l_dsemiz')
        simoptions.l_dsemiz=1; % by default, just one decision variable is used for the semi-exo state
    end
end


%% Non-standard endogenous states
if simoptions.experienceasset>=1
    if ~isfield(simoptions,'l_dexperienceasset')
        simoptions.l_dexperienceasset=1; % by default, only one decision variable influences the experienceasset
    end
    if N_semiz==0
        StationaryDist=StationaryDist_FHorz_ExpAsset(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,pi_z_J,Parameters,simoptions);
        return
    else
        StationaryDist=StationaryDist_FHorz_ExpAssetSemiExo(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,simoptions.n_semiz,n_z,N_j,simoptions.pi_semiz_J,pi_z_J,Parameters,simoptions);
        return
    end
end
if simoptions.experienceassetu>=1
    if ~isfield(simoptions,'l_dexperienceassetu')
        simoptions.l_dexperienceassetu=1; % by default, only one decision variable influences the experienceasset
    end
    if N_semiz==0
        StationaryDist=StationaryDist_FHorz_ExpAssetu(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,pi_z_J,Parameters,simoptions);
        return

    else
        StationaryDist=StationaryDist_FHorz_ExpAssetuSemiExo(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,simoptions.n_semiz,n_z,N_j,simoptions.pi_semiz_J,pi_z_J,Parameters,simoptions);
        return
    end
end
if simoptions.experienceassete>=1
    if ~isfield(simoptions,'l_dexperienceassete')
        simoptions.l_dexperienceassete=1; % by default, only one decision variable influences the experienceassete
    end
    if N_semiz==0
        StationaryDist=StationaryDist_FHorz_ExpAssete(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,pi_z_J,Parameters,simoptions);
        return
    else
        StationaryDist=StationaryDist_FHorz_ExpAsseteSemiExo(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,simoptions.n_semiz,n_z,N_j,simoptions.pi_semiz_J,pi_z_J,Parameters,simoptions);
        return
    end
end
if simoptions.experienceassetz>=1
    if ~isfield(simoptions,'l_dexperienceassetz')
        simoptions.l_dexperienceassetz=1; % by default, only one decision variable influences the experienceassetz
    end
    if N_semiz==0
        StationaryDist=StationaryDist_FHorz_ExpAssetz(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,z_gridvals_J,pi_z_J,Parameters,simoptions);
        return
    else
        StationaryDist=StationaryDist_FHorz_ExpAssetzSemiExo(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,simoptions.n_semiz,n_z,N_j,simoptions.pi_semiz_J,z_gridvals_J,pi_z_J,Parameters,simoptions);
        return
    end
end
if simoptions.experienceassetsemiz>=1
    % semiz is always present (it drives the experience asset)
    if ~isfield(simoptions,'l_dexperienceassetsemiz')
        simoptions.l_dexperienceassetsemiz=1; % by default, only one decision variable influences the experienceassetsemiz
    end
    StationaryDist=StationaryDist_FHorz_ExpAssetsemiz(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,simoptions.n_semiz,n_z,N_j,simoptions.pi_semiz_J,simoptions.semiz_gridvals_J,pi_z_J,Parameters,simoptions);
    return
end
if simoptions.experienceassetze>=1
    if ~isfield(simoptions,'l_dexperienceassetze')
        simoptions.l_dexperienceassetze=1; % by default, only one decision variable influences the experienceassetze
    end
    if N_semiz==0
        StationaryDist=StationaryDist_FHorz_ExpAssetze(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,z_gridvals_J,pi_z_J,Parameters,simoptions);
        return
    else
        StationaryDist=StationaryDist_FHorz_ExpAssetzeSemiExo(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,simoptions.n_semiz,n_z,N_j,simoptions.pi_semiz_J,z_gridvals_J,pi_z_J,Parameters,simoptions);
        return
    end
end
if simoptions.riskyasset==1
    if ~isfield(simoptions,'refine_d')
        warning('Using simoptions.riskyasset=1 without setting simoptions.refine_d is outdated behaviour, it is strongly recommended you set simoptions.refine_d')
    end

    if N_semiz==0
        StationaryDist=StationaryDist_FHorz_RiskyAsset(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,pi_z_J,Parameters,simoptions);
        return
    else
        StationaryDist=StationaryDist_FHorz_RiskyAssetSemiExo(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,simoptions.n_semiz,n_z,N_j,simoptions.pi_semiz_J,pi_z_J,Parameters,simoptions);
        return
    end
end
if simoptions.residualasset==1
    StationaryDist=StationaryDist_FHorz_ResidAsset(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,n_z,N_j,z_gridvals_J,pi_z_J,Parameters,simoptions);
    return
end



%% Standard endogenous states
if N_semiz>0
    StationaryDist=StationaryDist_FHorz_SemiExo(jequaloneDist,AgeWeightParamNames,Policy,n_d,n_a,simoptions.n_semiz,n_z,N_j,simoptions.pi_semiz_J,pi_z_J,Parameters,simoptions);
    return
end





%% Now we are just left with the baseline: standard endogenous state, with/without markov z and with/without iid e

%% Key to understanding the below is to notice that the agent distribution evolves according to aprime, but d is irrelevant
% So the code is just cleaning up Policy_aprime, and then goes to the appropriate iteration command based on what shocks are in the model

if prod(n_d)==0
    l_d=0;
else
    l_d=length(n_d);
end
l_a=length(n_a);

N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(simoptions.n_e);

% Deal with the no z and no e first (as it needs different shapes to the rest)
if N_z==0 && N_e==0
    jequaloneDist=gpuArray(jequaloneDist); % make sure it is on gpu
    jequaloneDist=reshape(jequaloneDist,[N_a,1]);
    Policy=reshape(Policy,[size(Policy,1),N_a,N_j]);

    % Policy_aprime
    if l_a==1 % one endo state
        Policy_aprime=Policy(l_d+1,:,:);
    elseif l_a==2 % two endo states
        Policy_aprime=Policy(l_d+1,:,:)+n_a(1)*(Policy(l_d+2,:,:)-1);
    elseif l_a==3 % three endo states
        Policy_aprime=Policy(l_d+1,:,:)+n_a(1)*(Policy(l_d+2,:,:)-1)+n_a(1)*n_a(2)*(Policy(l_d+3,:,:)-1);
    elseif l_a==4 % four endo states
        Policy_aprime=Policy(l_d+1,:,:)+n_a(1)*(Policy(l_d+2,:,:)-1)+n_a(1)*n_a(2)*(Policy(l_d+3,:,:)-1)+n_a(1)*n_a(2)*n_a(3)*(Policy(l_d+4,:,:)-1);
    else
        error('Not yet implemented standard endogenous states with length(n_a)>4')
    end
    Policy_aprime=shiftdim(Policy_aprime,1);

    if simoptions.gridinterplayer==0
        StationaryDist=StationaryDist_FHorz_Iteration_noz_raw(jequaloneDist,AgeWeightParamNames,Policy_aprime,N_a,N_j,Parameters,simoptions.gpusparse);
    elseif simoptions.gridinterplayer==1
        % (a,1,j)
        Policy_aprime=reshape(Policy_aprime,[N_a,1,N_j]);
        Policy_aprime=repmat(Policy_aprime,1,2,1);
        PolicyProbs=ones([N_a,2,N_j],'gpuArray');
        % Policy_aprime(:,1,:) lower grid point for a1 is unchanged
        Policy_aprime(:,2,:)=Policy_aprime(:,2,:)+1; % add one to a1, to get upper grid point

        % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
        L2index=Policy(end-1,:,:); % L2 index (end-1 because end is L2flag)
        L2flag=Policy(end,:,:);
        L2index(L2flag==1)=1;                        % force all weight to lower grid point
        L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
        aprimeProbs_upper=reshape(shiftdim((L2index-1)/(simoptions.ngridinterp+1),1),[N_a,1,N_j]); % probability of upper grid point
        PolicyProbs(:,1,:)=PolicyProbs(:,1,:).*(1-aprimeProbs_upper); % lower a1
        PolicyProbs(:,2,:)=PolicyProbs(:,2,:).*aprimeProbs_upper; % upper a1

        StationaryDist=StationaryDist_FHorz_Iteration_nProbs_noz_raw(jequaloneDist,AgeWeightParamNames,Policy_aprime,PolicyProbs,2,N_a,N_j,Parameters,simoptions.gpusparse);
    end
else
    if N_z==0
        n_ze=simoptions.n_e;
        N_ze=N_e;
    elseif N_e==0
        n_ze=n_z;
        N_ze=N_z;
    else % neither is zero
        n_ze=[n_z,simoptions.n_e];
        N_ze=N_z*N_e;
    end
    jequaloneDist=gpuArray(jequaloneDist); % make sure it is on gpu
    jequaloneDist=reshape(jequaloneDist,[N_a*N_ze,1]);
    Policy=reshape(Policy,[size(Policy,1),N_a,N_ze,N_j]);

    % Policy_aprime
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
    Policy_aprime=shiftdim(Policy_aprime,1);


    %%
    if simoptions.gridinterplayer==0
        if N_z==0 && N_e==0 % handled separately above
            % StationaryDist=StationaryDist_FHorz_Iteration_noz_raw(jequaloneDist,AgeWeightParamNames,Policy_aprime,N_a,N_j,Parameters);
        elseif N_e==0 % just z
            StationaryDist=StationaryDist_FHorz_Iteration_raw(jequaloneDist,AgeWeightParamNames,Policy_aprime,N_a,N_z,N_j,pi_z_J,Parameters,simoptions.gpusparse);
        elseif N_z==0 % just e
            StationaryDist=StationaryDist_FHorz_Iteration_noz_e_raw(jequaloneDist,AgeWeightParamNames,Policy_aprime,N_a,N_e,N_j,simoptions.pi_e_J,Parameters,simoptions.gpusparse);
        else % both z and e
            StationaryDist=StationaryDist_FHorz_Iteration_e_raw(jequaloneDist,AgeWeightParamNames,Policy_aprime,N_a,N_z,N_e,N_j,pi_z_J,simoptions.pi_e_J,Parameters,simoptions.gpusparse);
        end
    elseif simoptions.gridinterplayer==1
        % (a,z,1,j)
        Policy_aprime=reshape(Policy_aprime,[N_a,N_ze,1,N_j]);
        Policy_aprime=repmat(Policy_aprime,1,1,2,1);
        PolicyProbs=ones([N_a,N_ze,2,N_j],'gpuArray');
        % Policy_aprime(:,:,1,:) lower grid point for a1 is unchanged
        Policy_aprime(:,:,2,:)=Policy_aprime(:,:,2,:)+1; % add one to a1, to get upper grid point

        % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
        L2index=Policy(end-1,:,:,:); % L2 index (end-1 because end is L2flag)
        L2flag=Policy(end,:,:,:);
        L2index(L2flag==1)=1;                        % force all weight to lower grid point
        L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
        aprimeProbs_upper=reshape(shiftdim((L2index-1)/(simoptions.ngridinterp+1),1),[N_a,N_ze,1,N_j]); % probability of upper grid point
        PolicyProbs(:,:,1,:)=PolicyProbs(:,:,1,:).*(1-aprimeProbs_upper); % lower a1
        PolicyProbs(:,:,2,:)=PolicyProbs(:,:,2,:).*aprimeProbs_upper; % upper a1

        if N_z==0 && N_e==0 % handled separately above
            % StationaryDist=StationaryDist_FHorz_Iteration_nProbs_noz_raw(jequaloneDist,AgeWeightParamNames,Policy_aprime,PolicyProbs,2,N_a,N_j,Parameters);
        elseif N_e==0 % just z
            StationaryDist=StationaryDist_FHorz_Iteration_nProbs_raw(jequaloneDist,AgeWeightParamNames,Policy_aprime,PolicyProbs,2,N_a,N_z,N_j,pi_z_J,Parameters,simoptions.gpusparse);
        elseif N_z==0 % just e
            StationaryDist=StationaryDist_FHorz_Iteration_nProbs_noz_e_raw(jequaloneDist,AgeWeightParamNames,Policy_aprime,PolicyProbs,2,N_a,N_e,N_j,simoptions.pi_e_J,Parameters,simoptions.gpusparse);
        else % both z and e
            StationaryDist=StationaryDist_FHorz_Iteration_nProbs_e_raw(jequaloneDist,AgeWeightParamNames,Policy_aprime,PolicyProbs,2,N_a,N_z,N_e,N_j,pi_z_J,simoptions.pi_e_J,Parameters,simoptions.gpusparse);
        end
    end
end


if N_z==0 && N_e==0
    if simoptions.outputkron==0
        StationaryDist=reshape(StationaryDist,[n_a,N_j]);
    else
        % If 1 then leave output in Kron form
        StationaryDist=reshape(StationaryDist,[N_a,N_j]);
    end
else
    if simoptions.outputkron==0
        StationaryDist=reshape(StationaryDist,[n_a,n_ze,N_j]);
    else
        % If 1 then leave output in Kron form
        StationaryDist=reshape(StationaryDist,[N_a,N_ze,N_j]);
    end
end

end
