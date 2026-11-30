function AgentDistPath=AgentDistOnTransPath_FHorz_SemiExo(AgentDist_initial, jequaloneDist, PolicyPath, AgeWeights, AgeWeights_T, n_d, n_a, n_z, n_e, N_j, pi_z_J, pi_z_J_sim, pi_e_J, pi_e_J_sim, T, Parameters, PricePathNames, ParamPath, ParamPathNames, ParamPathSizeVec, transpathoptions, simoptions)
% Agent distribution along the transition path, with a semi-exogenous state.
% The semi-exogenous transition (semiz->semiz') depends on the decision d2, so it is folded into the
% single-step iteration (cannot be a fixed markov step). semiz and z are treated as the composite
% bothze=(semiz,z,e) with semiz indexing fastest.
% Note: called from AgentDistOnTransPath_Case1_FHorz before its (non-semiz) reshapes, so this command
% does its own reshaping of AgentDist_initial/jequaloneDist/PolicyPath.

if ~isfield(simoptions,'gpusparse')
    simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
end

n_semiz=simoptions.n_semiz;
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_e=prod(n_e);

if ~isscalar(n_a)
    error('Transition paths with semi-exogenous states only allow a single endogenous state (cannot have length(n_a)>1)')
end

%% bothze composite
if N_z==0
    if N_e==0
        n_bothze=n_semiz; N_bothze=N_semiz;
    else
        n_bothze=[n_semiz,n_e]; N_bothze=N_semiz*N_e;
    end
else
    if N_e==0
        n_bothze=[n_semiz,n_z]; N_bothze=N_semiz*N_z;
    else
        n_bothze=[n_semiz,n_z,n_e]; N_bothze=N_semiz*N_z*N_e;
    end
end

%% Set up the semi-exogenous state (transition probabilities depend on d2)
if ~isfield(simoptions,'d_grid')
    error('To use a semi-exogenous state in AgentDistOnTransPath you must provide simoptions.d_grid')
end
[~,pi_semiz_J,~,transpathoptions,simoptions]=SemiExogShockSetup_FHorz_TPath(n_d,N_j,simoptions.d_grid,Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,T,transpathoptions,simoptions,struct(),2);
% pi_semiz_J is [N_semiz,N_semiz',N_dsemiz,N_j-1] standard form (on cpu); when
% transpathoptions.semizpathtrivial=0 the per-period transpathoptions.pi_semiz_J_sim_T is also built

% Decision variables: split into d1 (standard) and d2 (those determining the semi-exogenous transition), as made by the setup
l_d=length(n_d);
l_d1=l_d-simoptions.l_dsemiz;
N_dsemiz=simoptions.setup_semiexo.N_dsemiz;


%% pi_e_J [N_e,N_j] is used by the slowOLG raws; pi_e_J_sim (with N_asemiz) by the fastOLG raws.
% For fastOLG the passed-in pi_e_J is the value-fn form (not [N_e,N_j]), so build pi_e_J_sim from the generic
% pi_e_J_sim (the agent-dist form [N_a*(N_j-1)(*N_z),N_e]) by repelem (valid: pi_e is constant within each age block).
if N_e>0
    if simoptions.fastOLG==1
        pi_e_J_sim=gpuArray(repelem(gather(pi_e_J_sim),N_semiz,1)); % [N_a*(N_j-1)(*N_z),N_e] -> [N_asemiz*(N_j-1)(*N_z),N_e]
    else
        pi_e_J=gather(pi_e_J); % [N_e,N_j]
    end
end

%% N_probs and grid interpolation layer
N_probs=1;
if simoptions.gridinterplayer==1
    N_probs=2;
end

%% Reshape PolicyPath to [npol,N_a,N_bothze,N_j,T]
% Policy_aprime and Policy_dsemiexo (and PolicyProbs for GI) are built inside the loops over t below, from one period
% of PolicyPath at a time, so no operation is ever done on a whole-path array (a single permute of a whole-path gpuArray
% of 12 GB was seen to return zeros)
PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),N_a,N_bothze,N_j,T]);
if simoptions.l_dsemiz>2
    error('simoptions.l_dsemiz>2 not yet implemented for AgentDistOnTransPath with semiz')
end

%% Reshape AgentDist_initial to [N_a*N_bothze,N_j], get age weights, check
AgentDist_initial=gpuArray(reshape(AgentDist_initial,[N_a*N_bothze,N_j]));
AgeWeights_initial=sum(AgentDist_initial,1); % [1,N_j]
if transpathoptions.ageweightstrivial==1
    if max(abs(AgeWeights_initial-AgeWeights'))>10^(-9)
        error('AgeWeights differs from the weights implicit in the initial agent distribution')
    end
elseif max(abs(AgeWeights_initial(:)-AgeWeights_T(:,1)))>10^(-9)
    % The age weights are on the ParamPath, so period 1 aggregates use their first period. If the initial agent
    % distribution has other age weights, those are not used (it is normalised within each age first), which
    % is legitimate if the population is meant to jump at the start of the path, but is more often a mistake.
    warning('AgentDistOnTransPath_Case1_FHorz: the age weights in period 1 of the ParamPath differ from those implicit in the initial agent distribution, by up to %g. Period 1 uses the ParamPath ones; the initial distribution is only used within each age.',max(abs(AgeWeights_initial(:)-AgeWeights_T(:,1))))
end

%% jequaloneDist (only the constant case is supported)
jequaloneDist=gpuArray(reshape(jequaloneDist,[N_a*N_bothze,1]));

%% Iterate the agent distribution along the path
if simoptions.fastOLG==0
    %% slowOLG: AgentDist panel is [N_a*N_bothze,N_j]
    AgentDistPath=zeros(N_a*N_bothze,N_j,T,'gpuArray');
    AgentDist=AgentDist_initial./AgeWeights_initial; % remove age weights
    AgentDistPath(:,:,1)=AgentDist;
    for tt=1:T-1
        if transpathoptions.semizpathtrivial==0
            pi_semiz_J=transpathoptions.pi_semiz_J_sim_T(:,:,:,:,tt); % standard form (semiz,semiz',d2,j)
        end
        % z and e varying over the path (as in TransitionPath_FHorz_substeps_Step3tt_IterAgentDist_SemiExo)
        if N_z>0 && transpathoptions.zpathtrivial==0
            pi_z_J=transpathoptions.pi_z_J_T(:,:,:,tt); % (z,z',j) standard form
        end
        if N_e>0 && transpathoptions.epathtrivial==0
            pi_e_J=gather(transpathoptions.pi_e_J_T(:,:,tt)); % [N_e,N_j]
        end
        % This period's Policy_aprime (single endogenous state, so just the aprime index in 1..N_a) and
        % Policy_dsemiexo (the d2 index: l_dsemiz decision variables, immediately after the l_d1 standard ones)
        PolicyPath_tt=PolicyPath(:,:,:,:,tt);
        Policy_aprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,:),[N_a*N_bothze,N_j]);
        if simoptions.l_dsemiz==1
            Policy_dsemiexo_tt=reshape(PolicyPath_tt(l_d1+1,:,:,:),[N_a*N_bothze,N_j]);
        elseif simoptions.l_dsemiz==2
            Policy_dsemiexo_tt=reshape(PolicyPath_tt(l_d1+1,:,:,:)+n_d(l_d1+1)*(PolicyPath_tt(l_d1+2,:,:,:)-1),[N_a*N_bothze,N_j]);
        end
        if simoptions.gridinterplayer==1
            % Build lower/upper aprime points and the corresponding probabilities (from the L2 index)
            % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
            L2index=PolicyPath_tt(end-1,:,:,:); % L2 index (end-1 because end is L2flag)
            L2flag=PolicyPath_tt(end,:,:,:);
            L2index(L2flag==1)=1;                        % force all weight to lower grid point
            L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
            aprimeProbs_upper=reshape((L2index-1)/(simoptions.ngridinterp+1),[N_a*N_bothze,1,N_j]); % prob of upper grid point
            Policy_aprime_tt=reshape(Policy_aprime_tt,[N_a*N_bothze,1,N_j]);
            Policy_aprime_tt=repmat(Policy_aprime_tt,1,2,1);
            Policy_aprime_tt(:,2,:)=Policy_aprime_tt(:,2,:)+1; % upper grid point
            PolicyProbs_tt=ones([N_a*N_bothze,2,N_j],'gpuArray');
            PolicyProbs_tt(:,1,:)=1-aprimeProbs_upper; % lower
            PolicyProbs_tt(:,2,:)=aprimeProbs_upper; % upper
        end
        if simoptions.gridinterplayer==0
            if N_z==0 && N_e==0
                AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_SemiExo_noz_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,N_dsemiz,N_a,N_semiz,N_j,pi_semiz_J,jequaloneDist,simoptions.gpusparse);
            elseif N_e==0
                AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_SemiExo_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,N_dsemiz,N_a,N_semiz,N_z,N_j,pi_semiz_J,pi_z_J,jequaloneDist,simoptions.gpusparse);
            elseif N_z==0
                AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_SemiExo_noz_e_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,N_dsemiz,N_a,N_semiz,N_e,N_j,pi_semiz_J,pi_e_J,jequaloneDist,simoptions.gpusparse);
            else
                AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_SemiExo_e_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,N_dsemiz,N_a,N_semiz,N_z,N_e,N_j,pi_semiz_J,pi_z_J,pi_e_J,jequaloneDist,simoptions.gpusparse);
            end
        else % gridinterplayer==1
            if N_z==0 && N_e==0
                AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_SemiExo_noz_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,PolicyProbs_tt,N_probs,N_dsemiz,N_a,N_semiz,N_j,pi_semiz_J,jequaloneDist,simoptions.gpusparse);
            elseif N_e==0
                AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_SemiExo_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,PolicyProbs_tt,N_probs,N_dsemiz,N_a,N_semiz,N_z,N_j,pi_semiz_J,pi_z_J,jequaloneDist,simoptions.gpusparse);
            elseif N_z==0
                AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_SemiExo_noz_e_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,PolicyProbs_tt,N_probs,N_dsemiz,N_a,N_semiz,N_e,N_j,pi_semiz_J,pi_e_J,jequaloneDist,simoptions.gpusparse);
            else
                AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_SemiExo_e_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,PolicyProbs_tt,N_probs,N_dsemiz,N_a,N_semiz,N_z,N_e,N_j,pi_semiz_J,pi_z_J,pi_e_J,jequaloneDist,simoptions.gpusparse);
            end
        end
        AgentDistPath(:,:,tt+1)=AgentDist;
    end
    AgentDistPath=AgentDistPath.*shiftdim(AgeWeights_T,-1); % put in the age weights
    AgentDistPath=reshape(AgentDistPath,[n_a,n_bothze,N_j,T]);

else
    %% fastOLG: convert AgentDist_initial and jequaloneDist to the fast layout, iterate, reapply age weights
    AgentDist_noweights=AgentDist_initial./AgeWeights_initial; % [N_a*N_bothze,N_j], remove age weights
    % reshape to [N_a,N_bothz,(N_e),N_j] then permute so that the order is (a,j,bothz) with e in trailing columns,
    % bothz=(semiz,z): the same layout as without semiz, with bothz in place of z (the fastOLG SemiExo dist raws store it so)
    N_bothzfast=N_semiz*max(N_z,1);
    if N_e==0
        AgentDist=reshape(permute(reshape(AgentDist_noweights,[N_a,N_bothzfast,N_j]),[1,3,2]),[N_a*N_j*N_bothzfast,1]);
        jequalOneDist=reshape(jequaloneDist,[N_a*N_bothzfast,1]); % listed (a,semiz,(z)); the raws place it at j=1
        AgentDistPath=zeros(N_a*N_j*N_bothzfast,T,'gpuArray');
    else
        AgentDist=reshape(permute(reshape(AgentDist_noweights,[N_a,N_bothzfast,N_e,N_j]),[1,4,2,3]),[N_a*N_j*N_bothzfast,N_e]);
        jequalOneDist=reshape(jequaloneDist,[N_a*N_bothzfast*N_e,1]); % listed (a,semiz,(z),e); the raws place it at j=1
        AgentDistPath=zeros(N_a*N_j*N_bothzfast,N_e,T,'gpuArray');
    end
    if N_z==0 && N_e==0
        AgentDistPath(:,1)=AgentDist;
    elseif N_e==0
        AgentDistPath(:,1)=AgentDist;
    else
        AgentDistPath(:,:,1)=AgentDist;
    end

    for tt=1:T-1
        if transpathoptions.semizpathtrivial==0
            pi_semiz_J=transpathoptions.pi_semiz_J_sim_T(:,:,:,:,tt); % standard form (semiz,semiz',d2,j)
        end
        % z and e varying over the path (as in TransitionPath_FHorz_substeps_Step3tt_IterAgentDist_SemiExo)
        if N_z>0 && transpathoptions.zpathtrivial==0
            pi_z_J_sim=transpathoptions.pi_z_J_sim_T{tt};
        end
        if N_e>0 && transpathoptions.epathtrivial==0
            pi_e_J_sim=gpuArray(repelem(gather(transpathoptions.pi_e_J_sim_T(:,:,tt)),N_semiz,1)); % expanded to N_asemiz, as above
        end
        % This period's Policy_aprime (single endogenous state, so just the aprime index in 1..N_a) and
        % Policy_dsemiexo (the d2 index: l_dsemiz decision variables, immediately after the l_d1 standard ones)
        PolicyPath_tt=PolicyPath(:,:,:,:,tt);
        Policy_aprime_tt=reshape(PolicyPath_tt(l_d+1,:,:,:),[N_a*N_bothze,N_j]);
        if simoptions.l_dsemiz==1
            Policy_dsemiexo_tt=reshape(PolicyPath_tt(l_d1+1,:,:,:),[N_a*N_bothze,N_j]);
        elseif simoptions.l_dsemiz==2
            Policy_dsemiexo_tt=reshape(PolicyPath_tt(l_d1+1,:,:,:)+n_d(l_d1+1)*(PolicyPath_tt(l_d1+2,:,:,:)-1),[N_a*N_bothze,N_j]);
        end
        if simoptions.gridinterplayer==1
            % Build lower/upper aprime points and the corresponding probabilities (from the L2 index)
            % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
            L2index=PolicyPath_tt(end-1,:,:,:); % L2 index (end-1 because end is L2flag)
            L2flag=PolicyPath_tt(end,:,:,:);
            L2index(L2flag==1)=1;                        % force all weight to lower grid point
            L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
            aprimeProbs_upper=reshape((L2index-1)/(simoptions.ngridinterp+1),[N_a*N_bothze,1,N_j]); % prob of upper grid point
            Policy_aprime_tt=reshape(Policy_aprime_tt,[N_a*N_bothze,1,N_j]);
            Policy_aprime_tt=repmat(Policy_aprime_tt,1,2,1);
            Policy_aprime_tt(:,2,:)=Policy_aprime_tt(:,2,:)+1; % upper grid point
            PolicyProbs_tt=ones([N_a*N_bothze,2,N_j],'gpuArray');
            PolicyProbs_tt(:,1,:)=1-aprimeProbs_upper; % lower
            PolicyProbs_tt(:,2,:)=aprimeProbs_upper; % upper
        end
        if simoptions.gridinterplayer==0
            if N_z==0 && N_e==0
                AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_SemiExo_noz_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,N_dsemiz,N_a,N_semiz,N_j,pi_semiz_J,jequalOneDist,simoptions.gpusparse);
                AgentDistPath(:,tt+1)=AgentDist;
            elseif N_e==0
                AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_SemiExo_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,N_dsemiz,N_a,N_semiz,N_z,N_j,pi_semiz_J,pi_z_J_sim,jequalOneDist,simoptions.gpusparse);
                AgentDistPath(:,tt+1)=AgentDist;
            elseif N_z==0
                AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_SemiExo_noz_e_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,N_dsemiz,N_a,N_semiz,N_e,N_j,pi_semiz_J,pi_e_J_sim,jequalOneDist,simoptions.gpusparse);
                AgentDistPath(:,:,tt+1)=AgentDist;
            else
                AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_SemiExo_e_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,N_dsemiz,N_a,N_semiz,N_z,N_e,N_j,pi_semiz_J,pi_z_J_sim,pi_e_J_sim,jequalOneDist,simoptions.gpusparse);
                AgentDistPath(:,:,tt+1)=AgentDist;
            end
        else % gridinterplayer==1
            if N_z==0 && N_e==0
                AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_SemiExo_noz_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,PolicyProbs_tt,N_probs,N_dsemiz,N_a,N_semiz,N_j,pi_semiz_J,jequalOneDist,simoptions.gpusparse);
                AgentDistPath(:,tt+1)=AgentDist;
            elseif N_e==0
                AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_SemiExo_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,PolicyProbs_tt,N_probs,N_dsemiz,N_a,N_semiz,N_z,N_j,pi_semiz_J,pi_z_J_sim,jequalOneDist,simoptions.gpusparse);
                AgentDistPath(:,tt+1)=AgentDist;
            elseif N_z==0
                AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_SemiExo_noz_e_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,PolicyProbs_tt,N_probs,N_dsemiz,N_a,N_semiz,N_e,N_j,pi_semiz_J,pi_e_J_sim,jequalOneDist,simoptions.gpusparse);
                AgentDistPath(:,:,tt+1)=AgentDist;
            else
                AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_SemiExo_e_raw(AgentDist,Policy_dsemiexo_tt,Policy_aprime_tt,PolicyProbs_tt,N_probs,N_dsemiz,N_a,N_semiz,N_z,N_e,N_j,pi_semiz_J,pi_z_J_sim,pi_e_J_sim,jequalOneDist,simoptions.gpusparse);
                AgentDistPath(:,:,tt+1)=AgentDist;
            end
        end
    end

    % Put the age weights back in, and reshape to output [n_a,n_bothze,N_j,T]
    if N_e==0
        AgentDistPath=AgentDistPath.*repmat(repelem(AgeWeights_T,N_a,1),N_bothzfast,1); % [N_a*N_j*N_bothz,T]
        AgentDistPath=reshape(AgentDistPath,[N_a,N_j,N_bothzfast,T]);
        AgentDistPathStd=zeros(N_a,N_bothzfast,N_j,T,'gpuArray');
        for tt=1:T % (a,j,bothz) to (a,bothz,j), one period at a time (a single permute of a whole-path gpuArray of 12 GB was seen to return zeros)
            AgentDistPathStd(:,:,:,tt)=permute(AgentDistPath(:,:,:,tt),[1,3,2]);
        end
        AgentDistPath=AgentDistPathStd;
        clear AgentDistPathStd
        AgentDistPath=reshape(AgentDistPath,[n_a,n_bothze,N_j,T]);
    else
        AgentDistPath=AgentDistPath.*repmat(repelem(reshape(AgeWeights_T,[N_j,1,T]),N_a,1),N_bothzfast,1); % [N_a*N_j*N_bothz,N_e,T]
        AgentDistPath=reshape(AgentDistPath,[N_a,N_j,N_bothzfast,N_e,T]);
        AgentDistPathStd=zeros(N_a,N_bothzfast,N_e,N_j,T,'gpuArray');
        for tt=1:T % (a,j,bothz,e) to (a,bothz,e,j), one period at a time (a single permute of a whole-path gpuArray of 12 GB was seen to return zeros)
            AgentDistPathStd(:,:,:,:,tt)=permute(AgentDistPath(:,:,:,:,tt),[1,3,4,2]);
        end
        AgentDistPath=AgentDistPathStd;
        clear AgentDistPathStd
        AgentDistPath=reshape(AgentDistPath,[n_a,n_bothze,N_j,T]);
    end
end

end
