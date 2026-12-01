function SimPanel=SimPanelIndexes_FHorz_semiz(InitialDist,Policy,n_d,n_a,n_z,N_j,pi_z_J, Parameters,simoptions)
% InitialDist should be on cpu, output is on cpu
% The simulation is done on the gpu: loop over ages, vectorised over the simoptions.numbersims simulations
%
% Intended to be called from SimPanelValues_FHorz_Case1()

N_d=prod(n_d);
if N_d>0
    l_d=length(n_d);
else
    l_d=0;
end

N_a=prod(n_a);
l_a=length(n_a);

N_z=prod(n_z);
if N_z>0
    l_z=length(n_z);
    cumsumpi_z_J=cumsum(gpuArray(pi_z_J),2);
else
    l_z=0;
end
N_e=prod(simoptions.n_e);
if N_e==0
    l_e=0;
else
    l_e=length(simoptions.n_e);
    cumsumpi_e_J=cumsum(gpuArray(simoptions.pi_e_J),1);
end

cumsumInitialDistVec=cumsum(InitialDist(:))/sum(InitialDist(:)); % Note: by using (:) I can ignore what the original dimensions were


%% Setup related to semi-exogenous state (an exogenous state whose transition probabilities depend on a decision variable)
if ~isfield(simoptions,'n_semiz')
    error('When using simoptions.SemiExoShockFn you must declare simoptions.n_semiz')
end
if ~isfield(simoptions,'semiz_grid')
    error('When using simoptions.SemiExoShockFn you must declare simoptions.semiz_grid')
end
if ~isfield(simoptions,'d_grid')
    error('When using simoptions.SemiExoShockFn you must declare simoptions.d_grid')
else
    simoptions.d_grid=gpuArray(simoptions.d_grid);
end
if ~isfield(simoptions,'l_dsemiz')
    simoptions.l_dsemiz=1; % by default, only one decision variable influences the semi-exogenous state
end
if length(n_d)>simoptions.l_dsemiz
    n_d1=n_d(1:end-simoptions.l_dsemiz);
    d1_grid=simoptions.d_grid(1:sum(n_d1));
    l_d1=length(n_d1);
else
    n_d1=0;
    d1_grid=[];
    l_d1=0;
end
N_d1=prod(n_d1);
n_d2=n_d(end-simoptions.l_dsemiz+1:end); % n_d2 is the decision variable that influences the transition probabilities of the semi-exogenous state
l_d2=length(n_d2);
d2_grid=simoptions.d_grid(sum(n_d1)+1:end);


% Internally, only ever use age-dependent joint-grids (makes all the code much easier to write)
simoptions=SemiExogShockSetup_FHorz(n_d,N_j,simoptions.d_grid,Parameters,simoptions,3);
% output: vfoptions.semiz_gridvals_J, vfoptions.pi_semiz_J
% size(semiz_gridvals_J)=[prod(n_z),length(n_z),N_j]
% size(pi_semiz_J)=[prod(n_semiz),prod(n_semiz),prod(n_dsemiz),N_j]
% If no semiz, then vfoptions just does not contain these field


% Create the transition matrix in terms of (d,zprime,z) for the semi-exogenous states for each age
n_semiz=simoptions.n_semiz; % used to convert the results out of kron
N_semiz=prod(n_semiz);
l_semiz=length(n_semiz);
cumsumpi_semiz_J=cumsum(gpuArray(simoptions.pi_semiz_J),2);


%%
if N_z==0
    if N_e==0
        N_semizze=N_semiz;
    else
        N_semizze=N_semiz*N_e;
    end
else
    if N_e==0
        N_semizze=N_semiz*N_z;
    else
        N_semizze=N_semiz*N_z*N_e;
    end
end


if N_semizze==0
    Policy=reshape(Policy,[size(Policy,1),N_a,N_j]);
else
    Policy=reshape(Policy,[size(Policy,1),N_a,N_semizze,N_j]);
end

Policy_aprime=KronPolicyIndexes_forSimPanelIndexes(Policy,n_d,n_a,N_semizze,N_j,simoptions);
if simoptions.gridinterplayer==1
    % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
    L2index=reshape(Policy_aprime(2,:,:,:),[N_a,N_semizze,1,N_j]); % L2 index
    L2flag=reshape(Policy_aprime(3,:,:,:),[N_a,N_semizze,1,N_j]);
    L2index(L2flag==1)=1;                        % force all weight to lower grid point
    L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
    CumPolicyProbs=ones([N_a,N_semizze,2,N_j]);
    CumPolicyProbs(:,:,1,:)=1-(L2index-1)/(simoptions.ngridinterp+1); % prob of lower index
    % CumPolicyProbs(:,:,2,:) just leave this as ones
    Policy_aprime=repmat(reshape(Policy_aprime(1,:,:,:),[N_a,N_semizze,1,N_j]),1,1,2,1); % lower grid index
    Policy_aprime(:,:,2,:)=Policy_aprime(:,:,2,:)+1; % upper grid index
end

%% Policy_dsemiexo

% d2 is the variable relevant for the semi-exogenous asset.
if l_d2==1
    Policy_dsemiexo=Policy(l_d1+1,:,:,:);
elseif l_d2==2
    Policy_dsemiexo=Policy(l_d1+1,:,:,:)+n_d(l_d1+1)*(Policy(l_d1+2,:,:,:)-1);
elseif l_d2==3
    Policy_dsemiexo=Policy(l_d1+1,:,:,:)+n_d(l_d1+1)*(Policy(l_d1+2,:,:,:)-1)+n_d(l_d1+1)*n_d(l_d1+2)*(Policy(l_d1+3,:,:,:)-1);
elseif l_d2==4
    Policy_dsemiexo=Policy(l_d1+1,:,:,:)+n_d(l_d1+1)*(Policy(l_d1+2,:,:,:)-1)+n_d(l_d1+1)*n_d(l_d1+2)*(Policy(l_d1+3,:,:,:)-1)+n_d(l_d1+1)*n_d(l_d1+2)*n_d(l_d1+3)*(Policy(l_d1+4,:,:,:)-1);
end
Policy_dsemiexo=shiftdim(Policy_dsemiexo,1);

%% Simulations are done on gpu (loop over ages, vectorised over the simulations)
Policy_aprime=gpuArray(Policy_aprime);
if simoptions.gridinterplayer==1
    CumPolicyProbs=gpuArray(CumPolicyProbs);
end
Policy_dsemiexo=gpuArray(Policy_dsemiexo);


%% Do the simulations themselves

if N_z==0
    if N_e==0  % No z, No e
        if simoptions.gridinterplayer==0
            Policy_aprime=reshape(Policy_aprime,[N_a,N_semiz,N_j]);
        elseif simoptions.gridinterplayer==1
            Policy_aprime=reshape(Policy_aprime,[N_a,N_semiz,2,N_j]);
            CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_semiz,2,N_j]);
        end
        Policy_dsemiexo=reshape(Policy_dsemiexo,[N_a,N_semiz,N_j]);

        % Get seedpoints from InitialDist
        seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
        if numel(InitialDist)==N_a*N_semiz % Has just been given for age j=1
            seedpoints=[ind2sub_vec_homemade([N_a,N_semiz],seedpointind'),ones(simoptions.numbersims,1)];
        else  % Distribution across ages as well
            seedpoints=[ind2sub_vec_homemade([N_a,N_semiz,N_j],seedpointind'),ones(simoptions.numbersims,1)];
        end
        seedpoints=gather(floor(seedpoints)); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.

        % Simulate: loop over ages, vectorised over the simulations. Each simulation is recorded from its initial age for
        % simoptions.simperiods periods (or to N_j); before its initial age it just holds its seedpoint.
        initialage=seedpoints(:,3); % j in (a,semiz,j)
        lastage=min(initialage+simoptions.simperiods,N_j);
        jjstart=min(initialage);
        jjend=max(lastage);
        initialage=gpuArray(initialage);
        lastage=gpuArray(lastage);
        currstate_a=gpuArray(seedpoints(:,1));
        currstate_semiz=gpuArray(seedpoints(:,2));
        SimPanel=nan(simoptions.numbersims,N_j,3,'gpuArray'); % (ii,j,[a,semiz,j])
        if simoptions.gridinterplayer==0
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_semiz;
                if jj<jjend
                    started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
                    currstate_ind=currstate_a+N_a*(currstate_semiz-1); % index of the current (a,semiz) on [N_a,N_semiz]
                    d2ind=Policy_dsemiexo(currstate_ind+N_a*N_semiz*(jj-1));
                    aprime=Policy_aprime(currstate_ind+N_a*N_semiz*(jj-1));
                    semizprime=min(1+sum(cumsumpi_semiz_J(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1)+N_semiz*N_semiz*size(cumsumpi_semiz_J,3)*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz_J is [N_semiz,N_semizprime,N_d2,N_j]
                    currstate_a(started)=aprime(started);
                    currstate_semiz(started)=semizprime(started);
                end
            end
        elseif simoptions.gridinterplayer==1
            N_probs_sim=size(CumPolicyProbs,3); % number of points the policy puts probability on
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_semiz;
                if jj<jjend
                    started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
                    currstate_ind=currstate_a+N_a*(currstate_semiz-1); % index of the current (a,semiz) on [N_a,N_semiz]
                    d2ind=Policy_dsemiexo(currstate_ind+N_a*N_semiz*(jj-1));
                    probindex=min(1+sum(CumPolicyProbs(currstate_ind+N_a*N_semiz*(0:1:N_probs_sim-1)+N_a*N_semiz*N_probs_sim*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_semiz,N_probs,N_j]
                    aprime=Policy_aprime(currstate_ind+N_a*N_semiz*(probindex-1)+N_a*N_semiz*N_probs_sim*(jj-1));
                    semizprime=min(1+sum(cumsumpi_semiz_J(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1)+N_semiz*N_semiz*size(cumsumpi_semiz_J,3)*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz_J is [N_semiz,N_semizprime,N_d2,N_j]
                    currstate_a(started)=aprime(started);
                    currstate_semiz(started)=semizprime(started);
                end
            end
        end
        SimPanel(:,:,3)=repmat(1:N_j,simoptions.numbersims,1); % j
        SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,3))=NaN; % only ages initialage to lastage are recorded
        SimPanel=gather(permute(SimPanel,[3,2,1])); % [3,N_j,numbersims]

        if simoptions.simpanelindexkron==0 % Convert results out of kron
            SimPanelKron=reshape(SimPanel,[3,N_j*simoptions.numbersims]);
            SimPanel=nan(l_a+l_semiz+1,N_j*simoptions.numbersims); % (a,semiz,j)

            SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
            SimPanel(l_a+1:l_a+l_semiz,:)=ind2sub_vec_homemade(n_semiz,SimPanelKron(2,:)')'; % semiz
            SimPanel(end,:)=SimPanelKron(3,:); % j

            SimPanel=reshape(SimPanel,[l_a+l_semiz+1,N_j,simoptions.numbersims]);
        else
            % All exogenous states together
            % Only semiz, so nothing to do
        end

    else % No z, e
        if simoptions.gridinterplayer==0
            Policy_aprime=reshape(Policy_aprime,[N_a,N_semiz,N_e,N_j]);
        elseif simoptions.gridinterplayer==1
            Policy_aprime=reshape(Policy_aprime,[N_a,N_semiz,N_e,2,N_j]);
            CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_semiz,N_e,2,N_j]);
        end
        Policy_dsemiexo=reshape(Policy_dsemiexo,[N_a,N_semiz,N_e,N_j]);

        % Get seedpoints from InitialDist
        seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
        if numel(InitialDist)==N_a*N_semiz*N_e % Has just been given for age j=1
            seedpoints=[ind2sub_vec_homemade([N_a,N_semiz,N_e],seedpointind'),ones(simoptions.numbersims,1)];
        else  % Distribution across ages as well
            seedpoints=[ind2sub_vec_homemade([N_a,N_semiz,N_e,N_j],seedpointind'),ones(simoptions.numbersims,1)];
        end
        seedpoints=gather(floor(seedpoints)); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.

        % Simulate: loop over ages, vectorised over the simulations. Each simulation is recorded from its initial age for
        % simoptions.simperiods periods (or to N_j); before its initial age it just holds its seedpoint.
        initialage=seedpoints(:,4); % j in (a,semiz,e,j)
        lastage=min(initialage+simoptions.simperiods,N_j);
        jjstart=min(initialage);
        jjend=max(lastage);
        initialage=gpuArray(initialage);
        lastage=gpuArray(lastage);
        currstate_a=gpuArray(seedpoints(:,1));
        currstate_semiz=gpuArray(seedpoints(:,2));
        currstate_e=gpuArray(seedpoints(:,3));
        SimPanel=nan(simoptions.numbersims,N_j,4,'gpuArray'); % (ii,j,[a,semiz,e,j])
        if simoptions.gridinterplayer==0
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_semiz;
                SimPanel(:,jj,3)=currstate_e;
                if jj<jjend
                    started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
                    currstate_ind=currstate_a+N_a*(currstate_semiz-1)+N_a*N_semiz*(currstate_e-1); % index of the current (a,semiz,e) on [N_a,N_semiz,N_e]
                    d2ind=Policy_dsemiexo(currstate_ind+N_a*N_semiz*N_e*(jj-1));
                    aprime=Policy_aprime(currstate_ind+N_a*N_semiz*N_e*(jj-1));
                    semizprime=min(1+sum(cumsumpi_semiz_J(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1)+N_semiz*N_semiz*size(cumsumpi_semiz_J,3)*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz_J is [N_semiz,N_semizprime,N_d2,N_j]
                    eprime=min(1+sum(cumsumpi_e_J(:,jj+1)'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e); % the e realized in period jj+1
                    currstate_a(started)=aprime(started);
                    currstate_semiz(started)=semizprime(started);
                    currstate_e(started)=eprime(started);
                end
            end
        elseif simoptions.gridinterplayer==1
            N_probs_sim=size(CumPolicyProbs,4); % number of points the policy puts probability on
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_semiz;
                SimPanel(:,jj,3)=currstate_e;
                if jj<jjend
                    started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
                    currstate_ind=currstate_a+N_a*(currstate_semiz-1)+N_a*N_semiz*(currstate_e-1); % index of the current (a,semiz,e) on [N_a,N_semiz,N_e]
                    d2ind=Policy_dsemiexo(currstate_ind+N_a*N_semiz*N_e*(jj-1));
                    probindex=min(1+sum(CumPolicyProbs(currstate_ind+N_a*N_semiz*N_e*(0:1:N_probs_sim-1)+N_a*N_semiz*N_e*N_probs_sim*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_semiz,N_e,N_probs,N_j]
                    aprime=Policy_aprime(currstate_ind+N_a*N_semiz*N_e*(probindex-1)+N_a*N_semiz*N_e*N_probs_sim*(jj-1));
                    semizprime=min(1+sum(cumsumpi_semiz_J(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1)+N_semiz*N_semiz*size(cumsumpi_semiz_J,3)*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz_J is [N_semiz,N_semizprime,N_d2,N_j]
                    eprime=min(1+sum(cumsumpi_e_J(:,jj+1)'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e); % the e realized in period jj+1
                    currstate_a(started)=aprime(started);
                    currstate_semiz(started)=semizprime(started);
                    currstate_e(started)=eprime(started);
                end
            end
        end
        SimPanel(:,:,4)=repmat(1:N_j,simoptions.numbersims,1); % j
        SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,4))=NaN; % only ages initialage to lastage are recorded
        SimPanel=gather(permute(SimPanel,[3,2,1])); % [4,N_j,numbersims]

        if simoptions.simpanelindexkron==0 % Convert results out of kron
            SimPanelKron=reshape(SimPanel,[4,N_j*simoptions.numbersims]);
            SimPanel=nan(l_a+l_semiz+l_e+1,N_j*simoptions.numbersims); % (a,semiz,e,j)

            SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
            SimPanel(l_a+1:l_a+l_semiz,:)=ind2sub_vec_homemade(n_semiz,SimPanelKron(2,:)')'; % semiz
            SimPanel(l_a+l_semiz+l_z+1:l_a+l_semiz+l_e,:)=ind2sub_vec_homemade(simoptions.n_e,SimPanelKron(3,:)')'; % e
            SimPanel(end,:)=SimPanelKron(4,:); % j

            SimPanel=reshape(SimPanel,[l_a+l_semiz+l_e+1,N_j,simoptions.numbersims]);
        else
            % All exogenous states together
            SimPanel(2,:,:)=SimPanel(2,:,:)+N_semiz*(SimPanel(3,:,:)-1); % put semiz and e together
            SimPanel(3,:,:)=SimPanel(4,:,:); % move j forward
            SimPanel=SimPanel(1:3,:,:);
        end
    end

else % N_z>0
    if N_e==0  % z, No e
        if simoptions.gridinterplayer==0
            Policy_aprime=reshape(Policy_aprime,[N_a,N_semiz,N_z,N_j]);
        elseif simoptions.gridinterplayer==1
            Policy_aprime=reshape(Policy_aprime,[N_a,N_semiz,N_z,2,N_j]);
            CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_semiz,N_z,2,N_j]);
        end
        Policy_dsemiexo=reshape(Policy_dsemiexo,[N_a,N_semiz,N_z,N_j]);

        % Get seedpoints from InitialDist
        seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
        if numel(InitialDist)==N_a*N_semiz*N_z % Has just been given for age j=1
            seedpoints=[ind2sub_vec_homemade([N_a,N_semiz,N_z],seedpointind'),ones(simoptions.numbersims,1)];
        else  % Distribution across ages as well
            seedpoints=[ind2sub_vec_homemade([N_a,N_semiz,N_z,N_j],seedpointind'),ones(simoptions.numbersims,1)];
        end
        seedpoints=gather(floor(seedpoints)); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.

        % Simulate: loop over ages, vectorised over the simulations. Each simulation is recorded from its initial age for
        % simoptions.simperiods periods (or to N_j); before its initial age it just holds its seedpoint.
        initialage=seedpoints(:,4); % j in (a,semiz,z,j)
        lastage=min(initialage+simoptions.simperiods,N_j);
        jjstart=min(initialage);
        jjend=max(lastage);
        initialage=gpuArray(initialage);
        lastage=gpuArray(lastage);
        currstate_a=gpuArray(seedpoints(:,1));
        currstate_semiz=gpuArray(seedpoints(:,2));
        currstate_z=gpuArray(seedpoints(:,3));
        SimPanel=nan(simoptions.numbersims,N_j,4,'gpuArray'); % (ii,j,[a,semiz,z,j])
        if simoptions.gridinterplayer==0
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_semiz;
                SimPanel(:,jj,3)=currstate_z;
                if jj<jjend
                    started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
                    currstate_ind=currstate_a+N_a*(currstate_semiz-1)+N_a*N_semiz*(currstate_z-1); % index of the current (a,semiz,z) on [N_a,N_semiz,N_z]
                    d2ind=Policy_dsemiexo(currstate_ind+N_a*N_semiz*N_z*(jj-1));
                    aprime=Policy_aprime(currstate_ind+N_a*N_semiz*N_z*(jj-1));
                    semizprime=min(1+sum(cumsumpi_semiz_J(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1)+N_semiz*N_semiz*size(cumsumpi_semiz_J,3)*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz_J is [N_semiz,N_semizprime,N_d2,N_j]
                    zprime=min(1+sum(cumsumpi_z_J(currstate_z,:,jj)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                    currstate_a(started)=aprime(started);
                    currstate_semiz(started)=semizprime(started);
                    currstate_z(started)=zprime(started);
                end
            end
        elseif simoptions.gridinterplayer==1
            N_probs_sim=size(CumPolicyProbs,4); % number of points the policy puts probability on
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_semiz;
                SimPanel(:,jj,3)=currstate_z;
                if jj<jjend
                    started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
                    currstate_ind=currstate_a+N_a*(currstate_semiz-1)+N_a*N_semiz*(currstate_z-1); % index of the current (a,semiz,z) on [N_a,N_semiz,N_z]
                    d2ind=Policy_dsemiexo(currstate_ind+N_a*N_semiz*N_z*(jj-1));
                    probindex=min(1+sum(CumPolicyProbs(currstate_ind+N_a*N_semiz*N_z*(0:1:N_probs_sim-1)+N_a*N_semiz*N_z*N_probs_sim*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_semiz,N_z,N_probs,N_j]
                    aprime=Policy_aprime(currstate_ind+N_a*N_semiz*N_z*(probindex-1)+N_a*N_semiz*N_z*N_probs_sim*(jj-1));
                    semizprime=min(1+sum(cumsumpi_semiz_J(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1)+N_semiz*N_semiz*size(cumsumpi_semiz_J,3)*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz_J is [N_semiz,N_semizprime,N_d2,N_j]
                    zprime=min(1+sum(cumsumpi_z_J(currstate_z,:,jj)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                    currstate_a(started)=aprime(started);
                    currstate_semiz(started)=semizprime(started);
                    currstate_z(started)=zprime(started);
                end
            end
        end
        SimPanel(:,:,4)=repmat(1:N_j,simoptions.numbersims,1); % j
        SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,4))=NaN; % only ages initialage to lastage are recorded
        SimPanel=gather(permute(SimPanel,[3,2,1])); % [4,N_j,numbersims]

        if simoptions.simpanelindexkron==0 % Convert results out of kron
            SimPanelKron=reshape(SimPanel,[4,N_j*simoptions.numbersims]);
            SimPanel=nan(l_a+l_semiz+l_z+1,N_j*simoptions.numbersims); % (a,semiz,z,j)

            SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
            SimPanel(l_a+1:l_a+l_semiz,:)=ind2sub_vec_homemade(n_semiz,SimPanelKron(2,:)')'; % semiz
            SimPanel(l_a+l_semiz+1:l_a+l_semiz+l_z,:)=ind2sub_vec_homemade(n_z,SimPanelKron(3,:)')'; % z
            SimPanel(end,:)=SimPanelKron(4,:); % j

            SimPanel=reshape(SimPanel,[l_a+l_semiz+l_z+1,N_j,simoptions.numbersims]);
        else
            % All exogenous states together
            SimPanel(2,:,:)=SimPanel(2,:,:)+N_semiz*(SimPanel(3,:,:)-1); % put semiz and z together
            SimPanel(3,:,:)=SimPanel(4,:,:); % move j forward
            SimPanel=SimPanel(1:3,:,:);
        end

    else % z, e
        if simoptions.gridinterplayer==0
            Policy_aprime=reshape(Policy_aprime,[N_a,N_semiz,N_z,N_e,N_j]);
        elseif simoptions.gridinterplayer==1
            Policy_aprime=reshape(Policy_aprime,[N_a,N_semiz,N_z,N_e,2,N_j]);
            CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_semiz,N_z,N_e,2,N_j]);
        end
        Policy_dsemiexo=reshape(Policy_dsemiexo,[N_a,N_semiz,N_z,N_e,N_j]);

        % Get seedpoints from InitialDist
        seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
        if numel(InitialDist)==N_a*N_semiz*N_z*N_e % Has just been given for age j=1
            seedpoints=[ind2sub_vec_homemade([N_a,N_semiz,N_z,N_e],seedpointind'),ones(simoptions.numbersims,1)];
        else  % Distribution across ages as well
            seedpoints=[ind2sub_vec_homemade([N_a,N_semiz,N_z,N_e,N_j],seedpointind'),ones(simoptions.numbersims,1)];
        end
        seedpoints=gather(floor(seedpoints)); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.

        % Simulate: loop over ages, vectorised over the simulations. Each simulation is recorded from its initial age for
        % simoptions.simperiods periods (or to N_j); before its initial age it just holds its seedpoint.
        initialage=seedpoints(:,5); % j in (a,semiz,z,e,j)
        lastage=min(initialage+simoptions.simperiods,N_j);
        jjstart=min(initialage);
        jjend=max(lastage);
        initialage=gpuArray(initialage);
        lastage=gpuArray(lastage);
        currstate_a=gpuArray(seedpoints(:,1));
        currstate_semiz=gpuArray(seedpoints(:,2));
        currstate_z=gpuArray(seedpoints(:,3));
        currstate_e=gpuArray(seedpoints(:,4));
        SimPanel=nan(simoptions.numbersims,N_j,5,'gpuArray'); % (ii,j,[a,semiz,z,e,j])
        if simoptions.gridinterplayer==0
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_semiz;
                SimPanel(:,jj,3)=currstate_z;
                SimPanel(:,jj,4)=currstate_e;
                if jj<jjend
                    started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
                    currstate_ind=currstate_a+N_a*(currstate_semiz-1)+N_a*N_semiz*(currstate_z-1)+N_a*N_semiz*N_z*(currstate_e-1); % index of the current (a,semiz,z,e) on [N_a,N_semiz,N_z,N_e]
                    d2ind=Policy_dsemiexo(currstate_ind+N_a*N_semiz*N_z*N_e*(jj-1));
                    aprime=Policy_aprime(currstate_ind+N_a*N_semiz*N_z*N_e*(jj-1));
                    semizprime=min(1+sum(cumsumpi_semiz_J(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1)+N_semiz*N_semiz*size(cumsumpi_semiz_J,3)*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz_J is [N_semiz,N_semizprime,N_d2,N_j]
                    zprime=min(1+sum(cumsumpi_z_J(currstate_z,:,jj)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                    eprime=min(1+sum(cumsumpi_e_J(:,jj+1)'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e); % the e realized in period jj+1
                    currstate_a(started)=aprime(started);
                    currstate_semiz(started)=semizprime(started);
                    currstate_z(started)=zprime(started);
                    currstate_e(started)=eprime(started);
                end
            end
        elseif simoptions.gridinterplayer==1
            N_probs_sim=size(CumPolicyProbs,5); % number of points the policy puts probability on
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_semiz;
                SimPanel(:,jj,3)=currstate_z;
                SimPanel(:,jj,4)=currstate_e;
                if jj<jjend
                    started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
                    currstate_ind=currstate_a+N_a*(currstate_semiz-1)+N_a*N_semiz*(currstate_z-1)+N_a*N_semiz*N_z*(currstate_e-1); % index of the current (a,semiz,z,e) on [N_a,N_semiz,N_z,N_e]
                    d2ind=Policy_dsemiexo(currstate_ind+N_a*N_semiz*N_z*N_e*(jj-1));
                    probindex=min(1+sum(CumPolicyProbs(currstate_ind+N_a*N_semiz*N_z*N_e*(0:1:N_probs_sim-1)+N_a*N_semiz*N_z*N_e*N_probs_sim*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_semiz,N_z,N_e,N_probs,N_j]
                    aprime=Policy_aprime(currstate_ind+N_a*N_semiz*N_z*N_e*(probindex-1)+N_a*N_semiz*N_z*N_e*N_probs_sim*(jj-1));
                    semizprime=min(1+sum(cumsumpi_semiz_J(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1)+N_semiz*N_semiz*size(cumsumpi_semiz_J,3)*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz_J is [N_semiz,N_semizprime,N_d2,N_j]
                    zprime=min(1+sum(cumsumpi_z_J(currstate_z,:,jj)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                    eprime=min(1+sum(cumsumpi_e_J(:,jj+1)'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e); % the e realized in period jj+1
                    currstate_a(started)=aprime(started);
                    currstate_semiz(started)=semizprime(started);
                    currstate_z(started)=zprime(started);
                    currstate_e(started)=eprime(started);
                end
            end
        end
        SimPanel(:,:,5)=repmat(1:N_j,simoptions.numbersims,1); % j
        SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,5))=NaN; % only ages initialage to lastage are recorded
        SimPanel=gather(permute(SimPanel,[3,2,1])); % [5,N_j,numbersims]

        if simoptions.simpanelindexkron==0 % Convert results out of kron
            SimPanelKron=reshape(SimPanel,[5,N_j*simoptions.numbersims]);
            SimPanel=nan(l_a+l_semiz+l_z+l_e+1,N_j*simoptions.numbersims); % (a,semiz,z,e,j)

            SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
            SimPanel(l_a+1:l_a+l_semiz,:)=ind2sub_vec_homemade(n_semiz,SimPanelKron(2,:)')'; % semiz
            SimPanel(l_a+l_semiz+1:l_a+l_semiz+l_z,:)=ind2sub_vec_homemade(n_z,SimPanelKron(3,:)')'; % z
            SimPanel(l_a+l_semiz+l_z+1:l_a+l_semiz+l_z+l_e,:)=ind2sub_vec_homemade(simoptions.n_e,SimPanelKron(4,:)')'; % e
            SimPanel(end,:)=SimPanelKron(5,:); % j

            SimPanel=reshape(SimPanel,[l_a+l_semiz+l_z+l_e+1,N_j,simoptions.numbersims]);
        else
            % All exogenous states together
            SimPanel(2,:,:)=SimPanel(2,:,:)+N_semiz*(SimPanel(3,:,:)-1)+N_semiz*N_z*(SimPanel(4,:,:)-1); % put semiz and z and e together
            SimPanel(3,:,:)=SimPanel(5,:,:); % move j forward
            SimPanel=SimPanel(1:3,:,:);
        end
    end
end



end



