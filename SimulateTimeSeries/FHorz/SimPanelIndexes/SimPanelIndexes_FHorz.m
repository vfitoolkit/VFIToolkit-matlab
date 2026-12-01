function SimPanel=SimPanelIndexes_FHorz(InitialDist,Policy,n_d,n_a,n_z,N_j,pi_z_J, simoptions)
% InitialDist should be on cpu, output is on cpu
% The simulation is done on the gpu: loop over ages, vectorised over the simoptions.numbersims simulations
%
% Intended to be called from SimPanelValues_FHorz_Case1()

N_a=prod(n_a);
l_a=length(n_a);

N_z=prod(n_z);
if N_z>0
    l_z=length(n_z);
    cumsumpi_z_J=cumsum(gpuArray(pi_z_J),2); % [N_z,N_zprime,N_j]
else
    l_z=0;
end
N_e=prod(simoptions.n_e);
if N_e==0
    l_e=0;
else
    l_e=length(simoptions.n_e);
    cumsumpi_e_J=cumsum(gpuArray(simoptions.pi_e_J),1); % [N_e,N_j]
end

cumsumInitialDistVec=cumsum(InitialDist(:))/sum(InitialDist(:)); % Note: by using (:) I can ignore what the original dimensions were

%%
if N_z==0
    if N_e==0
        N_bothze=0;
    else
        N_bothze=N_e;
    end
else
    if N_e==0
        N_bothze=N_z;
    else
        N_bothze=N_z*N_e;
    end
end

Policy_aprime=KronPolicyIndexes_forSimPanelIndexes(Policy,n_d,n_a,N_bothze,N_j,simoptions);

if N_bothze==0
    if simoptions.gridinterplayer==1
        % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
        L2index=reshape(Policy_aprime(2,:,:),[N_a,1,N_j]); % L2 index
        L2flag=reshape(Policy_aprime(3,:,:),[N_a,1,N_j]);
        L2index(L2flag==1)=1;                        % force all weight to lower grid point
        L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
        CumPolicyProbs=ones([N_a,2,N_j]);
        CumPolicyProbs(:,1,:)=1-(L2index-1)/(simoptions.ngridinterp+1); % prob of lower index
        % CumPolicyProbs(:,2,:) just leave this as ones
        Policy_aprime=repmat(reshape(Policy_aprime(1,:,:),[N_a,1,N_j]),1,2,1); % lower grid index
        Policy_aprime(:,2,:)=Policy_aprime(:,2,:)+1; % upper grid index
    end
else
    if simoptions.gridinterplayer==1
        % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
        L2index=reshape(Policy_aprime(2,:,:,:),[N_a,N_bothze,1,N_j]); % L2 index
        L2flag=reshape(Policy_aprime(3,:,:,:),[N_a,N_bothze,1,N_j]);
        L2index(L2flag==1)=1;                        % force all weight to lower grid point
        L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
        CumPolicyProbs=ones([N_a,N_bothze,2,N_j]);
        CumPolicyProbs(:,:,1,:)=1-(L2index-1)/(simoptions.ngridinterp+1); % prob of lower index
        % CumPolicyProbs(:,:,2,:) just leave this as ones
        Policy_aprime=repmat(reshape(Policy_aprime(1,:,:,:),[N_a,N_bothze,1,N_j]),1,1,2,1); % lower grid index
        Policy_aprime(:,:,2,:)=Policy_aprime(:,:,2,:)+1; % upper grid index
    end
end


%% Simulations are done on gpu
Policy_aprime=gpuArray(Policy_aprime);
if simoptions.gridinterplayer==1
    CumPolicyProbs=gpuArray(CumPolicyProbs);
end

%% First do the case without e variables, otherwise do with e variables
if N_z==0
    if N_e==0  % No z, No e
        if simoptions.gridinterplayer==0
            Policy_aprime=reshape(Policy_aprime,[N_a,N_j]);
        elseif simoptions.gridinterplayer==1
            Policy_aprime=reshape(Policy_aprime,[N_a,2,N_j]);
            CumPolicyProbs=reshape(CumPolicyProbs,[N_a,2,N_j]);
        end

        % Get seedpoints from InitialDist
        if simoptions.lowmemory==0
            seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
        else % simoptions.lowmemory==1
            seedpointind=zeros(1,simoptions.numbersims);
            parfor ii=1:simoptions.numbersims
                [~,ind_ii]=max(cumsumInitialDistVec>rand(1,1));
                seedpointind(ii)=ind_ii;
            end
        end
        if numel(InitialDist)==N_a % Has just been given for age j=1
            seedpoints=[ind2sub_vec_homemade(N_a,seedpointind'),ones(simoptions.numbersims,1)];
        else  % Distribution across ages as well
            seedpoints=[ind2sub_vec_homemade([N_a,N_j],seedpointind')]; %,ones(simoptions.numbersims,1)];
        end
        seedpoints=gather(floor(seedpoints)); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.

        % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
        % Simulate: loop over ages, vectorised over the simulations. Each simulation is recorded from its initial age for
        % simoptions.simperiods periods (or to N_j); before its initial age it just holds its seedpoint.
        initialage=seedpoints(:,2); % j in (a,j)
        lastage=min(initialage+simoptions.simperiods,N_j);
        jjstart=min(initialage);
        jjend=max(lastage);
        initialage=gpuArray(initialage);
        lastage=gpuArray(lastage);
        currstate_a=gpuArray(seedpoints(:,1));
        SimPanel=nan(simoptions.numbersims,N_j,2,'gpuArray'); % (ii,j,[a,j])
        if simoptions.gridinterplayer==0
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                if jj<jjend
                    started=(initialage<=jj);
                    aprime=Policy_aprime(currstate_a+N_a*(jj-1));
                    currstate_a(started)=aprime(started);
                end
            end
        elseif simoptions.gridinterplayer==1
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                if jj<jjend
                    started=(initialage<=jj);
                    probindex=1+(CumPolicyProbs(currstate_a+N_a*2*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray')); % CumPolicyProbs is [N_a,2,N_j]; lower grid point if the draw is below the prob of the lower index
                    aprime=Policy_aprime(currstate_a+N_a*(probindex-1)+N_a*2*(jj-1));
                    currstate_a(started)=aprime(started);
                end
            end
        end
        SimPanel(:,:,2)=repmat(1:N_j,simoptions.numbersims,1); % j
        SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,2))=NaN; % only ages initialage to lastage are recorded
        SimPanel=gather(permute(SimPanel,[3,2,1])); % [2,N_j,numbersims]

        if simoptions.simpanelindexkron==0 % Convert results out of kron
            SimPanelKron=reshape(SimPanel,[2,N_j*simoptions.numbersims]);
            SimPanel=nan(l_a+1,N_j*simoptions.numbersims); % (a,j)

            SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
            SimPanel(end,:)=SimPanelKron(2,:); % j

            SimPanel=reshape(SimPanel,[l_a+1,N_j,simoptions.numbersims]);
        end

    else  % No z, with e
        if simoptions.gridinterplayer==0
            Policy_aprime=reshape(Policy_aprime,[N_a,N_e,N_j]);
        elseif simoptions.gridinterplayer==1
            Policy_aprime=reshape(Policy_aprime,[N_a,N_e,2,N_j]);
            CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_e,2,N_j]);
        end

        % Get seedpoints from InitialDist
        if simoptions.lowmemory==0
            seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
        else % simoptions.lowmemory==1
            seedpointind=zeros(1,simoptions.numbersims);
            parfor ii=1:simoptions.numbersims
                [~,ind_ii]=max(cumsumInitialDistVec>rand(1,1));
                seedpointind(ii)=ind_ii;
            end
        end
        if numel(InitialDist)==N_a*N_e % Has just been given for age j=1
            seedpoints=[ind2sub_vec_homemade([N_a,N_e],seedpointind'),ones(simoptions.numbersims,1)];
        else  % Distribution across ages as well
            seedpoints=[ind2sub_vec_homemade([N_a,N_e,N_j],seedpointind'),ones(simoptions.numbersims,1)];
        end
        seedpoints=gather(floor(seedpoints)); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.

        % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
        % Simulate: loop over ages, vectorised over the simulations. Each simulation is recorded from its initial age for
        % simoptions.simperiods periods (or to N_j); before its initial age it just holds its seedpoint.
        initialage=seedpoints(:,3); % j in (a,e,j)
        lastage=min(initialage+simoptions.simperiods,N_j);
        jjstart=min(initialage);
        jjend=max(lastage);
        initialage=gpuArray(initialage);
        lastage=gpuArray(lastage);
        currstate_a=gpuArray(seedpoints(:,1));
        currstate_e=gpuArray(seedpoints(:,2));
        SimPanel=nan(simoptions.numbersims,N_j,3,'gpuArray'); % (ii,j,[a,e,j])
        if simoptions.gridinterplayer==0
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_e;
                if jj<jjend
                    started=(initialage<=jj);
                    aprime=Policy_aprime(currstate_a+N_a*(currstate_e-1)+N_a*N_e*(jj-1));
                    eprime=min(1+sum(cumsumpi_e_J(:,jj+1)'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e); % the e realized in period jj+1
                    currstate_a(started)=aprime(started);
                    currstate_e(started)=eprime(started);
                end
            end
        elseif simoptions.gridinterplayer==1
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_e;
                if jj<jjend
                    started=(initialage<=jj);
                    probindex=1+(CumPolicyProbs(currstate_a+N_a*(currstate_e-1)+N_a*N_e*2*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray')); % CumPolicyProbs is [N_a,N_e,2,N_j]; lower grid point if the draw is below the prob of the lower index
                    aprime=Policy_aprime(currstate_a+N_a*(currstate_e-1)+N_a*N_e*(probindex-1)+N_a*N_e*2*(jj-1));
                    eprime=min(1+sum(cumsumpi_e_J(:,jj+1)'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e); % the e realized in period jj+1
                    currstate_a(started)=aprime(started);
                    currstate_e(started)=eprime(started);
                end
            end
        end
        SimPanel(:,:,3)=repmat(1:N_j,simoptions.numbersims,1); % j
        SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,3))=NaN; % only ages initialage to lastage are recorded
        SimPanel=gather(permute(SimPanel,[3,2,1])); % [3,N_j,numbersims]

        if simoptions.simpanelindexkron==0 % Convert results out of kron
            SimPanelKron=reshape(SimPanel,[3,N_j*simoptions.numbersims]);
            SimPanel=nan(l_a+l_e+1,N_j*simoptions.numbersims); % (a,e,j)

            SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
            SimPanel(l_a+1:l_a+l_e,:)=ind2sub_vec_homemade(simoptions.n_e,SimPanelKron(2,:)')'; % e
            SimPanel(end,:)=SimPanelKron(3,:); % j

            SimPanel=reshape(SimPanel,[l_a+l_e+1,N_j,simoptions.numbersims]);
        else
            % All exogenous states together
            % Only e, so already is
        end
    end
else % N_z>0
    if N_e==0 % z, no e
        if simoptions.gridinterplayer==0
            Policy_aprime=reshape(Policy_aprime,[N_a,N_z,N_j]);
        elseif simoptions.gridinterplayer==1
            Policy_aprime=reshape(Policy_aprime,[N_a,N_z,2,N_j]);
            CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_z,2,N_j]);
        end

        % Get seedpoints from InitialDist
        if simoptions.lowmemory==0
            seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
        else % simoptions.lowmemory==1
            seedpointind=zeros(1,simoptions.numbersims);
            parfor ii=1:simoptions.numbersims
                [~,ind_ii]=max(cumsumInitialDistVec>rand(1,1));
                seedpointind(ii)=ind_ii;
            end
        end
        if numel(InitialDist)==N_a*N_z % Has just been given for age j=1
            seedpoints=[ind2sub_vec_homemade([N_a,N_z],seedpointind'),ones(simoptions.numbersims,1)];
        else  % Distribution across ages as well
            seedpoints=[ind2sub_vec_homemade([N_a,N_z,N_j],seedpointind')]; %,ones(simoptions.numbersims,1)];
        end
        seedpoints=gather(floor(seedpoints)); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.

        % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
        % Simulate: loop over ages, vectorised over the simulations. Each simulation is recorded from its initial age for
        % simoptions.simperiods periods (or to N_j); before its initial age it just holds its seedpoint.
        initialage=seedpoints(:,3); % j in (a,z,j)
        lastage=min(initialage+simoptions.simperiods,N_j);
        jjstart=min(initialage);
        jjend=max(lastage);
        initialage=gpuArray(initialage);
        lastage=gpuArray(lastage);
        currstate_a=gpuArray(seedpoints(:,1));
        currstate_z=gpuArray(seedpoints(:,2));
        SimPanel=nan(simoptions.numbersims,N_j,3,'gpuArray'); % (ii,j,[a,z,j])
        if simoptions.gridinterplayer==0
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_z;
                if jj<jjend
                    started=(initialage<=jj);
                    aprime=Policy_aprime(currstate_a+N_a*(currstate_z-1)+N_a*N_z*(jj-1));
                    zprime=min(1+sum(cumsumpi_z_J(currstate_z,:,jj)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                    currstate_a(started)=aprime(started);
                    currstate_z(started)=zprime(started);
                end
            end
        elseif simoptions.gridinterplayer==1
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_z;
                if jj<jjend
                    started=(initialage<=jj);
                    probindex=1+(CumPolicyProbs(currstate_a+N_a*(currstate_z-1)+N_a*N_z*2*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray')); % CumPolicyProbs is [N_a,N_z,2,N_j]; lower grid point if the draw is below the prob of the lower index
                    aprime=Policy_aprime(currstate_a+N_a*(currstate_z-1)+N_a*N_z*(probindex-1)+N_a*N_z*2*(jj-1));
                    zprime=min(1+sum(cumsumpi_z_J(currstate_z,:,jj)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                    currstate_a(started)=aprime(started);
                    currstate_z(started)=zprime(started);
                end
            end
        end
        SimPanel(:,:,3)=repmat(1:N_j,simoptions.numbersims,1); % j
        SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,3))=NaN; % only ages initialage to lastage are recorded
        SimPanel=gather(permute(SimPanel,[3,2,1])); % [3,N_j,numbersims]

        if simoptions.simpanelindexkron==0 % Convert results out of kron
            SimPanelKron=reshape(SimPanel,[3,N_j*simoptions.numbersims]);
            SimPanel=nan(l_a+l_z+1,N_j*simoptions.numbersims); % (a,z,j)

            SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
            SimPanel(l_a+1:l_a+l_z,:)=ind2sub_vec_homemade(n_z,SimPanelKron(2,:)')'; % z
            SimPanel(end,:)=SimPanelKron(3,:); % j

            SimPanel=reshape(SimPanel,[l_a+l_z+1,N_j,simoptions.numbersims]);
        else
            % All exogenous states together
            % Only z, so already is
        end


    else % z and e
        if simoptions.gridinterplayer==0
            Policy_aprime=reshape(Policy_aprime,[N_a,N_z,N_e,N_j]);
        elseif simoptions.gridinterplayer==1
            Policy_aprime=reshape(Policy_aprime,[N_a,N_z,N_e,2,N_j]);
            CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_z,N_e,2,N_j]);
        end

        % Get seedpoints from InitialDist
        if simoptions.lowmemory==0
            seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
        else % simoptions.lowmemory==1
            seedpointind=zeros(1,simoptions.numbersims);
            parfor ii=1:simoptions.numbersims
                [~,ind_ii]=max(cumsumInitialDistVec>rand(1,1));
                seedpointind(ii)=ind_ii;
            end
        end
        if numel(InitialDist)==N_a*N_z*N_e % Has just been given for age j=1
            seedpoints=[ind2sub_vec_homemade([N_a,N_z,N_e],seedpointind'),ones(simoptions.numbersims,1)];
        else  % Distribution across ages as well
            seedpoints=[ind2sub_vec_homemade([N_a,N_z,N_e,N_j],seedpointind'),ones(simoptions.numbersims,1)];
        end
        seedpoints=gather(floor(seedpoints)); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.

        % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
        % Simulate: loop over ages, vectorised over the simulations. Each simulation is recorded from its initial age for
        % simoptions.simperiods periods (or to N_j); before its initial age it just holds its seedpoint.
        initialage=seedpoints(:,4); % j in (a,z,e,j)
        lastage=min(initialage+simoptions.simperiods,N_j);
        jjstart=min(initialage);
        jjend=max(lastage);
        initialage=gpuArray(initialage);
        lastage=gpuArray(lastage);
        currstate_a=gpuArray(seedpoints(:,1));
        currstate_z=gpuArray(seedpoints(:,2));
        currstate_e=gpuArray(seedpoints(:,3));
        SimPanel=nan(simoptions.numbersims,N_j,4,'gpuArray'); % (ii,j,[a,z,e,j])
        if simoptions.gridinterplayer==0
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_z;
                SimPanel(:,jj,3)=currstate_e;
                if jj<jjend
                    started=(initialage<=jj);
                    aprime=Policy_aprime(currstate_a+N_a*(currstate_z-1)+N_a*N_z*(currstate_e-1)+N_a*N_z*N_e*(jj-1));
                    zprime=min(1+sum(cumsumpi_z_J(currstate_z,:,jj)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                    eprime=min(1+sum(cumsumpi_e_J(:,jj+1)'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e); % the e realized in period jj+1
                    currstate_a(started)=aprime(started);
                    currstate_z(started)=zprime(started);
                    currstate_e(started)=eprime(started);
                end
            end
        elseif simoptions.gridinterplayer==1
            for jj=jjstart:jjend
                SimPanel(:,jj,1)=currstate_a;
                SimPanel(:,jj,2)=currstate_z;
                SimPanel(:,jj,3)=currstate_e;
                if jj<jjend
                    started=(initialage<=jj);
                    probindex=1+(CumPolicyProbs(currstate_a+N_a*(currstate_z-1)+N_a*N_z*(currstate_e-1)+N_a*N_z*N_e*2*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray')); % CumPolicyProbs is [N_a,N_z,N_e,2,N_j]; lower grid point if the draw is below the prob of the lower index
                    aprime=Policy_aprime(currstate_a+N_a*(currstate_z-1)+N_a*N_z*(currstate_e-1)+N_a*N_z*N_e*(probindex-1)+N_a*N_z*N_e*2*(jj-1));
                    zprime=min(1+sum(cumsumpi_z_J(currstate_z,:,jj)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                    eprime=min(1+sum(cumsumpi_e_J(:,jj+1)'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e); % the e realized in period jj+1
                    currstate_a(started)=aprime(started);
                    currstate_z(started)=zprime(started);
                    currstate_e(started)=eprime(started);
                end
            end
        end
        SimPanel(:,:,4)=repmat(1:N_j,simoptions.numbersims,1); % j
        SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,4))=NaN; % only ages initialage to lastage are recorded
        SimPanel=gather(permute(SimPanel,[3,2,1])); % [4,N_j,numbersims]

        if simoptions.simpanelindexkron==0 % Convert results out of kron
            SimPanelKron=reshape(SimPanel,[4,N_j*simoptions.numbersims]);
            SimPanel=nan(l_a+l_z+l_e+1,N_j*simoptions.numbersims); % (a,z,e,j)

            SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
            SimPanel(l_a+1:l_a+l_z,:)=ind2sub_vec_homemade(n_z,SimPanelKron(2,:)')'; % z
            SimPanel(l_a+l_z+1:l_a+l_z+l_e,:)=ind2sub_vec_homemade(simoptions.n_e,SimPanelKron(3,:)')'; % e
            SimPanel(end,:)=SimPanelKron(4,:); % j

            SimPanel=reshape(SimPanel,[l_a+l_z+l_e+1,N_j,simoptions.numbersims]);
        else
            % All exogenous states together
            SimPanel(2,:,:)=SimPanel(2,:,:)+N_z*(SimPanel(3,:,:)-1); % put z and e together
            SimPanel(3,:,:)=SimPanel(4,:,:); % move j forward
            SimPanel=SimPanel(1:3,:,:);
        end
    end
end


end



