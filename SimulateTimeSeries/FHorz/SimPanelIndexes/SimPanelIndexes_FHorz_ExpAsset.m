function SimPanel=SimPanelIndexes_FHorz_ExpAsset(InitialDist,Policy,n_d,n_a,n_z,N_j,pi_z_J, Parameters, simoptions)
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

%% Experience asset
n_d2=n_d(end); % decision variable that controls experience asset
l_d2=length(n_d2); % wouldn't be here if no d2
% if length(n_d)>2
    % n_d1=n_d(1:end-2);
    % l_d1=length(n_d1);
% else
    % n_d1=0;
    % l_d1=0;
% end

%% Setup related to experience asset
% Split endogenous assets into the standard ones and the experience asset
l_a2=simoptions.experienceasset; % l_a2 = number of a2 (experience-asset) dims
if length(n_a)<=l_a2
    n_a1=0;
    l_a1=0;
    N_a1=0;
else
    n_a1=n_a(1:end-l_a2);
    l_a1=length(n_a1);
    N_a1=prod(n_a1);
end
n_a2=n_a(end-l_a2+1:end); % the last l_a2 dims are the experience asset

if ~isfield(simoptions,'aprimeFn')
    error('To use an experience asset you must define simoptions.aprimeFn')
end
if isfield(simoptions,'a_grid')
    a2_grid=simoptions.a_grid(sum(n_a1)+1:end);
else
    error('To use an experience asset you must define simoptions.a_grid')
end
if isfield(simoptions,'d_grid')
    d_grid=simoptions.d_grid;
else
    error('To use an experience asset you must define simoptions.d_grid')
end


% aprimeFnParamNames in same fashion
% l_d2=length(n_d2);
% l_a2 is set above, from simoptions.experienceasset
temp=getAnonymousFnInputNames(simoptions.aprimeFn);
if length(temp)>(l_d2+l_a2+(l_a2>=2))
    aprimeFnParamNames={temp{l_d2+l_a2+(l_a2>=2)+1:end}}; % the first inputs are (d2,a2), plus the 'whicha' selector when l_a2>=2
else
    aprimeFnParamNames={};
end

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

if N_bothze==0
    Policy=reshape(Policy,[size(Policy,1),N_a,1,N_j]);
else
    Policy=reshape(Policy,[size(Policy,1),N_a,N_bothze,N_j]);
end

%% expasset transitions
% Policy is currently about d and a1prime. Convert it to being about aprime
% as that is what we need for simulation, and we can then just send it to standard Case1 commands.
N_probs=2^l_a2; % 2 points (lower and upper index) per dimension of a2
Policy_aprime=zeros(N_a,max(1,N_bothze),N_probs,N_j,'gpuArray');
PolicyProbs=zeros(N_a,max(1,N_bothze),N_probs,N_j,'gpuArray'); % third dimension indexes the interpolation corners
whichisdforexpasset=length(n_d);  % is just saying which is the decision variable that influences the experience asset (it is the 'last' decision variable)
for jj=1:N_j
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [aprimeIndexes, aprimeProbs]=CreateaprimePolicyExperienceAsset(Policy(:,:,:,jj),simoptions.aprimeFn, whichisdforexpasset, n_d, n_a1,n_a2, N_bothze, d_grid, a2_grid, aprimeFnParamsVec);
    % Note: aprimeIndexes and aprimeProbs are both [N_a,N_bothze]
    % Note: aprimeIndexes is always the 'lower' point (the upper points are just aprimeIndexes+1), and the aprimeProbs are the probability of this lower point (prob of upper point is just 1 minus this).

    if l_a2==1
        if l_a1==0
            Policy_aprime(:,:,1,jj)=aprimeIndexes;
            Policy_aprime(:,:,2,jj)=aprimeIndexes+1;
        elseif l_a1==1 % experience asset and one other asset
            Policy_aprime(:,:,1,jj)=shiftdim(Policy(l_d+1,:,:,jj),1)+n_a(1)*(aprimeIndexes-1);
            Policy_aprime(:,:,2,jj)=Policy_aprime(:,:,1,jj)+n_a(1);
        elseif l_a1==2 % experience asset and two other assets
            Policy_aprime(:,:,1,jj)=shiftdim(Policy(l_d+1,:,:,jj),1)+n_a(1)*(shiftdim(Policy(l_d+2,:,:,jj),1)-1)+prod(n_a(1:2))*(aprimeIndexes-1);
            Policy_aprime(:,:,2,jj)=Policy_aprime(:,:,1,jj)+prod(n_a(1:2));
        else
            error('Not yet implemented experience asset with more than two standard assets')
        end
        PolicyProbs(:,:,1,jj)=aprimeProbs;
        PolicyProbs(:,:,2,jj)=1-aprimeProbs;
    else
        % l_a2==2: aprimeIndexes/aprimeProbs are [N_a,l_a2,N_bothze] per-dim factored.
        % Kron-fold to N_probs=4 corners (mirrors StationaryDist_FHorz_ExpAsset_noz).
        n_a2_1=n_a2(1);
        loIdx_1=reshape(aprimeIndexes(:,1,:),[N_a,max(1,N_bothze)]);
        loIdx_2=reshape(aprimeIndexes(:,2,:),[N_a,max(1,N_bothze)]);
        prob_1=reshape(aprimeProbs(:,1,:),[N_a,max(1,N_bothze)]);
        prob_2=reshape(aprimeProbs(:,2,:),[N_a,max(1,N_bothze)]);
        if l_a1==0
            a1primeIndexes=[];
        elseif l_a1==1
            a1primeIndexes=shiftdim(Policy(l_d+1,:,:,jj),1);
        elseif l_a1==2
            a1primeIndexes=shiftdim(Policy(l_d+1,:,:,jj),1)+n_a(1)*(shiftdim(Policy(l_d+2,:,:,jj),1)-1);
        else
            error('Not yet implemented experience asset with more than two standard assets')
        end
        bits=[0 0; 1 0; 0 1; 1 1];
        for c=1:N_probs
            b1=bits(c,1); b2=bits(c,2);
            a2_kron=(loIdx_1+b1)+n_a2_1*((loIdx_2+b2)-1);
            if l_a1==0
                Policy_aprime(:,:,c,jj)=a2_kron;
            else
                Policy_aprime(:,:,c,jj)=a1primeIndexes+N_a1*(a2_kron-1);
            end
            p1=prob_1; if b1==1, p1=1-p1; end
            p2=prob_2; if b2==1, p2=1-p2; end
            PolicyProbs(:,:,c,jj)=p1.*p2;
        end
    end
end

if simoptions.gridinterplayer==1
    % The interpolation layer adds the two a1prime grid points: duplicate the a2 corners, the
    % first N_probs keeping the lower a1 point and the next N_probs taking the upper one.
    Policy_aprime=repmat(Policy_aprime,1,1,2,1);
    PolicyProbs=repmat(PolicyProbs,1,1,2,1);
    % Policy_aprime(:,:,1:N_probs,:) lower grid point for a1 is unchanged
    Policy_aprime(:,:,N_probs+1:2*N_probs,:)=Policy_aprime(:,:,N_probs+1:2*N_probs,:)+1; % add one to a1, to get upper grid point (a1 is the fastest-varying dim of the aprime index)

    % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
    L2index=Policy(end-1,:,:,:); % L2 index (end-1 because end is L2flag)
    L2flag=Policy(end,:,:,:);
    L2index(L2flag==1)=1;                        % force all weight to lower grid point
    L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
    aprimeProbs_upper=reshape(shiftdim((L2index-1)/(simoptions.ngridinterp+1),1),[N_a,max(1,N_bothze),1,N_j]); % probability of upper grid point
    PolicyProbs(:,:,1:N_probs,:)=PolicyProbs(:,:,1:N_probs,:).*(1-aprimeProbs_upper); % lower a1
    PolicyProbs(:,:,N_probs+1:2*N_probs,:)=PolicyProbs(:,:,N_probs+1:2*N_probs,:).*aprimeProbs_upper; % upper a1
    N_probs=2*N_probs;
end
CumPolicyProbs=cumsum(PolicyProbs,3);

%% Simulations are done on gpu (loop over ages, vectorised over the simulations)
Policy_aprime=gpuArray(Policy_aprime);
CumPolicyProbs=gpuArray(CumPolicyProbs);

%% First do the case without e variables, otherwise do with e variables
if N_z==0
    if N_e==0  % No z, No e
        Policy_aprime=reshape(Policy_aprime,[N_a,N_probs,N_j]);
        CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_probs,N_j]);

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
        N_probs_sim=size(CumPolicyProbs,2); % number of points the policy puts probability on
        for jj=jjstart:jjend
            SimPanel(:,jj,1)=currstate_a;
            if jj<jjend
                started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
                currstate_ind=currstate_a;
                probindex=min(1+sum(CumPolicyProbs(currstate_ind+N_a*(0:1:N_probs_sim-1)+N_a*N_probs_sim*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_probs,N_j]
                aprime=Policy_aprime(currstate_ind+N_a*(probindex-1)+N_a*N_probs_sim*(jj-1));
                currstate_a(started)=aprime(started);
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
        Policy_aprime=reshape(Policy_aprime,[N_a,N_e,N_probs,N_j]);
        CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_e,N_probs,N_j]);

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
        N_probs_sim=size(CumPolicyProbs,3); % number of points the policy puts probability on
        for jj=jjstart:jjend
            SimPanel(:,jj,1)=currstate_a;
            SimPanel(:,jj,2)=currstate_e;
            if jj<jjend
                started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
                currstate_ind=currstate_a+N_a*(currstate_e-1); % index of the current (a,e) on [N_a,N_e]
                probindex=min(1+sum(CumPolicyProbs(currstate_ind+N_a*N_e*(0:1:N_probs_sim-1)+N_a*N_e*N_probs_sim*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_e,N_probs,N_j]
                aprime=Policy_aprime(currstate_ind+N_a*N_e*(probindex-1)+N_a*N_e*N_probs_sim*(jj-1));
                eprime=min(1+sum(cumsumpi_e_J(:,jj+1)'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e); % the e realized in period jj+1
                currstate_a(started)=aprime(started);
                currstate_e(started)=eprime(started);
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
        Policy_aprime=reshape(Policy_aprime,[N_a,N_z,N_probs,N_j]);
        CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_z,N_probs,N_j]);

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
        N_probs_sim=size(CumPolicyProbs,3); % number of points the policy puts probability on
        for jj=jjstart:jjend
            SimPanel(:,jj,1)=currstate_a;
            SimPanel(:,jj,2)=currstate_z;
            if jj<jjend
                started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
                currstate_ind=currstate_a+N_a*(currstate_z-1); % index of the current (a,z) on [N_a,N_z]
                probindex=min(1+sum(CumPolicyProbs(currstate_ind+N_a*N_z*(0:1:N_probs_sim-1)+N_a*N_z*N_probs_sim*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_z,N_probs,N_j]
                aprime=Policy_aprime(currstate_ind+N_a*N_z*(probindex-1)+N_a*N_z*N_probs_sim*(jj-1));
                zprime=min(1+sum(cumsumpi_z_J(currstate_z,:,jj)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                currstate_a(started)=aprime(started);
                currstate_z(started)=zprime(started);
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
        Policy_aprime=reshape(Policy_aprime,[N_a,N_z,N_e,N_probs,N_j]);
        CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_z,N_e,N_probs,N_j]);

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
        N_probs_sim=size(CumPolicyProbs,4); % number of points the policy puts probability on
        for jj=jjstart:jjend
            SimPanel(:,jj,1)=currstate_a;
            SimPanel(:,jj,2)=currstate_z;
            SimPanel(:,jj,3)=currstate_e;
            if jj<jjend
                started=(initialage<=jj); % before their initial age the simulations hold their seedpoint
                currstate_ind=currstate_a+N_a*(currstate_z-1)+N_a*N_z*(currstate_e-1); % index of the current (a,z,e) on [N_a,N_z,N_e]
                probindex=min(1+sum(CumPolicyProbs(currstate_ind+N_a*N_z*N_e*(0:1:N_probs_sim-1)+N_a*N_z*N_e*N_probs_sim*(jj-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_z,N_e,N_probs,N_j]
                aprime=Policy_aprime(currstate_ind+N_a*N_z*N_e*(probindex-1)+N_a*N_z*N_e*N_probs_sim*(jj-1));
                zprime=min(1+sum(cumsumpi_z_J(currstate_z,:,jj)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                eprime=min(1+sum(cumsumpi_e_J(:,jj+1)'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e); % the e realized in period jj+1
                currstate_a(started)=aprime(started);
                currstate_z(started)=zprime(started);
                currstate_e(started)=eprime(started);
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



