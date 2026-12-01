function SimPanel=SimPanelIndexes_FHorz_RiskyAsset_semiz(InitialDist,Policy,n_d,n_a,n_z,N_j,pi_z_J, Parameters, simoptions)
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

%% Setup related to risky asset
if ~isfield(simoptions,'aprimeFn')
    error('To use a risky asset you must define simoptions.aprimeFn')
end
if ~isfield(simoptions,'a_grid')
    error('To use a risky asset you must define simoptions.a_grid')
end
if ~isfield(simoptions,'d_grid')
    error('To use a risky asset you must define simoptions.d_grid')
end

% Sort out decision variables, need to get those for riskyasset, and those for semiz
if ~isfield(simoptions,'refine_d')
    error('Cannot use riskyasset+semiz without setting simoptions.refine_d')
end
if length(simoptions.refine_d)>=4 && simoptions.refine_d(end)==simoptions.l_dsemiz
    if sum(simoptions.refine_d)~=length(n_d)
        error('simoptions.refine_d (and agreeing simoptions.l_dsemiz) should sum together to length(n_d)')
    end
elseif (sum(simoptions.refine_d)+simoptions.l_dsemiz)~=length(n_d)
    error('simoptions.refine_d and simoptions.l_dsemiz should all sum together to length(n_d)')
end
l_d4=simoptions.l_dsemiz;
n_d23=n_d(simoptions.refine_d(1)+1:sum(simoptions.refine_d(1:3))); % decision variables for riskyasset
l_d123=sum(simoptions.refine_d(1:3)); % everything except the d_semiz

% Split endogenous assets into the standard ones and the risky asset
if isscalar(n_a)
    n_a1=0;
else
    n_a1=n_a(1:end-1);
end
n_a2=n_a(end); % n_a2 is the risky asset
a2_grid=simoptions.a_grid(sum(n_a1)+1:end);

%%
if ~isfield(simoptions,'n_u')
    error('To use a risky asset you must define simoptions.n_u')
end
if ~isfield(simoptions,'u_grid')
    error('To use a risky asset you must define simoptions.u_grid')
end
if ~isfield(simoptions,'pi_u')
    error('To use a risky asset you must define simoptions.pi_u')
end
% to evaluate the aprimeFn we need the grids on gpu
n_u=simoptions.n_u;
u_grid=gpuArray(simoptions.u_grid);
pi_u=gpuArray(simoptions.pi_u);
N_u=prod(n_u);

%% aprimeFnParamNames: aprimeFn takes (d, u, ...)
l_u=length(n_u);
l_d23=length(n_d23);
temp=getAnonymousFnInputNames(simoptions.aprimeFn);
if length(temp)>(l_d23+l_u)
    aprimeFnParamNames={temp{l_d23+l_u+1:end}}; % the first inputs will always be (d,u)
else
    aprimeFnParamNames={};
end

%% Setup related to semi-exogenous state
% Internally, only ever use age-dependent joint-grids (makes all the code much easier to write)
simoptions=SemiExogShockSetup_FHorz(n_d,N_j,simoptions.d_grid,Parameters,simoptions,3);
% output: simoptions.semiz_gridvals_J, simoptions.pi_semiz_J

N_semiz=prod(simoptions.n_semiz);
l_semiz=length(simoptions.n_semiz);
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

InitialDist=reshape(InitialDist,[N_a*N_semizze,1]);
Policy=reshape(Policy,[size(Policy,1),N_a,N_semizze,N_j]);


%% riskyasset transitions
Policy_aprime=zeros(N_a,N_semizze,N_u,2,N_j,'gpuArray'); % the lower grid point
PolicyProbs=zeros(N_a,N_semizze,N_u,2,N_j,'gpuArray'); % probabilities of grid points
whichisdforriskyasset=(simoptions.refine_d(1)+1):1:sum(simoptions.refine_d(1:3));  % is just saying which is the decision variable that influences the risky asset
for jj=1:N_j
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [aprimeIndexes, aprimeProbs]=CreateaprimePolicyRiskyAsset(Policy(1:l_d,:,:,jj),simoptions.aprimeFn, whichisdforriskyasset, n_d, n_a1,n_a2, N_semizze, n_u, simoptions.d_grid, a2_grid, u_grid, aprimeFnParamsVec);
    % Note: aprimeIndexes and aprimeProbs are both [N_a,N_semizze,N_u]
    % Note: aprimeIndexes is always the 'lower' point (the upper points are just aprimeIndexes+1), and the aprimeProbs are the probability of this lower point (prob of upper point is just 1 minus this).

    if l_a==1 % just riskyasset
        Policy_aprime(:,:,:,1,jj)=aprimeIndexes;
        Policy_aprime(:,:,:,2,jj)=aprimeIndexes+1;
    elseif l_a==2 % one other asset, then riskyasset
        Policy_aprime(:,:,:,1,jj)=shiftdim(Policy(l_d+1,:,:,jj),1)+n_a(1)*(aprimeIndexes-1);
        Policy_aprime(:,:,:,2,jj)=Policy_aprime(:,:,:,1,jj)+n_a(1);
    elseif l_a==3 % two other assets, then riskyasset
        Policy_aprime(:,:,:,1,jj)=shiftdim(Policy(l_d+1,:,:,jj),1)+n_a(1)*(shiftdim(Policy(l_d+2,:,:,jj),1)-1)+n_a(1)*n_a(2)*(aprimeIndexes-1);
        Policy_aprime(:,:,:,2,jj)=Policy_aprime(:,:,:,1,jj)+n_a(1)*n_a(2);
    else
        error('Not yet implemented riskyasset with length(n_a)>3')
    end

    % Encode the u probabilities (pi_u) into the PolicyProbs
    PolicyProbs(:,:,:,1,jj)=aprimeProbs.*shiftdim(pi_u,-2); % lower grid point probability (and probability of u)
    PolicyProbs(:,:,:,2,jj)=(1-aprimeProbs).*shiftdim(pi_u,-2); % upper grid point probability (and probability of u)
end

Policy_aprime=reshape(Policy_aprime,[N_a,N_semizze,N_u*2,N_j]);
PolicyProbs=reshape(PolicyProbs,[N_a,N_semizze,N_u*2,N_j]);

N_probs=N_u*2;
if simoptions.gridinterplayer==1
    N_probs=2*N_u*2;
    % (a,z,N_u*2,j)
    Policy_aprime=repmat(Policy_aprime,1,1,2,1);
    PolicyProbs=repmat(PolicyProbs,1,1,2,1);
    % Policy_aprime(:,:,1:N_u*2,:) lower grid point for a1 is unchanged
    Policy_aprime(:,:,N_u*2+1:end,:)=Policy_aprime(:,:,N_u*2+1:end,:)+1; % add one to a1, to get upper grid point

    % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
    L2index=Policy(end-1,:,:,:); % L2 index (end-1 because end is L2flag)
    L2flag=Policy(end,:,:,:);
    L2index(L2flag==1)=1;                        % force all weight to lower grid point
    L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
    aprimeProbs_upper=reshape(shiftdim((L2index-1)/(simoptions.ngridinterp+1),1),[N_a,N_semizze,1,N_j]); % probability of upper grid point
    PolicyProbs(:,:,1:N_u*2,:)=PolicyProbs(:,:,1:N_u*2,:).*(1-aprimeProbs_upper); % lower a1
    PolicyProbs(:,:,N_u*2+1:end,:)=PolicyProbs(:,:,N_u*2+1:end,:).*aprimeProbs_upper; % upper a1
end
CumPolicyProbs=cumsum(PolicyProbs,3);

%% Policy_dsemiexo

% d4 is the variable relevant for the semi-exogenous asset.
if l_d4==1
    Policy_dsemiexo=Policy(l_d123+1,:,:,:);
elseif l_d4==2
    Policy_dsemiexo=Policy(l_d123+1,:,:,:)+n_d(l_d123+1)*(Policy(l_d123+2,:,:,:)-1);
elseif l_d4==3
    Policy_dsemiexo=Policy(l_d123+1,:,:,:)+n_d(l_d123+1)*(Policy(l_d123+2,:,:,:)-1)+n_d(l_d123+1)*n_d(l_d123+2)*(Policy(l_d123+3,:,:,:)-1);
elseif l_d4==4
    Policy_dsemiexo=Policy(l_d123+1,:,:,:)+n_d(l_d123+1)*(Policy(l_d123+2,:,:,:)-1)+n_d(l_d123+1)*n_d(l_d123+2)*(Policy(l_d123+3,:,:,:)-1)+n_d(l_d123+1)*n_d(l_d123+2)*n_d(l_d123+3)*(Policy(l_d123+4,:,:,:)-1);
end
Policy_dsemiexo=shiftdim(Policy_dsemiexo,1);

%% Simulations are done on gpu (loop over ages, vectorised over the simulations)
Policy_aprime=gpuArray(Policy_aprime);
CumPolicyProbs=gpuArray(CumPolicyProbs);
Policy_dsemiexo=gpuArray(Policy_dsemiexo);

%% Dispatch on (z, e) presence
if N_z==0
    if N_e==0 % No z, No e
        Policy_aprime=reshape(Policy_aprime,[N_a,N_semiz,N_probs,N_j]);
        CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_semiz,N_probs,N_j]);
        Policy_dsemiexo=reshape(Policy_dsemiexo,[N_a,N_semiz,N_j]);

        seedpointdim=[N_a,N_semiz];
        if numel(InitialDist)==N_a*N_semiz*N_j
            seedpointdim=[N_a,N_semiz,N_j]; % Initial dist depends on j
        end

        % Get seedpoints from InitialDist (the last column, of ones, is j when InitialDist is only for j=1)
        seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
        seedpoints=[ind2sub_vec_homemade(seedpointdim,seedpointind'),ones(simoptions.numbersims,1)];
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
        SimPanel(:,:,3)=repmat(1:N_j,simoptions.numbersims,1); % j
        SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,3))=NaN; % only ages initialage to lastage are recorded
        SimPanel=gather(permute(SimPanel,[3,2,1])); % [3,N_j,numbersims]

        if simoptions.simpanelindexkron==0 % Convert results out of kron
            SimPanelKron=reshape(SimPanel,[3,N_j*simoptions.numbersims]);
            SimPanel=nan(l_a+l_semiz+1,N_j*simoptions.numbersims); % (a,semiz,j)

            SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
            SimPanel(l_a+1:l_a+l_semiz,:)=ind2sub_vec_homemade(simoptions.n_semiz,SimPanelKron(2,:)')'; % semiz
            SimPanel(end,:)=SimPanelKron(3,:); % j

            SimPanel=reshape(SimPanel,[l_a+l_semiz+1,N_j,simoptions.numbersims]);
        else
            % All exogenous states together
            % Only semiz, so nothing to do
        end

    else % No z, e
        Policy_aprime=reshape(Policy_aprime,[N_a,N_semiz,N_e,N_probs,N_j]);
        CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_semiz,N_e,N_probs,N_j]);
        Policy_dsemiexo=reshape(Policy_dsemiexo,[N_a,N_semiz,N_e,N_j]);

        seedpointdim=[N_a,N_semiz,N_e];
        if numel(InitialDist)==N_a*N_semiz*N_e*N_j
            seedpointdim=[N_a,N_semiz,N_e,N_j]; % Initial dist depends on j
        end

        % Get seedpoints from InitialDist (the last column, of ones, is j when InitialDist is only for j=1)
        seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
        seedpoints=[ind2sub_vec_homemade(seedpointdim,seedpointind'),ones(simoptions.numbersims,1)];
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
        SimPanel(:,:,4)=repmat(1:N_j,simoptions.numbersims,1); % j
        SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,4))=NaN; % only ages initialage to lastage are recorded
        SimPanel=gather(permute(SimPanel,[3,2,1])); % [4,N_j,numbersims]

        if simoptions.simpanelindexkron==0 % Convert results out of kron
            SimPanelKron=reshape(SimPanel,[4,N_j*simoptions.numbersims]);
            SimPanel=nan(l_a+l_semiz+l_e+1,N_j*simoptions.numbersims); % (a,semiz,e,j)

            SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
            SimPanel(l_a+1:l_a+l_semiz,:)=ind2sub_vec_homemade(simoptions.n_semiz,SimPanelKron(2,:)')'; % semiz
            SimPanel(l_a+l_semiz+1:l_a+l_semiz+l_e,:)=ind2sub_vec_homemade(simoptions.n_e,SimPanelKron(3,:)')'; % e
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
    if N_e==0 % z, no e
        Policy_aprime=reshape(Policy_aprime,[N_a,N_semiz,N_z,N_probs,N_j]);
        CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_semiz,N_z,N_probs,N_j]);
        Policy_dsemiexo=reshape(Policy_dsemiexo,[N_a,N_semiz,N_z,N_j]);

        seedpointdim=[N_a,N_semiz,N_z];
        if numel(InitialDist)==N_a*N_semiz*N_z*N_j
            seedpointdim=[N_a,N_semiz,N_z,N_j]; % Initial dist depends on j
        end

        % Get seedpoints from InitialDist (the last column, of ones, is j when InitialDist is only for j=1)
        seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
        seedpoints=[ind2sub_vec_homemade(seedpointdim,seedpointind'),ones(simoptions.numbersims,1)];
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
        SimPanel(:,:,4)=repmat(1:N_j,simoptions.numbersims,1); % j
        SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,4))=NaN; % only ages initialage to lastage are recorded
        SimPanel=gather(permute(SimPanel,[3,2,1])); % [4,N_j,numbersims]

        if simoptions.simpanelindexkron==0 % Convert results out of kron
            SimPanelKron=reshape(SimPanel,[4,N_j*simoptions.numbersims]);
            SimPanel=nan(l_a+l_semiz+l_z+1,N_j*simoptions.numbersims); % (a,semiz,z,j)

            SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
            SimPanel(l_a+1:l_a+l_semiz,:)=ind2sub_vec_homemade(simoptions.n_semiz,SimPanelKron(2,:)')'; % semiz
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
        Policy_aprime=reshape(Policy_aprime,[N_a,N_semiz,N_z,N_e,N_probs,N_j]);
        CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_semiz,N_z,N_e,N_probs,N_j]);
        Policy_dsemiexo=reshape(Policy_dsemiexo,[N_a,N_semiz,N_z,N_e,N_j]);

        seedpointdim=[N_a,N_semiz,N_z,N_e];
        if numel(InitialDist)==N_a*N_semiz*N_z*N_e*N_j
            seedpointdim=[N_a,N_semiz,N_z,N_e,N_j]; % Initial dist depends on j
        end

        % Get seedpoints from InitialDist (the last column, of ones, is j when InitialDist is only for j=1)
        seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
        seedpoints=[ind2sub_vec_homemade(seedpointdim,seedpointind'),ones(simoptions.numbersims,1)];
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
        SimPanel(:,:,5)=repmat(1:N_j,simoptions.numbersims,1); % j
        SimPanel(repmat((1:N_j)<initialage | (1:N_j)>lastage,1,1,5))=NaN; % only ages initialage to lastage are recorded
        SimPanel=gather(permute(SimPanel,[3,2,1])); % [5,N_j,numbersims]

        if simoptions.simpanelindexkron==0 % Convert results out of kron
            SimPanelKron=reshape(SimPanel,[5,N_j*simoptions.numbersims]);
            SimPanel=nan(l_a+l_semiz+l_z+l_e+1,N_j*simoptions.numbersims); % (a,semiz,z,e,j)

            SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
            SimPanel(l_a+1:l_a+l_semiz,:)=ind2sub_vec_homemade(simoptions.n_semiz,SimPanelKron(2,:)')'; % semiz
            SimPanel(l_a+l_semiz+1:l_a+l_semiz+l_z,:)=ind2sub_vec_homemade(n_z,SimPanelKron(3,:)')'; % z
            SimPanel(l_a+l_semiz+l_z+1:l_a+l_semiz+l_z+l_e,:)=ind2sub_vec_homemade(simoptions.n_e,SimPanelKron(4,:)')'; % e
            SimPanel(end,:)=SimPanelKron(5,:); % j

            SimPanel=reshape(SimPanel,[l_a+l_semiz+l_z+l_e+1,N_j,simoptions.numbersims]);
        else
            % All exogenous states together
            SimPanel(2,:,:)=SimPanel(2,:,:)+N_semiz*(SimPanel(3,:,:)-1)+N_semiz*N_z*(SimPanel(4,:,:)-1); % put semiz, z and e together
            SimPanel(3,:,:)=SimPanel(5,:,:); % move j forward
            SimPanel=SimPanel(1:3,:,:);
        end
    end
end


end
