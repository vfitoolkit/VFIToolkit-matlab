function SimPanel=SimPanelIndexes_InfHorz(InitialDist,Policy,n_d,n_a,n_z,pi_z, simoptions, CondlProbOfSurvival, Parameters)
% Input must already be on CPU, output is on cpu
% The simulation is done on the gpu: loop over periods, vectorised over the simoptions.numbersims simulations
% Simulates a panel based on PolicyIndexes of 'numbersims' agents of length 'simperiods' beginning from randomly drawn InitialDist.
%
% CondlProbOfSurvival is an optional input. Only needed when using: simoptions.exitinpanel=1, there there is exit, either exog, endog or mix of both.
% Parameters is an optional input. Only needed when you have mixed (endogenous and exogenous) exit.
%
% simoptions are already set, this is an internal use only command
% (SimPanelIndexes is called by SimPanelValues)

%%
simoptions.numbersims=gather(simoptions.numbersims); % This is just to deal with weird error that matlab decided simoptions.numbersims was on gpu and so couldn't be an input to rand()
simoptions.simperiods=gather(simoptions.simperiods);
simoptions.burnin=gather(simoptions.burnin);

simoptions.simperiodsfinal=simoptions.simperiods;
simoptions.simperiods=simoptions.simperiods+simoptions.burnin; % just simulate this many periods, then burnin is removed later

if ~isfield(simoptions,'exitinpanel')
    simoptions.exitinpanel=0;
end

%%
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
    cumsumpi_z=cumsum(gpuArray(pi_z),2);
else
    l_z=0;
end

N_e=prod(simoptions.n_e);
if N_e==0
    l_e=0;
else
    l_e=length(simoptions.n_e);
    cumsumpi_e=cumsum(gpuArray(simoptions.pi_e),1);
end

if ~isfield(simoptions,'n_semiz')
    simoptions.n_semiz=0;
end
N_semiz=prod(simoptions.n_semiz);
if N_semiz>0
    % semiz: simoptions.pi_semiz(semiz,semizprime,dsemiz), where dsemiz are the last simoptions.l_dsemiz decision variables
    % (SimPanelValues_InfHorz has already called SemiExogShockSetup_InfHorz)
    l_semiz=length(simoptions.n_semiz);
    l_dsemiz=simoptions.l_dsemiz;
    n_dsemiz=n_d(end-l_dsemiz+1:end);
    cumsumpi_semiz=cumsum(gpuArray(simoptions.pi_semiz),2);
end

cumsumInitialDistVec=cumsum(gather(InitialDist(:)/sum(InitialDist(:)))); % Note: by using (:) I can ignore what the original dimensions were. gather just before the cumsum (after normalising, which is elementwise, so fine on the gpu): these are the bin edges of the seed point draw with discretize(), which must be nondecreasing; a cumsum on the gpu is a parallel scan, and with zero-mass states it can come out 1 ulp smaller after a step that adds nothing, which discretize() refuses

%%
if exist('CondlProbOfSurvival','var')
    simoptions.exitinpanel=1;
    CondlProbOfSurvival=reshape(CondlProbOfSurvival,[N_a,N_z]);
    if ~isfield(simoptions,'endogenousexit')
        simoptions.endogenousexit=0;  % Note: this will only be relevant if exitinpanel=1
    end
else
    CondlProbOfSurvival=0; % will be unused, but otherwise there was an error that it wasnt recognized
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
if N_semiz>0
    N_bothze=N_semiz*max(N_bothze,1); % semiz comes first, then z, then e
end

if N_semiz>0
    % the (joint) index of the dsemiz decision variables
    Policy_dsemiz=reshape(Policy,[size(Policy,1),N_a,N_bothze]);
    Policy_dsemiz=gather(reshape(Policy_dsemiz(l_d-l_dsemiz+1,:,:),[N_a,N_bothze]));
    for ii=2:l_dsemiz
        Policy_dsemiz=Policy_dsemiz+prod(n_dsemiz(1:ii-1))*(gather(reshape(Policy(l_d-l_dsemiz+ii,:,:),[N_a,N_bothze]))-1);
    end
end

if N_bothze==0
    Policy=reshape(Policy,[size(Policy,1),N_a]);
    Policy_aprime=Policy(l_d+1:end,:,:);
else
    Policy=reshape(Policy,[size(Policy,1),N_a,N_bothze]);
    Policy_aprime=Policy(l_d+1:end,:,:,:);
end

if N_bothze==0
    if simoptions.gridinterplayer==0
        if l_a==1
            Policy_aprime=reshape(Policy_aprime,[N_a,1]);
        else %l_a>1
            temp=ones(l_a,1,'gpuArray')-eye(l_a,1,'gpuArray');
            temp2=gpuArray(cumprod(n_a')); % column vector
            PolicyTemp=(reshape(Policy_aprime,[l_a,N_a])-temp*ones(1,N_a,'gpuArray')).*([1;temp2(1:end-1)]*ones(1,N_a,'gpuArray'));
            Policy_aprime=reshape(sum(PolicyTemp,1),[N_a,1]);
        end
    elseif simoptions.gridinterplayer==1
        if l_a==1
            Policy_aprime=reshape(Policy_aprime,[3,N_a]); % aprimeIndex, L2index and L2flag
        else %l_a>1
            temp=ones(l_a,1,'gpuArray')-eye(l_a,1,'gpuArray');
            temp2=gpuArray(cumprod(n_a')); % column vector
            PolicyTemp=(reshape(Policy_aprime(1:end-2,:,:),[l_a,N_a])-temp*ones(1,N_a,'gpuArray')).*([1;temp2(1:end-1)]*ones(1,N_a,'gpuArray'));
            Policy_aprime=[reshape(sum(PolicyTemp,1),[1,N_a]); Policy_aprime(end-1,:); Policy_aprime(end,:)]; % end-1 is the L2 index; end is the L2flag (kept, the override below needs it)
        end
        % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
        L2index=reshape(Policy_aprime(2,:),[N_a,1]); % L2 index
        L2flag=reshape(Policy_aprime(3,:),[N_a,1]);
        L2index(L2flag==1)=1;                        % force all weight to lower grid point
        L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
        CumPolicyProbs=ones([N_a,2]);
        CumPolicyProbs(:,1)=1-(L2index-1)/(simoptions.ngridinterp+1); % prob of lower index
        % CumPolicyProbs(:,2) just leave this as ones
        Policy_aprime=repmat(reshape(Policy_aprime(1,:),[N_a,1]),1,2); % lower grid index
        Policy_aprime(:,2)=Policy_aprime(:,2)+1; % upper grid index
    end
else
    if simoptions.gridinterplayer==0
        if l_a==1
            Policy_aprime=reshape(Policy_aprime,[N_a,N_bothze]);
        else %l_a>1
            temp=ones(l_a,1,'gpuArray')-eye(l_a,1,'gpuArray');
            temp2=gpuArray(cumprod(n_a')); % column vector
            PolicyTemp=(reshape(Policy_aprime,[l_a,N_a,N_bothze])-temp*ones(1,N_a,'gpuArray')).*([1;temp2(1:end-1)]*ones(1,N_a,'gpuArray'));
            Policy_aprime=reshape(sum(PolicyTemp,1),[N_a,N_bothze]);
        end
    elseif simoptions.gridinterplayer==1
        if l_a==1
            Policy_aprime=reshape(Policy_aprime,[3,N_a,N_bothze]); % aprimeIndex, L2index and L2flag
        else %l_a>1
            temp=ones(l_a,1,'gpuArray')-eye(l_a,1,'gpuArray');
            temp2=gpuArray(cumprod(n_a')); % column vector
            PolicyTemp=(reshape(Policy_aprime(1:end-2,:,:,:),[l_a,N_a*N_bothze])-temp*ones(1,N_a*N_bothze,'gpuArray')).*([1;temp2(1:end-1)]*ones(1,N_a*N_bothze,'gpuArray'));
            Policy_aprime=[reshape(sum(PolicyTemp,1),[1,N_a,N_bothze]); Policy_aprime(end-1,:,:); Policy_aprime(end,:,:)]; % end-1 is the L2 index; end is the L2flag (kept, the override below needs it)
        end
        % L2flag override (1=force all weight to lower, 2=usual, 3=force all weight to upper)
        L2index=reshape(Policy_aprime(2,:,:),[N_a,N_bothze,1]); % L2 index
        L2flag=reshape(Policy_aprime(3,:,:),[N_a,N_bothze,1]);
        L2index(L2flag==1)=1;                        % force all weight to lower grid point
        L2index(L2flag==3)=simoptions.ngridinterp+2; % force all weight to upper grid point
        CumPolicyProbs=ones([N_a,N_bothze,2]);
        CumPolicyProbs(:,:,1)=1-(L2index-1)/(simoptions.ngridinterp+1); % prob of lower index
        % CumPolicyProbs(:,:,2) just leave this as ones
        Policy_aprime=repmat(reshape(Policy_aprime(1,:,:),[N_a,N_bothze,1]),1,1,2); % lower grid index
        Policy_aprime(:,:,2)=Policy_aprime(:,:,2)+1; % upper grid index
    end
end


%%

SimPanel=nan(l_a+l_z,simoptions.simperiodsfinal,simoptions.numbersims); % preallocate

exitinpanel=simoptions.exitinpanel; % reduce overhead with parfor

if exitinpanel==0
    %% First do the case without e variables, otherwise do with e variables
    if N_semiz>0
        if N_e>0 && N_z==0 % semiz and e, no z
            Policy_dsemiz=reshape(Policy_dsemiz,[N_a,N_semiz,N_e]);

            % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
            % Get seedpoints from InitialDist
            seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
            seedpoints=round(ind2sub_vec_homemade([N_a,N_semiz,N_e],seedpointind')); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.
            % Simulate: loop over periods (burnin, then simperiodsfinal recorded), vectorised over the simulations
            currstate_a=gpuArray(seedpoints(:,1));
            currstate_semiz=gpuArray(seedpoints(:,2));
            currstate_e=gpuArray(seedpoints(:,3));
            SimPanel=nan(simoptions.numbersims,simoptions.simperiodsfinal,3,'gpuArray'); % (ii,t,[a,semiz,e])
            if simoptions.gridinterplayer==0
                Policy_aprime=gpuArray(reshape(Policy_aprime,[N_a,N_semiz,N_e]));
                Policy_dsemiz=gpuArray(Policy_dsemiz);
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_semiz;
                        SimPanel(:,tt-simoptions.burnin,3)=currstate_e;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_semiz-1)+N_a*N_semiz*(currstate_e-1); % index of the current (a,semiz,e) on [N_a,N_semiz,N_e]
                        d2ind=reshape(Policy_dsemiz(currstate_ind),[],1);
                        aprime=reshape(Policy_aprime(currstate_ind),[],1);
                        semizprime=min(1+sum(cumsumpi_semiz(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz is [N_semiz,N_semizprime,N_dsemiz]
                        eprime=min(1+sum(cumsumpi_e'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e);
                        currstate_a=aprime;
                        currstate_semiz=semizprime;
                        currstate_e=eprime;
                    end
                end
            elseif simoptions.gridinterplayer==1
                Policy_aprime=gpuArray(reshape(Policy_aprime,[N_a,N_semiz,N_e,2]));
                CumPolicyProbs=gpuArray(reshape(CumPolicyProbs,[N_a,N_semiz,N_e,2]));
                Policy_dsemiz=gpuArray(Policy_dsemiz);
                N_probs_sim=size(CumPolicyProbs,4); % number of points the policy puts probability on
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_semiz;
                        SimPanel(:,tt-simoptions.burnin,3)=currstate_e;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_semiz-1)+N_a*N_semiz*(currstate_e-1); % index of the current (a,semiz,e) on [N_a,N_semiz,N_e]
                        d2ind=reshape(Policy_dsemiz(currstate_ind),[],1);
                        probindex=min(1+sum(reshape(CumPolicyProbs(currstate_ind+N_a*N_semiz*N_e*(0:1:N_probs_sim-1)),simoptions.numbersims,[])<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_semiz,N_e,N_probs]
                        aprime=reshape(Policy_aprime(currstate_ind+N_a*N_semiz*N_e*(probindex-1)),[],1);
                        semizprime=min(1+sum(cumsumpi_semiz(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz is [N_semiz,N_semizprime,N_dsemiz]
                        eprime=min(1+sum(cumsumpi_e'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e);
                        currstate_a=aprime;
                        currstate_semiz=semizprime;
                        currstate_e=eprime;
                    end
                end
            end
            SimPanel=gather(permute(SimPanel,[3,2,1])); % [3,simperiodsfinal,numbersims]

            if simoptions.simpanelindexkron==0 % Convert results out of kron
                SimPanelKron=reshape(SimPanel,[3,simoptions.simperiodsfinal*simoptions.numbersims]);
                SimPanel=nan(l_a+l_semiz+l_e,simoptions.simperiodsfinal*simoptions.numbersims); % (a,semiz,e)

                SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
                SimPanel(l_a+1:l_a+l_semiz,:)=ind2sub_vec_homemade(simoptions.n_semiz,SimPanelKron(2,:)')'; % semiz
                SimPanel(l_a+l_semiz+1:l_a+l_semiz+l_e,:)=ind2sub_vec_homemade(simoptions.n_e,SimPanelKron(3,:)')'; % e
                SimPanel=reshape(SimPanel,[l_a+l_semiz+l_e,simoptions.simperiodsfinal,simoptions.numbersims]);
            else
                % All exogenous states together
                SimPanel(2,:,:)=SimPanel(2,:,:)+N_semiz*(SimPanel(3,:,:)-1); % put semiz and e together
                SimPanel=SimPanel(1:2,:,:);
            end
        elseif N_e>0 % semiz, z and e
            Policy_dsemiz=reshape(Policy_dsemiz,[N_a,N_semiz,N_z,N_e]);

            % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
            % Get seedpoints from InitialDist
            seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
            seedpoints=round(ind2sub_vec_homemade([N_a,N_semiz,N_z,N_e],seedpointind')); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.
            % Simulate: loop over periods (burnin, then simperiodsfinal recorded), vectorised over the simulations
            currstate_a=gpuArray(seedpoints(:,1));
            currstate_semiz=gpuArray(seedpoints(:,2));
            currstate_z=gpuArray(seedpoints(:,3));
            currstate_e=gpuArray(seedpoints(:,4));
            SimPanel=nan(simoptions.numbersims,simoptions.simperiodsfinal,4,'gpuArray'); % (ii,t,[a,semiz,z,e])
            if simoptions.gridinterplayer==0
                Policy_aprime=gpuArray(reshape(Policy_aprime,[N_a,N_semiz,N_z,N_e]));
                Policy_dsemiz=gpuArray(Policy_dsemiz);
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_semiz;
                        SimPanel(:,tt-simoptions.burnin,3)=currstate_z;
                        SimPanel(:,tt-simoptions.burnin,4)=currstate_e;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_semiz-1)+N_a*N_semiz*(currstate_z-1)+N_a*N_semiz*N_z*(currstate_e-1); % index of the current (a,semiz,z,e) on [N_a,N_semiz,N_z,N_e]
                        d2ind=reshape(Policy_dsemiz(currstate_ind),[],1);
                        aprime=reshape(Policy_aprime(currstate_ind),[],1);
                        semizprime=min(1+sum(cumsumpi_semiz(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz is [N_semiz,N_semizprime,N_dsemiz]
                        zprime=min(1+sum(cumsumpi_z(currstate_z,:)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                        eprime=min(1+sum(cumsumpi_e'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e);
                        currstate_a=aprime;
                        currstate_semiz=semizprime;
                        currstate_z=zprime;
                        currstate_e=eprime;
                    end
                end
            elseif simoptions.gridinterplayer==1
                Policy_aprime=gpuArray(reshape(Policy_aprime,[N_a,N_semiz,N_z,N_e,2]));
                CumPolicyProbs=gpuArray(reshape(CumPolicyProbs,[N_a,N_semiz,N_z,N_e,2]));
                Policy_dsemiz=gpuArray(Policy_dsemiz);
                N_probs_sim=size(CumPolicyProbs,5); % number of points the policy puts probability on
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_semiz;
                        SimPanel(:,tt-simoptions.burnin,3)=currstate_z;
                        SimPanel(:,tt-simoptions.burnin,4)=currstate_e;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_semiz-1)+N_a*N_semiz*(currstate_z-1)+N_a*N_semiz*N_z*(currstate_e-1); % index of the current (a,semiz,z,e) on [N_a,N_semiz,N_z,N_e]
                        d2ind=reshape(Policy_dsemiz(currstate_ind),[],1);
                        probindex=min(1+sum(reshape(CumPolicyProbs(currstate_ind+N_a*N_semiz*N_z*N_e*(0:1:N_probs_sim-1)),simoptions.numbersims,[])<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_semiz,N_z,N_e,N_probs]
                        aprime=reshape(Policy_aprime(currstate_ind+N_a*N_semiz*N_z*N_e*(probindex-1)),[],1);
                        semizprime=min(1+sum(cumsumpi_semiz(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz is [N_semiz,N_semizprime,N_dsemiz]
                        zprime=min(1+sum(cumsumpi_z(currstate_z,:)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                        eprime=min(1+sum(cumsumpi_e'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e);
                        currstate_a=aprime;
                        currstate_semiz=semizprime;
                        currstate_z=zprime;
                        currstate_e=eprime;
                    end
                end
            end
            SimPanel=gather(permute(SimPanel,[3,2,1])); % [4,simperiodsfinal,numbersims]

            if simoptions.simpanelindexkron==0 % Convert results out of kron
                SimPanelKron=reshape(SimPanel,[4,simoptions.simperiodsfinal*simoptions.numbersims]);
                SimPanel=nan(l_a+l_semiz+l_z+l_e,simoptions.simperiodsfinal*simoptions.numbersims); % (a,semiz,z,e)

                SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
                SimPanel(l_a+1:l_a+l_semiz,:)=ind2sub_vec_homemade(simoptions.n_semiz,SimPanelKron(2,:)')'; % semiz
                SimPanel(l_a+l_semiz+1:l_a+l_semiz+l_z,:)=ind2sub_vec_homemade(n_z,SimPanelKron(3,:)')'; % z
                SimPanel(l_a+l_semiz+l_z+1:l_a+l_semiz+l_z+l_e,:)=ind2sub_vec_homemade(simoptions.n_e,SimPanelKron(4,:)')'; % e
                SimPanel=reshape(SimPanel,[l_a+l_semiz+l_z+l_e,simoptions.simperiodsfinal,simoptions.numbersims]);
            else
                % All exogenous states together
                SimPanel(2,:,:)=SimPanel(2,:,:)+N_semiz*(SimPanel(3,:,:)-1)+N_semiz*N_z*(SimPanel(4,:,:)-1); % put semiz, z and e together
                SimPanel=SimPanel(1:2,:,:);
            end
        elseif N_z==0 % semiz, no z
            Policy_dsemiz=reshape(Policy_dsemiz,[N_a,N_semiz]);

            % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
            % Get seedpoints from InitialDist
            seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
            seedpoints=round(ind2sub_vec_homemade([N_a,N_semiz],seedpointind')); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.
            % Simulate: loop over periods (burnin, then simperiodsfinal recorded), vectorised over the simulations
            currstate_a=gpuArray(seedpoints(:,1));
            currstate_semiz=gpuArray(seedpoints(:,2));
            SimPanel=nan(simoptions.numbersims,simoptions.simperiodsfinal,2,'gpuArray'); % (ii,t,[a,semiz])
            if simoptions.gridinterplayer==0
                Policy_aprime=gpuArray(reshape(Policy_aprime,[N_a,N_semiz]));
                Policy_dsemiz=gpuArray(Policy_dsemiz);
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_semiz;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_semiz-1); % index of the current (a,semiz) on [N_a,N_semiz]
                        d2ind=reshape(Policy_dsemiz(currstate_ind),[],1);
                        aprime=reshape(Policy_aprime(currstate_ind),[],1);
                        semizprime=min(1+sum(cumsumpi_semiz(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz is [N_semiz,N_semizprime,N_dsemiz]
                        currstate_a=aprime;
                        currstate_semiz=semizprime;
                    end
                end
            elseif simoptions.gridinterplayer==1
                Policy_aprime=gpuArray(reshape(Policy_aprime,[N_a,N_semiz,2]));
                CumPolicyProbs=gpuArray(reshape(CumPolicyProbs,[N_a,N_semiz,2]));
                Policy_dsemiz=gpuArray(Policy_dsemiz);
                N_probs_sim=size(CumPolicyProbs,3); % number of points the policy puts probability on
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_semiz;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_semiz-1); % index of the current (a,semiz) on [N_a,N_semiz]
                        d2ind=reshape(Policy_dsemiz(currstate_ind),[],1);
                        probindex=min(1+sum(reshape(CumPolicyProbs(currstate_ind+N_a*N_semiz*(0:1:N_probs_sim-1)),simoptions.numbersims,[])<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_semiz,N_probs]
                        aprime=reshape(Policy_aprime(currstate_ind+N_a*N_semiz*(probindex-1)),[],1);
                        semizprime=min(1+sum(cumsumpi_semiz(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz is [N_semiz,N_semizprime,N_dsemiz]
                        currstate_a=aprime;
                        currstate_semiz=semizprime;
                    end
                end
            end
            SimPanel=gather(permute(SimPanel,[3,2,1])); % [2,simperiodsfinal,numbersims]

            if simoptions.simpanelindexkron==0 % Convert results out of kron
                SimPanelKron=reshape(SimPanel,[2,simoptions.simperiodsfinal*simoptions.numbersims]);
                SimPanel=nan(l_a+l_semiz,simoptions.simperiodsfinal*simoptions.numbersims); % (a,semiz)

                SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
                SimPanel(l_a+1:l_a+l_semiz,:)=ind2sub_vec_homemade(simoptions.n_semiz,SimPanelKron(2,:)')'; % semiz
                SimPanel=reshape(SimPanel,[l_a+l_semiz,simoptions.simperiodsfinal,simoptions.numbersims]);
            else
                % All exogenous states together
                % Only semiz, so already is
            end
        else % semiz and z
            Policy_dsemiz=reshape(Policy_dsemiz,[N_a,N_semiz,N_z]);

            % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
            % Get seedpoints from InitialDist
            seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
            seedpoints=round(ind2sub_vec_homemade([N_a,N_semiz,N_z],seedpointind')); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.
            % Simulate: loop over periods (burnin, then simperiodsfinal recorded), vectorised over the simulations
            currstate_a=gpuArray(seedpoints(:,1));
            currstate_semiz=gpuArray(seedpoints(:,2));
            currstate_z=gpuArray(seedpoints(:,3));
            SimPanel=nan(simoptions.numbersims,simoptions.simperiodsfinal,3,'gpuArray'); % (ii,t,[a,semiz,z])
            if simoptions.gridinterplayer==0
                Policy_aprime=gpuArray(reshape(Policy_aprime,[N_a,N_semiz,N_z]));
                Policy_dsemiz=gpuArray(Policy_dsemiz);
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_semiz;
                        SimPanel(:,tt-simoptions.burnin,3)=currstate_z;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_semiz-1)+N_a*N_semiz*(currstate_z-1); % index of the current (a,semiz,z) on [N_a,N_semiz,N_z]
                        d2ind=reshape(Policy_dsemiz(currstate_ind),[],1);
                        aprime=reshape(Policy_aprime(currstate_ind),[],1);
                        semizprime=min(1+sum(cumsumpi_semiz(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz is [N_semiz,N_semizprime,N_dsemiz]
                        zprime=min(1+sum(cumsumpi_z(currstate_z,:)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                        currstate_a=aprime;
                        currstate_semiz=semizprime;
                        currstate_z=zprime;
                    end
                end
            elseif simoptions.gridinterplayer==1
                Policy_aprime=gpuArray(reshape(Policy_aprime,[N_a,N_semiz,N_z,2]));
                CumPolicyProbs=gpuArray(reshape(CumPolicyProbs,[N_a,N_semiz,N_z,2]));
                Policy_dsemiz=gpuArray(Policy_dsemiz);
                N_probs_sim=size(CumPolicyProbs,4); % number of points the policy puts probability on
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_semiz;
                        SimPanel(:,tt-simoptions.burnin,3)=currstate_z;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_semiz-1)+N_a*N_semiz*(currstate_z-1); % index of the current (a,semiz,z) on [N_a,N_semiz,N_z]
                        d2ind=reshape(Policy_dsemiz(currstate_ind),[],1);
                        probindex=min(1+sum(reshape(CumPolicyProbs(currstate_ind+N_a*N_semiz*N_z*(0:1:N_probs_sim-1)),simoptions.numbersims,[])<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_semiz,N_z,N_probs]
                        aprime=reshape(Policy_aprime(currstate_ind+N_a*N_semiz*N_z*(probindex-1)),[],1);
                        semizprime=min(1+sum(cumsumpi_semiz(currstate_semiz+N_semiz*(0:1:N_semiz-1)+N_semiz*N_semiz*(d2ind-1))<=rand(simoptions.numbersims,1,'gpuArray'),2),N_semiz); % cumsumpi_semiz is [N_semiz,N_semizprime,N_dsemiz]
                        zprime=min(1+sum(cumsumpi_z(currstate_z,:)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                        currstate_a=aprime;
                        currstate_semiz=semizprime;
                        currstate_z=zprime;
                    end
                end
            end
            SimPanel=gather(permute(SimPanel,[3,2,1])); % [3,simperiodsfinal,numbersims]

            if simoptions.simpanelindexkron==0 % Convert results out of kron
                SimPanelKron=reshape(SimPanel,[3,simoptions.simperiodsfinal*simoptions.numbersims]);
                SimPanel=nan(l_a+l_semiz+l_z,simoptions.simperiodsfinal*simoptions.numbersims); % (a,semiz,z)

                SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
                SimPanel(l_a+1:l_a+l_semiz,:)=ind2sub_vec_homemade(simoptions.n_semiz,SimPanelKron(2,:)')'; % semiz
                SimPanel(l_a+l_semiz+1:l_a+l_semiz+l_z,:)=ind2sub_vec_homemade(n_z,SimPanelKron(3,:)')'; % z
                SimPanel=reshape(SimPanel,[l_a+l_semiz+l_z,simoptions.simperiodsfinal,simoptions.numbersims]);
            else
                % All exogenous states together
                SimPanel(2,:,:)=SimPanel(2,:,:)+N_semiz*(SimPanel(3,:,:)-1); % put semiz and z together
                SimPanel=SimPanel(1:2,:,:);
            end
        end
    elseif N_z==0
        if N_e==0  % No z, No e
            if simoptions.gridinterplayer==0
                Policy_aprime=reshape(Policy_aprime,[N_a,1]);
            elseif simoptions.gridinterplayer==1
                Policy_aprime=reshape(Policy_aprime,[N_a,2]);
                CumPolicyProbs=reshape(CumPolicyProbs,[N_a,2]);
            end

            % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
            % Get seedpoints from InitialDist
            seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
            seedpoints=round(ind2sub_vec_homemade(N_a,seedpointind')); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.
            % Simulate: loop over periods (burnin, then simperiodsfinal recorded), vectorised over the simulations
            currstate_a=gpuArray(seedpoints(:,1));
            SimPanel=nan(simoptions.numbersims,simoptions.simperiodsfinal,1,'gpuArray'); % (ii,t,[a])
            if simoptions.gridinterplayer==0
                Policy_aprime=gpuArray(Policy_aprime);
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a;
                        aprime=reshape(Policy_aprime(currstate_ind),[],1);
                        currstate_a=aprime;
                    end
                end
            elseif simoptions.gridinterplayer==1
                Policy_aprime=gpuArray(Policy_aprime);
                CumPolicyProbs=gpuArray(CumPolicyProbs);
                N_probs_sim=size(CumPolicyProbs,2); % number of points the policy puts probability on
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a;
                        probindex=min(1+sum(reshape(CumPolicyProbs(currstate_ind+N_a*(0:1:N_probs_sim-1)),simoptions.numbersims,[])<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_probs]
                        aprime=reshape(Policy_aprime(currstate_ind+N_a*(probindex-1)),[],1);
                        currstate_a=aprime;
                    end
                end
            end
            SimPanel=gather(permute(SimPanel,[3,2,1])); % [1,simperiodsfinal,numbersims]

            if simoptions.simpanelindexkron==0 % Convert results out of kron
                SimPanelKron=reshape(SimPanel,[1,simoptions.simperiodsfinal*simoptions.numbersims]);
                SimPanel=nan(l_a,simoptions.simperiodsfinal*simoptions.numbersims); % (a)

                SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
                SimPanel=reshape(SimPanel,[l_a,simoptions.simperiodsfinal,simoptions.numbersims]);
            end

        else  % No z, with e
            if simoptions.gridinterplayer==0
                Policy_aprime=reshape(Policy_aprime,[N_a,N_e]);
            elseif simoptions.gridinterplayer==1
                Policy_aprime=reshape(Policy_aprime,[N_a,N_e,2]);
                CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_e,2]);
            end

            % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
            % Get seedpoints from InitialDist
            seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
            seedpoints=round(ind2sub_vec_homemade([N_a,N_e],seedpointind')); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.
            % Simulate: loop over periods (burnin, then simperiodsfinal recorded), vectorised over the simulations
            currstate_a=gpuArray(seedpoints(:,1));
            currstate_e=gpuArray(seedpoints(:,2));
            SimPanel=nan(simoptions.numbersims,simoptions.simperiodsfinal,2,'gpuArray'); % (ii,t,[a,e])
            if simoptions.gridinterplayer==0
                Policy_aprime=gpuArray(Policy_aprime);
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_e;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_e-1); % index of the current (a,e) on [N_a,N_e]
                        aprime=reshape(Policy_aprime(currstate_ind),[],1);
                        eprime=min(1+sum(cumsumpi_e'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e);
                        currstate_a=aprime;
                        currstate_e=eprime;
                    end
                end
            elseif simoptions.gridinterplayer==1
                Policy_aprime=gpuArray(Policy_aprime);
                CumPolicyProbs=gpuArray(CumPolicyProbs);
                N_probs_sim=size(CumPolicyProbs,3); % number of points the policy puts probability on
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_e;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_e-1); % index of the current (a,e) on [N_a,N_e]
                        probindex=min(1+sum(reshape(CumPolicyProbs(currstate_ind+N_a*N_e*(0:1:N_probs_sim-1)),simoptions.numbersims,[])<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_e,N_probs]
                        aprime=reshape(Policy_aprime(currstate_ind+N_a*N_e*(probindex-1)),[],1);
                        eprime=min(1+sum(cumsumpi_e'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e);
                        currstate_a=aprime;
                        currstate_e=eprime;
                    end
                end
            end
            SimPanel=gather(permute(SimPanel,[3,2,1])); % [2,simperiodsfinal,numbersims]

            if simoptions.simpanelindexkron==0 % Convert results out of kron
                SimPanelKron=reshape(SimPanel,[2,simoptions.simperiodsfinal*simoptions.numbersims]);
                SimPanel=nan(l_a+l_e,simoptions.simperiodsfinal*simoptions.numbersims); % (a,e)

                SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
                SimPanel(l_a+1:l_a+l_e,:)=ind2sub_vec_homemade(simoptions.n_e,SimPanelKron(2,:)')'; % e
                SimPanel=reshape(SimPanel,[l_a+l_e,simoptions.simperiodsfinal,simoptions.numbersims]);
            else
                % All exogenous states together
                % Only e, so already is
            end
        end
    else % N_z>0
        if N_e==0 % z, no e
            if simoptions.gridinterplayer==0
                Policy_aprime=reshape(Policy_aprime,[N_a,N_z]);
            elseif simoptions.gridinterplayer==1
                Policy_aprime=reshape(Policy_aprime,[N_a,N_z,2]);
                CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_z,2]);
            end

            % simoptions.simpanelindexkron==1 % Create the simulated data in kron form
            % Get seedpoints from InitialDist
            seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
            seedpoints=round(ind2sub_vec_homemade([N_a,N_z],seedpointind')); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.
            % Simulate: loop over periods (burnin, then simperiodsfinal recorded), vectorised over the simulations
            currstate_a=gpuArray(seedpoints(:,1));
            currstate_z=gpuArray(seedpoints(:,2));
            SimPanel=nan(simoptions.numbersims,simoptions.simperiodsfinal,2,'gpuArray'); % (ii,t,[a,z])
            if simoptions.gridinterplayer==0
                Policy_aprime=gpuArray(Policy_aprime);
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_z;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_z-1); % index of the current (a,z) on [N_a,N_z]
                        aprime=reshape(Policy_aprime(currstate_ind),[],1);
                        zprime=min(1+sum(cumsumpi_z(currstate_z,:)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                        currstate_a=aprime;
                        currstate_z=zprime;
                    end
                end
            elseif simoptions.gridinterplayer==1
                Policy_aprime=gpuArray(Policy_aprime);
                CumPolicyProbs=gpuArray(CumPolicyProbs);
                N_probs_sim=size(CumPolicyProbs,3); % number of points the policy puts probability on
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_z;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_z-1); % index of the current (a,z) on [N_a,N_z]
                        probindex=min(1+sum(reshape(CumPolicyProbs(currstate_ind+N_a*N_z*(0:1:N_probs_sim-1)),simoptions.numbersims,[])<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_z,N_probs]
                        aprime=reshape(Policy_aprime(currstate_ind+N_a*N_z*(probindex-1)),[],1);
                        zprime=min(1+sum(cumsumpi_z(currstate_z,:)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                        currstate_a=aprime;
                        currstate_z=zprime;
                    end
                end
            end
            SimPanel=gather(permute(SimPanel,[3,2,1])); % [2,simperiodsfinal,numbersims]

            if simoptions.simpanelindexkron==0 % Convert results out of kron
                SimPanelKron=reshape(SimPanel,[2,simoptions.simperiodsfinal*simoptions.numbersims]);
                SimPanel=nan(l_a+l_z,simoptions.simperiodsfinal*simoptions.numbersims); % (a,z)

                SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
                SimPanel(l_a+1:l_a+l_z,:)=ind2sub_vec_homemade(n_z,SimPanelKron(2,:)')'; % z
                SimPanel=reshape(SimPanel,[l_a+l_z,simoptions.simperiodsfinal,simoptions.numbersims]);
            else
                % All exogenous states together
                % Only z, so already is
            end


        else % z and e
            if simoptions.gridinterplayer==0
                Policy_aprime=reshape(Policy_aprime,[N_a,N_z,N_e]);
            elseif simoptions.gridinterplayer==1
                Policy_aprime=reshape(Policy_aprime,[N_a,N_z,N_e,2]);
                CumPolicyProbs=reshape(CumPolicyProbs,[N_a,N_z,N_e,2]);
            end

            % Get seedpoints from InitialDist
            seedpointind=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)
            seedpoints=round(ind2sub_vec_homemade([N_a,N_z,N_e],seedpointind')); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.
            % Simulate: loop over periods (burnin, then simperiodsfinal recorded), vectorised over the simulations
            currstate_a=gpuArray(seedpoints(:,1));
            currstate_z=gpuArray(seedpoints(:,2));
            currstate_e=gpuArray(seedpoints(:,3));
            SimPanel=nan(simoptions.numbersims,simoptions.simperiodsfinal,3,'gpuArray'); % (ii,t,[a,z,e])
            if simoptions.gridinterplayer==0
                Policy_aprime=gpuArray(Policy_aprime);
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_z;
                        SimPanel(:,tt-simoptions.burnin,3)=currstate_e;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_z-1)+N_a*N_z*(currstate_e-1); % index of the current (a,z,e) on [N_a,N_z,N_e]
                        aprime=reshape(Policy_aprime(currstate_ind),[],1);
                        zprime=min(1+sum(cumsumpi_z(currstate_z,:)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                        eprime=min(1+sum(cumsumpi_e'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e);
                        currstate_a=aprime;
                        currstate_z=zprime;
                        currstate_e=eprime;
                    end
                end
            elseif simoptions.gridinterplayer==1
                Policy_aprime=gpuArray(Policy_aprime);
                CumPolicyProbs=gpuArray(CumPolicyProbs);
                N_probs_sim=size(CumPolicyProbs,4); % number of points the policy puts probability on
                for tt=1:simoptions.simperiods
                    if tt>simoptions.burnin
                        SimPanel(:,tt-simoptions.burnin,1)=currstate_a;
                        SimPanel(:,tt-simoptions.burnin,2)=currstate_z;
                        SimPanel(:,tt-simoptions.burnin,3)=currstate_e;
                    end
                    if tt<simoptions.simperiods
                        currstate_ind=currstate_a+N_a*(currstate_z-1)+N_a*N_z*(currstate_e-1); % index of the current (a,z,e) on [N_a,N_z,N_e]
                        probindex=min(1+sum(reshape(CumPolicyProbs(currstate_ind+N_a*N_z*N_e*(0:1:N_probs_sim-1)),simoptions.numbersims,[])<=rand(simoptions.numbersims,1,'gpuArray'),2),N_probs_sim); % CumPolicyProbs is [N_a,N_z,N_e,N_probs]
                        aprime=reshape(Policy_aprime(currstate_ind+N_a*N_z*N_e*(probindex-1)),[],1);
                        zprime=min(1+sum(cumsumpi_z(currstate_z,:)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
                        eprime=min(1+sum(cumsumpi_e'<=rand(simoptions.numbersims,1,'gpuArray'),2),N_e);
                        currstate_a=aprime;
                        currstate_z=zprime;
                        currstate_e=eprime;
                    end
                end
            end
            SimPanel=gather(permute(SimPanel,[3,2,1])); % [3,simperiodsfinal,numbersims]

            if simoptions.simpanelindexkron==0 % Convert results out of kron
                SimPanelKron=reshape(SimPanel,[3,simoptions.simperiodsfinal*simoptions.numbersims]);
                SimPanel=nan(l_a+l_z+l_e,simoptions.simperiodsfinal*simoptions.numbersims); % (a,z,e)

                SimPanel(1:l_a,:)=ind2sub_vec_homemade(n_a,SimPanelKron(1,:)')'; % a
                SimPanel(l_a+1:l_a+l_z,:)=ind2sub_vec_homemade(n_z,SimPanelKron(2,:)')'; % z
                SimPanel(l_a+l_z+1:l_a+l_z+l_e,:)=ind2sub_vec_homemade(simoptions.n_e,SimPanelKron(3,:)')'; % e
                SimPanel=reshape(SimPanel,[l_a+l_z+l_e,simoptions.simperiodsfinal,simoptions.numbersims]);
            else
                % All exogenous states together
                SimPanel(2,:,:)=SimPanel(2,:,:)+N_z*(SimPanel(3,:,:)-1); % put z and e together
                SimPanel=SimPanel(1:2,:,:);
            end
        end
    end

else

    %% With exit and perhaps entry
    if N_semiz>0
        error('simoptions.n_semiz (semi-exogenous states) is not yet implemented for InfHorz panel simulation with exit')
    end

    % Get seedpoints from InitialDist
    seedpointvec=discretize(rand(1,simoptions.numbersims),[0;cumsumInitialDistVec(1:end-1);max(cumsumInitialDistVec(end),1)]); % simoptions.numbersims random draws from cumsumInitialDistVec (last edge at least 1, so rounding in cumsumInitialDistVec(end) cannot leave a draw outside every bin)

    if simoptions.endogenousexit==2
        exitprobabilities=CreateVectorFromParams(Parameters, simoptions.exitprobabilities);
        exitprobs=[1-sum(exitprobabilities),exitprobabilities];
    end

    if isscalar(n_a)
        if N_d==0
            Policy_aprime=gpuArray(reshape(Policy,[N_a,N_z]));
        else
            Policy_aprime=gpuArray(reshape(Policy(2,:,:),[N_a,N_z]));
        end
    else
        error('Entry/exit not yet impelemented for length(n_a)>1, ask on forum if you need this')
    end
    CondlProbOfSurvival=gpuArray(CondlProbOfSurvival);

    seedpoints=round(ind2sub_vec_homemade([N_a,N_z],seedpointvec')); % For some reason seedpoints had heaps of '.0000' decimal places and were not being treated as integers, this solves that.
    % Simulate: loop over periods (burnin, then simperiodsfinal recorded), vectorised over the simulations.
    % Once a simulation exits it is no longer recorded (stays NaN).
    currstate_a=gpuArray(seedpoints(:,1));
    currstate_z=gpuArray(seedpoints(:,2));
    alive=true(simoptions.numbersims,1,'gpuArray');
    SimPanelKron=nan(simoptions.numbersims,simoptions.simperiodsfinal,2,'gpuArray'); % (ii,t,[a,z])
    for tt=1:simoptions.burnin+simoptions.simperiodsfinal
        if tt>simoptions.burnin
            SimPanelKron(alive,tt-simoptions.burnin,1)=currstate_a(alive);
            SimPanelKron(alive,tt-simoptions.burnin,2)=currstate_z(alive);
        end
        currstate_ind=currstate_a+N_a*(currstate_z-1);
        if simoptions.endogenousexit==2 % Mixture of endogenous and exogenous exit
            exitdraw=rand(simoptions.numbersims,1,'gpuArray');
            % exog exit; or endog exit (maybe, agent has to make decision: CondlProbOfSurvival contains 1-ExitPolicy, so ==0 is checking for ExitPolicy==1)
            alive=alive & ~(exitdraw>exitprobs(1)+exitprobs(2)) & ~(exitdraw>exitprobs(1) & exitdraw<=exitprobs(1)+exitprobs(2) & reshape(CondlProbOfSurvival(currstate_ind),[],1)==0);
        else % Otherwise (either one of endogenous or exogenous exit; but not mixture)
            alive=alive & ~(rand(simoptions.numbersims,1,'gpuArray')>reshape(CondlProbOfSurvival(currstate_ind),[],1)); % Death/Exit
        end
        aprime=reshape(Policy_aprime(currstate_ind),[],1);
        currstate_a(alive)=aprime(alive); % only move the simulations still alive: Policy is zero where the agent exits, so an exited simulation would otherwise get a=0 and an invalid index next period; it keeps its last state instead (unrecorded)
        currstate_z=min(1+sum(cumsumpi_z(currstate_z,:)<=rand(simoptions.numbersims,1,'gpuArray'),2),N_z);
    end
    % Convert out of kron (the exit branch always returns subscripts)
    SimPanelKron=reshape(gather(permute(SimPanelKron,[3,2,1])),[2,simoptions.simperiodsfinal*simoptions.numbersims]);
    recorded=~isnan(SimPanelKron(1,:));
    SimPanel=nan(l_a+l_z,simoptions.simperiodsfinal*simoptions.numbersims); % (a,z)
    SimPanel(1:l_a,recorded)=ind2sub_vec_homemade(n_a,SimPanelKron(1,recorded)')'; % a
    SimPanel(l_a+1:l_a+l_z,recorded)=ind2sub_vec_homemade(n_z,SimPanelKron(2,recorded)')'; % z
    SimPanel=reshape(SimPanel,[l_a+l_z,simoptions.simperiodsfinal,simoptions.numbersims]);
end




end


