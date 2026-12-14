function [StationaryDistKron]=StationaryDist_InfHorz_Iteration_EntryExit_raw(StationaryDistKron,Parameters,EntryExitParamNames,Policy_aprime,N_a,N_z,pi_z,simoptions)
% Will treat the agents as being on a continuum of mass 1, and then keep
% track of actual mass using StationaryDistKron.mass.

% Options needed
%  simoptions.maxit
%  simoptions.tolerance
%  simoptions.parallel
%  simoptions.gpusparse (=0 sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices)

if ~isfield(simoptions,'gpusparse')
    simoptions.gpusparse=0;
end

% Get the Entry-Exit parameters out of Parameters.
CondlProbOfSurvival=Parameters.(EntryExitParamNames.CondlProbOfSurvival{1});
DistOfNewAgents=sparse(gather(Parameters.(EntryExitParamNames.DistOfNewAgents{1})));
MassOfNewAgents=gather(Parameters.(EntryExitParamNames.MassOfNewAgents{1}));
% StationaryDistKron.mass
% StationaryDistKron.pdf

% simoptions.DistOfNewAgents=kron(pistar_tau,pistar_s); % Note: these should be in 'reverse order'
% simoptions.CondlProbOfSurvivalParamNames={'lambda'};
% simoptions.CondlProbOfSurvival=@(lambda) 1-lambda;
% simoptions.MassOfNewAgents

%% Get the entry and exit variables into the appropriate form.
% Check whether CondlProbOfSurvival is a matrix, or scalar, and act accordingly.
if isscalar(gather(CondlProbOfSurvival))
    CondlProbOfSurvival=gather(CondlProbOfSurvival);
elseif isa(gather(CondlProbOfSurvival),'numeric')
    CondlProbOfSurvival=gather(reshape(CondlProbOfSurvival,[1,N_a*N_z]));
else % Does not appear to have been inputted correctly
    fprintf('ERROR: CondlProbOfSurvival parameter does not appear to have been inputted with correct format \n')
    dbstack
    return
end
% Move these to where they need to be.
DistOfNewAgentsKron=sparse(gather(reshape(DistOfNewAgents,[N_a*N_z,1])));

%% First, set up for Tan improvement (create Gammatranspose, and make pi_z sparse)

optaprime=gather(reshape(Policy_aprime,[1,N_a*N_z]));

if simoptions.endogenousexit==0
    % CondlProbOfSurvival is scalar or a [1,N_a*N_z] row (reshaped above); reshape to a column so sparse() gets a vector
    Gammatranspose=sparse(optaprime+kron(N_a*(0:1:N_z-1),ones(1,N_a)),1:1:N_a*N_z,reshape(CondlProbOfSurvival.*ones(1,N_a*N_z),[N_a*N_z,1]),N_a*N_z,N_a*N_z);
elseif simoptions.endogenousexit==1
    % Note: the (optaprime>0) handles the endogenous exit decisions (the decision to exit is optaprime=0)
    II1=optaprime+kron(N_a*(0:1:N_z-1),ones(1,N_a));
    II2=1:1:N_a*N_z;
    VV=reshape(CondlProbOfSurvival.*ones(1,N_a*N_z),[N_a*N_z,1]);
    Gammatranspose=sparse(II1(optaprime>0),II2(optaprime>0),VV(optaprime>0),N_a*N_z,N_a*N_z);
elseif simoptions.endogenousexit==2
    exitprobabilities=CreateVectorFromParams(Parameters, simoptions.exitprobabilities);
    exitprobs=[1-sum(exitprobabilities),exitprobabilities];
    % Mixed exit (endogenous and exogenous), so we know that CondlProbOfSurvival=reshape(CondlProbOfSurvival,[N_a*N_z,1]);
    Gammatranspose=sparse(optaprime++kron(N_a*(0:1:N_z-1),ones(1,N_a)),1:1:N_a*N_z,reshape((exitprobs(1)+exitprobs(2)*CondlProbOfSurvival).*ones(1,N_a*N_z),[N_a*N_z,1]),N_a*N_z,N_a*N_z);

    % NOTE TO SELF: This wasnt tested when I converted to Tan improvement (as is not in any of the three firm models implemented in toolkit), so following is a copy-paste backup of how it worked without Tan improvement
    % Ptranspose=sparse(N_a,N_a*N_z);
    % Ptranspose(optaprime+N_a*(0:1:N_a*N_z-1))=1;
    % % Ptranspose1=(kron(pi_z',ones(N_a,N_a))).*(kron(exitprob(1)*ones(N_z,1),Ptranspose)); % No exit, and remove exog exit
    % % Ptranspose2=(kron(pi_z',ones(N_a,N_a))).*kron(ones(N_z,1),(ones(N_a,1)*reshape(CondlProbOfSurvival,[1,N_a*N_z])).*Ptranspose); % The order of operations in this line is important, namely multiply the Ptranspose by the survival prob before the multiplication by pi_z
    % % Ptranspose=Ptranspose1+exitprob(2)*Ptranspose2; % Add the appropriate for endogenous exit
    % % Following line does (in one line) what the above three commented out lines do (doing it in one presumably reduces memory usage of Ptranspose1 and Ptranspose2)
    % Ptranspose=((kron(pi_z',ones(N_a,N_a))).*(kron(exitprobs(1)*ones(N_z,1),Ptranspose)))+exitprobs(2)*((kron(pi_z',ones(N_a,N_a))).*kron(ones(N_z,1),(ones(N_a,1)*reshape(CondlProbOfSurvival,[1,N_a*N_z])).*Ptranspose)); % Add the appropriate for endogenous exit
end
pi_z_sparse=sparse(gather(pi_z));


%% The rest is essentially the same regardless of which simoption.parallel is being used
StationaryDistKronOld=sparse(N_a*N_z,1);
currdist=sum(abs(StationaryDistKron.pdf-StationaryDistKronOld));
counter=0;
currdistprev=Inf; nocontraction=0; % for the non-convergence guard below

% Switch into 'mass times pdf' form, and work with that until get
% convergence, then switch solution back into separate mass and pdf form for output.
StationaryDistKron_pdf=sparse(gather(StationaryDistKron.mass*StationaryDistKron.pdf)); % Make it the pdf

% Gammatranspose, pi_z_sparse and DistOfNewAgentsKron are built as sparse cpu above; for gpusparse=1 or 2 move them to the gpu once, before iterating
if simoptions.gpusparse==1 % sparse gpu matrices
    % The agent dist itself is a full gpu vector (sparse*full is full), so no sparse gpuArray ever gets reshaped
    Gammatranspose=gpuArray(Gammatranspose); % cpu sparse becomes gpu sparse
    pi_z_sparse=gpuArray(pi_z_sparse); % cpu sparse becomes gpu sparse
    DistOfNewAgentsKron=gpuArray(full(DistOfNewAgentsKron));
    StationaryDistKron_pdf=gpuArray(full(StationaryDistKron_pdf));
elseif simoptions.gpusparse==2 % full gpu matrices
    Gammatranspose=gpuArray(full(Gammatranspose));
    pi_z_sparse=gpuArray(full(pi_z_sparse)); % Note: despite the name, this is a full gpu matrix when gpusparse=2
    DistOfNewAgentsKron=gpuArray(full(DistOfNewAgentsKron));
    StationaryDistKron_pdf=gpuArray(full(StationaryDistKron_pdf));
end


% Note: this loop does 100 transition applications per counter, so the number of iterations is
% 100*counter. simoptions.maxit counts ITERATIONS (as in the non-entry-exit raws, where counter
% is incremented once per application), so both the loop and the warning below must use 100*counter.
while currdist>simoptions.tolerance && (100*counter)<simoptions.maxit

    for jj=1:100
       %% Following line is essentially the only change that entry and exit require to the actual iteration
        % Note that it works with cdf, rather than pdf. So there are also some lines just pre and post to do that.

        % Two steps of the Tan improvement
        StationaryDistKron_pdf=reshape(Gammatranspose*StationaryDistKron_pdf,[N_a,N_z]); %No point checking distance every single iteration. Do 100, then check.
        StationaryDistKron_pdf=reshape(StationaryDistKron_pdf*pi_z_sparse,[N_a*N_z,1]);

        StationaryDistKron_pdf=MassOfNewAgents*DistOfNewAgentsKron+StationaryDistKron_pdf; %No point checking distance every single iteration. Do 100, then check.
        % Note: Exit, captured in the CondlProbOfSurvival is already included into Ptranspose when it is created.
    end
    StationaryDistKronOld=StationaryDistKron_pdf;

    % Two steps of the Tan improvement
    StationaryDistKron_pdf=reshape(Gammatranspose*StationaryDistKron_pdf,[N_a,N_z]); %No point checking distance every single iteration. Do 100, then check.
    StationaryDistKron_pdf=reshape(StationaryDistKron_pdf*pi_z_sparse,[N_a*N_z,1]);

    StationaryDistKron_pdf=MassOfNewAgents*DistOfNewAgentsKron+StationaryDistKron_pdf; %No point checking distance every single iteration. Do 100, then check.

    currdist=sum(abs(StationaryDistKron_pdf-StationaryDistKronOld));

    % Non-convergence guard. With entry and exit the distribution is NOT normalised inside this
    % loop -- StationaryDistKron is the unnormalised measure whose total is the agent mass -- so
    % currdist is the L1 change in MASS. If exit is unreachable at these parameters, mass simply
    % accumulates at MassOfNewAgents per period, currdist sits flat, and there is no stationary
    % distribution to find. Left alone that grinds the whole simoptions.maxit budget (default 10^6
    % iterations). A contraction factor of essentially 1 sustained over 1000 periods means the answer
    % is not going to arrive: stop and say so, rather than burning 10^8 matrix products.
    % Deliberately conservative (0.9999, ten consecutive blocks): a merely slow model still runs.
    % full() because the distribution is held sparse here, so currdist is a sparse scalar and
    % warning() refuses sparse inputs (the non-entry-exit raw has the same note on its while).
    contractionfactor=gather(full(currdist/currdistprev));
    if contractionfactor>0.9999
        nocontraction=nocontraction+1;
    else
        nocontraction=0;
    end
    if nocontraction>=10
        warning('VFIToolkit:StationaryDistEntryExitNotContracting', ...
            ['StationaryDist with entry-exit is not contracting: factor %.6f per 100 periods after %i periods. ' ...
             'The agent mass is not converging, which usually means exit is unreachable at these parameters, ' ...
             'so no stationary distribution exists. Stopping early and returning the last iterate.'], ...
            contractionfactor,100*counter)
        break
    end
    currdistprev=currdist;
    % Note: I just look for convergence in the pdf and 'assume' the mass will also have converged by then. I should probably correct this.

    counter=counter+1;
    if simoptions.verbose==1
        if rem(counter,50)==0
            % full() because the distribution is held sparse here, so currdist is a sparse scalar and
            % fprintf refuses sparse inputs. This print had never been exercised on the entry-exit path.
            fprintf('StationaryDist_InfHorz: after %i iterations the current distance ratio is %8.6f (currdist/tolerance, convergence when reaches 1) \n', 100*counter, gather(full(currdist))/simoptions.tolerance)
        end
    end
end


if simoptions.parallel==2
    StationaryDistKron.pdf=gpuArray(full(StationaryDistKron_pdf));
else
    StationaryDistKron.pdf=full(StationaryDistKron_pdf);
end
% Turn it into the 'mass and pdf' format required for output.
StationaryDistKron.mass=sum(sum(StationaryDistKron.pdf));
StationaryDistKron.pdf=StationaryDistKron.pdf/StationaryDistKron.mass; % Make it the pdf

if ~((100*counter)<simoptions.maxit)
    warning('SteadyState_Case1 stopped due to reaching simoptions.maxit, this might be causing a problem')
end

end
