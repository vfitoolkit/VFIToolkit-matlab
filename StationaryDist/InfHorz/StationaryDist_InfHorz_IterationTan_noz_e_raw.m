function StationaryDist=StationaryDist_InfHorz_IterationTan_noz_e_raw(StationaryDist,Policy_aprime,N_a,N_e,pi_e,simoptions)
% Will treat the agents as being on a continuum of mass 1.
% Uses the improvement of: Tan (2020) - A fast and low computational memory algorithm for non-stochastic simulations in heterogeneous agent models

% Options needed
%  simoptions.tolerance
%  simoptions.maxit
%  simoptions.multiiter
%  simoptions.gpusparse (=0 sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices)

if ~isfield(simoptions,'gpusparse')
    simoptions.gpusparse=0;
end

% Policy_aprime is currently [N_a,N_e]

%% Use Tan improvement
if simoptions.gpusparse==0 % sparse cpu matrices
    % Cannot reshape() with sparse gpuArrays. [And not obvious how to do Tan improvement without reshape()]
    Policy_aprime=gather(reshape(Policy_aprime,[N_a*N_e,1])); % sparse() requires inputs to be 2-D

    StationaryDist=sparse(gather(StationaryDist));

    % Gamma for first step of Tan improvement
    Gammatranspose=sparse(Policy_aprime,1:1:N_a*N_e,ones(1,N_a*N_e),N_a,N_a*N_e);
    % pi_e
    pi_e=sparse(gather(pi_e));

elseif simoptions.gpusparse==1 % sparse gpu matrices
    % The agent dist itself stays a full gpu vector (sparse*full is full), so no sparse gpuArray ever gets reshaped
    Policy_aprime=gpuArray(reshape(Policy_aprime,[N_a*N_e,1]));

    StationaryDist=gpuArray(full(reshape(StationaryDist,[N_a*N_e,1])));

    % Gamma for first step of Tan improvement
    Gammatranspose=sparse(Policy_aprime,gpuArray((1:1:N_a*N_e)'),ones(N_a*N_e,1,'gpuArray'),N_a,N_a*N_e);
    % pi_e (a full gpu vector, so kron(pi_e,StationaryDist) is full on gpu)
    pi_e=gpuArray(full(pi_e));

elseif simoptions.gpusparse==2 % full gpu matrices
    Policy_aprime=gpuArray(reshape(Policy_aprime,[N_a*N_e,1]));

    StationaryDist=gpuArray(full(reshape(StationaryDist,[N_a*N_e,1])));

    % Gamma for first step of Tan improvement
    Gammatranspose=accumarray([Policy_aprime,gpuArray((1:1:N_a*N_e)')],1,[N_a,N_a*N_e]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
    % pi_e
    pi_e=gpuArray(full(pi_e));
end

currdist=Inf;
counter=0;
while currdist>simoptions.tolerance && counter<simoptions.maxit

    % First step of Tan improvement
    StationaryDist=Gammatranspose*StationaryDist; %No point checking distance every single iteration. Do 100, then check.

     % Put e back into dist
    StationaryDist=kron(pi_e,StationaryDist);

    % Only check convergence every couple of iterations
    if rem(counter,simoptions.multiiter)==0
        StationaryDistKronOld=StationaryDist;
    elseif rem(counter,simoptions.multiiter)==10
        currdist=max(abs(StationaryDist-StationaryDistKronOld));
    end

    counter=counter+1;

    if simoptions.verbose==1
        if rem(counter,50)==0
            fprintf('StationaryDist_InfHorz: after %i iterations the current distance ratio is %8.6f (currdist/tolerance, convergence when reaches 1) \n', counter, gather(full(currdist))/simoptions.tolerance)
        end
    end
end

%%
% Convert back to full matrix for output (on cpu, whichever simoptions.gpusparse was used)
StationaryDist=gather(full(StationaryDist));

if ~(counter<simoptions.maxit)
    warning('SteadyState_Case1 stopped due to reaching simoptions.maxit, this might be causing a problem')
end

end
