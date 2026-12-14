function StationaryDistKron=StationaryDist_InfHorz_IterationTan_noz_raw(StationaryDistKron,Policy_aprime,N_a,simoptions)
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

%% Use Tan improvement [not actually relevant without z variable]
if simoptions.gpusparse==0 % sparse cpu matrices
    % First, get Gamma
    Policy_aprime=gather(reshape(Policy_aprime,[1,N_a]));

    StationaryDistKron=sparse(gather(StationaryDistKron));

    % Gamma for first step of Tan improvement
    Gammatranspose=sparse(Policy_aprime,1:1:N_a,ones(1,N_a),N_a,N_a);

elseif simoptions.gpusparse==1 % sparse gpu matrices
    % The agent dist itself stays a full gpu vector (sparse*full is full), so no sparse gpuArray ever gets reshaped
    Policy_aprime=gpuArray(reshape(Policy_aprime,[N_a,1]));

    StationaryDistKron=gpuArray(full(reshape(StationaryDistKron,[N_a,1])));

    % Gamma for first step of Tan improvement
    Gammatranspose=sparse(Policy_aprime,gpuArray((1:1:N_a)'),ones(N_a,1,'gpuArray'),N_a,N_a);

elseif simoptions.gpusparse==2 % full gpu matrices
    Policy_aprime=gpuArray(reshape(Policy_aprime,[N_a,1]));

    StationaryDistKron=gpuArray(full(reshape(StationaryDistKron,[N_a,1])));

    % Gamma for first step of Tan improvement
    Gammatranspose=accumarray([Policy_aprime,gpuArray((1:1:N_a)')],1,[N_a,N_a]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
end

currdist=Inf;
counter=0;
while currdist>simoptions.tolerance && counter<simoptions.maxit

    % First step of Tan improvement
    StationaryDistKron=reshape(Gammatranspose*StationaryDistKron,[N_a,1]); %No point checking distance every single iteration. Do 100, then check.

    % Only check convergence every couple of iterations
    if rem(counter,simoptions.multiiter)==0
        StationaryDistKronOld=StationaryDistKron;
    elseif rem(counter,simoptions.multiiter)==10
        currdist=max(abs(StationaryDistKron-StationaryDistKronOld));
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
StationaryDistKron=gather(full(StationaryDistKron));

if ~(counter<simoptions.maxit)
    warning('SteadyState_Case1 stopped due to reaching simoptions.maxit, this might be causing a problem')
end

end
