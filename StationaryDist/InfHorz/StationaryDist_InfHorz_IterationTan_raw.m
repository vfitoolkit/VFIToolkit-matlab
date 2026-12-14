function StationaryDistKron=StationaryDist_InfHorz_IterationTan_raw(StationaryDistKron,Policy_aprime,N_a,N_z,pi_z,simoptions)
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

% First, get Gamma
Policy_aprimez=Policy_aprime+N_a*(0:1:N_z-1);

%% Use Tan improvement
if simoptions.gpusparse==0 % sparse cpu matrices
    % Cannot reshape() with sparse gpuArrays. [And not obvious how to do Tan improvement without reshape()]
    Policy_aprimez=gather(reshape(Policy_aprimez,[1,N_a*N_z]));

    StationaryDistKron=sparse(gather(StationaryDistKron));

    % Gamma for first step of Tan improvement
    Gammatranspose=sparse(Policy_aprimez,1:1:N_a*N_z,ones(1,N_a*N_z),N_a*N_z,N_a*N_z);
    % pi_z for second step of Tan improvement
    pi_z=sparse(gather(pi_z));

elseif simoptions.gpusparse==1 % sparse gpu matrices
    % The agent dist itself stays a full gpu vector (sparse*full is full), so no sparse gpuArray ever gets reshaped
    Policy_aprimez=gpuArray(reshape(Policy_aprimez,[N_a*N_z,1]));

    StationaryDistKron=gpuArray(full(reshape(StationaryDistKron,[N_a*N_z,1])));

    % Gamma for first step of Tan improvement
    Gammatranspose=sparse(Policy_aprimez,gpuArray((1:1:N_a*N_z)'),ones(N_a*N_z,1,'gpuArray'),N_a*N_z,N_a*N_z);
    % pi_z for second step of Tan improvement
    pi_z=sparse(gpuArray(full(pi_z)));

elseif simoptions.gpusparse==2 % full gpu matrices
    Policy_aprimez=gpuArray(reshape(Policy_aprimez,[N_a*N_z,1]));

    StationaryDistKron=gpuArray(full(reshape(StationaryDistKron,[N_a*N_z,1])));

    % Gamma for first step of Tan improvement
    Gammatranspose=accumarray([Policy_aprimez,gpuArray((1:1:N_a*N_z)')],1,[N_a*N_z,N_a*N_z]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
    % pi_z for second step of Tan improvement
    pi_z=gpuArray(full(pi_z));
end

currdist=Inf;
counter=0;
while currdist>simoptions.tolerance && counter<simoptions.maxit

    % First step of Tan improvement
    StationaryDistKron=reshape(Gammatranspose*StationaryDistKron,[N_a,N_z]); %No point checking distance every single iteration. Do 100, then check.
    % Second step of Tan improvement
    StationaryDistKron=reshape(StationaryDistKron*pi_z,[N_a*N_z,1]);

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
