function StationaryDist=StationaryDist_InfHorz_Iteration_nProbs_e_raw(StationaryDist,Policy_aprime,PolicyProbs,N_probs,N_a,N_z,N_e,pi_z,pi_e,simoptions)
% 'nProbs' refers to N_probs probabilities.
% Policy_aprime has an additional dimension of length N_probs which is the N_probs points (and contains only the aprime indexes, no d indexes as would usually be the case).
% PolicyProbs are the corresponding probabilities of each of these N_probs.

% simoptions.gpusparse: =0 sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
if ~isfield(simoptions,'gpusparse')
    simoptions.gpusparse=0;
end

% Policy_aprime and PolicyProbs are currently [N_a,N_z*N_e,N_probs]
Policy_aprimez=Policy_aprime+repmat(N_a*gpuArray(0:1:N_z-1),1,N_e);  % Note: add z' index following the z dimension [Tan improvement, z stays where it is]

%% Use Tan improvement
if simoptions.gpusparse==0 % sparse cpu matrices
    % Cannot do max on sparse gpu matrix in Matlab yet, so this is on cpu
    Policy_aprimez=gather(reshape(Policy_aprimez,[N_a*N_z*N_e,N_probs])); % sparse() requires inputs to be 2-D
    PolicyProbs=gather(reshape(PolicyProbs,[N_a*N_z*N_e,N_probs])); % sparse() requires inputs to be 2-D

    StationaryDist=sparse(gather(StationaryDist)); % use sparse matrix

    % Precompute
    II2=repmat((1:1:N_a*N_z*N_e)',1,N_probs); %  Index for this period (a,z), note the N_probs-copies

    % Gamma for first step of Tan improvement
    Gammatranspose=sparse(Policy_aprimez,II2,PolicyProbs,N_a*N_z,N_a*N_z*N_e); % Note: sparse() will accumulate at repeated indices

    % pi_z for second step of Tan improvement
    pi_z=sparse(gather(pi_z));

    % pi_e
    pi_e=sparse(gather(pi_e));

elseif simoptions.gpusparse==1 % sparse gpu matrices
    % The agent dist itself stays a full gpu vector (sparse*full is full), so no sparse gpuArray ever gets reshaped (and max() is of a full gpu vector)
    Policy_aprimez=reshape(Policy_aprimez,[N_a*N_z*N_e*N_probs,1]);
    PolicyProbs=reshape(gpuArray(PolicyProbs),[N_a*N_z*N_e*N_probs,1]);

    StationaryDist=gpuArray(full(reshape(StationaryDist,[N_a*N_z*N_e,1])));

    % Precompute
    II2=repmat(gpuArray((1:1:N_a*N_z*N_e)'),N_probs,1); %  Index for this period (a,z,e), note the N_probs-copies

    % Gamma for first step of Tan improvement
    Gammatranspose=sparse(Policy_aprimez,II2,PolicyProbs,N_a*N_z,N_a*N_z*N_e); % Note: sparse() will accumulate at repeated indices

    % pi_z for second step of Tan improvement
    pi_z=sparse(gpuArray(full(pi_z)));

    % pi_e (a full gpu vector, so kron(pi_e,StationaryDist) is full on gpu)
    pi_e=gpuArray(full(pi_e));

elseif simoptions.gpusparse==2 % full gpu matrices
    Policy_aprimez=reshape(Policy_aprimez,[N_a*N_z*N_e*N_probs,1]);
    PolicyProbs=reshape(gpuArray(PolicyProbs),[N_a*N_z*N_e*N_probs,1]);

    StationaryDist=gpuArray(full(reshape(StationaryDist,[N_a*N_z*N_e,1])));

    % Precompute
    II2=repmat(gpuArray((1:1:N_a*N_z*N_e)'),N_probs,1); %  Index for this period (a,z,e), note the N_probs-copies

    % Gamma for first step of Tan improvement
    Gammatranspose=accumarray([Policy_aprimez,II2],PolicyProbs,[N_a*N_z,N_a*N_z*N_e]); % Note: accumarray() will accumulate at repeated indices (as does sparse())

    % pi_z for second step of Tan improvement
    pi_z=gpuArray(full(pi_z));

    % pi_e
    pi_e=gpuArray(full(pi_e));
end

currdist=Inf;
counter=0;
while currdist>simoptions.tolerance && counter<simoptions.maxit

    % First step of Tan improvement
    StationaryDist=reshape(Gammatranspose*StationaryDist,[N_a,N_z]); %No point checking distance every single iteration. Do 100, then check.
    % Second step of Tan improvement
    StationaryDist=reshape(StationaryDist*pi_z,[N_a*N_z,1]);

    % Put e back into dist
    StationaryDist=kron(pi_e,StationaryDist);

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

% Convert back to full matrix for output
StationaryDist=gpuArray(full(StationaryDist));

end