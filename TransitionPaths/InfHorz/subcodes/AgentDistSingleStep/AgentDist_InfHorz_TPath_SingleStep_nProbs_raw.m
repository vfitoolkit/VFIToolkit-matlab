function AgentDist=AgentDist_InfHorz_TPath_SingleStep_nProbs_raw(AgentDist,Policy_aprimez,II1,PolicyProbs,N_a,N_z,pi_z_sparse,gpusparse)
% 'nProbs' refers to n probabilities.
% Policy_aprimez has shape [N_a*N_z,N_probs] and contains only the (kron) aprime indexes, no d indexes.
% PolicyProbs are the corresponding probabilities of each of these N_probs.

% AgentDist is already sparse and on cpu

% Gamma for first step of Tan improvement
if gpusparse==0 % sparse cpu matrices
    Gammatranspose=sparse(gather(Policy_aprimez),II1,gather(PolicyProbs),N_a*N_z,N_a*N_z); % Note: sparse() will accumulate at repeated indices [only relevant at grid end points]
elseif gpusparse==1 % sparse gpu matrices
    AgentDist=gpuArray(full(AgentDist)); % the agent dist is a full gpu vector (sparse*full is full), so no sparse gpuArray is ever reshaped
    Gammatranspose=sparse(reshape(gpuArray(Policy_aprimez),[],1),reshape(gpuArray(II1),[],1),reshape(gpuArray(PolicyProbs),[],1),N_a*N_z,N_a*N_z);
    pi_z_sparse=gpuArray(pi_z_sparse); % cpu sparse becomes gpu sparse (does nothing if the caller already did it)
elseif gpusparse==2 % full gpu matrices
    AgentDist=gpuArray(full(AgentDist));
    Gammatranspose=accumarray([reshape(gpuArray(Policy_aprimez),[],1),reshape(gpuArray(II1),[],1)],reshape(gpuArray(PolicyProbs),[],1),[N_a*N_z,N_a*N_z]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
    pi_z_sparse=full(gpuArray(pi_z_sparse)); % Note: despite the name, a full gpu matrix when gpusparse=2
end

% Two steps of the Tan improvement
AgentDist=reshape(Gammatranspose*AgentDist,[N_a,N_z]); %No point checking distance every single iteration. Do 100, then check.
AgentDist=reshape(AgentDist*pi_z_sparse,[N_a*N_z,1]);


end
