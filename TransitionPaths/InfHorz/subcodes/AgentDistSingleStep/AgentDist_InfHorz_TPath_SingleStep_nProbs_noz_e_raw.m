function AgentDist=AgentDist_InfHorz_TPath_SingleStep_nProbs_noz_e_raw(AgentDist,Policy_aprime,II1,PolicyProbs,N_a,N_e,pi_e_sparse,gpusparse)
% 'nProbs' refers to n probabilities.
% Policy_aprime has shape [N_a*N_e,N_probs] and contains only the (kron) aprime indexes, no d indexes.
% PolicyProbs are the corresponding probabilities of each of these N_probs.
% II1=repelem((1:1:N_a*N_e)',1,N_probs);
% pi_e_sparse is [N_e,1], the distribution of next period's e

% AgentDist is already sparse and on cpu

if gpusparse==0 % sparse cpu matrices
    Gammatranspose=sparse(gather(Policy_aprime),II1,gather(PolicyProbs),N_a,N_a*N_e); % Note: sparse() will accumulate at repeated indices [only relevant at grid end points]
elseif gpusparse==1 % sparse gpu matrices
    AgentDist=gpuArray(full(AgentDist)); % the agent dist is a full gpu vector (sparse*full is full), so no sparse gpuArray is ever reshaped
    Gammatranspose=sparse(reshape(gpuArray(Policy_aprime),[],1),reshape(gpuArray(II1),[],1),reshape(gpuArray(PolicyProbs),[],1),N_a,N_a*N_e);
    pi_e_sparse=gpuArray(full(pi_e_sparse)); % full gpu vector, so kron(pi_e,.) is full on gpu
elseif gpusparse==2 % full gpu matrices
    AgentDist=gpuArray(full(AgentDist));
    Gammatranspose=accumarray([reshape(gpuArray(Policy_aprime),[],1),reshape(gpuArray(II1),[],1)],reshape(gpuArray(PolicyProbs),[],1),[N_a,N_a*N_e]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
    pi_e_sparse=gpuArray(full(pi_e_sparse));
end

% Two steps of the Tan improvement
AgentDist=Gammatranspose*AgentDist; % [N_a,1]
% full(): kron with the sparse pi_e returns a sparse matrix, and the AggVars multiply the dist into a gpuArray, which
% then gives a sparse gpuArray that isnan() cannot take. (Without e the dist stays full: Gammatranspose times a full
% vector is full.)
AgentDist=full(kron(pi_e_sparse,AgentDist)); % [N_a*N_e,1]


end
