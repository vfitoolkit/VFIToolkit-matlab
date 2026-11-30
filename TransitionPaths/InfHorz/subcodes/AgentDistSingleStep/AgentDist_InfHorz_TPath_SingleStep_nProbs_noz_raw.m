function AgentDist=AgentDist_InfHorz_TPath_SingleStep_nProbs_noz_raw(AgentDist,Policy_aprime,II1,PolicyProbs,N_a,gpusparse)
% 'nProbs' refers to n probabilities.
% Policy_aprime has shape [N_a,N_probs] and contains only the (kron) aprime indexes, no d indexes.
% PolicyProbs are the corresponding probabilities of each of these N_probs.
% II1=repelem((1:1:N_a)',1,N_probs);

% AgentDist is already sparse and on cpu

if gpusparse==0 % sparse cpu matrices
    Gammatranspose=sparse(gather(Policy_aprime),II1,gather(PolicyProbs),N_a,N_a); % Note: sparse() will accumulate at repeated indices [only relevant at grid end points]
elseif gpusparse==1 % sparse gpu matrices
    AgentDist=gpuArray(full(AgentDist)); % the agent dist is a full gpu vector (sparse*full is full), so no sparse gpuArray is ever reshaped
    Gammatranspose=sparse(reshape(gpuArray(Policy_aprime),[],1),reshape(gpuArray(II1),[],1),reshape(gpuArray(PolicyProbs),[],1),N_a,N_a);
elseif gpusparse==2 % full gpu matrices
    AgentDist=gpuArray(full(AgentDist));
    Gammatranspose=accumarray([reshape(gpuArray(Policy_aprime),[],1),reshape(gpuArray(II1),[],1)],reshape(gpuArray(PolicyProbs),[],1),[N_a,N_a]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
end

% No exogenous shocks, so the Tan improvement is just the one step
AgentDist=Gammatranspose*AgentDist;


end
