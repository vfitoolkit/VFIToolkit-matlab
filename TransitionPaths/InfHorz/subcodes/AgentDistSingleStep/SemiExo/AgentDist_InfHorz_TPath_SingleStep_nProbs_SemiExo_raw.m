function AgentDist=AgentDist_InfHorz_TPath_SingleStep_nProbs_SemiExo_raw(AgentDist,Policy_dsemiz,Policy_aprime,PolicyProbs,N_probs,N_dsemiz,N_a,N_semiz,N_z,pi_semiz,pi_z_sparse,gpusparse)
% One period (t to t+1) of the agent distribution on an InfHorz transition path, with semi-exogenous state semiz and
% markov z (no e). The states are (a,semiz,z), semiz varying first.
% AgentDist is [N_a*N_semiz*N_z,1] (on cpu)
% 'nProbs': each state goes to N_probs aprime points (e.g. lower and upper grid point with the grid interpolation layer)
% Policy_dsemiz is [N_a*N_semiz*N_z,1], the joint index of the decision variable(s) d2 that determine the semiz transitions
% Policy_aprime is [N_a*N_semiz*N_z,N_probs], the aprime indexes, and PolicyProbs [N_a*N_semiz*N_z,N_probs] their probabilities
% pi_semiz is [N_semiz,N_semiz,N_dsemiz] (semiz,semiz',d2), the t->t+1 transition (on cpu)
% pi_z_sparse is [N_z,N_zprime] (sparse, on cpu), the t->t+1 transition
%
% Tan improvement: the first step maps (a,semiz,z) to (a',semiz',z), folding in semiz->semiz' (which depends on d2),
% the second step is the standard z to z'. [As StationaryDist_InfHorz_SemiExo_raw, one iteration.]

%% Sparsity trick on pi_semiz: N_semizshort is the maximum number of non-zeros in any row of pi_semiz
pi_semiz=gather(pi_semiz);
N_semizshort=max(max(sum((pi_semiz>0),2)));
[pi_semiz_short, idx] = sort(pi_semiz,2); % puts all the zeros on the left of the matrix
pi_semiz_short=pi_semiz_short(:,end-N_semizshort+1:end,:);
idxshort=idx(:,end-N_semizshort+1:end,:);

N_bothz=N_semiz*N_z;
Policy_dsemiz=gather(reshape(Policy_dsemiz,[N_a*N_bothz,1]));
Policy_aprime=gather(reshape(Policy_aprime,[N_a*N_bothz,N_probs]));
PolicyProbs=gather(reshape(PolicyProbs,[N_a*N_bothz,N_probs]));

semizindex_short=repmat(repelem((1:1:N_semiz)',N_a,1),N_z,1)+N_semiz*(0:1:N_semizshort-1)+(N_semiz*N_semizshort)*(Policy_dsemiz-1); % [N_a*N_bothz,N_semizshort], index for (semiz,semizprime(short),dsemiz) in pi_semiz_short and idxshort
zoffset=repelem(N_a*N_semiz*(0:1:N_z-1)',N_a*N_semiz,1); % [Tan improvement, z stays where it is in the first step]
Policy_aprimesemizz=repelem(Policy_aprime,1,N_semizshort)+repmat(N_a*(idxshort(semizindex_short)-1),1,N_probs)+repmat(zoffset,1,N_semizshort*N_probs); % columns are (semiz short) within each of the N_probs aprime points
semiztransitions=repelem(PolicyProbs,1,N_semizshort).*repmat(pi_semiz_short(semizindex_short),1,N_probs); % probability of each aprime point times probability of each semiz'

II2=repelem((1:1:N_a*N_bothz)',1,N_semizshort*N_probs);

if gpusparse==0 % sparse cpu matrices
    Gammatranspose=sparse(Policy_aprimesemizz,II2,semiztransitions,N_a*N_bothz,N_a*N_bothz); % From (a,semiz,z) to (a',semiz',z) [sparse() accumulates at repeated indices]
    AgentDist=gather(AgentDist);
elseif gpusparse==1 % sparse gpu matrices
    AgentDist=gpuArray(full(AgentDist)); % the agent dist is a full gpu vector (sparse*full is full), so no sparse gpuArray is ever reshaped
    Gammatranspose=sparse(reshape(gpuArray(Policy_aprimesemizz),[],1),reshape(gpuArray(II2),[],1),reshape(gpuArray(semiztransitions),[],1),N_a*N_bothz,N_a*N_bothz);
    pi_z_sparse=gpuArray(pi_z_sparse); % cpu sparse becomes gpu sparse (does nothing if the caller already did it)
elseif gpusparse==2 % full gpu matrices
    AgentDist=gpuArray(full(AgentDist));
    Gammatranspose=accumarray([reshape(gpuArray(Policy_aprimesemizz),[],1),reshape(gpuArray(II2),[],1)],reshape(gpuArray(semiztransitions),[],1),[N_a*N_bothz,N_a*N_bothz]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
    pi_z_sparse=full(gpuArray(pi_z_sparse)); % Note: despite the name, a full gpu matrix when gpusparse=2
end

% Two steps of the Tan improvement
AgentDist=reshape(Gammatranspose*AgentDist,[N_a*N_semiz,N_z]);
AgentDist=reshape(AgentDist*pi_z_sparse,[N_a*N_bothz,1]);

AgentDist=full(AgentDist); % returned full (kron with the sparse pi_e would otherwise leave it sparse), as the AggVars multiply it into a gpuArray

end
