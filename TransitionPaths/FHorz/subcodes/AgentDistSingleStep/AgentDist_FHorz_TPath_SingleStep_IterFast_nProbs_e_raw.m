function AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_e_raw(AgentDist,Policy_aprimejz,PolicyProbs,N_a,N_z,N_e,N_j,pi_z_J_sim,pi_e_J_sim,II,exceptlastj,exceptfirstj,justfirstj,jequalOneDist,gpusparse)
% Parallelizes over age jj (age weights are handled elsewhere, here all are normalized to one)
% AgentDist is [N_a*N_j*N_z,N_e] % To be able to do Step 2 of Tan improvement it needs to be this form (note N_j then N_z,N_e)
% pi_z_J_sim is [(N_j-1)*N_z,N_z] (j,z,z')
% pi_e_J_sim is [N_a*(N_j-1)*N_z,N_e]
% Policy_aprime is [N_a*(N_j-1)*N_z*N_e,N_probs], already except last j
% PolicyProbs is [N_a*(N_j-1)*N_z*N_e,N_probs], already except last j

% precomputed:
% II=repelem((1:1:N_a*(N_j-1)*N_z*N_e)',1,N_probs);
% policyexceptlastj=repmat((1:1:N_a)',(N_j-1)*N_z*N_e*N_probs,1)+repmat(repelem(N_a*(0:1:N_j-2)',N_a,1),N_z*N_e*N_probs,1)+repelem(N_a*N_j*(0:1:N_z*N_e*N_probs-1)',N_a*(N_j-1),1);
% exceptlastj=repmat((1:1:N_a)',(N_j-1)*N_z*N_e,1)+repmat(repelem(N_a*(0:1:N_j-2)',N_a,1),N_z*N_e,1)+repelem(N_a*N_j*(0:1:N_z*N_e-1)',N_a*(N_j-1),1);
% exceptfirstj=repmat((1:1:N_a)',(N_j-1)*N_z*N_e,1)+repmat(repelem(N_a*(1:1:N_j-1)',N_a,1),N_z*N_e,1)+repelem(N_a*N_j*(0:1:N_z*N_e-1)',N_a*(N_j-1),1);
% justfirstj=repmat((1:1:N_a)',N_z*N_e,1)+N_a*N_j*repelem((0:1:N_z*N_e-1)',N_a,1);

% Get AgentDist for periods 1:N_j-1
if gpusparse==0 % sparse cpu matrices
    AgentDist_tt=sparse(gather(reshape(AgentDist(exceptlastj),[N_a*(N_j-1)*N_z*N_e,1]))); % avoiding those that correspond to jj=N_j
    Gammatranspose=sparse(gather(Policy_aprimejz),II,gather(PolicyProbs),N_a*(N_j-1)*N_z,N_a*(N_j-1)*N_z*N_e);
elseif gpusparse==1 % sparse gpu matrices (the agent dist stays a full gpu vector, so no sparse gpuArray is ever reshaped)
    AgentDist_tt=gpuArray(full(reshape(AgentDist(exceptlastj),[N_a*(N_j-1)*N_z*N_e,1])));
    Gammatranspose=sparse(reshape(gpuArray(Policy_aprimejz),[],1),reshape(gpuArray(II),[],1),reshape(gpuArray(PolicyProbs),[],1),N_a*(N_j-1)*N_z,N_a*(N_j-1)*N_z*N_e);
    pi_z_J_sim=gpuArray(pi_z_J_sim); % cpu sparse becomes gpu sparse (does nothing if the caller already did it)
elseif gpusparse==2 % full gpu matrices
    AgentDist_tt=gpuArray(full(reshape(AgentDist(exceptlastj),[N_a*(N_j-1)*N_z*N_e,1])));
    Gammatranspose=accumarray([reshape(gpuArray(Policy_aprimejz),[],1),reshape(gpuArray(II),[],1)],reshape(gpuArray(PolicyProbs),[],1),[N_a*(N_j-1)*N_z,N_a*(N_j-1)*N_z*N_e]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
    pi_z_J_sim=full(gpuArray(pi_z_J_sim));
end

% Tan improvement Step 1
% Note: N_j-1, not N_j
% Note that Gamma goes from (a,j,z,e) to (a',j,z) [Gammatranspose is has these reversed]

AgentDist_tt=reshape(Gammatranspose*AgentDist_tt,[N_a,(N_j-1)*N_z]);

% Tan improvement Step 2

% Note, we just construct a block-diagonal, the blocks are the (z,z'). The diagonal is j.
% Because we are going from an agent dist on j=1,...,N_j-1 to an agent dist
% on j=2,...,N_j the diagonal for j actually corresponds to deterministic ageing
AgentDist_tt=reshape(AgentDist_tt*pi_z_J_sim,[N_a*(N_j-1)*N_z,1]);

AgentDist_tt=gpuArray(full(AgentDist_tt)).*pi_e_J_sim; % put e' in

AgentDist(exceptfirstj)=AgentDist_tt; % N_a*N_z+1 is avoiding those that correspond to jj=1

AgentDist(justfirstj)=jequalOneDist; % age j=1 dist


end
