function AgentDist=AgentDist_FHorz_TPath_SingleStep_IterFast_nProbs_SemiExo_raw(AgentDist,Policy_dsemiexo,Policy_aprime,PolicyProbs,N_probs,N_dsemiz,N_a,N_semiz,N_z,N_j,pi_semiz_J,pi_z_J_sim,jequalOneDist,gpusparse)
% fastOLG: parallelizes over age jj. One time-step of the agent distribution, semi-exogenous state and markov z (no e), grid interpolation layer (N_probs points).
% age weights are handled elsewhere, here all are normalized to one
% AgentDist is [N_a*N_j*N_semiz*N_z,1], STORED (a,j,semiz,z) with a fastest (computed in (a,semiz,j,z) order, see the index sets)
% Policy_dsemiexo is [N_a*N_semiz*N_z,N_j]; Policy_aprime and PolicyProbs are [N_a*N_semiz*N_z,N_probs,N_j]
% pi_z_J_sim is [(N_j-1)*N_z,(N_j-1)*N_z] block-diagonal (j,z,j',z')

N_asemiz=N_a*N_semiz;

%% Sparsity trick on pi_semiz_J
N_semizshort=max(max(max(sum((pi_semiz_J>0),2))));
[pi_semiz_J_short, idx] = sort(pi_semiz_J,2);
pi_semiz_J_short=gather(pi_semiz_J_short(:,end-N_semizshort+1:end,:,:));
idxshort=gather(idx(:,end-N_semizshort+1:end,:,:));

% Restrict policy to ages j=1,...,N_j-1 and put in (a,semiz,j,z) order (rows), probs in columns
Policy_dsemiexo=reshape(Policy_dsemiexo,[N_asemiz,N_z,N_j]);
Policy_dsemiexo=gather(reshape(permute(Policy_dsemiexo(:,:,1:N_j-1),[1,3,2]),[N_asemiz*(N_j-1)*N_z,1]));
Policy_aprime=permute(reshape(Policy_aprime,[N_asemiz,N_z,N_probs,N_j]),[1,4,2,3]); % [N_asemiz,N_j,N_z,N_probs]
Policy_aprime=gather(reshape(Policy_aprime(:,1:N_j-1,:,:),[N_asemiz*(N_j-1)*N_z,N_probs]));
PolicyProbs=permute(reshape(PolicyProbs,[N_asemiz,N_z,N_probs,N_j]),[1,4,2,3]); % [N_asemiz,N_j,N_z,N_probs]
PolicyProbs=gather(reshape(PolicyProbs(:,1:N_j-1,:,:),[N_asemiz*(N_j-1)*N_z,N_probs]));

semizindexbase=repmat(repelem((1:1:N_semiz)',N_a,1),(N_j-1)*N_z,1)+N_semiz*(0:1:N_semizshort-1);
jtermsemiz=(N_semiz*N_semizshort*N_dsemiz)*repmat(repelem((0:1:N_j-2)',N_asemiz,1),N_z,1);
destoffset=repmat(repelem(N_asemiz*(0:1:N_j-2)',N_asemiz,1),N_z,1)+repelem(N_asemiz*(N_j-1)*(0:1:N_z-1)',N_asemiz*(N_j-1),1);

semizindex_short=semizindexbase+(N_semiz*N_semizshort)*(Policy_dsemiexo-1)+jtermsemiz;
Policy_aprimesemizz=repelem(Policy_aprime,1,N_semizshort)+repmat(N_a*(idxshort(semizindex_short)-1),1,N_probs)+destoffset; % destoffset broadcasts over columns
PolicyProbs_comb=repelem(PolicyProbs,1,N_semizshort).*repmat(pi_semiz_J_short(semizindex_short),1,N_probs);

II2=repelem((1:1:N_asemiz*(N_j-1)*N_z)',1,N_semizshort*N_probs);

% The dist is STORED (a,j,semiz,z) with e in columns, the same layout as without semiz (with semiz as part of z),
% but the computation below works in (a,semiz,j,z,e) order, as the semiz transition moves a and semiz together.
% These index sets read and write the stored dist in that computation order, so nothing else needs to know.
exceptlastj=repmat((1:1:N_a)',N_semiz*(N_j-1)*N_z,1)+repmat(repelem(N_a*N_j*(0:1:N_semiz-1)',N_a,1),(N_j-1)*N_z,1)+repmat(repelem(N_a*(0:1:N_j-2)',N_asemiz,1),N_z,1)+repelem(N_a*N_j*N_semiz*(0:1:N_z-1)',N_asemiz*(N_j-1),1);
exceptfirstj=repmat((1:1:N_a)',N_semiz*(N_j-1)*N_z,1)+repmat(repelem(N_a*N_j*(0:1:N_semiz-1)',N_a,1),(N_j-1)*N_z,1)+repmat(repelem(N_a*(1:1:N_j-1)',N_asemiz,1),N_z,1)+repelem(N_a*N_j*N_semiz*(0:1:N_z-1)',N_asemiz*(N_j-1),1);
justfirstj=repmat((1:1:N_a)',N_semiz*N_z,1)+repmat(repelem(N_a*N_j*(0:1:N_semiz-1)',N_a,1),N_z,1)+repelem(N_a*N_j*N_semiz*(0:1:N_z-1)',N_asemiz,1);

% Tan improvement Step 1
if gpusparse==0 % sparse cpu matrices
    AgentDist_tt=sparse(gather(AgentDist(exceptlastj)));
    Gammatranspose=sparse(Policy_aprimesemizz,II2,PolicyProbs_comb,N_asemiz*(N_j-1)*N_z,N_asemiz*(N_j-1)*N_z); % sparse() accumulates at repeated indices
elseif gpusparse==1 % sparse gpu matrices (the agent dist stays a full gpu vector, so no sparse gpuArray is ever reshaped)
    AgentDist_tt=gpuArray(full(AgentDist(exceptlastj)));
    Gammatranspose=sparse(reshape(gpuArray(Policy_aprimesemizz),[],1),reshape(gpuArray(II2),[],1),reshape(gpuArray(PolicyProbs_comb),[],1),N_asemiz*(N_j-1)*N_z,N_asemiz*(N_j-1)*N_z);
    pi_z_J_sim=gpuArray(pi_z_J_sim); % cpu sparse becomes gpu sparse (does nothing if the caller already did it)
elseif gpusparse==2 % full gpu matrices
    AgentDist_tt=gpuArray(full(AgentDist(exceptlastj)));
    Gammatranspose=accumarray([reshape(gpuArray(Policy_aprimesemizz),[],1),reshape(gpuArray(II2),[],1)],reshape(gpuArray(PolicyProbs_comb),[],1),[N_asemiz*(N_j-1)*N_z,N_asemiz*(N_j-1)*N_z]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
    pi_z_J_sim=full(gpuArray(pi_z_J_sim));
end
AgentDist_tt=reshape(Gammatranspose*AgentDist_tt,[N_asemiz,(N_j-1)*N_z]);
% Tan improvement Step 2
AgentDist_tt=reshape(AgentDist_tt*pi_z_J_sim,[N_asemiz*(N_j-1)*N_z,1]);

AgentDist(exceptfirstj)=gpuArray(full(AgentDist_tt));
AgentDist(justfirstj)=jequalOneDist; % age j=1 dist

end
