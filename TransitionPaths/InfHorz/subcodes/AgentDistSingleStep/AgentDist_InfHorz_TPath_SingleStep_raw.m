function AgentDist=AgentDist_InfHorz_TPath_SingleStep_raw(AgentDist,Policy_aprimez,II1,II2,N_a,N_z,pi_z_sparse,gpusparse)
% II1 and II2 are inputs just so they can be precomputed and then reused each period of transition
% II1=gpuArray(1:1:N_a*N_z);
% II2=ones(N_a*N_z,1,'gpuArray');
% AgentDist is [N_a*N_z,1]
% Policy_aprimez is either [2,N_a,N_z] if N_d>0 or [N_a,N_z] if N_d==0
% pi_z_sparse is [N_z,N_zprime]

% AgentDist is already sparse and on cpu

if gpusparse==0 % sparse cpu matrices
    Gammatranspose=sparse(gather(Policy_aprimez),II1,II2,N_a*N_z,N_a*N_z);
elseif gpusparse==1 % sparse gpu matrices
    AgentDist=gpuArray(full(AgentDist)); % the agent dist is a full gpu vector (sparse*full is full), so no sparse gpuArray is ever reshaped
    Gammatranspose=sparse(reshape(gpuArray(Policy_aprimez),[],1),reshape(gpuArray(II1),[],1),reshape(gpuArray(II2),[],1),N_a*N_z,N_a*N_z);
    pi_z_sparse=gpuArray(pi_z_sparse); % cpu sparse becomes gpu sparse (does nothing if the caller already did it)
elseif gpusparse==2 % full gpu matrices
    AgentDist=gpuArray(full(AgentDist));
    Gammatranspose=accumarray([reshape(gpuArray(Policy_aprimez),[],1),reshape(gpuArray(II1),[],1)],reshape(gpuArray(II2),[],1),[N_a*N_z,N_a*N_z]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
    pi_z_sparse=full(gpuArray(pi_z_sparse)); % Note: despite the name, a full gpu matrix when gpusparse=2
end

% Two steps of the Tan improvement
AgentDist=reshape(Gammatranspose*AgentDist,[N_a,N_z]);
AgentDist=reshape(AgentDist*pi_z_sparse,[N_a*N_z,1]);

end
