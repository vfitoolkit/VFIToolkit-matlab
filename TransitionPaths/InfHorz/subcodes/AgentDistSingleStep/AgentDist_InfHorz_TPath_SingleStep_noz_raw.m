function AgentDist=AgentDist_InfHorz_TPath_SingleStep_noz_raw(AgentDist,Policy_aprime,II1,II2,N_a,gpusparse)
% II1 and II2 are inputs just so they can be precomputed and then reused each period of transition
% II1=1:1:N_a;
% II2=ones(N_a,1);
% AgentDist is [N_a,1]
% Policy_aprime is [N_a,1], the aprime index

% AgentDist is already sparse and on cpu

if gpusparse==0 % sparse cpu matrices
    Gammatranspose=sparse(gather(Policy_aprime),II1,II2,N_a,N_a);
elseif gpusparse==1 % sparse gpu matrices
    AgentDist=gpuArray(full(AgentDist)); % the agent dist is a full gpu vector (sparse*full is full), so no sparse gpuArray is ever reshaped
    Gammatranspose=sparse(reshape(gpuArray(Policy_aprime),[],1),reshape(gpuArray(II1),[],1),reshape(gpuArray(II2),[],1),N_a,N_a);
elseif gpusparse==2 % full gpu matrices
    AgentDist=gpuArray(full(AgentDist));
    Gammatranspose=accumarray([reshape(gpuArray(Policy_aprime),[],1),reshape(gpuArray(II1),[],1)],reshape(gpuArray(II2),[],1),[N_a,N_a]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
end

% No exogenous shocks, so the Tan improvement is just the one step
AgentDist=Gammatranspose*AgentDist;

end
