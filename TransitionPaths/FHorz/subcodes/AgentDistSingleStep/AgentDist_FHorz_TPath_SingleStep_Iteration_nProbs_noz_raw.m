function AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_noz_raw(AgentDist,Policy_aprime,PolicyProbs,N_a,N_j,II1,jequalOneDist,gpusparse)
% age weights are handled elsewhere, here all are normalized to one
% AgentDist is [N_a,N_j]
% Policy_aprime=gather(reshape(Policy_aprime,[N_a,N_j,N_probs]));
% PolicyProbs=gather(reshape(PolicyProbs,[N_a,N_j,N_probs]));

if gpusparse==0
    AgentDist=gather(AgentDist);
end

% precompute:
% II1=repelem((1:1:N_a)',1,N_probs);

for jjr=1:(N_j-1)
    jj=N_j-jjr; % It is important that this is in reverse order (due to just overwriting AgentDist)
    if gpusparse==0 % sparse cpu matrices
        AgentDist_jj=sparse(AgentDist(:,jj));
        Gammatranspose=sparse(gather(reshape(Policy_aprime(:,jj,:),[],1)),gather(reshape(II1,[],1)),gather(reshape(PolicyProbs(:,jj,:),[],1)),N_a,N_a);
    elseif gpusparse==1 % sparse gpu matrices (the agent dist stays a full gpu vector, so no sparse gpuArray is ever reshaped)
        AgentDist_jj=gpuArray(full(AgentDist(:,jj)));
        Gammatranspose=sparse(reshape(gpuArray(Policy_aprime(:,jj,:)),[],1),reshape(gpuArray(II1),[],1),reshape(gpuArray(PolicyProbs(:,jj,:)),[],1),N_a,N_a);
    elseif gpusparse==2 % full gpu matrices
        AgentDist_jj=gpuArray(full(AgentDist(:,jj)));
        Gammatranspose=accumarray([reshape(gpuArray(Policy_aprime(:,jj,:)),[],1),reshape(gpuArray(II1),[],1)],reshape(gpuArray(PolicyProbs(:,jj,:)),[],1),[N_a,N_a]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
    end


    AgentDist_jj=Gammatranspose*AgentDist_jj;

    AgentDist(:,jj+1)=full(AgentDist_jj);
end

% Move the solution to the gpu
AgentDist=gpuArray(AgentDist);
AgentDist(:,1)=jequalOneDist; % age j=1 dist

end
