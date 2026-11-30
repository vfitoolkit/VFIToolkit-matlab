function AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_nProbs_raw(AgentDist,Policy_aprimez,PolicyProbs,N_a,N_z,N_j,pi_z_J,II1,jequalOneDist,gpusparse)
% age weights are handled elsewhere, here all are normalized to one

% AgentDist=reshape(AgentDist,[N_a*N_z,N_j]);
% Policy_aprimez=gather(reshape(Policy_aprimez,[N_a*N_z,N_j,N_probs]));
% PolicyProbs=gather(reshape(PolicyProbs,[N_a*N_z,N_j,N_probs]));

% precomputed:
% II1=repelem((1:1:N_a*N_z)',1,N_probs);

pi_z_J=gather(pi_z_J);

for jjr=1:(N_j-1)
    jj=N_j-jjr; % It is important that this is in reverse order (due to just overwriting AgentDist)
    if gpusparse==0 % sparse cpu matrices
        AgentDist_jj=sparse(gather(AgentDist(:,jj)));
        Gammatranspose=sparse(gather(reshape(Policy_aprimez(:,jj,:),[],1)),gather(reshape(II1,[],1)),gather(reshape(PolicyProbs(:,jj,:),[],1)),N_a*N_z,N_a*N_z);
        pi_z=sparse(pi_z_J(:,:,jj));
    elseif gpusparse==1 % sparse gpu matrices (the agent dist stays a full gpu vector, so no sparse gpuArray is ever reshaped)
        AgentDist_jj=gpuArray(full(AgentDist(:,jj)));
        Gammatranspose=sparse(reshape(gpuArray(Policy_aprimez(:,jj,:)),[],1),reshape(gpuArray(II1),[],1),reshape(gpuArray(PolicyProbs(:,jj,:)),[],1),N_a*N_z,N_a*N_z);
        pi_z=sparse(gpuArray(full(pi_z_J(:,:,jj))));
    elseif gpusparse==2 % full gpu matrices
        AgentDist_jj=gpuArray(full(AgentDist(:,jj)));
        Gammatranspose=accumarray([reshape(gpuArray(Policy_aprimez(:,jj,:)),[],1),reshape(gpuArray(II1),[],1)],reshape(gpuArray(PolicyProbs(:,jj,:)),[],1),[N_a*N_z,N_a*N_z]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
        pi_z=gpuArray(full(pi_z_J(:,:,jj)));
    end

    % Tan improvement

     % Two steps of the Tan improvement
    AgentDist_jj=reshape(Gammatranspose*AgentDist_jj,[N_a,N_z]); %No point checking distance every single iteration. Do 100, then check.
    AgentDist_jj=reshape(AgentDist_jj*pi_z,[N_a*N_z,1]);

    AgentDist(:,jj+1)=full(AgentDist_jj);
end
% Move result to gpu
AgentDist=gpuArray(AgentDist);
% Note: sparse gpu matrices do exist in matlab, but cannot index nor reshape() them. So cannot do Tan improvement with them.
AgentDist(:,1)=jequalOneDist;


end
