function AgentDist=AgentDist_FHorz_TPath_SingleStep_Iteration_SemiExo_e_raw(AgentDist,Policy_dsemiexo,Policy_aprime,N_dsemiz,N_a,N_semiz,N_z,N_e,N_j,pi_semiz_J,pi_z_J,pi_e_J,jequalOneDist,gpusparse)
% One time-step of the agent distribution iteration, with semi-exogenous state, markov z, and iid e.
% age weights are handled elsewhere, here all are normalized to one
% AgentDist is [N_a*N_semiz*N_z*N_e,N_j] (the time-t panel); output is the time-(t+1) panel
% Policy_dsemiexo and Policy_aprime are [N_a*N_semiz*N_z*N_e,N_j]
% semiz->semiz' (depends on d2) is folded into Gammatranspose (which also sums out e); z->z' is the Tan second step; e' is added via kron(pi_e,.)

%% Sparsity trick on pi_semiz_J
N_semizshort=max(max(max(sum((pi_semiz_J>0),2))));
[pi_semiz_J_short, idx] = sort(pi_semiz_J,2);
pi_semiz_J_short=pi_semiz_J_short(:,end-N_semizshort+1:end,:,:);
idxshort=idx(:,end-N_semizshort+1:end,:,:);

N_bothz=N_semiz*N_z;
Policy_dsemiexo=gather(Policy_dsemiexo);
Policy_aprime=gather(Policy_aprime);
pi_semiz_J_short=gather(pi_semiz_J_short);
idxshort=gather(idxshort);
pi_z_J=gather(pi_z_J);
semizindexbase=repmat(repelem((1:1:N_semiz)',N_a,1),N_z*N_e,1)+N_semiz*(0:1:N_semizshort-1); % age-independent part of semizindex_short
zprimeoffset=repmat(repelem(N_a*N_semiz*(0:1:N_z-1)',N_a*N_semiz,1),N_e,1);
% semizindex_short_jj (built per age below) is [N_a*N_semiz*N_z*N_e,N_semizshort]

if gpusparse==0
    AgentDist=gather(AgentDist);
end

II2=repelem((1:1:N_a*N_bothz*N_e)',1,N_semizshort);

for jjr=1:(N_j-1)
    jj=N_j-jjr; % It is important that this is in reverse order (due to just overwriting AgentDist)

    semizindex_short_jj=semizindexbase+(N_semiz*N_semizshort)*(Policy_dsemiexo(:,jj)-1)+(N_semiz*N_semizshort*N_dsemiz)*(jj-1);
    Policy_aprimesemizz_jj=repelem(Policy_aprime(:,jj),1,N_semizshort)+N_a*(idxshort(semizindex_short_jj)-1)+zprimeoffset; % add semiz' index, and z' index for Tan improvement
    semiztransitions_jj=pi_semiz_J_short(semizindex_short_jj);

    if gpusparse==0 % sparse cpu matrices
        AgentDist_jj=sparse(AgentDist(:,jj));
        Gammatranspose=sparse(Policy_aprimesemizz_jj,II2,semiztransitions_jj,N_a*N_bothz,N_a*N_bothz*N_e); % From (a,semiz,z,e) to (a',semiz',z)
        pi_z=sparse(pi_z_J(:,:,jj));
        pi_e=sparse(gather(pi_e_J(:,jj+1))); % pi_e_J(:,jj+1) is the distribution of the e realized in period jj+1
    elseif gpusparse==1 % sparse gpu matrices (the agent dist stays a full gpu vector, so no sparse gpuArray is ever reshaped)
        AgentDist_jj=gpuArray(full(AgentDist(:,jj)));
        Gammatranspose=sparse(reshape(gpuArray(Policy_aprimesemizz_jj),[],1),reshape(gpuArray(II2),[],1),reshape(gpuArray(semiztransitions_jj),[],1),N_a*N_bothz,N_a*N_bothz*N_e);
        pi_z=sparse(gpuArray(full(pi_z_J(:,:,jj))));
        pi_e=gpuArray(full(pi_e_J(:,jj+1))); % full gpu vector, so kron(pi_e,.) is full on gpu
    elseif gpusparse==2 % full gpu matrices
        AgentDist_jj=gpuArray(full(AgentDist(:,jj)));
        Gammatranspose=accumarray([reshape(gpuArray(Policy_aprimesemizz_jj),[],1),reshape(gpuArray(II2),[],1)],reshape(gpuArray(semiztransitions_jj),[],1),[N_a*N_bothz,N_a*N_bothz*N_e]); % Note: accumarray() will accumulate at repeated indices (as does sparse())
        pi_z=gpuArray(full(pi_z_J(:,:,jj)));
        pi_e=gpuArray(full(pi_e_J(:,jj+1)));
    end

    % First step of Tan improvement (e is summed out by Gammatranspose)
    AgentDist_jj=reshape(Gammatranspose*AgentDist_jj,[N_a*N_semiz,N_z]);
    % Second step of Tan improvement
    AgentDist_jj=reshape(AgentDist_jj*pi_z,[N_a*N_bothz,1]);

    % Add e back into the distribution
    AgentDist_jj=kron(pi_e,AgentDist_jj);

    AgentDist(:,jj+1)=full(AgentDist_jj);
end

% Move the solution to the gpu
AgentDist=gpuArray(AgentDist);
AgentDist(:,1)=jequalOneDist; % age j=1 dist

end
