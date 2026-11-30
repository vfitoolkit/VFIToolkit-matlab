function StationaryDist=StationaryDist_FHorz_Iteration_SemiExo_nProbs_e_raw(jequaloneDistKron,AgeWeightParamNames,Policy_dsemiexo,Policy_aprime,PolicyProbs,N_probs,N_dsemiz,N_a,N_semiz,N_z,N_e,N_j,pi_semiz_J,pi_z_J,pi_e_J,Parameters,gpusparse)
% 'nProbs' refers to N_probs probabilities.
% Policy_aprime has an additional dimension of length N_probs which is the N_probs points (and contains only the aprime indexes, no d indexes as would usually be the case).
% PolicyProbs are the corresponding probabilities of each of these N_probs.

% When we use semiz, we need to use a different shape for Policy_aprime.
% sparse() limits us to 2-D, and we need to get in a semiz' dimension. So I
% put a&semiz&z together into the 1st dim, semiz'&nprobs into the 2nd dim.

% Note: Tried doing creation of semiztransitions, etc., in parallel over jj
% before the loop. Having it in the loop massively reduces the memory-use which
% was a bottleneck when parallel over jj, and the runtime is actually if
% anything faster in the loop version that it was parallel over jj.

%%
% It is likely that most of the elements in pi_semiz_J are zero, we can
% take advantage of this to speed things up. Ignore for a moment the
% dependence on d and j, and pretend it is just a N_semiz-by-N_semiz
% matrix. Then we can calculate N_semizshort=max(sum((pi_semiz>0),2)), the
% maximum number of non-zeros in any row of pi_semiz. And we then use this
% in place of N_semiz as the second dimension.

N_semizshort=max(max(max(sum((pi_semiz_J>0),2))));
% Create smaller version of pi_semiz_J that eliminates as many non-zeros as possible
[pi_semiz_J_short, idx] = sort(pi_semiz_J,2); % puts all the zeros on the left of the matrix

pi_semiz_J_short=pi_semiz_J_short(:,end-N_semizshort+1:end,:,:);
idxshort=idx(:,end-N_semizshort+1:end,:,:);

N_bothz=N_semiz*N_z;
semizindexbase=repmat(repelem((1:1:N_semiz)',N_a,1),N_z*N_e,1)+N_semiz*(0:1:N_semizshort-1); % age-independent part of semizindex_short
zprimeoffset=repmat(repelem(N_a*N_semiz*(0:1:N_z-1)',N_a*N_semiz,1),N_e,1);
% semizindex_short_jj (built per age below) is [N_a*N_semiz*N_z*N_e,N_semizshort], used to index pi_semiz_J_short and idxshort which are [N_semiz,N_semizshort,N_dsemiz,N_j-1]

%% Use Tan improvement

StationaryDist=zeros(N_a*N_semiz*N_z*N_e,N_j,'gpuArray'); % StationaryDist cannot be sparse
StationaryDist(:,1)=jequaloneDistKron;

if gpusparse==0 % sparse cpu matrices
    Policy_dsemiexo=gather(reshape(Policy_dsemiexo,[N_a*N_semiz*N_z*N_e,1,N_j]));
    Policy_aprime=reshape(gather(Policy_aprime),[N_a*N_semiz*N_z*N_e,N_probs,N_j]);
    PolicyProbs=reshape(gather(PolicyProbs),[N_a*N_semiz*N_z*N_e,N_probs,N_j]);
    pi_semiz_J_short=gather(pi_semiz_J_short);
    idxshort=gather(idxshort);
    pi_z_J=gather(pi_z_J);

    StationaryDist_jj=sparse(gather(jequaloneDistKron)); % use sparse matrix

    % Precompute; II2 used only for sparse matrix creation...best done on CPU
    II2=repelem((1:1:N_a*N_semiz*N_z*N_e)',1,N_semizshort*N_probs); % Index for this period (a,semiz), note the N_semizshort*N_probs-copies

    for jj=1:(N_j-1)
        semizindex_short_jj=semizindexbase+(N_semiz*N_semizshort)*(Policy_dsemiexo(:,1,jj)-1)+(N_semiz*N_semizshort*N_dsemiz)*(jj-1);
        Policy_aprimesemizz_jj=repelem(Policy_aprime(:,:,jj),1,N_semizshort)+repmat(N_a*(idxshort(semizindex_short_jj)-1),1,N_probs)+zprimeoffset; % Note: add semiz' index, and z' index for Tan improvement
        PolicyProbs_jj=repelem(PolicyProbs(:,:,jj),1,N_semizshort).*repmat(pi_semiz_J_short(semizindex_short_jj),1,N_probs);

        Gammatranspose=sparse(Policy_aprimesemizz_jj,II2,PolicyProbs_jj,N_a*N_bothz,N_a*N_bothz*N_e); % Note: sparse() will accumulate at repeated indices [only relevant at grid end points]

        % First step of Tan improvement
        StationaryDist_jj=reshape(Gammatranspose*StationaryDist_jj,[N_a*N_semiz,N_z]);

        % Second step of Tan improvement
        StationaryDist_jj=reshape(StationaryDist_jj*pi_z_J(:,:,jj),[N_a*N_bothz,1]);

        % Now do e transitions
        pi_e=sparse(gather(pi_e_J(:,jj+1))); % pi_e_J(:,jj+1) is the distribution of the e realized in period jj+1
        StationaryDist_jj=kron(pi_e,StationaryDist_jj);

        StationaryDist(:,jj+1)=gpuArray(full(StationaryDist_jj));
    end

elseif gpusparse==1 % sparse gpu matrices
    % The agent dist itself stays a full gpu vector (sparse*full is full), so no sparse gpuArray ever gets reshaped
    Policy_dsemiexo=reshape(gpuArray(Policy_dsemiexo),[N_a*N_semiz*N_z*N_e,1,N_j]);
    Policy_aprime=reshape(gpuArray(Policy_aprime),[N_a*N_semiz*N_z*N_e,N_probs,N_j]);
    PolicyProbs=reshape(gpuArray(PolicyProbs),[N_a*N_semiz*N_z*N_e,N_probs,N_j]);
    pi_semiz_J_short=gpuArray(pi_semiz_J_short);
    idxshort=gpuArray(idxshort);
    pi_z_J=gpuArray(pi_z_J);
    pi_e_J=gpuArray(pi_e_J);
    semizindexbase=gpuArray(semizindexbase);
    zprimeoffset=gpuArray(zprimeoffset);

    StationaryDist_jj=reshape(gpuArray(jequaloneDistKron),[N_a*N_semiz*N_z*N_e,1]);

    II2=repmat(gpuArray((1:1:N_a*N_semiz*N_z*N_e)'),N_semizshort*N_probs,1); % same as repelem((1:1:N_a*N_semiz*N_z*N_e)',1,N_semizshort*N_probs), but as a column

    for jj=1:(N_j-1)
        semizindex_short_jj=semizindexbase+(N_semiz*N_semizshort)*(Policy_dsemiexo(:,1,jj)-1)+(N_semiz*N_semizshort*N_dsemiz)*(jj-1);
        Policy_aprimesemizz_jj=repelem(Policy_aprime(:,:,jj),1,N_semizshort)+repmat(N_a*(idxshort(semizindex_short_jj)-1),1,N_probs)+zprimeoffset; % Note: add semiz' index, and z' index for Tan improvement
        PolicyProbs_jj=repelem(PolicyProbs(:,:,jj),1,N_semizshort).*repmat(pi_semiz_J_short(semizindex_short_jj),1,N_probs);

        Gammatranspose=sparse(Policy_aprimesemizz_jj(:),II2,PolicyProbs_jj(:),N_a*N_bothz,N_a*N_bothz*N_e); % Note: sparse() will accumulate at repeated indices [only relevant at grid end points]

        % First step of Tan improvement
        StationaryDist_jj=reshape(Gammatranspose*StationaryDist_jj,[N_a*N_semiz,N_z]);

        % Second step of Tan improvement
        StationaryDist_jj=reshape(StationaryDist_jj*pi_z_J(:,:,jj),[N_a*N_bothz,1]);

        % Now do e transitions [same as kron(pi_e,StationaryDist_jj)]
        StationaryDist_jj=reshape(StationaryDist_jj*pi_e_J(:,jj+1)',[N_a*N_bothz*N_e,1]); % pi_e_J(:,jj+1) is the distribution of the e realized in period jj+1

        StationaryDist(:,jj+1)=StationaryDist_jj;
    end

elseif gpusparse==2 % full gpu matrices
    Policy_dsemiexo=reshape(gpuArray(Policy_dsemiexo),[N_a*N_semiz*N_z*N_e,1,N_j]);
    Policy_aprime=reshape(gpuArray(Policy_aprime),[N_a*N_semiz*N_z*N_e,N_probs,N_j]);
    PolicyProbs=reshape(gpuArray(PolicyProbs),[N_a*N_semiz*N_z*N_e,N_probs,N_j]);
    pi_semiz_J_short=gpuArray(pi_semiz_J_short);
    idxshort=gpuArray(idxshort);
    pi_z_J=gpuArray(pi_z_J);
    pi_e_J=gpuArray(pi_e_J);
    semizindexbase=gpuArray(semizindexbase);
    zprimeoffset=gpuArray(zprimeoffset);

    StationaryDist_jj=reshape(gpuArray(jequaloneDistKron),[N_a*N_semiz*N_z*N_e,1]);

    II2=repmat(gpuArray((1:1:N_a*N_semiz*N_z*N_e)'),N_semizshort*N_probs,1); % same as repelem((1:1:N_a*N_semiz*N_z*N_e)',1,N_semizshort*N_probs), but as a column

    for jj=1:(N_j-1)
        semizindex_short_jj=semizindexbase+(N_semiz*N_semizshort)*(Policy_dsemiexo(:,1,jj)-1)+(N_semiz*N_semizshort*N_dsemiz)*(jj-1);
        Policy_aprimesemizz_jj=repelem(Policy_aprime(:,:,jj),1,N_semizshort)+repmat(N_a*(idxshort(semizindex_short_jj)-1),1,N_probs)+zprimeoffset; % Note: add semiz' index, and z' index for Tan improvement
        PolicyProbs_jj=repelem(PolicyProbs(:,:,jj),1,N_semizshort).*repmat(pi_semiz_J_short(semizindex_short_jj),1,N_probs);

        Gammatranspose=accumarray([Policy_aprimesemizz_jj(:),II2],PolicyProbs_jj(:),[N_a*N_bothz,N_a*N_bothz*N_e]); % Note: accumarray() will accumulate at repeated indices (as does sparse())

        % First step of Tan improvement
        StationaryDist_jj=reshape(Gammatranspose*StationaryDist_jj,[N_a*N_semiz,N_z]);

        % Second step of Tan improvement
        StationaryDist_jj=reshape(StationaryDist_jj*pi_z_J(:,:,jj),[N_a*N_bothz,1]);

        % Now do e transitions [same as kron(pi_e,StationaryDist_jj)]
        StationaryDist_jj=reshape(StationaryDist_jj*pi_e_J(:,jj+1)',[N_a*N_bothz*N_e,1]); % pi_e_J(:,jj+1) is the distribution of the e realized in period jj+1

        StationaryDist(:,jj+1)=StationaryDist_jj;
    end
end

% Reweight the different ages based on 'AgeWeightParamNames'. (it is assumed there is only one Age Weight Parameter (name))
try
    AgeWeights=Parameters.(AgeWeightParamNames{1});
catch
    error('Unable to find the AgeWeightParamNames in the parameter structure')
end
% I assume AgeWeights is a row vector
if size(AgeWeights,2)==1 % If it seems to be a column vector, then transpose it
    AgeWeights=AgeWeights';
end

StationaryDist=StationaryDist.*AgeWeights;


end
