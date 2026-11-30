function StationaryDist=StationaryDist_FHorz_Iteration_nProbs_noz_raw(jequaloneDistKron,AgeWeightParamNames,Policy_aprime,PolicyProbs,N_probs,N_a,N_j,Parameters,gpusparse)
% 'nProbs' refers to four probabilities.
% Policy_aprime has an additional dimension of length 4 which is the four points (and contains only the aprime indexes, no d indexes as would usually be the case).
% PolicyProbs are the corresponding probabilities of each of these four
% gpusparse: =0 sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices

% Policy_aprime and PolicyProbs are currently [N_a,N_probs,N_j]

%% Use Tan improvement

StationaryDist=zeros(N_a,N_j,'gpuArray');
StationaryDist(:,1)=jequaloneDistKron;

if gpusparse==0 % sparse cpu matrices
    Policy_aprime=gather(Policy_aprime);
    PolicyProbs=gather(PolicyProbs);

    StationaryDist_jj=sparse(gather(jequaloneDistKron)); % sparse() creates a matrix of zeros

    % Precompute
    II2=repmat((1:1:N_a)',1,N_probs); % Note the N_probs-copies

    for jj=1:(N_j-1)
        % First, get Gamma
        Gammatranspose=sparse(Policy_aprime(:,:,jj),II2,PolicyProbs(:,:,jj),N_a,N_a);  % Note: sparse() will accumulate at repeated indices

        % No z, so just a single step
        StationaryDist_jj=Gammatranspose*StationaryDist_jj;

        StationaryDist(:,jj+1)=gather(full(StationaryDist_jj));
    end

elseif gpusparse==1 % sparse gpu matrices
    Policy_aprime=reshape(gpuArray(Policy_aprime),[N_a*N_probs,N_j]); % column jj is (a,probs) for age jj
    PolicyProbs=reshape(gpuArray(PolicyProbs),[N_a*N_probs,N_j]);

    StationaryDist_jj=reshape(gpuArray(jequaloneDistKron),[N_a,1]);

    % Precompute
    II2=repmat(gpuArray((1:1:N_a)'),N_probs,1); % Note the N_probs-copies

    for jj=1:(N_j-1)
        % First, get Gamma
        Gammatranspose=sparse(Policy_aprime(:,jj),II2,PolicyProbs(:,jj),N_a,N_a);  % Note: sparse() will accumulate at repeated indices

        % No z, so just a single step
        StationaryDist_jj=Gammatranspose*StationaryDist_jj;

        StationaryDist(:,jj+1)=StationaryDist_jj;
    end

elseif gpusparse==2 % full gpu matrices
    Policy_aprime=reshape(gpuArray(Policy_aprime),[N_a*N_probs,N_j]); % column jj is (a,probs) for age jj
    PolicyProbs=reshape(gpuArray(PolicyProbs),[N_a*N_probs,N_j]);

    StationaryDist_jj=reshape(gpuArray(jequaloneDistKron),[N_a,1]);

    % Precompute
    II2=repmat(gpuArray((1:1:N_a)'),N_probs,1); % Note the N_probs-copies

    for jj=1:(N_j-1)
        % First, get Gamma
        Gammatranspose=accumarray([Policy_aprime(:,jj),II2],PolicyProbs(:,jj),[N_a,N_a]); % Note: accumarray() will accumulate at repeated indices (as does sparse())

        % No z, so just a single step
        StationaryDist_jj=Gammatranspose*StationaryDist_jj;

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
