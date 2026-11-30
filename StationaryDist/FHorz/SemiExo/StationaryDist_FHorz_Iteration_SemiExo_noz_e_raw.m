function StationaryDist=StationaryDist_FHorz_Iteration_SemiExo_noz_e_raw(jequaloneDistKron, AgeWeightParamNames,Policy_dsemiexo,Policy_aprime,N_dsemiz,N_a,N_semiz,N_e,N_j,pi_semiz_J,pi_e_J,Parameters,gpusparse)
% Will treat the agents as being on a continuum of mass 1.

% When we use semiz, we need to use a different shape for Policy_aprime.
% sparse() limits us to 2-D, and we need to get in a semiz' dimension. So I
% put a&semiz&e together into the 1st dim.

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

semizindexbase=repmat(repelem((1:1:N_semiz)',N_a,1),N_e,1)+N_semiz*(0:1:N_semizshort-1); % age-independent part of semizindex_short
% semizindex_short_jj (built per age below) is [N_a*N_semiz*N_e,N_semizshort], used to index pi_semiz_J_short and idxshort which are [N_semiz,N_semizshort,N_dsemiz,N_j-1]

%% No z, so no Tan improvement

StationaryDist=zeros(N_a*N_semiz*N_e,N_j,'gpuArray');
StationaryDist(:,1)=jequaloneDistKron;

if gpusparse==0 % sparse cpu matrices
    Policy_dsemiexo=gather(reshape(Policy_dsemiexo,[N_a*N_semiz*N_e,1,N_j]));
    Policy_aprime=reshape(gather(Policy_aprime),[N_a*N_semiz*N_e,1,N_j]);
    pi_semiz_J_short=gather(pi_semiz_J_short);
    idxshort=gather(idxshort);

    StationaryDist_jj=sparse(gather(jequaloneDistKron));

    II2=repelem((1:1:N_a*N_semiz*N_e)',1,N_semizshort);

    for jj=1:(N_j-1)
        semizindex_short_jj=semizindexbase+(N_semiz*N_semizshort)*(Policy_dsemiexo(:,1,jj)-1)+(N_semiz*N_semizshort*N_dsemiz)*(jj-1);
        Policy_aprimesemiz_jj=repelem(Policy_aprime(:,1,jj),1,N_semizshort)+N_a*(idxshort(semizindex_short_jj)-1); % Note: add semiz' index following the semiz' dimension
        semiztransitions_jj=pi_semiz_J_short(semizindex_short_jj);

        Gammatranspose=sparse(Policy_aprimesemiz_jj,II2,semiztransitions_jj,N_a*N_semiz,N_a*N_semiz*N_e); % From (a,semiz,e) to (a',semiz')

        % No z, so just one-step for iteration
        StationaryDist_jj=Gammatranspose*StationaryDist_jj;

        % Add e back into the distribution
        pi_e=sparse(gather(pi_e_J(:,jj+1))); % pi_e_J(:,jj+1) is the distribution of the e realized in period jj+1. Note: this cannot be moved outside the for-loop as Matlab only allows sparse for 2-D arrays (so cannot, e.g., do sparse(pi_z_J)).
        StationaryDist_jj=kron(pi_e,StationaryDist_jj);

        StationaryDist(:,jj+1)=gpuArray(full(StationaryDist_jj));
    end

elseif gpusparse==1 % sparse gpu matrices
    % The agent dist itself stays a full gpu vector (sparse*full is full), so no sparse gpuArray ever gets reshaped
    Policy_dsemiexo=reshape(gpuArray(Policy_dsemiexo),[N_a*N_semiz*N_e,1,N_j]);
    Policy_aprime=reshape(gpuArray(Policy_aprime),[N_a*N_semiz*N_e,1,N_j]);
    pi_semiz_J_short=gpuArray(pi_semiz_J_short);
    idxshort=gpuArray(idxshort);
    pi_e_J=gpuArray(pi_e_J);
    semizindexbase=gpuArray(semizindexbase);

    StationaryDist_jj=reshape(gpuArray(jequaloneDistKron),[N_a*N_semiz*N_e,1]);

    II2=repmat(gpuArray((1:1:N_a*N_semiz*N_e)'),N_semizshort,1); % same as repelem((1:1:N_a*N_semiz*N_e)',1,N_semizshort), but as a column

    for jj=1:(N_j-1)
        semizindex_short_jj=semizindexbase+(N_semiz*N_semizshort)*(Policy_dsemiexo(:,1,jj)-1)+(N_semiz*N_semizshort*N_dsemiz)*(jj-1);
        Policy_aprimesemiz_jj=repelem(Policy_aprime(:,1,jj),1,N_semizshort)+N_a*(idxshort(semizindex_short_jj)-1); % Note: add semiz' index following the semiz' dimension
        semiztransitions_jj=pi_semiz_J_short(semizindex_short_jj);

        Gammatranspose=sparse(Policy_aprimesemiz_jj(:),II2,semiztransitions_jj(:),N_a*N_semiz,N_a*N_semiz*N_e); % From (a,semiz,e) to (a',semiz')

        % No z, so just one-step for iteration
        StationaryDist_jj=Gammatranspose*StationaryDist_jj;

        % Add e back into the distribution [same as kron(pi_e,StationaryDist_jj)]
        StationaryDist_jj=reshape(StationaryDist_jj*pi_e_J(:,jj+1)',[N_a*N_semiz*N_e,1]); % pi_e_J(:,jj+1) is the distribution of the e realized in period jj+1

        StationaryDist(:,jj+1)=StationaryDist_jj;
    end

elseif gpusparse==2 % full gpu matrices
    Policy_dsemiexo=reshape(gpuArray(Policy_dsemiexo),[N_a*N_semiz*N_e,1,N_j]);
    Policy_aprime=reshape(gpuArray(Policy_aprime),[N_a*N_semiz*N_e,1,N_j]);
    pi_semiz_J_short=gpuArray(pi_semiz_J_short);
    idxshort=gpuArray(idxshort);
    pi_e_J=gpuArray(pi_e_J);
    semizindexbase=gpuArray(semizindexbase);

    StationaryDist_jj=reshape(gpuArray(jequaloneDistKron),[N_a*N_semiz*N_e,1]);

    II2=repmat(gpuArray((1:1:N_a*N_semiz*N_e)'),N_semizshort,1); % same as repelem((1:1:N_a*N_semiz*N_e)',1,N_semizshort), but as a column

    for jj=1:(N_j-1)
        semizindex_short_jj=semizindexbase+(N_semiz*N_semizshort)*(Policy_dsemiexo(:,1,jj)-1)+(N_semiz*N_semizshort*N_dsemiz)*(jj-1);
        Policy_aprimesemiz_jj=repelem(Policy_aprime(:,1,jj),1,N_semizshort)+N_a*(idxshort(semizindex_short_jj)-1); % Note: add semiz' index following the semiz' dimension
        semiztransitions_jj=pi_semiz_J_short(semizindex_short_jj);

        Gammatranspose=accumarray([Policy_aprimesemiz_jj(:),II2],semiztransitions_jj(:),[N_a*N_semiz,N_a*N_semiz*N_e]); % From (a,semiz,e) to (a',semiz'). Note: accumarray() will accumulate at repeated indices (as does sparse())

        % No z, so just one-step for iteration
        StationaryDist_jj=Gammatranspose*StationaryDist_jj;

        % Add e back into the distribution [same as kron(pi_e,StationaryDist_jj)]
        StationaryDist_jj=reshape(StationaryDist_jj*pi_e_J(:,jj+1)',[N_a*N_semiz*N_e,1]); % pi_e_J(:,jj+1) is the distribution of the e realized in period jj+1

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
