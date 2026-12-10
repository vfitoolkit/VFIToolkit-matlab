function [V,Policy2]=ValueFnIter_FHorz_ResidAsset_raw(n_d,n_a,n_r,n_z,N_j, d_grid, a_grid, r_grid, z_gridvals_J, pi_z_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions)

N_d=prod(n_d);
N_a=prod(n_a);
N_r=prod(n_r);
N_z=prod(n_z);
d_gridvals=CreateGridvals(n_d,d_grid,1);

V=zeros(N_a,N_r,N_z,N_j,'gpuArray');
Policy=zeros(N_a,N_r,N_z,N_j,'gpuArray'); %first dim indexes the optimal choice for d and aprime rest of dimensions a,z

%%
r_grid=gpuArray(r_grid);

if vfoptions.lowmemory==1
    special_n_z=ones(1,length(n_z));
end

% Note on timing: rprime=rprimeFn(d,aprime,a,z) depends on this period's z, while next period's V
% is over (aprime,r,zprime). So first take the expectation over zprime, giving EVpre over
% (aprime,r,z) with z this period's, and only then interpolate EVpre onto rprime(d,aprime,a,z) at
% the same z.
aprimeIndexes=repelem(repmat((1:1:N_a)',N_a*N_z,1),N_d,1); % aprime over (d,aprime,a,z)
zIndexes=repelem((1:1:N_z)',N_d*N_a*N_a,1); % z (this period) over (d,aprime,a,z)

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0

        ReturnMatrix=CreateReturnFnMatrix_ResidAsset_Disc(ReturnFn, n_d, n_a, n_r, n_z, d_gridvals, a_grid, r_grid, z_gridvals_J(:,:,N_j), ReturnFnParamsCell,0);
        %Calc the max and it's index
        [Vtemp,maxindex]=max(ReturnMatrix,[],1);
        V(:,:,:,N_j)=Vtemp;
        Policy(:,:,:,N_j)=maxindex;

    elseif vfoptions.lowmemory==1

        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,N_j);
            ReturnMatrix_z=CreateReturnFnMatrix_ResidAsset_Disc(ReturnFn, n_d, n_a, n_r, special_n_z, d_gridvals, a_grid, r_grid, z_val, ReturnFnParamsCell,0);
            %Calc the max and it's index
            [Vtemp,maxindex]=max(ReturnMatrix_z,[],1);
            V(:,:,z_c,N_j)=Vtemp;
            Policy(:,:,z_c,N_j)=maxindex;
        end
    else
        error('vfoptions.lowmemory can only be 0 or 1 for residual assets')
    end
else
    % Using V_Jplus1
    V_Jplus1=reshape(vfoptions.V_Jplus1,[N_a,N_r,N_z]);    % First, switch V_Jplus1 into Kron form

    % Expectation over zprime: EVpre is over (aprime,r,z)
    EVinf=(V_Jplus1==-Inf);
    EVpre=V_Jplus1;
    EVpre(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EVpre=reshape(EVpre,[N_a*N_r,N_z])*pi_z_J(:,:,N_j)';
    EVpre(reshape(EVinf,[N_a*N_r,N_z])*(pi_z_J(:,:,N_j)'>0)>0)=-Inf; % exact -Inf restoration

    % Residual asset:
    % EVpre is over (aprime,r,z)
    % Need to convert to be over (d,aprime,a,z)
    rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,N_j);
    [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_Case1(rprimeFn, n_d, n_a, n_r, n_z, d_gridvals, a_grid, r_grid, z_gridvals_J(:,:,N_j), rprimeFnParamsCell);  % Note, is actually rprime_grid (but r_grid is anyway same for all ages)
    % Note: rprimeIndex is [N_d*N_a*N_a*N_z,1], and rprimeProbs is [N_d*N_a*N_a*N_z,1]

    % lower r index (size is N_d*N_a*N_a*N_z)
    fullindex=aprimeIndexes+N_a*(rprimeIndexes-1)+N_a*N_r*(zIndexes-1); % index for (a',r',z), as function of (d,a',a,z)
    Vindex1=EVpre(fullindex);
    % upper r index
    fullindex=aprimeIndexes+N_a*rprimeIndexes+N_a*N_r*(zIndexes-1); % index for (a',r',z), as function of (d,a',a,z)
    Vindex2=EVpre(fullindex);
    % So now we have expected next period value function, but with state (d,a',a,z)
    Vindex1=Vindex1.*rprimeProbs;
    Vindex1(rprimeProbs==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
    Vindex2=Vindex2.*(1-rprimeProbs);
    Vindex2(rprimeProbs==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
    EV=Vindex1+Vindex2;
    EV=reshape(EV,[N_d*N_a,N_a,N_z]);
    % now, it is over (d,a',a,z)

    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    if vfoptions.lowmemory==0

        ReturnMatrix=CreateReturnFnMatrix_ResidAsset_Disc(ReturnFn, n_d, n_a, n_r, n_z, d_gridvals, a_grid, r_grid, z_gridvals_J(:,:,N_j), ReturnFnParamsCell,0);
        % (d,aprime,a,r,z)

        entireRHS=ReturnMatrix+DiscountFactorParamsVec*reshape(EV,[N_d*N_a,N_a,1,N_z]); % singular third dimension is r

        %Calc the max and it's index
        [Vtemp,maxindex]=max(entireRHS,[],1);

        V(:,:,:,N_j)=shiftdim(Vtemp,1);
        Policy(:,:,:,N_j)=shiftdim(maxindex,1);

    elseif vfoptions.lowmemory==1
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,N_j);
            ReturnMatrix_z=CreateReturnFnMatrix_ResidAsset_Disc(ReturnFn, n_d, n_a, n_r, special_n_z, d_gridvals, a_grid, r_grid, z_val, ReturnFnParamsCell,0);

            entireRHS_z=ReturnMatrix_z+DiscountFactorParamsVec*EV(:,:,z_c); % singular third dimension is r

            %Calc the max and it's index
            [Vtemp,maxindex]=max(entireRHS_z,[],1);
            V(:,:,z_c,N_j)=Vtemp;
            Policy(:,:,z_c,N_j)=maxindex;
        end
    else
        error('vfoptions.lowmemory can only be 0 or 1 for residual assets')
    end
end

%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    % Expectation over zprime: EVpre is over (aprime,r,z)
    EVpre=V(:,:,:,jj+1);
    EVinf=(EVpre==-Inf);
    EVpre(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EVpre=reshape(EVpre,[N_a*N_r,N_z])*pi_z_J(:,:,jj)';
    EVpre(reshape(EVinf,[N_a*N_r,N_z])*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration

    % Residual asset:
    % EVpre is over (aprime,r,z)
    % Need to convert to be over (d,aprime,a,z)
    rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
    [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_Case1(rprimeFn, n_d, n_a, n_r, n_z, d_gridvals, a_grid, r_grid, z_gridvals_J(:,:,jj), rprimeFnParamsCell);  % Note, is actually rprime_grid (but r_grid is anyway same for all ages)
    % Note: rprimeIndex is [N_d*N_a*N_a*N_z,1], and rprimeProbs is [N_d*N_a*N_a*N_z,1]

    % lower r index (size is N_d*N_a*N_a*N_z)
    fullindex=aprimeIndexes+N_a*(rprimeIndexes-1)+N_a*N_r*(zIndexes-1); % index for (a',r',z), as function of (d,a',a,z)
    Vindex1=EVpre(fullindex);
    % upper r index
    fullindex=aprimeIndexes+N_a*rprimeIndexes+N_a*N_r*(zIndexes-1); % index for (a',r',z), as function of (d,a',a,z)
    Vindex2=EVpre(fullindex);
    % So now we have expected next period value function, but with state (d,a',a,z)
    Vindex1=Vindex1.*rprimeProbs;
    Vindex1(rprimeProbs==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
    Vindex2=Vindex2.*(1-rprimeProbs);
    Vindex2(rprimeProbs==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
    EV=Vindex1+Vindex2;
    EV=reshape(EV,[N_d*N_a,N_a,N_z]);
    % now, it is over (d,a',a,z)

    if vfoptions.lowmemory==0

        ReturnMatrix=CreateReturnFnMatrix_ResidAsset_Disc(ReturnFn, n_d, n_a, n_r, n_z, d_gridvals, a_grid, r_grid, z_gridvals_J(:,:,jj), ReturnFnParamsCell,0);
        % (d,aprime,a,r,z)

        entireRHS=ReturnMatrix+DiscountFactorParamsVec*reshape(EV,[N_d*N_a,N_a,1,N_z]); % singular third dimension is r

        %Calc the max and it's index
        [Vtemp,maxindex]=max(entireRHS,[],1);

        V(:,:,:,jj)=shiftdim(Vtemp,1);
        Policy(:,:,:,jj)=shiftdim(maxindex,1);

    elseif vfoptions.lowmemory==1
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,jj);
            ReturnMatrix_z=CreateReturnFnMatrix_ResidAsset_Disc(ReturnFn, n_d, n_a, n_r, special_n_z, d_gridvals, a_grid, r_grid, z_val, ReturnFnParamsCell,0);

            entireRHS_z=ReturnMatrix_z+DiscountFactorParamsVec*EV(:,:,z_c); % singular third dimension is r

            %Calc the max and it's index
            [Vtemp,maxindex]=max(entireRHS_z,[],1);
            V(:,:,z_c,jj)=Vtemp;
            Policy(:,:,z_c,jj)=maxindex;
        end
    else
        error('vfoptions.lowmemory can only be 0 or 1 for residual assets')
    end
end

%%
Policy2=zeros(2,N_a,N_r,N_z,N_j,'gpuArray'); %NOTE: this is not actually in Kron form
Policy2(1,:,:,:,:)=shiftdim(rem(Policy-1,N_d)+1,-1);
Policy2(2,:,:,:,:)=shiftdim(ceil(Policy/N_d),-1);

end
