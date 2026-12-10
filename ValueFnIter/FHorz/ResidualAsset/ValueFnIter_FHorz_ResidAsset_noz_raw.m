function [V,Policy2]=ValueFnIter_FHorz_ResidAsset_noz_raw(n_d,n_a,n_r,N_j, d_grid, a_grid, r_grid, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions)

N_d=prod(n_d);
N_a=prod(n_a);
N_r=prod(n_r);
d_gridvals=CreateGridvals(n_d,d_grid,1);

V=zeros(N_a,N_r,N_j,'gpuArray');
Policy=zeros(N_a,N_r,N_j,'gpuArray'); %first dim indexes the optimal choice for d and aprime rest of dimensions a,r

%%
r_grid=gpuArray(r_grid);
a_gridvals=CreateGridvals(n_a,a_grid,1);

% Note: no lowmemory, as lowmemory loops over the exogenous states, and there are none

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')

    ReturnMatrix=CreateReturnFnMatrix_ResidAsset_Disc_noz(ReturnFn, n_d, n_a, n_a, n_r, d_gridvals, a_gridvals, a_gridvals, r_grid, ReturnFnParamsCell,0);
    %Calc the max and it's index
    [Vtemp,maxindex]=max(ReturnMatrix,[],1);
    V(:,:,N_j)=Vtemp;
    Policy(:,:,N_j)=maxindex;

else
    % Using V_Jplus1
    V_Jplus1=reshape(vfoptions.V_Jplus1,[N_a,N_r]);    % First, switch V_Jplus1 into Kron form

    % Residual asset:
    % EV is over (aprime,r)
    % Need to convert to be over (d,aprime,a)
    rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,N_j);
    [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_Case1(rprimeFn, n_d, n_a, n_r, 0, d_gridvals, a_grid, r_grid, [], rprimeFnParamsCell);  % Note, is actually rprime_grid (but r_grid is anyway same for all ages)
    % Note: rprimeIndex is [N_d*N_a*N_a,1], and rprimeProbs is [N_d*N_a*N_a,1]
    aprimeIndexes=repelem(repmat((1:1:N_a)',N_a,1),N_d,1); % aprime over (d,aprime,a)

    % lower r index (size is N_d*N_a*N_a)
    fullindex=aprimeIndexes+N_a*(rprimeIndexes-1); % index for (a',r'), as function of (d,a',a)
    Vindex1=V_Jplus1(fullindex);
    % upper r index
    fullindex=aprimeIndexes+N_a*rprimeIndexes; % index for (a',r'), as function of (d,a',a)
    Vindex2=V_Jplus1(fullindex);
    % So now we have next period value function, but with state (d,a',a)
    Vindex1=Vindex1.*rprimeProbs;
    Vindex1(rprimeProbs==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
    Vindex2=Vindex2.*(1-rprimeProbs);
    Vindex2(rprimeProbs==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
    EV=Vindex1+Vindex2;
    % now, it is over (d,a',a)

    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    ReturnMatrix=CreateReturnFnMatrix_ResidAsset_Disc_noz(ReturnFn, n_d, n_a, n_a, n_r, d_gridvals, a_gridvals, a_gridvals, r_grid, ReturnFnParamsCell,0);
    % (d,aprime,a,r)

    entireRHS=ReturnMatrix+DiscountFactorParamsVec*reshape(EV,[N_d*N_a,N_a,1]); % no expectation, as no exogenous states; singular third dimension is r

    %Calc the max and it's index
    [Vtemp,maxindex]=max(entireRHS,[],1);

    V(:,:,N_j)=shiftdim(Vtemp,1);
    Policy(:,:,N_j)=shiftdim(maxindex,1);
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

    EV=V(:,:,jj+1);

    % Residual asset:
    % EV is over (aprime,r)
    % Need to convert to be over (d,aprime,a)
    rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
    [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_Case1(rprimeFn, n_d, n_a, n_r, 0, d_gridvals, a_grid, r_grid, [], rprimeFnParamsCell);  % Note, is actually rprime_grid (but r_grid is anyway same for all ages)
    % Note: rprimeIndex is [N_d*N_a*N_a,1], and rprimeProbs is [N_d*N_a*N_a,1]
    aprimeIndexes=repelem(repmat((1:1:N_a)',N_a,1),N_d,1); % aprime over (d,aprime,a)

    % lower r index (size is N_d*N_a*N_a)
    fullindex=aprimeIndexes+N_a*(rprimeIndexes-1); % index for (a',r'), as function of (d,a',a)
    Vindex1=EV(fullindex);
    % upper r index
    fullindex=aprimeIndexes+N_a*rprimeIndexes; % index for (a',r'), as function of (d,a',a)
    Vindex2=EV(fullindex);
    % So now we have next period value function, but with state (d,a',a)
    Vindex1=Vindex1.*rprimeProbs;
    Vindex1(rprimeProbs==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
    Vindex2=Vindex2.*(1-rprimeProbs);
    Vindex2(rprimeProbs==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
    EV=Vindex1+Vindex2;
    % now, it is over (d,a',a)

    ReturnMatrix=CreateReturnFnMatrix_ResidAsset_Disc_noz(ReturnFn, n_d, n_a, n_a, n_r, d_gridvals, a_gridvals, a_gridvals, r_grid, ReturnFnParamsCell,0);
    % (d,aprime,a,r)

    entireRHS=ReturnMatrix+DiscountFactorParamsVec*reshape(EV,[N_d*N_a,N_a,1]); % no expectation, as no exogenous states; singular third dimension is r

    %Calc the max and it's index
    [Vtemp,maxindex]=max(entireRHS,[],1);

    V(:,:,jj)=shiftdim(Vtemp,1);
    Policy(:,:,jj)=shiftdim(maxindex,1);
end

%%
Policy2=zeros(2,N_a,N_r,N_j,'gpuArray'); %NOTE: this is not actually in Kron form
Policy2(1,:,:,:)=shiftdim(rem(Policy-1,N_d)+1,-1);
Policy2(2,:,:,:)=shiftdim(ceil(Policy/N_d),-1);

end
