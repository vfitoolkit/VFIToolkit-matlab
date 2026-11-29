function [V,Policy2]=ValueFnIter_FHorz_GulPesendorfer_noz_raw(n_d,n_a,N_j, d_gridvals, a_grid, ReturnFn, TemptationFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, TemptationFnParamNames, vfoptions)

N_d=prod(n_d);
N_a=prod(n_a);

V=zeros(N_a,N_j,'gpuArray');
Policy=zeros(N_a,N_j,'gpuArray'); %first dim indexes the optimal choice for d and aprime rest of dimensions a,z

%%

a_gridvals=CreateGridvals(n_a,a_grid,1); % The 1 at end indicates want output in form of matrix.

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);
TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames, N_j);

if ~isfield(vfoptions,'V_Jplus1')
    ReturnMatrix=CreateReturnFnMatrix_Disc_noz(ReturnFn, n_d, n_a, d_gridvals, a_grid, ReturnFnParamsCell,0);

    TemptationMatrix=CreateReturnFnMatrix_Disc_noz(TemptationFn, n_d, n_a, d_gridvals, a_grid, TemptationFnParamsCell,0);
    MostTempting=max(TemptationMatrix,[],1);
    entireRHS=ReturnMatrix+TemptationMatrix;

    %Calc the max and it's index
    [Vtemp,maxindex]=max(entireRHS,[],1);
    V(:,N_j)=Vtemp-MostTempting;
    Policy(:,N_j)=maxindex;
else
    % Using V_Jplus1
    V_Jplus1=reshape(vfoptions.V_Jplus1,[N_a,1]);    % First, switch V_Jplus1 into Kron form

    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    ReturnMatrix=CreateReturnFnMatrix_Disc_noz(ReturnFn, n_d, n_a, d_gridvals, a_grid, ReturnFnParamsCell,0);
    % (d,aprime,a)

    entireEV=kron(V_Jplus1,ones(N_d,1));

    TemptationMatrix=CreateReturnFnMatrix_Disc_noz(TemptationFn, n_d, n_a, d_gridvals, a_grid, TemptationFnParamsCell,0);
    MostTempting=max(TemptationMatrix,[],1);
    entireRHS=ReturnMatrix+TemptationMatrix+DiscountFactorParamsVec*entireEV; %*ones(1,N_a,1); % aprime-by-a

    %Calc the max and it's index
    [Vtemp,maxindex]=max(entireRHS,[],1);
    V(:,N_j)=Vtemp-MostTempting;
    Policy(:,N_j)=maxindex;
end

%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end


    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames, jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    EV=V(:,jj+1);

    ReturnMatrix=CreateReturnFnMatrix_Disc_noz(ReturnFn, n_d, n_a, d_gridvals, a_grid, ReturnFnParamsCell,0);
    % (d,aprime,a)

    entireEV=kron(EV,ones(N_d,1));

    TemptationMatrix=CreateReturnFnMatrix_Disc_noz(TemptationFn, n_d, n_a, d_gridvals, a_grid, TemptationFnParamsCell,0);
    MostTempting=max(TemptationMatrix,[],1);
    entireRHS=ReturnMatrix+TemptationMatrix+DiscountFactorParamsVec*entireEV; %*ones(1,N_a,1); % aprime-by-a

    %Calc the max and it's index
    [Vtemp,maxindex]=max(entireRHS,[],1);
    V(:,jj)=Vtemp-MostTempting;
    Policy(:,jj)=maxindex;
end

%%
% Return the joint (d,aprime) Kron index (d fastest); the dispatcher's UnKron does the split
Policy2=shiftdim(Policy,-1);

end