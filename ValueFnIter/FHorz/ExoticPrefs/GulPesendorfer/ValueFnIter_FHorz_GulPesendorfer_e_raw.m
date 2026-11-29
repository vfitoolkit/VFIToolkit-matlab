function [V,Policy2]=ValueFnIter_FHorz_GulPesendorfer_e_raw(n_d,n_a,n_z,n_e,N_j, d_gridvals, a_grid, z_gridvals_J, e_gridvals_J,pi_z_J, pi_e_J, ReturnFn, TemptationFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, TemptationFnParamNames, vfoptions)

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(n_e);

V=zeros(N_a,N_z,N_e,N_j,'gpuArray');
Policy=zeros(N_a,N_z,N_e,N_j,'gpuArray'); %first dim indexes the optimal choice for d and aprime rest of dimensions a,z

%%

special_n_e=ones(1,length(n_e)); % if vfoptions.lowmemory>0
pi_e_J=shiftdim(pi_e_J,-2); % Move to third dimension
if vfoptions.lowmemory>1
    l_z=length(n_z);
    special_n_z=ones(1,l_z);
end

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);
TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames, N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        ReturnMatrix=CreateReturnFnMatrix_Disc_e(ReturnFn, n_d, n_a, n_z, n_e, d_gridvals, a_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,0);

        TemptationMatrix=CreateReturnFnMatrix_Disc_e(TemptationFn, n_d, n_a, n_z, n_e, d_gridvals, a_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,0);
        MostTempting=max(TemptationMatrix,[],1);
        entireRHS=ReturnMatrix+TemptationMatrix;

        %Calc the max and it's index
        [Vtemp,maxindex]=max(entireRHS,[],1);
        V(:,:,:,N_j)=Vtemp-MostTempting;
        Policy(:,:,:,N_j)=maxindex;

    elseif vfoptions.lowmemory==1

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            ReturnMatrix_e=CreateReturnFnMatrix_Disc_e(ReturnFn, n_d, n_a, n_z, special_n_e, d_gridvals, a_grid, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,0);

            TemptationMatrix_e=CreateReturnFnMatrix_Disc_e(TemptationFn, n_d, n_a, n_z, special_n_e, d_gridvals, a_grid, z_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,0);
            MostTempting_e=max(TemptationMatrix_e,[],1);
            entireRHS_e=ReturnMatrix_e+TemptationMatrix_e;

            % Calc the max and it's index
            [Vtemp,maxindex]=max(entireRHS_e,[],1);
            V(:,:,e_c,N_j)=Vtemp-MostTempting_e;
            Policy(:,:,e_c,N_j)=maxindex;
        end

    elseif vfoptions.lowmemory==2

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            for z_c=1:N_z
                z_val=z_gridvals_J(z_c,:,N_j);
                ReturnMatrix_ze=CreateReturnFnMatrix_Disc_e(ReturnFn, n_d, n_a, special_n_z, special_n_e, d_gridvals, a_grid, z_val, e_val, ReturnFnParamsCell,0);

                TemptationMatrix_ze=CreateReturnFnMatrix_Disc_e(TemptationFn, n_d, n_a, special_n_z, special_n_e, d_gridvals, a_grid, z_val, e_val, TemptationFnParamsCell,0);
                MostTempting_ze=max(TemptationMatrix_ze,[],1);
                entireRHS_ze=ReturnMatrix_ze+TemptationMatrix_ze;

                % Calc the max and it's index
                [Vtemp,maxindex]=max(entireRHS_ze,[],1);
                V(:,z_c,e_c,N_j)=Vtemp-MostTempting_ze;
                Policy(:,z_c,e_c,N_j)=maxindex;
            end
        end

    end
else
    % Using V_Jplus1
    V_Jplus1=reshape(vfoptions.V_Jplus1,[N_a,N_z,N_e]);    % First, switch V_Jplus1 into Kron form

    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    V_Jplus1=sum(V_Jplus1.*pi_e_J(1,1,:,N_j+1),3);

    if vfoptions.lowmemory==0
        ReturnMatrix=CreateReturnFnMatrix_Disc_e(ReturnFn, n_d, n_a, n_z, n_e, d_gridvals, a_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,0);
        % (d,aprime,a,z,e)

        EVinf=(V_Jplus1==-Inf);
        EV=V_Jplus1;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_z_J(:,:,N_j)';
        EV(EVinf*(pi_z_J(:,:,N_j)'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_z]); % sum over z', leaving a singular second dimension

        entireEV=repelem(EV,N_d,1,1);

        TemptationMatrix=CreateReturnFnMatrix_Disc_e(TemptationFn, n_d, n_a, n_z, n_e, d_gridvals, a_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,0);
        MostTempting=max(TemptationMatrix,[],1);
        entireRHS=ReturnMatrix+TemptationMatrix+DiscountFactorParamsVec*entireEV; %*repmat(entireEV,1,N_a,1,N_e);

        % Calc the max and it's index
        [Vtemp,maxindex]=max(entireRHS,[],1);

        V(:,:,:,N_j)=shiftdim(Vtemp-MostTempting,1);
        Policy(:,:,:,N_j)=shiftdim(maxindex,1);

    elseif vfoptions.lowmemory==1
        EVinf=(V_Jplus1==-Inf);
        EV=V_Jplus1;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_z_J(:,:,N_j)';
        EV(EVinf*(pi_z_J(:,:,N_j)'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_z]); % sum over z', leaving a singular second dimension

        entireEV=repelem(EV,N_d,1,1);

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            ReturnMatrix_e=CreateReturnFnMatrix_Disc_e(ReturnFn, n_d, n_a, n_z, special_n_e, d_gridvals, a_grid, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,0);
            % (d,aprime,a,z)

            TemptationMatrix_e=CreateReturnFnMatrix_Disc_e(TemptationFn, n_d, n_a, n_z, special_n_e, d_gridvals, a_grid, z_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,0);
            MostTempting_e=max(TemptationMatrix_e,[],1);
            entireRHS_e=ReturnMatrix_e+TemptationMatrix_e+DiscountFactorParamsVec*entireEV; %.*ones(1,N_a,1);

            % Calc the max and it's index
            [Vtemp,maxindex]=max(entireRHS_e,[],1);

            V(:,:,e_c,N_j)=shiftdim(Vtemp-MostTempting_e,1);
            Policy(:,:,e_c,N_j)=shiftdim(maxindex,1);
        end

    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,N_j);

            %Calc the condl expectation term (except beta) which depends on z but not control variables
            EV_z=V_Jplus1.*(ones(N_a,1,'gpuArray')*pi_z_J(z_c,:,N_j));
            EV_z(isnan(EV_z))=0; %multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
            EV_z=sum(EV_z,2);
            entireEV_z=kron(EV_z,ones(N_d,1));

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);

                ReturnMatrix_ze=CreateReturnFnMatrix_Disc_e(ReturnFn, n_d, n_a, special_n_z, special_n_e, d_gridvals, a_grid, z_val, e_val, ReturnFnParamsCell,0);

                TemptationMatrix_ze=CreateReturnFnMatrix_Disc_e(TemptationFn, n_d, n_a, special_n_z, special_n_e, d_gridvals, a_grid, z_val, e_val, TemptationFnParamsCell,0);
                MostTempting_ze=max(TemptationMatrix_ze,[],1);
                entireRHS_ze=ReturnMatrix_ze+TemptationMatrix_ze+DiscountFactorParamsVec*entireEV_z; %*ones(1,N_a,1);

                %Calc the max and it's index
                [Vtemp,maxindex]=max(entireRHS_ze,[],1);
                V(:,z_c,e_c,N_j)=Vtemp-MostTempting_ze;
                Policy(:,z_c,e_c,N_j)=maxindex;
            end
        end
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
    TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames, jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    EV=V(:,:,:,jj+1);

    EV=sum(EV.*pi_e_J(1,1,:,jj+1),3);

    if vfoptions.lowmemory==0
        ReturnMatrix=CreateReturnFnMatrix_Disc_e(ReturnFn, n_d, n_a, n_z, n_e, d_gridvals, a_grid, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,0);
        % (d,aprime,a,z,e)

        EVinf=(EV==-Inf);
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_z_J(:,:,jj)';
        EV(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_z]); % sum over z', leaving a singular second dimension

        entireEV=repelem(EV,N_d,1,1);

        TemptationMatrix=CreateReturnFnMatrix_Disc_e(TemptationFn, n_d, n_a, n_z, n_e, d_gridvals, a_grid, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,0);
        MostTempting=max(TemptationMatrix,[],1);
        entireRHS=ReturnMatrix+TemptationMatrix+DiscountFactorParamsVec*entireEV; %*repmat(entireEV,1,N_a,1,N_e);

        % Calc the max and it's index
        [Vtemp,maxindex]=max(entireRHS,[],1);

        V(:,:,:,jj)=shiftdim(Vtemp-MostTempting,1);
        Policy(:,:,:,jj)=shiftdim(maxindex,1);

    elseif vfoptions.lowmemory==1
        EVinf=(EV==-Inf);
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_z_J(:,:,jj)';
        EV(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_z]); % sum over z', leaving a singular second dimension

        entireEV=repelem(EV,N_d,1,1);

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);
            ReturnMatrix_e=CreateReturnFnMatrix_Disc_e(ReturnFn, n_d, n_a, n_z, special_n_e, d_gridvals, a_grid, z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,0);
            % (d,aprime,a,z)

            TemptationMatrix_e=CreateReturnFnMatrix_Disc_e(TemptationFn, n_d, n_a, n_z, special_n_e, d_gridvals, a_grid, z_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,0);
            MostTempting_e=max(TemptationMatrix_e,[],1);
            entireRHS_e=ReturnMatrix_e+TemptationMatrix_e+DiscountFactorParamsVec*entireEV; %.*ones(1,N_a,1);

            % Calc the max and it's index
            [Vtemp,maxindex]=max(entireRHS_e,[],1);

            V(:,:,e_c,jj)=shiftdim(Vtemp-MostTempting_e,1);
            Policy(:,:,e_c,jj)=shiftdim(maxindex,1);
        end

    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,jj);

            %Calc the condl expectation term (except beta) which depends on z but not control variables
            EV_z=EV.*(ones(N_a,1,'gpuArray')*pi_z_J(z_c,:,jj));
            EV_z(isnan(EV_z))=0; %multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
            EV_z=sum(EV_z,2);
            entireEV_z=kron(EV_z,ones(N_d,1));

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);

                ReturnMatrix_ze=CreateReturnFnMatrix_Disc_e(ReturnFn, n_d, n_a, special_n_z, special_n_e, d_gridvals, a_grid, z_val, e_val, ReturnFnParamsCell,0);

                TemptationMatrix_ze=CreateReturnFnMatrix_Disc_e(TemptationFn, n_d, n_a, special_n_z, special_n_e, d_gridvals, a_grid, z_val, e_val, TemptationFnParamsCell,0);
                MostTempting_ze=max(TemptationMatrix_ze,[],1);
                entireRHS_ze=ReturnMatrix_ze+TemptationMatrix_ze+DiscountFactorParamsVec*entireEV_z; %*ones(1,N_a,1);

                %Calc the max and it's index
                [Vtemp,maxindex]=max(entireRHS_ze,[],1);
                V(:,z_c,e_c,jj)=Vtemp-MostTempting_ze;
                Policy(:,z_c,e_c,jj)=maxindex;
            end
        end
    end

end

%%
% Return the joint (d,aprime) Kron index (d fastest); the dispatcher's UnKron does the split
Policy2=shiftdim(Policy,-1);

end