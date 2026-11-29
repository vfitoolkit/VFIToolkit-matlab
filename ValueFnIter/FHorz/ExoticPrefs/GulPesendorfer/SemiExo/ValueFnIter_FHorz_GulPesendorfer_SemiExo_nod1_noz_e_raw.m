function [V,Policy3]=ValueFnIter_FHorz_GulPesendorfer_SemiExo_nod1_noz_e_raw(n_d2,n_a,n_semiz,n_e, N_j, d2_gridvals, a_grid, semiz_gridvals_J, e_gridvals_J, pi_semiz_J, pi_e_J, ReturnFn, TemptationFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, TemptationFnParamNames, vfoptions)
% Gul-Pesendorfer with a semi-exogenous state. The tempted objective u+v+beta*EV goes through
% the standard per-d2 machinery (an inner solve per d2 value, then a max over d2, so the
% windows/argmax are those of the TEMPTED objective); the most-tempting term is a max over the
% FULL (d2,aprime) choice set: a per-d2 full max is collected alongside each inner solve
% and the max over d2 is subtracted from V after the outer max (the '-max v' term is constant
% w.r.t. the choice given the state, so the subtraction after the d2-max is exact).

N_d2=prod(n_d2);
N_d=prod(n_d2); % Needed for N_j when converting to form of Policy3
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_e=prod(n_e);

V=zeros(N_a,N_semiz,N_e,N_j,'gpuArray');
% For semiz it turns out to be easier to go straight to constructing policy that stores d,d2,aprime seperately
Policy3=zeros(2,N_a,N_semiz,N_e,N_j,'gpuArray');

%%
special_n_d2=ones(1,length(n_d2));

if vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory==2
    special_n_semiz=ones(1,length(n_semiz));
    special_n_e=ones(1,length(n_e));
end

% Preallocate
if vfoptions.lowmemory==0
    V_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
    Policy_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
    MostTempting_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray'); % per-d2 full aprime max of the temptation
elseif vfoptions.lowmemory==1 % loops over e
    V_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
    Policy_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
    MostTempting_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray'); % per-d2 full aprime max of the temptation
elseif vfoptions.lowmemory==2 % outer loop semiz, inner loop e
    V_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
    Policy_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
    MostTempting_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray'); % per-d2 full aprime max of the temptation
end

pi_e_J=shiftdim(pi_e_J,-2); % Move to third dimension


%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);
TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0

        ReturnMatrix=CreateReturnFnMatrix_Disc_e(ReturnFn, n_d2, n_a, n_semiz, n_e, d2_gridvals, a_grid, semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,0);
        TemptationMatrix=CreateReturnFnMatrix_Disc_e(TemptationFn, n_d2, n_a, n_semiz, n_e, d2_gridvals, a_grid, semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,0);
        MostTempting=max(TemptationMatrix,[],1); % full (d2,aprime) choice set
        %Calc the max and it's index
        [Vtemp,maxindex]=max(ReturnMatrix+TemptationMatrix,[],1);
        V(:,:,:,N_j)=Vtemp-MostTempting;
        d_ind=shiftdim(rem(maxindex-1,N_d)+1,-1);
        Policy3(1,:,:,:,N_j)=shiftdim(d_ind,-1);
        Policy3(2,:,:,:,N_j)=shiftdim(ceil(maxindex/N_d),-1);

    elseif vfoptions.lowmemory==1

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            ReturnMatrix_e=CreateReturnFnMatrix_Disc_e(ReturnFn, n_d2, n_a, n_semiz, special_n_e, d2_gridvals, a_grid, semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,0);
            TemptationMatrix_e=CreateReturnFnMatrix_Disc_e(TemptationFn, n_d2, n_a, n_semiz, special_n_e, d2_gridvals, a_grid, semiz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,0);
            MostTempting_e=max(TemptationMatrix_e,[],1); % full (d2,aprime) choice set
            %Calc the max and it's index
            [Vtemp,maxindex]=max(ReturnMatrix_e+TemptationMatrix_e,[],1);
            V(:,:,e_c,N_j)=Vtemp-MostTempting_e;
            d_ind=shiftdim(rem(maxindex-1,N_d)+1,-1);
            Policy3(1,:,:,e_c,N_j)=shiftdim(d_ind,-1);
            Policy3(2,:,:,e_c,N_j)=shiftdim(ceil(maxindex/N_d),-1);
        end

    elseif vfoptions.lowmemory==2

        for semiz_c=1:N_semiz
            semiz_val=semiz_gridvals_J(semiz_c,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_semize=CreateReturnFnMatrix_Disc_e(ReturnFn, n_d2, n_a, special_n_semiz, special_n_e, d2_gridvals, a_grid, semiz_val, e_val, ReturnFnParamsCell,0);
                TemptationMatrix_semize=CreateReturnFnMatrix_Disc_e(TemptationFn, n_d2, n_a, special_n_semiz, special_n_e, d2_gridvals, a_grid, semiz_val, e_val, TemptationFnParamsCell,0);
                MostTempting_semize=max(TemptationMatrix_semize,[],1); % full (d2,aprime) choice set
                %Calc the max and it's index
                [Vtemp,maxindex]=max(ReturnMatrix_semize+TemptationMatrix_semize,[],1);
                V(:,semiz_c,e_c,N_j)=Vtemp-MostTempting_semize;
                d_ind=shiftdim(rem(maxindex-1,N_d)+1,-1);
                Policy3(1,:,semiz_c,e_c,N_j)=shiftdim(d_ind,-1);
                Policy3(2,:,semiz_c,e_c,N_j)=shiftdim(ceil(maxindex/N_d),-1);
            end
        end
    end
else
    % Using V_Jplus1
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    EV=sum(reshape(vfoptions.V_Jplus1,[N_a,N_semiz,N_e]).*pi_e_J(1,1,:,N_j+1),3);    % First, switch V_Jplus1 into Kron form

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_semiz=pi_semiz_J(:,:,d2_c,N_j);

            ReturnMatrix_d2=CreateReturnFnMatrix_Disc_e(ReturnFn, special_n_d2, n_a, n_semiz,n_e, d2_val, a_grid, semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,0);
            % (d,aprime,a,z)
            TemptationMatrix_d2=CreateReturnFnMatrix_Disc_e(TemptationFn, special_n_d2, n_a, n_semiz,n_e, d2_val, a_grid, semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,0);
            MostTempting_ford2_jj(:,:,:,d2_c)=shiftdim(max(TemptationMatrix_d2,[],1),1); % full aprime for this d2

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_semiz';
            EV_d2(EVinf*(pi_semiz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_semiz]); % sum over z', leaving a singular second dimension

            entireRHS=ReturnMatrix_d2+TemptationMatrix_d2+DiscountFactorParamsVec*EV_d2; %repmat(entireEV,1,N_a,1);

            %Calc the max and it's index
            [Vtemp,maxindex]=max(entireRHS,[],1);

            V_ford2_jj(:,:,:,d2_c)=shiftdim(Vtemp,1);
            Policy_ford2_jj(:,:,:,d2_c)=shiftdim(maxindex,1);

        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        Policy3(2,:,:,:,N_j)=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindex-1)),[1,N_a,N_semiz,N_e]);

    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_semiz=pi_semiz_J(:,:,d2_c,N_j);

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_semiz';
            EV_d2(EVinf*(pi_semiz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_semiz]); % sum over z', leaving a singular second dimension

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_d2e=CreateReturnFnMatrix_Disc_e(ReturnFn, special_n_d2, n_a, n_semiz,special_n_e, d2_val, a_grid, semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,0);
                % (d,aprime,a,z)
                TemptationMatrix_d2e=CreateReturnFnMatrix_Disc_e(TemptationFn, special_n_d2, n_a, n_semiz,special_n_e, d2_val, a_grid, semiz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,0);
                MostTempting_ford2_jj(:,:,e_c,d2_c)=shiftdim(max(TemptationMatrix_d2e,[],1),1); % full aprime for this d2

                entireRHSe=ReturnMatrix_d2e+TemptationMatrix_d2e+DiscountFactorParamsVec*EV_d2; %repmat(entireEV,1,N_a,1);

                %Calc the max and it's index
                [Vtemp,maxindex]=max(entireRHSe,[],1);

                V_ford2_jj(:,:,e_c,d2_c)=shiftdim(Vtemp,1);
                Policy_ford2_jj(:,:,e_c,d2_c)=shiftdim(maxindex,1);
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        Policy3(2,:,:,:,N_j)=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindex-1)),[1,N_a,N_semiz,N_e]);

    elseif vfoptions.lowmemory==2
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_semiz=pi_semiz_J(:,:,d2_c,N_j);

            for semiz_c=1:N_semiz
                semiz_val=semiz_gridvals_J(semiz_c,:,N_j);
                EV_d2semiz=EV.*pi_semiz(semiz_c,:);
                EV_d2semiz(isnan(EV_d2semiz))=0; %multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
                EV_d2semiz=sum(EV_d2semiz,2); % sum over semiz', leaving [N_a,1]

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d2semize=CreateReturnFnMatrix_Disc_e(ReturnFn, special_n_d2, n_a, special_n_semiz, special_n_e, d2_val, a_grid, semiz_val, e_val, ReturnFnParamsCell,0);
                    TemptationMatrix_d2semize=CreateReturnFnMatrix_Disc_e(TemptationFn, special_n_d2, n_a, special_n_semiz, special_n_e, d2_val, a_grid, semiz_val, e_val, TemptationFnParamsCell,0);
                    MostTempting_ford2_jj(:,semiz_c,e_c,d2_c)=max(TemptationMatrix_d2semize,[],1); % full aprime for this d2

                    entireRHS=ReturnMatrix_d2semize+TemptationMatrix_d2semize+DiscountFactorParamsVec*EV_d2semiz;

                    [Vtemp,maxindex]=max(entireRHS,[],1);
                    V_ford2_jj(:,semiz_c,e_c,d2_c)=Vtemp;
                    Policy_ford2_jj(:,semiz_c,e_c,d2_c)=maxindex;
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        Policy3(2,:,:,:,N_j)=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindex-1)),[1,N_a,N_semiz,N_e]);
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
    TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    EV=sum(V(:,:,:,jj+1).*pi_e_J(1,1,:,jj+1),3);

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_semiz=pi_semiz_J(:,:,d2_c,jj);

            ReturnMatrix_d2=CreateReturnFnMatrix_Disc_e(ReturnFn, special_n_d2, n_a, n_semiz,n_e, d2_val, a_grid, semiz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,0);
            % (d,aprime,a,z)
            TemptationMatrix_d2=CreateReturnFnMatrix_Disc_e(TemptationFn, special_n_d2, n_a, n_semiz,n_e, d2_val, a_grid, semiz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,0);
            MostTempting_ford2_jj(:,:,:,d2_c)=shiftdim(max(TemptationMatrix_d2,[],1),1); % full aprime for this d2

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_semiz';
            EV_d2(EVinf*(pi_semiz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_semiz]); % sum over z', leaving a singular second dimension

            entireRHS=ReturnMatrix_d2+TemptationMatrix_d2+DiscountFactorParamsVec*EV_d2;

            %Calc the max and it's index
            [Vtemp,maxindex]=max(entireRHS,[],1);

            V_ford2_jj(:,:,:,d2_c)=shiftdim(Vtemp,1);
            Policy_ford2_jj(:,:,:,d2_c)=shiftdim(maxindex,1);

        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,jj)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        Policy3(2,:,:,:,jj)=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindex-1)),[1,N_a,N_semiz,N_e]);

    elseif vfoptions.lowmemory==1

        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_semiz=pi_semiz_J(:,:,d2_c,jj);

            % Calc the condl expectation term (except beta), which depends on z but not on control variables
            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_semiz';
            EV_d2(EVinf*(pi_semiz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_semiz]);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                ReturnMatrix_d2e=CreateReturnFnMatrix_Disc_e(ReturnFn, special_n_d2, n_a, n_semiz, special_n_e, d2_val, a_grid, semiz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,0);
                TemptationMatrix_d2e=CreateReturnFnMatrix_Disc_e(TemptationFn, special_n_d2, n_a, n_semiz, special_n_e, d2_val, a_grid, semiz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,0);
                MostTempting_ford2_jj(:,:,e_c,d2_c)=max(TemptationMatrix_d2e,[],1); % full aprime for this d2

                entireRHS_e=ReturnMatrix_d2e+TemptationMatrix_d2e+DiscountFactorParamsVec*EV_d2;

                %Calc the max and it's index
                [Vtemp,maxindex]=max(entireRHS_e,[],1);
                V_ford2_jj(:,:,e_c,d2_c)=Vtemp;
                Policy_ford2_jj(:,:,e_c,d2_c)=maxindex;
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,jj)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        Policy3(2,:,:,:,jj)=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindex-1)),[1,N_a,N_semiz,N_e]);

    elseif vfoptions.lowmemory==2

        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_semiz=pi_semiz_J(:,:,d2_c,jj);

            for semiz_c=1:N_semiz
                semiz_val=semiz_gridvals_J(semiz_c,:,jj);
                EV_d2semiz=EV.*pi_semiz(semiz_c,:);
                EV_d2semiz(isnan(EV_d2semiz))=0; %multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
                EV_d2semiz=sum(EV_d2semiz,2); % sum over semiz', leaving [N_a,1]

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);
                    ReturnMatrix_d2semize=CreateReturnFnMatrix_Disc_e(ReturnFn, special_n_d2, n_a, special_n_semiz, special_n_e, d2_val, a_grid, semiz_val, e_val, ReturnFnParamsCell,0);
                    TemptationMatrix_d2semize=CreateReturnFnMatrix_Disc_e(TemptationFn, special_n_d2, n_a, special_n_semiz, special_n_e, d2_val, a_grid, semiz_val, e_val, TemptationFnParamsCell,0);
                    MostTempting_ford2_jj(:,semiz_c,e_c,d2_c)=max(TemptationMatrix_d2semize,[],1); % full aprime for this d2

                    entireRHS=ReturnMatrix_d2semize+TemptationMatrix_d2semize+DiscountFactorParamsVec*EV_d2semiz;

                    [Vtemp,maxindex]=max(entireRHS,[],1);
                    V_ford2_jj(:,semiz_c,e_c,d2_c)=Vtemp;
                    Policy_ford2_jj(:,semiz_c,e_c,d2_c)=maxindex;
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,jj)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        Policy3(2,:,:,:,jj)=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindex-1)),[1,N_a,N_semiz,N_e]);

    end
end


end
