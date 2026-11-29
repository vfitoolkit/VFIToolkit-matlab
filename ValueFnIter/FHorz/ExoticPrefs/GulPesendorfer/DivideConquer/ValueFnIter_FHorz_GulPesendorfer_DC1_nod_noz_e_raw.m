function [V, Policy]=ValueFnIter_FHorz_GulPesendorfer_DC1_nod_noz_e_raw(n_a,n_e,N_j, a_grid, e_gridvals_J, pi_e_J, ReturnFn, TemptationFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, TemptationFnParamNames, vfoptions)
% Gul-Pesendorfer with divide-and-conquer on a. The tempted objective u+v+beta*EV goes through
% the standard DC machinery (so the windows bracket the argmax of the TEMPTED objective); the
% most-tempting term is a max over the FULL aprime grid (never over a window), computed from
% full-column temptation matrices one a-slab at a time, and subtracted from V after the max.

N_a=prod(n_a);
N_e=prod(n_e);

V=zeros(N_a,N_e,N_j,'gpuArray');
Policy=zeros(N_a,N_e,N_j,'gpuArray'); %first dim indexes the optimal choice for aprime rest of dimensions a,z

%%
if vfoptions.lowmemory==0
    loweredgesize=[1,1,N_e];
elseif vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
end

% n-Monotonicity
level1ii=round(linspace(1,n_a,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, N_j);
TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames, N_j);

pi_e_J=shiftdim(pi_e_J,-1); % Move to second dimension

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, n_e, a_grid, a_grid(level1ii), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, n_e, a_grid, a_grid(level1ii), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1);
        MostTempting1=max(TemptationMatrix_ii,[],1); % full aprime grid at the level-1 stations

        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii;

        %Calc the max and it's index
        [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

        V(level1ii,:,N_j)=shiftdim(Vtempii-MostTempting1,1);
        Policy(level1ii,:,N_j)=shiftdim(maxindex1,1);

        % Attempt for improved version
        maxgap=max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3);
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            % Most-tempting term over the FULL aprime grid for these a (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, n_e, a_grid, a_grid(curraindex), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1);
            MostTempting_ii=max(TemptationMatrix_full,[],1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is 1-by-1-by-n_e
                aprimeindexes=loweredge+(0:1:maxgap(ii))';
                % aprime possibilities are maxgap(ii)+1-by-1-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,2);
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,:,N_j)=shiftdim(Vtempii-MostTempting_ii,1);
                Policy(curraindex,:,N_j)=shiftdim(maxindex+loweredge-1,1);
            else
                loweredge=maxindex1(1,ii,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, n_e, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, n_e, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,2);
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                V(curraindex,:,N_j)=shiftdim(entireRHS_ii-MostTempting_ii,1);
                Policy(curraindex,:,N_j)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
            end
        end
    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            % n-Monotonicity
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, special_n_e, a_grid, a_grid(level1ii), e_val, ReturnFnParamsCell,1);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, special_n_e, a_grid, a_grid(level1ii), e_val, TemptationFnParamsCell,1);
            MostTempting1=max(TemptationMatrix_ii,[],1); % full aprime grid at the level-1 stations

            entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii;

            %Calc the max and it's index
            [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

            V(level1ii,e_c,N_j)=shiftdim(Vtempii-MostTempting1,1);
            Policy(level1ii,e_c,N_j)=shiftdim(maxindex1,1);

            % Attempt for improved version
            maxgap=maxindex1(1,2:end)-maxindex1(1,1:end-1);
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % Most-tempting term over the FULL aprime grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, special_n_e, a_grid, a_grid(curraindex), e_val, TemptationFnParamsCell,1);
                MostTempting_ii=max(TemptationMatrix_full,[],1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-1
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are maxgap(ii)+1-by-1
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_val, ReturnFnParamsCell,2);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_val, TemptationFnParamsCell,2);
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V(curraindex,e_c,N_j)=shiftdim(Vtempii-MostTempting_ii,1);
                    Policy(curraindex,e_c,N_j)=shiftdim(maxindex+loweredge-1,1);
                else
                    loweredge=maxindex1(1,ii);
                    % Just use aprime(ii) for everything
                    % No need for reshape(a_grid(loweredge),loweredgesize) as is just a single point
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, special_n_e, a_grid(loweredge), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_val, ReturnFnParamsCell,2);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, special_n_e, a_grid(loweredge), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_val, TemptationFnParamsCell,2);
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                    V(curraindex,e_c,N_j)=shiftdim(entireRHS_ii-MostTempting_ii,1);
                    Policy(curraindex,e_c,N_j)=loweredge;
                end
            end
        end
    end

else
    % Using V_Jplus1
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    EV=reshape(vfoptions.V_Jplus1,[N_a,N_e]);    % First, switch V_Jplus1 into Kron form
    EV=sum(EV.*pi_e_J(1,:,N_j+1),2);

    if vfoptions.lowmemory==0
        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, n_e, a_grid, a_grid(level1ii), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, n_e, a_grid, a_grid(level1ii), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1);
        MostTempting1=max(TemptationMatrix_ii,[],1); % full aprime grid at the level-1 stations

        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV;

        %Calc the max and it's index
        [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

        V(level1ii,:,N_j)=shiftdim(Vtempii-MostTempting1,1);
        Policy(level1ii,:,N_j)=shiftdim(maxindex1,1);

        % Attempt for improved version
        maxgap=max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3);
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            % Most-tempting term over the FULL aprime grid for these a (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, n_e, a_grid, a_grid(curraindex), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1);
            MostTempting_ii=max(TemptationMatrix_full,[],1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is 1-by-1-by-n_e
                aprimeindexes=loweredge+(0:1:maxgap(ii))';
                % aprime possibilities are maxgap(ii)+1-by-1-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,2);
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV(aprimeindexes),[maxgap(ii)+1,1,N_e]); % autoexpand level1iidiff(ii) in 2nd-dim
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,:,N_j)=shiftdim(Vtempii-MostTempting_ii,1);
                Policy(curraindex,:,N_j)=shiftdim(maxindex+loweredge-1,1);
            else
                loweredge=maxindex1(1,ii,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, n_e, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, n_e, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,2);
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV(loweredge),[1,1,N_e]); % autoexpand level1iidiff(ii) in 2nd-dim
                V(curraindex,:,N_j)=shiftdim(entireRHS_ii-MostTempting_ii,1);
                Policy(curraindex,:,N_j)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
            end
        end
    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            % n-Monotonicity
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, special_n_e, a_grid, a_grid(level1ii), e_val, ReturnFnParamsCell,1);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, special_n_e, a_grid, a_grid(level1ii), e_val, TemptationFnParamsCell,1);
            MostTempting1=max(TemptationMatrix_ii,[],1); % full aprime grid at the level-1 stations

            entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV;

            %Calc the max and it's index
            [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

            V(level1ii,e_c,N_j)=shiftdim(Vtempii-MostTempting1,1);
            Policy(level1ii,e_c,N_j)=shiftdim(maxindex1,1);

            % Attempt for improved version
            maxgap=maxindex1(1,2:end)-maxindex1(1,1:end-1);
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % Most-tempting term over the FULL aprime grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, special_n_e, a_grid, a_grid(curraindex), e_val, TemptationFnParamsCell,1);
                MostTempting_ii=max(TemptationMatrix_full,[],1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii),n_a-maxgap(ii)); % maxindex1(ii), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-1-by-n_e
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are maxgap(ii)+1-by-1-by-1
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_val, ReturnFnParamsCell,2);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_val, TemptationFnParamsCell,2);
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV(aprimeindexes); % autoexpand level1iidiff(ii) in 2nd-dim
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V(curraindex,e_c,N_j)=shiftdim(Vtempii-MostTempting_ii,1);
                    Policy(curraindex,e_c,N_j)=shiftdim(maxindex+loweredge-1,1);
                else
                    loweredge=maxindex1(1,ii);
                    % Just use aprime(ii) for everything
                    % No need for reshape(a_grid(loweredge),loweredgesize) as is just a single point
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, special_n_e, a_grid(loweredge), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_val, ReturnFnParamsCell,2);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, special_n_e, a_grid(loweredge), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_val, TemptationFnParamsCell,2);
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV(loweredge);
                    V(curraindex,e_c,N_j)=shiftdim(entireRHS_ii-MostTempting_ii,1);
                    Policy(curraindex,e_c,N_j)=loweredge;
                end
            end
        end
    end
end



%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i (counting backwards to 1) \n',jj, N_j)
    end


    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    EV=V(:,:,jj+1);
    EV=sum(EV.*pi_e_J(1,:,jj+1),2);

    if vfoptions.lowmemory==0
        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, n_e, a_grid, a_grid(level1ii), e_gridvals_J(:,:,jj), ReturnFnParamsCell,1);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, n_e, a_grid, a_grid(level1ii), e_gridvals_J(:,:,jj), TemptationFnParamsCell,1);
        MostTempting1=max(TemptationMatrix_ii,[],1); % full aprime grid at the level-1 stations

        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV;

        %Calc the max and it's index
        [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

        V(level1ii,:,jj)=shiftdim(Vtempii-MostTempting1,1);
        Policy(level1ii,:,jj)=shiftdim(maxindex1,1);

        % Attempt for improved version
        maxgap=max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3);
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            % Most-tempting term over the FULL aprime grid for these a (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, n_e, a_grid, a_grid(curraindex), e_gridvals_J(:,:,jj), TemptationFnParamsCell,1);
            MostTempting_ii=max(TemptationMatrix_full,[],1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is 1-by-1-by-n_e
                aprimeindexes=loweredge+(0:1:maxgap(ii))';
                % aprime possibilities are maxgap(ii)+1-by-1-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_gridvals_J(:,:,jj), ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_gridvals_J(:,:,jj), TemptationFnParamsCell,2);
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV(aprimeindexes),[maxgap(ii)+1,1,N_e]); % autoexpand level1iidiff(ii) in 2nd-dim
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,:,jj)=shiftdim(Vtempii-MostTempting_ii,1);
                Policy(curraindex,:,jj)=shiftdim(maxindex+loweredge-1,1);
            else % maxgap(ii)==0
                loweredge=maxindex1(1,ii,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, n_e, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_gridvals_J(:,:,jj), ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, n_e, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_gridvals_J(:,:,jj), TemptationFnParamsCell,2);
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV(loweredge),[1,1,N_e]);  % autoexpand level1iidiff(ii) in 2nd-dim
                V(curraindex,:,jj)=shiftdim(entireRHS_ii-MostTempting_ii,1);
                Policy(curraindex,:,jj)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
            end
        end
    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);
            % n-Monotonicity
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, special_n_e, a_grid, a_grid(level1ii), e_val, ReturnFnParamsCell,1);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, special_n_e, a_grid, a_grid(level1ii), e_val, TemptationFnParamsCell,1);
            MostTempting1=max(TemptationMatrix_ii,[],1); % full aprime grid at the level-1 stations

            entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV;

            %Calc the max and it's index
            [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

            V(level1ii,e_c,jj)=shiftdim(Vtempii-MostTempting1,1);
            Policy(level1ii,e_c,jj)=shiftdim(maxindex1,1);

            % Attempt for improved version
            maxgap=maxindex1(1,2:end)-maxindex1(1,1:end-1);
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % Most-tempting term over the FULL aprime grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, special_n_e, a_grid, a_grid(curraindex), e_val, TemptationFnParamsCell,1);
                MostTempting_ii=max(TemptationMatrix_full,[],1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-1-by-n_e
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are maxgap(ii)+1-by-1
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_val, ReturnFnParamsCell,2);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_val, TemptationFnParamsCell,2);
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV(aprimeindexes); % autoexpand level1iidiff(ii) in 2nd-dim
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V(curraindex,e_c,jj)=shiftdim(Vtempii-MostTempting_ii,1);
                    Policy(curraindex,e_c,jj)=shiftdim(maxindex+loweredge-1,1);
                else % maxgap(ii)==0
                    loweredge=maxindex1(1,ii);
                    % Just use aprime(ii) for everything
                    % No need for reshape(a_grid(loweredge),loweredgesize) as is just a single point
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(ReturnFn, special_n_e, a_grid(loweredge), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_val, ReturnFnParamsCell,2);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod(TemptationFn, special_n_e, a_grid(loweredge), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), e_val, TemptationFnParamsCell,2);
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV(loweredge);
                    V(curraindex,e_c,jj)=shiftdim(entireRHS_ii-MostTempting_ii,1);
                    Policy(curraindex,e_c,jj)=loweredge;
                end
            end
        end
    end
end

%%
Policy=shiftdim(Policy,-1);

end
