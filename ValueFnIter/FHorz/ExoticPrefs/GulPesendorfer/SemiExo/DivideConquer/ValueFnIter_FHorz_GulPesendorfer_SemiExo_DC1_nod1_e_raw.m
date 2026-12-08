function [V,Policy3]=ValueFnIter_FHorz_GulPesendorfer_SemiExo_DC1_nod1_e_raw(n_d2,n_a,n_z,n_semiz, n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J,pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, TemptationFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, TemptationFnParamNames, vfoptions)
% Gul-Pesendorfer with a semi-exogenous state and divide-and-conquer on a. The tempted
% objective u+v+beta*EV goes through the standard per-d2 DC machinery (an inner solve per d2
% value, then a max over d2, so the windows/argmax are those of the TEMPTED objective); the
% most-tempting term is a max over the FULL (d2,aprime) choice set: a per-d2 full aprime
% max is collected alongside each inner solve (from the level-1 temptation matrix at the level-1
% stations, and from full-column temptation matrices one a-slab at a time for the intermediate a,
% never over a window) and the max over d2 is subtracted from V after the outer max (the '-max v'
% term is constant w.r.t. the choice given the state, so the subtraction after the d2-max is exact).

n_bothz=[n_semiz,n_z];

N_d2=prod(n_d2);
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);
N_e=prod(n_e);

V=zeros(N_a,N_semiz*N_z,N_e,N_j,'gpuArray');
% For semiz it turns out to be easier to go straight to constructing policy that stores d,d2,aprime seperately
Policy3=zeros(2,N_a,N_semiz*N_z,N_e,N_j,'gpuArray'); % first dim indexes the optimal choice for d2, aprime

%%
special_n_d2=ones(1,length(n_d2));

if vfoptions.lowmemory==0
    loweredgesize=[1,1,N_semiz*N_z,N_e];
elseif vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
    loweredgesize=[1,1,N_semiz*N_z];
elseif vfoptions.lowmemory==2
    special_n_z=ones(1,length(n_z));
    special_n_e=ones(1,length(n_e));
    loweredgesize=[1,1,N_semiz];
elseif vfoptions.lowmemory==3
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
    special_n_e=ones(1,length(n_e));
    loweredgesize=[1,1,1];
end

bothzind=shiftdim(gpuArray(0:1:N_bothz-1),-1); % already includes -1
semizind=shiftdim(gpuArray(0:1:N_semiz-1),-1); % already includes -1
eind=shiftdim(gpuArray(0:1:N_e-1),-2); % already includes -1

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

% Preallocate
if vfoptions.lowmemory==0
    V_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
    Policy_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
    MostTempting_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray'); % per-d2 full aprime max of the temptation
elseif vfoptions.lowmemory==1 % loops over e
    V_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
    Policy_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
    MostTempting_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray'); % per-d2 full aprime max of the temptation
elseif vfoptions.lowmemory==2 % outer z / inner e, vectorize semiz
    V_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
    Policy_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
    MostTempting_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray'); % per-d2 full aprime max of the temptation
elseif vfoptions.lowmemory==3 % joint bothz, inner e
    V_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
    Policy_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
    MostTempting_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray'); % per-d2 full aprime max of the temptation
end

pi_e_J=shiftdim(pi_e_J,-2); % Move to third dimension

% n-Monotonicity
level1ii=round(linspace(1,n_a,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);
TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')

    if vfoptions.lowmemory==0

        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);

            % n-Monotonicity
            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,4);
            TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,4);
            MostTempting_ford2_jj(level1ii,:,:,d2_c)=shiftdim(max(TemptationMatrix_d2ii,[],1),1); % full aprime grid at the level-1 stations

            entireRHS_ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii;

            % First, we want aprime conditional on (1,a,z,e)
            [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

            % Store
            V_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii,1);
            Policy_ford2_jj(level1ii,:,:,d2_c)=shiftdim(maxindex1,1); % d,aprime

            % Second level based on monotonicity
            maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % Most-tempting term over the FULL aprime grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(curraindex), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,4);
                MostTempting_ford2_jj(curraindex,:,:,d2_c)=shiftdim(max(TemptationMatrix_full,[],1),1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-1-by-n_bothz-by-n_e
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are maxgap(ii)+1-by-1-by-n_bothz-by-n_e
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,5);
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=shiftdim(maxindex+(loweredge-1)); % no d1
                else
                    loweredge=maxindex1(1,ii,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,5);
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                    V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(entireRHS_ii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1); % no d1
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy3(2,:,:,:,N_j)=shiftdim(aprime_ind,-1);

    elseif vfoptions.lowmemory==1

        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);

                % n-Monotonicity
                ReturnMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,4);
                TemptationMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,4);
                MostTempting_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(max(TemptationMatrix_d2iie,[],1),1); % full aprime grid at the level-1 stations

                entireRHS_ii=ReturnMatrix_d2iie+TemptationMatrix_d2iie;

                % First, we want aprime conditional on (d,1,a,z,e)
                [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

                % Store
                V_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii,1);
                Policy_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(maxindex1,1); % d,aprime

                % Second level based on monotonicity
                maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % Most-tempting term over the FULL aprime grid for these a (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(curraindex), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,4);
                    MostTempting_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(max(TemptationMatrix_full,[],1),1);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is 1-by-1-by-n_bothz
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        % aprime possibilities are maxgap(ii)+1-by-1-by-n_bothz
                        ReturnMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        TemptationMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,5);
                        entireRHS_ii=ReturnMatrix_iie+TemptationMatrix_iie;
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(maxindex+(loweredge-1)); % no d1
                    else
                        loweredge=maxindex1(1,ii,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        TemptationMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,5);
                        entireRHS_ii=ReturnMatrix_iie+TemptationMatrix_iie;
                        V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                    end
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy3(2,:,:,:,N_j)=shiftdim(aprime_ind,-1);

    elseif vfoptions.lowmemory==2 % outer z / inner e, vectorize semiz

        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,N_j);
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);

                    % n-Monotonicity
                    ReturnMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, ReturnFnParamsCell,4);
                    TemptationMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, TemptationFnParamsCell,4);
                    MostTempting_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(max(TemptationMatrix_d2iize,[],1),1); % full aprime grid at the level-1 stations

                    entireRHS_ii=ReturnMatrix_d2iize+TemptationMatrix_d2iize;

                    % First, we want aprime conditional on (d,1,a,z,e)
                    [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

                    % Store
                    V_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(maxindex1,1); % d,aprime

                    % Second level based on monotonicity
                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        % Most-tempting term over the FULL aprime grid for these a (never just the window)
                        TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(curraindex), z_valblock, e_val, TemptationFnParamsCell,4);
                        MostTempting_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(max(TemptationMatrix_full,[],1),1);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is 1-by-1-by-n_semiz
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            % aprime possibilities are maxgap(ii)+1-by-1-by-n_semiz
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, TemptationFnParamsCell,5);
                            entireRHS_ii=ReturnMatrix_iize+TemptationMatrix_iize;
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(maxindex+(loweredge-1)); % no d1
                        else
                            loweredge=maxindex1(1,ii,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, TemptationFnParamsCell,5);
                            entireRHS_ii=ReturnMatrix_iize+TemptationMatrix_iize;
                            V_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_ford2_jj(curraindex,semizblock,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy3(2,:,:,:,N_j)=shiftdim(aprime_ind,-1);

    elseif vfoptions.lowmemory==3 % joint bothz, inner e

        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);

                    % n-Monotonicity
                    ReturnMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,4);
                    TemptationMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, TemptationFnParamsCell,4);
                    MostTempting_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(max(TemptationMatrix_d2iize,[],1),1); % full aprime grid at the level-1 stations

                    entireRHS_ii=ReturnMatrix_d2iize+TemptationMatrix_d2iize;

                    % First, we want aprime conditional on (d,1,a,z,e)
                    [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

                    % Store
                    V_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(maxindex1,1); % d,aprime

                    % Second level based on monotonicity
                    maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        % Most-tempting term over the FULL aprime grid for these a (never just the window)
                        TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(curraindex), z_val, e_val, TemptationFnParamsCell,4);
                        MostTempting_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(max(TemptationMatrix_full,[],1),1);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is 1-by-1-by-1
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            % aprime possibilities are maxgap(ii)+1-by-1
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, TemptationFnParamsCell,5);
                            entireRHS_ii=ReturnMatrix_iize+TemptationMatrix_iize;
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(maxindex+(loweredge-1)); % no d1
                        else
                            loweredge=maxindex1(1,ii,:,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, TemptationFnParamsCell,5);
                            entireRHS_ii=ReturnMatrix_iize+TemptationMatrix_iize;
                            V_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_ford2_jj(curraindex,z_c,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy3(2,:,:,:,N_j)=shiftdim(aprime_ind,-1);
    end
else
    % Using V_Jplus1
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    EV=reshape(vfoptions.V_Jplus1,[N_a,N_semiz*N_z,N_e]);    % First, switch V_Jplus1 into Kron form
    EV=sum(EV.*pi_e_J(1,1,:,N_j+1),3);

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,N_j), pi_semiz_J(:,:,d2_c,N_j)); % reverse order

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % sum over z', leaving a singular second dimension

            % n-Monotonicity
            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,4);
            TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,4);
            MostTempting_ford2_jj(level1ii,:,:,d2_c)=shiftdim(max(TemptationMatrix_d2ii,[],1),1); % full aprime grid at the level-1 stations

            entireRHS_ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii+DiscountFactorParamsVec*EV_d2;

            % First, we want aprime conditional on (1,a,z,e)
            [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

            % Store
            V_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii,1);
            Policy_ford2_jj(level1ii,:,:,d2_c)=shiftdim(maxindex1,1); % d,aprime

            % Second level based on monotonicity
            maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % Most-tempting term over the FULL aprime grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(curraindex), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,4);
                MostTempting_ford2_jj(curraindex,:,:,d2_c)=shiftdim(max(TemptationMatrix_full,[],1),1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-1-by-n_bothz-by-n_e
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are maxgap(ii)+1-by-1-by-n_bothz-by-n_e
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,5);
                    aprimez=aprimeindexes+N_a*bothzind;
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz,N_e]);  % autoexpand level1iidiff(ii) in 2nd-dim
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=shiftdim(maxindex+(loweredge-1)); % no d1
                else
                    loweredge=maxindex1(1,ii,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,5);
                    aprimez=loweredge+N_a*bothzind;
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[1,1,N_bothz,N_e]);  % autoexpand level1iidiff(ii) in 2nd-dim
                    V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(entireRHS_ii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1); % no d1
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy3(2,:,:,:,N_j)=shiftdim(aprime_ind,-1);

    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d2_c,N_j));

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % sum over z', leaving a singular second dimension

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);

                % n-Monotonicity
                ReturnMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,4);
                TemptationMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,4);
                MostTempting_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(max(TemptationMatrix_d2iie,[],1),1); % full aprime grid at the level-1 stations

                entireRHS_ii=ReturnMatrix_d2iie+TemptationMatrix_d2iie+DiscountFactorParamsVec*EV_d2;

                % First, we want aprime conditional on (d,1,a,z,e)
                [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

                % Store
                V_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii,1);
                Policy_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(maxindex1,1); % d,aprime

                % Second level based on monotonicity
                maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % Most-tempting term over the FULL aprime grid for these a (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(curraindex), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,4);
                    MostTempting_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(max(TemptationMatrix_full,[],1),1);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is 1-by-1-by-n_bothz
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        % aprime possibilities are maxgap(ii)+1-by-1-by-n_bothz
                        ReturnMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        TemptationMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,5);
                        aprimez=aprimeindexes+N_a*bothzind;
                        entireRHS_ii=ReturnMatrix_iie+TemptationMatrix_iie+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz]); % autoexpand level1iidiff(ii) in 2nd-dim
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(maxindex+(loweredge-1)); % no d1
                    else
                        loweredge=maxindex1(1,ii,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        TemptationMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,5);
                        aprimez=loweredge+N_a*bothzind;
                        entireRHS_ii=ReturnMatrix_iie+TemptationMatrix_iie+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[1,1,N_bothz]); % autoexpand level1iidiff(ii) in 2nd-dim
                        V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                    end
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy3(2,:,:,:,N_j)=shiftdim(aprime_ind,-1);

    elseif vfoptions.lowmemory==2 % outer z / inner e, vectorize semiz
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d2_c,N_j));

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,N_j);
                EVinf=(EV==-Inf);
                EV_d2z=EV;
                EV_d2z(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                EV_d2z=EV_d2z*pi_bothz(semizblock,:)';
                EV_d2z(EVinf*(pi_bothz(semizblock,:)'>0)>0)=-Inf; % exact -Inf restoration
                EV_d2z=reshape(EV_d2z,[N_a,1,N_semiz]); % [N_a, 1, N_semiz]

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);

                    % n-Monotonicity
                    ReturnMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, ReturnFnParamsCell,4);
                    TemptationMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, TemptationFnParamsCell,4);
                    MostTempting_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(max(TemptationMatrix_d2iize,[],1),1); % full aprime grid at the level-1 stations

                    entireRHS_ii=ReturnMatrix_d2iize+TemptationMatrix_d2iize+DiscountFactorParamsVec*EV_d2z;

                    % First, we want aprime conditional on (d,1,a,z,e)
                    [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

                    % Store
                    V_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(maxindex1,1); % d,aprime

                    % Second level based on monotonicity
                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        % Most-tempting term over the FULL aprime grid for these a (never just the window)
                        TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(curraindex), z_valblock, e_val, TemptationFnParamsCell,4);
                        MostTempting_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(max(TemptationMatrix_full,[],1),1);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is 1-by-1-by-n_semiz
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            % aprime possibilities are maxgap(ii)+1-by-1-by-n_semiz
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, TemptationFnParamsCell,5);
                            aprimez=aprimeindexes+N_a*semizind;
                            entireRHS_ii=ReturnMatrix_iize+TemptationMatrix_iize+DiscountFactorParamsVec*reshape(EV_d2z(aprimez),[(maxgap(ii)+1),1,N_semiz]);  % autoexpand level1iidiff(ii) in 2nd-dim
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(maxindex+(loweredge-1)); % no d1
                        else
                            loweredge=maxindex1(1,ii,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, TemptationFnParamsCell,5);
                            aprimez=loweredge+N_a*semizind;
                            entireRHS_ii=ReturnMatrix_iize+TemptationMatrix_iize+DiscountFactorParamsVec*reshape(EV_d2z(aprimez),[1,1,N_semiz]);  % autoexpand level1iidiff(ii) in 2nd-dim
                            V_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_ford2_jj(curraindex,semizblock,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy3(2,:,:,:,N_j)=shiftdim(aprime_ind,-1);

    elseif vfoptions.lowmemory==3 % joint bothz, inner e
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d2_c,N_j));

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                EV_d2z=EV.*shiftdim(pi_bothz(z_c,:)',-1);
                EV_d2z(isnan(EV_d2z))=0; %multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
                EV_d2z=sum(EV_d2z,2); % [N_a, 1]

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);

                    % n-Monotonicity
                    ReturnMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,4);
                    TemptationMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, TemptationFnParamsCell,4);
                    MostTempting_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(max(TemptationMatrix_d2iize,[],1),1); % full aprime grid at the level-1 stations

                    entireRHS_ii=ReturnMatrix_d2iize+TemptationMatrix_d2iize+DiscountFactorParamsVec*EV_d2z;

                    % First, we want aprime conditional on (d,1,a,z,e)
                    [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

                    % Store
                    V_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(maxindex1,1); % d,aprime

                    % Second level based on monotonicity
                    maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        % Most-tempting term over the FULL aprime grid for these a (never just the window)
                        TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(curraindex), z_val, e_val, TemptationFnParamsCell,4);
                        MostTempting_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(max(TemptationMatrix_full,[],1),1);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is 1-by-1-by-1
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            % aprime possibilities are maxgap(ii)+1-by-1
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, TemptationFnParamsCell,5);
                            aprimez=aprimeindexes;
                            entireRHS_ii=ReturnMatrix_iize+TemptationMatrix_iize+DiscountFactorParamsVec*reshape(EV_d2z(aprimez),[(maxgap(ii)+1),1]);  % autoexpand level1iidiff(ii) in 2nd-dim
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(maxindex+(loweredge-1)); % no d1
                        else
                            loweredge=maxindex1(1,ii,:,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, TemptationFnParamsCell,5);
                            aprimez=loweredge;
                            entireRHS_ii=ReturnMatrix_iize+TemptationMatrix_iize+DiscountFactorParamsVec*reshape(EV_d2z(aprimez),[1,1]);  % autoexpand level1iidiff(ii) in 2nd-dim
                            V_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_ford2_jj(curraindex,z_c,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy3(2,:,:,:,N_j)=shiftdim(aprime_ind,-1);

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

    EV=V(:,:,:,jj+1);
    EV=sum(EV.*pi_e_J(1,1,:,jj+1),3);

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz_J(:,:,d2_c,jj)); % reverse order

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % sum over z', leaving a singular second dimension

            % n-Monotonicity
            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,4);
            TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,4);
            MostTempting_ford2_jj(level1ii,:,:,d2_c)=shiftdim(max(TemptationMatrix_d2ii,[],1),1); % full aprime grid at the level-1 stations

            entireRHS_ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii+DiscountFactorParamsVec*EV_d2;

            % First, we want aprime conditional on (1,a,z,e)
            [Vtempii,maxindex1]=max(entireRHS_ii,[],1);
            % Store
            V_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii,1);
            Policy_ford2_jj(level1ii,:,:,d2_c)=shiftdim(maxindex1,1); % d,aprime

            % Second level based on monotonicity
            maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % Most-tempting term over the FULL aprime grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, a_grid, a_grid(curraindex), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,4);
                MostTempting_ford2_jj(curraindex,:,:,d2_c)=shiftdim(max(TemptationMatrix_full,[],1),1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-1-by-n_bothz-by-n_e
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are maxgap(ii)+1-by-1-by-n_bothz-by-n_e
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,5);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,5);
                    aprimez=aprimeindexes+N_a*bothzind;
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz,N_e]);  % autoexpand level1iidiff(ii) in 2nd-dim
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=shiftdim(maxindex+(loweredge-1)); % no d1
                else
                    loweredge=maxindex1(1,ii,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,5);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,5);
                    aprimez=loweredge+N_a*bothzind;
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[1,1,N_bothz,N_e]);  % autoexpand level1iidiff(ii) in 2nd-dim
                    V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(entireRHS_ii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1); % no d1
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,jj)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy3(2,:,:,:,jj)=shiftdim(aprime_ind,-1);

    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj));

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % sum over z', leaving a singular second dimension

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);

                % n-Monotonicity
                ReturnMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,4);
                TemptationMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,4);
                MostTempting_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(max(TemptationMatrix_d2iie,[],1),1); % full aprime grid at the level-1 stations

                entireRHS_ii=ReturnMatrix_d2iie+TemptationMatrix_d2iie+DiscountFactorParamsVec*EV_d2;

                % First, we want aprime conditional on (1,a,z,e)
                [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

                % Store
                V_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii,1);
                Policy_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(maxindex1,1); % d,aprime

                % Second level based on monotonicity
                maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % Most-tempting term over the FULL aprime grid for these a (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(curraindex), bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,4);
                    MostTempting_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(max(TemptationMatrix_full,[],1),1);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is 1-by-1-by-n_bothz
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        % aprime possibilities are maxgap(ii)+1-by-1-by-n_bothz
                        ReturnMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,5);
                        TemptationMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,5);
                        aprimez=aprimeindexes+N_a*bothzind;
                        entireRHS_ii=ReturnMatrix_iie+TemptationMatrix_iie+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz]); % autoexpand level1iidiff(ii) in 2nd-dim
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(maxindex+(loweredge-1)); % no d1
                    else
                        loweredge=maxindex1(1,ii,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,5);
                        TemptationMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,5);
                        aprimez=loweredge+N_a*bothzind;
                        entireRHS_ii=ReturnMatrix_iie+TemptationMatrix_iie+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[1,1,N_bothz]); % autoexpand level1iidiff(ii) in 2nd-dim
                        V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                    end
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,jj)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy3(2,:,:,:,jj)=shiftdim(aprime_ind,-1);

    elseif vfoptions.lowmemory==2 % outer z / inner e, vectorize semiz
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj));

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,jj);
                EVinf=(EV==-Inf);
                EV_d2z=EV;
                EV_d2z(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                EV_d2z=EV_d2z*pi_bothz(semizblock,:)';
                EV_d2z(EVinf*(pi_bothz(semizblock,:)'>0)>0)=-Inf; % exact -Inf restoration
                EV_d2z=reshape(EV_d2z,[N_a,1,N_semiz]); % [N_a, 1, N_semiz]

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);

                    % n-Monotonicity
                    ReturnMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, ReturnFnParamsCell,4);
                    TemptationMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, TemptationFnParamsCell,4);
                    MostTempting_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(max(TemptationMatrix_d2iize,[],1),1); % full aprime grid at the level-1 stations

                    entireRHS_ii=ReturnMatrix_d2iize+TemptationMatrix_d2iize+DiscountFactorParamsVec*EV_d2z;

                    % First, we want aprime conditional on (d,1,a,z,e)
                    [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

                    % Store
                    V_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(maxindex1,1); % d,aprime

                    % Second level based on monotonicity
                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        % Most-tempting term over the FULL aprime grid for these a (never just the window)
                        TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(curraindex), z_valblock, e_val, TemptationFnParamsCell,4);
                        MostTempting_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(max(TemptationMatrix_full,[],1),1);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is 1-by-1-by-n_semiz
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            % aprime possibilities are maxgap(ii)+1-by-1-by-n_semiz
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, TemptationFnParamsCell,5);
                            aprimez=aprimeindexes+N_a*semizind;
                            entireRHS_ii=ReturnMatrix_iize+TemptationMatrix_iize+DiscountFactorParamsVec*reshape(EV_d2z(aprimez),[(maxgap(ii)+1),1,N_semiz]);  % autoexpand level1iidiff(ii) in 2nd-dim
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(maxindex+(loweredge-1)); % no d1
                        else
                            loweredge=maxindex1(1,ii,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, TemptationFnParamsCell,5);
                            aprimez=loweredge+N_a*semizind;
                            entireRHS_ii=ReturnMatrix_iize+TemptationMatrix_iize+DiscountFactorParamsVec*reshape(EV_d2z(aprimez),[1,1,N_semiz]);  % autoexpand level1iidiff(ii) in 2nd-dim
                            V_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_ford2_jj(curraindex,semizblock,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,jj)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy3(2,:,:,:,jj)=shiftdim(aprime_ind,-1);

    elseif vfoptions.lowmemory==3 % joint bothz, inner e
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj));

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,jj);
                EV_d2z=EV.*shiftdim(pi_bothz(z_c,:)',-1);
                EV_d2z(isnan(EV_d2z))=0; %multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
                EV_d2z=sum(EV_d2z,2); % [N_a, 1]

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);

                    % n-Monotonicity
                    ReturnMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,4);
                    TemptationMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, TemptationFnParamsCell,4);
                    MostTempting_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(max(TemptationMatrix_d2iize,[],1),1); % full aprime grid at the level-1 stations

                    entireRHS_ii=ReturnMatrix_d2iize+TemptationMatrix_d2iize+DiscountFactorParamsVec*EV_d2z;

                    % First, we want aprime conditional on (d,1,a,z,e)
                    [Vtempii,maxindex1]=max(entireRHS_ii,[],1);

                    % Store
                    V_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(maxindex1,1); % d,aprime

                    % Second level based on monotonicity
                    maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        % Most-tempting term over the FULL aprime grid for these a (never just the window)
                        TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(curraindex), z_val, e_val, TemptationFnParamsCell,4);
                        MostTempting_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(max(TemptationMatrix_full,[],1),1);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is 1-by-1-by-1
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            % aprime possibilities are maxgap(ii)+1-by-1
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, TemptationFnParamsCell,5);
                            aprimez=aprimeindexes;
                            entireRHS_ii=ReturnMatrix_iize+TemptationMatrix_iize+DiscountFactorParamsVec*reshape(EV_d2z(aprimez),[(maxgap(ii)+1),1]);  % autoexpand level1iidiff(ii) in 2nd-dim
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(maxindex+(loweredge-1)); % no d1
                        else
                            loweredge=maxindex1(1,ii,:,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, TemptationFnParamsCell,5);
                            aprimez=loweredge;
                            entireRHS_ii=ReturnMatrix_iize+TemptationMatrix_iize+DiscountFactorParamsVec*reshape(EV_d2z(aprimez),[1,1]);  % autoexpand level1iidiff(ii) in 2nd-dim
                            V_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_ford2_jj(curraindex,z_c,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end
            end
        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,jj)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime) most-tempting term
        Policy3(1,:,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy3(2,:,:,:,jj)=shiftdim(aprime_ind,-1);

    end
end


end
