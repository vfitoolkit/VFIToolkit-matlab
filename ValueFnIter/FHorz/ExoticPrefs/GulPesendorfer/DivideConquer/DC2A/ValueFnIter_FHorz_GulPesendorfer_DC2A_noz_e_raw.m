function [V,Policy]=ValueFnIter_FHorz_GulPesendorfer_DC2A_noz_e_raw(n_d,n_a,n_e,N_j, d_gridvals, a_grid, e_gridvals_J, pi_e_J, ReturnFn, TemptationFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, TemptationFnParamNames, vfoptions)
% Gul-Pesendorfer with divide-and-conquer on a1 (a2prime fully scanned). The tempted objective
% u+v+beta*EV goes through the standard DC machinery (so the windows bracket the argmax of the
% TEMPTED objective); the most-tempting term is a max over the FULL joint (d,a1prime,a2prime) choice
% (never over a window), computed from full-column temptation matrices one a1-slab at a time,
% and subtracted from V after the max.
% divide-and-conquer in the first endo state
% lowmemory: =0 vectorize over e, =1 loop over e

N_d=prod(n_d);
N_a=prod(n_a);
N_e=prod(n_e);

V=zeros(N_a,N_e,N_j,'gpuArray');
Policy=zeros(N_a,N_e,N_j,'gpuArray'); %first dim indexes the optimal choice for d and aprime rest of dimensions a,z

%%
n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=n_a2;
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% n-Monotonicity
level1ii=round(linspace(1,n_a(1),vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

pi_e_J=shiftdim(pi_e_J,-1);

% precompute
a2ind=gpuArray(0:1:N_a2-1); % already includes -1
a2Bind=shiftdim(gpuArray(0:1:N_a2-1),-1); % already includes -1
if vfoptions.lowmemory==0
    eind=shiftdim(gpuArray(0:1:N_e-1),-1); % already includes -1
elseif vfoptions.lowmemory>=1
    special_n_e=ones(1,length(n_e),'gpuArray');
end

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);
TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames, N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1,0);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1,0);
        MostTempting1=max(reshape(TemptationMatrix_ii,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2,N_e]),[],1); % full joint (d,a1prime,a2prime) grid at the level-1 stations

        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii;

        % size(ReturnMatrix_ii) % (d, aprime, a,z)
        % [n_d,n_a,vfoptions.level1n,n_z]

        % First, we want a1prime conditional on (d,1,a2prime,a)
        [~,maxindex1]=max(entireRHS_ii,[],2);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2,N_e]),[],1);
        % Store
        curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem(a2ind',vfoptions.level1n,1);
        V(curraindex,:,N_j)=shiftdim(Vtempii-MostTempting1,1);
        Policy(curraindex,:,N_j)=shiftdim(maxindex2,1);

        % Attempt for improved version
        maxgap=squeeze(max(max(max(max(maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:),[],6),[],5),[],3),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem(a2ind',level1iidiff(ii),1);
            % Most-tempting term over the FULL joint (d,a1prime,a2prime) grid for these a (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1,0);
            MostTempting_ii=max(reshape(TemptationMatrix_full,[N_d*N_a1*N_a2,level1iidiff(ii)*N_a2,N_e]),[],1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_e
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                % aprime possibilities are n_d-by-maxgap(ii)+1-by-n_a2-by-1-by-n_a2-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, n_e, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2,0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, n_e, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,N_j), TemptationFnParamsCell,2,0);
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,:,N_j)=shiftdim(Vtempii-MostTempting_ii,1);
                % maxindex needs to be reworked:
                %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                dind=(rem(maxindex-1,N_d)+1);
                a1primeind=rem(ceil(maxindex/N_d)-1,maxgap(ii)+1)+1-1; % already includes -1
                a2primeind=ceil(maxindex/(N_d*(maxgap(ii)+1)))-1; % already includes -1
                maxindexfix=dind+N_d*a1primeind+N_d*N_a1*a2primeind; % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                allind=dind+N_d*a2primeind+N_d*N_a2*repelem(a2ind,1,level1iidiff(ii))+N_d*N_a2*N_a2*eind; % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_e
                Policy(curraindex,:,N_j)=shiftdim(maxindexfix+N_d*(loweredge(allind)-1),1);
            else
                loweredge=maxindex1(:,1,:,ii,:,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, n_e, d_gridvals, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2,0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, n_e, d_gridvals, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,N_j), TemptationFnParamsCell,2,0);
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,:,N_j)=shiftdim(Vtempii-MostTempting_ii,1);
                % maxindex needs to be reworked:
                %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                dind=(rem(maxindex-1,N_d)+1);
                a1primeind=0; %1-1; % already includes -1
                a2primeind=ceil(maxindex/N_d)-1; % already includes -1 % divide by (N_d*1)
                maxindexfix=dind+N_d*a1primeind+N_d*N_a1*a2primeind; % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                allind=dind+N_d*a2primeind+N_d*N_a2*repelem(a2ind,1,level1iidiff(ii))+N_d*N_a2*N_a2*eind; % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_e
                Policy(curraindex,:,N_j)=shiftdim(maxindexfix+N_d*(loweredge(allind)-1),1);
            end

        end

    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_vals=e_gridvals_J(e_c,:,N_j);
            % n-Monotonicity
            ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, special_n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, e_vals, ReturnFnParamsCell,1,0);
            TemptationMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, special_n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, e_vals, TemptationFnParamsCell,1,0);
            MostTempting1=max(reshape(TemptationMatrix_ii_e,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2]),[],1); % full joint (d,a1prime,a2prime) grid at the level-1 stations

            entireRHS_ii=ReturnMatrix_ii_e+TemptationMatrix_ii_e;

            % First, we want a1prime conditional on (d,1,a2prime,a)
            [~,maxindex1]=max(entireRHS_ii,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2]),[],1);
            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem(a2ind',vfoptions.level1n,1);
            V(curraindex,e_c,N_j)=shiftdim(Vtempii-MostTempting1,1);
            Policy(curraindex,e_c,N_j)=shiftdim(maxindex2,1);

            % Attempt for improved version
            maxgap=squeeze(max(max(max(maxindex1(:,1,:,2:end,:)-maxindex1(:,1,:,1:end-1,:),[],5),[],3),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem(a2ind',level1iidiff(ii),1);
                % Most-tempting term over the FULL joint (d,a1prime,a2prime) grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, special_n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, TemptationFnParamsCell,1,0);
                MostTempting_ii=max(reshape(TemptationMatrix_full,[N_d*N_a1*N_a2,level1iidiff(ii)*N_a2]),[],1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,:,ii,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    % aprime possibilities are n_d-by-maxgap(ii)+1-by-n_a2-by-1-by-n_a2
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, ReturnFnParamsCell,2,0);
                    TemptationMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, TemptationFnParamsCell,2,0);
                    entireRHS_ii=ReturnMatrix_ii_e+TemptationMatrix_ii_e;
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V(curraindex,e_c,N_j)=shiftdim(Vtempii-MostTempting_ii,1);
                    % maxindex needs to be reworked:
                    %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                    dind=(rem(maxindex-1,N_d)+1);
                    a1primeind=rem(ceil(maxindex/N_d)-1,maxgap(ii)+1)+1-1; % already includes -1
                    a2primeind=ceil(maxindex/(N_d*(maxgap(ii)+1)))-1; % already includes -1
                    maxindexfix=dind+N_d*a1primeind+N_d*N_a1*a2primeind; % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    allind=dind+N_d*a2primeind+N_d*N_a2*repelem(a2ind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                    Policy(curraindex,e_c,N_j)=shiftdim(maxindexfix+N_d*(loweredge(allind)-1),1);
                else
                    loweredge=maxindex1(:,1,:,ii,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, special_n_e, d_gridvals, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, ReturnFnParamsCell,2,0);
                    TemptationMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, special_n_e, d_gridvals, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, TemptationFnParamsCell,2,0);
                    entireRHS_ii=ReturnMatrix_ii_e+TemptationMatrix_ii_e;
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V(curraindex,e_c,N_j)=shiftdim(Vtempii-MostTempting_ii,1);
                    % maxindex needs to be reworked:
                    %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                    dind=(rem(maxindex-1,N_d)+1);
                    a1primeind=0; %1-1; % already includes -1
                    a2primeind=ceil(maxindex/N_d)-1; % already includes -1 % divide by (N_d*1)
                    maxindexfix=dind+N_d*a1primeind+N_d*N_a1*a2primeind; % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    allind=dind+N_d*a2primeind+N_d*N_a2*repelem(a2ind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                    Policy(curraindex,e_c,N_j)=shiftdim(maxindexfix+N_d*(loweredge(allind)-1),1);
                end

            end
        end
    end

else
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    EV=sum(reshape(vfoptions.V_Jplus1,[N_a,N_e]).*pi_e_J(1,:,N_j+1),2); % Using V_Jplus1

    DiscountedEV=DiscountFactorParamsVec*reshape(EV,[1,N_a1,N_a2,1,1]); % will autoexpand d in 1st-dim

    if vfoptions.lowmemory==0
        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1,0);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1,0);
        MostTempting1=max(reshape(TemptationMatrix_ii,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2,N_e]),[],1); % full joint (d,a1prime,a2prime) grid at the level-1 stations

        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV;

        % First, we want a1prime conditional on (d,1,a2prime,a,z,e)
        [~,maxindex1]=max(entireRHS_ii,[],2);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2,N_e]),[],1);
        % Store
        curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem(a2ind',vfoptions.level1n,1);
        V(curraindex,:,N_j)=shiftdim(Vtempii-MostTempting1,1);
        Policy(curraindex,:,N_j)=shiftdim(maxindex2,1);

        % Attempt for improved version
        maxgap=squeeze(max(max(max(max(maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:),[],6),[],5),[],3),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem(a2ind',level1iidiff(ii),1);
            % Most-tempting term over the FULL joint (d,a1prime,a2prime) grid for these a (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1,0);
            MostTempting_ii=max(reshape(TemptationMatrix_full,[N_d*N_a1*N_a2,level1iidiff(ii)*N_a2,N_e]),[],1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_e
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                % aprime possibilities are n_d-by-maxgap(ii)+1-by-n_a2-by-1-by-n_a2-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, n_e, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2,0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, n_e, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,N_j), TemptationFnParamsCell,2,0);
                aprime=repelem(a1primeindexes,1,1,1,level1iidiff(ii),1,1)+N_a1*a2Bind;
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV(reshape(aprime,[N_d*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2,N_e]));
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,:,N_j)=shiftdim(Vtempii-MostTempting_ii,1);
                % maxindex needs to be reworked:
                %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                dind=(rem(maxindex-1,N_d)+1);
                a1primeind=rem(ceil(maxindex/N_d)-1,maxgap(ii)+1)+1-1; % already includes -1
                a2primeind=ceil(maxindex/(N_d*(maxgap(ii)+1)))-1; % already includes -1
                maxindexfix=dind+N_d*a1primeind+N_d*N_a1*a2primeind; % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                allind=dind+N_d*a2primeind+N_d*N_a2*repelem(a2ind,1,level1iidiff(ii))+N_d*N_a2*N_a2*eind; % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_e
                Policy(curraindex,:,N_j)=shiftdim(maxindexfix+N_d*(loweredge(allind)-1),1);
            else
                loweredge=maxindex1(:,1,:,ii,:,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, n_e, d_gridvals, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2,0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, n_e, d_gridvals, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,N_j), TemptationFnParamsCell,2,0);
                aprime=repelem(loweredge,1,1,1,level1iidiff(ii),1,1)+N_a1*a2Bind;
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV(reshape(aprime,[N_d*1*N_a2,level1iidiff(ii)*N_a2,N_e]));
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,:,N_j)=shiftdim(Vtempii-MostTempting_ii,1);
                % maxindex needs to be reworked:
                %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                dind=(rem(maxindex-1,N_d)+1);
                a1primeind=0; %1-1; % already includes -1
                a2primeind=ceil(maxindex/N_d)-1; % already includes -1 % divide by (N_d*1)
                maxindexfix=dind+N_d*a1primeind+N_d*N_a1*a2primeind; % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                allind=dind+N_d*a2primeind+N_d*N_a2*repelem(a2ind,1,level1iidiff(ii))+N_d*N_a2*N_a2*eind; % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_e
                Policy(curraindex,:,N_j)=shiftdim(maxindexfix+N_d*(loweredge(allind)-1),1);
            end

        end

    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_vals=e_gridvals_J(e_c,:,N_j);
            % n-Monotonicity
            ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, special_n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, e_vals, ReturnFnParamsCell,1,0);
            TemptationMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, special_n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, e_vals, TemptationFnParamsCell,1,0);
            MostTempting1=max(reshape(TemptationMatrix_ii_e,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2]),[],1); % full joint (d,a1prime,a2prime) grid at the level-1 stations

            entireRHS_ii=ReturnMatrix_ii_e+TemptationMatrix_ii_e+DiscountedEV;

            % First, we want a1prime conditional on (d,1,a2prime,a,z,e)
            [~,maxindex1]=max(entireRHS_ii,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2]),[],1);
            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem(a2ind',vfoptions.level1n,1);
            V(curraindex,e_c,N_j)=shiftdim(Vtempii-MostTempting1,1);
            Policy(curraindex,e_c,N_j)=shiftdim(maxindex2,1);

            % Attempt for improved version
            maxgap=squeeze(max(max(max(maxindex1(:,1,:,2:end,:)-maxindex1(:,1,:,1:end-1,:),[],5),[],3),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem(a2ind',level1iidiff(ii),1);
                % Most-tempting term over the FULL joint (d,a1prime,a2prime) grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, special_n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, TemptationFnParamsCell,1,0);
                MostTempting_ii=max(reshape(TemptationMatrix_full,[N_d*N_a1*N_a2,level1iidiff(ii)*N_a2]),[],1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,:,ii,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    % aprime possibilities are n_d-by-maxgap(ii)+1-by-n_a2-by-1-by-n_a2
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, ReturnFnParamsCell,2,0);
                    TemptationMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, TemptationFnParamsCell,2,0);
                    aprime=repelem(a1primeindexes,1,1,1,level1iidiff(ii),1,1)+N_a1*a2Bind;
                    entireRHS_ii=ReturnMatrix_ii_e+TemptationMatrix_ii_e+DiscountedEV(reshape(aprime,[N_d*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2]));
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V(curraindex,e_c,N_j)=shiftdim(Vtempii-MostTempting_ii,1);
                    % maxindex needs to be reworked:
                    %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                    dind=(rem(maxindex-1,N_d)+1);
                    a1primeind=rem(ceil(maxindex/N_d)-1,maxgap(ii)+1)+1-1; % already includes -1
                    a2primeind=ceil(maxindex/(N_d*(maxgap(ii)+1)))-1; % already includes -1
                    maxindexfix=dind+N_d*a1primeind+N_d*N_a1*a2primeind; % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    allind=dind+N_d*a2primeind+N_d*N_a2*repelem(a2ind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                    Policy(curraindex,e_c,N_j)=shiftdim(maxindexfix+N_d*(loweredge(allind)-1),1);
                else
                    loweredge=maxindex1(:,1,:,ii,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, special_n_e, d_gridvals, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, ReturnFnParamsCell,2,0);
                    TemptationMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, special_n_e, d_gridvals, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, TemptationFnParamsCell,2,0);
                    aprime=repelem(loweredge,1,1,1,level1iidiff(ii),1,1)+N_a1*a2Bind;
                    entireRHS_ii=ReturnMatrix_ii_e+TemptationMatrix_ii_e+DiscountedEV(reshape(aprime,[N_d*1*N_a2,level1iidiff(ii)*N_a2]));
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V(curraindex,e_c,N_j)=shiftdim(Vtempii-MostTempting_ii,1);
                    % maxindex needs to be reworked:
                    %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                    dind=(rem(maxindex-1,N_d)+1);
                    a1primeind=0; %1-1; % already includes -1
                    a2primeind=ceil(maxindex/N_d)-1; % already includes -1 % divide by (N_d*1)
                    maxindexfix=dind+N_d*a1primeind+N_d*N_a1*a2primeind; % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    allind=dind+N_d*a2primeind+N_d*N_a2*repelem(a2ind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                    Policy(curraindex,e_c,N_j)=shiftdim(maxindexfix+N_d*(loweredge(allind)-1),1);
                end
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
    TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    EV=sum(V(:,:,jj+1).*pi_e_J(1,:,jj+1),2);
    DiscountedEV=DiscountFactorParamsVec*reshape(EV,[1,N_a1,N_a2,1,1]); % will autoexpand d in 1st-dim

    if vfoptions.lowmemory==0
        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, e_gridvals_J(:,:,jj), ReturnFnParamsCell,1,0);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, e_gridvals_J(:,:,jj), TemptationFnParamsCell,1,0);
        MostTempting1=max(reshape(TemptationMatrix_ii,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2,N_e]),[],1); % full joint (d,a1prime,a2prime) grid at the level-1 stations

        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV;

        % First, we want a1prime conditional on (d,1,a2prime,a,z)
        [~,maxindex1]=max(entireRHS_ii,[],2);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2,N_e]),[],1);
        % Store
        curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem(a2ind',vfoptions.level1n,1);
        V(curraindex,:,jj)=shiftdim(Vtempii-MostTempting1,1);
        Policy(curraindex,:,jj)=shiftdim(maxindex2,1);

        % Attempt for improved version
        maxgap=squeeze(max(max(max(max(maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:),[],6),[],5),[],3),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem(a2ind',level1iidiff(ii),1);
            % Most-tempting term over the FULL joint (d,a1prime,a2prime) grid for these a (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,jj), TemptationFnParamsCell,1,0);
            MostTempting_ii=max(reshape(TemptationMatrix_full,[N_d*N_a1*N_a2,level1iidiff(ii)*N_a2,N_e]),[],1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                % aprime possibilities are n_d-by-maxgap(ii)+1-by-n_a2-by-1-by-n_a2-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, n_e, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,jj), ReturnFnParamsCell,2,0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, n_e, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,jj), TemptationFnParamsCell,2,0);
                aprime=repelem(a1primeindexes,1,1,1,level1iidiff(ii),1,1)+N_a1*a2Bind;
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV(reshape(aprime,[N_d*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2,N_e]));
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,:,jj)=shiftdim(Vtempii-MostTempting_ii,1);
                % maxindex needs to be reworked:
                %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                dind=(rem(maxindex-1,N_d)+1);
                a1primeind=rem(ceil(maxindex/N_d)-1,maxgap(ii)+1)+1-1; % already includes -1
                a2primeind=ceil(maxindex/(N_d*(maxgap(ii)+1)))-1; % already includes -1
                maxindexfix=dind+N_d*a1primeind+N_d*N_a1*a2primeind; % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                allind=dind+N_d*a2primeind+N_d*N_a2*repelem(a2ind,1,level1iidiff(ii))+N_d*N_a2*N_a2*eind; % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_e
                Policy(curraindex,:,jj)=shiftdim(maxindexfix+N_d*(loweredge(allind)-1),1);
            else
                loweredge=maxindex1(:,1,:,ii,:,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, n_e, d_gridvals, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,jj), ReturnFnParamsCell,2,0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, n_e, d_gridvals, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_gridvals_J(:,:,jj), TemptationFnParamsCell,2,0);
                aprime=repelem(loweredge,1,1,1,level1iidiff(ii),1,1)+N_a1*a2Bind;
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV(reshape(aprime,[N_d*1*N_a2,level1iidiff(ii)*N_a2,N_e]));
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,:,jj)=shiftdim(Vtempii-MostTempting_ii,1);
                % maxindex needs to be reworked:
                %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                dind=(rem(maxindex-1,N_d)+1);
                a1primeind=0; %1-1; % already includes -1
                a2primeind=ceil(maxindex/N_d)-1; % already includes -1 % divide by (N_d*1)
                maxindexfix=dind+N_d*a1primeind+N_d*N_a1*a2primeind; % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                allind=dind+N_d*a2primeind+N_d*N_a2*repelem(a2ind,1,level1iidiff(ii))+N_d*N_a2*N_a2*eind; % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_e
                Policy(curraindex,:,jj)=shiftdim(maxindexfix+N_d*(loweredge(allind)-1),1);
            end
        end

    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_vals=e_gridvals_J(e_c,:,jj);
            % n-Monotonicity
            ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, special_n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, e_vals, ReturnFnParamsCell,1,0);
            TemptationMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, special_n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, e_vals, TemptationFnParamsCell,1,0);
            MostTempting1=max(reshape(TemptationMatrix_ii_e,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2]),[],1); % full joint (d,a1prime,a2prime) grid at the level-1 stations

            entireRHS_ii=ReturnMatrix_ii_e+TemptationMatrix_ii_e+DiscountedEV;

            % First, we want a1prime conditional on (d,1,a2prime,a,z)
            [~,maxindex1]=max(entireRHS_ii,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2]),[],1);
            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem(a2ind',vfoptions.level1n,1);
            V(curraindex,e_c,jj)=shiftdim(Vtempii-MostTempting1,1);
            Policy(curraindex,e_c,jj)=shiftdim(maxindex2,1);

            % Attempt for improved version
            maxgap=squeeze(max(max(max(maxindex1(:,1,:,2:end,:)-maxindex1(:,1,:,1:end-1,:),[],5),[],3),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem(a2ind',level1iidiff(ii),1);
                % Most-tempting term over the FULL joint (d,a1prime,a2prime) grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, special_n_e, d_gridvals, a1_grid, a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, TemptationFnParamsCell,1,0);
                MostTempting_ii=max(reshape(TemptationMatrix_full,[N_d*N_a1*N_a2,level1iidiff(ii)*N_a2]),[],1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,:,ii,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    % aprime possibilities are n_d-by-maxgap(ii)+1-by-n_a2-by-1-by-n_a2
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, ReturnFnParamsCell,2,0);
                    TemptationMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, TemptationFnParamsCell,2,0);
                    aprime=repelem(a1primeindexes,1,1,1,level1iidiff(ii),1,1)+N_a1*a2Bind;
                    entireRHS_ii=ReturnMatrix_ii_e+TemptationMatrix_ii_e+DiscountedEV(reshape(aprime,[N_d*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2]));
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V(curraindex,e_c,jj)=shiftdim(Vtempii-MostTempting_ii,1);
                    % maxindex needs to be reworked:
                    %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                    dind=(rem(maxindex-1,N_d)+1);
                    a1primeind=rem(ceil(maxindex/N_d)-1,maxgap(ii)+1)+1-1; % already includes -1
                    a2primeind=ceil(maxindex/(N_d*(maxgap(ii)+1)))-1; % already includes -1
                    maxindexfix=dind+N_d*a1primeind+N_d*N_a1*a2primeind; % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    allind=dind+N_d*a2primeind+N_d*N_a2*repelem(a2ind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                    Policy(curraindex,e_c,jj)=shiftdim(maxindexfix+N_d*(loweredge(allind)-1),1);
                else
                    loweredge=maxindex1(:,1,:,ii,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, n_d, special_n_e, d_gridvals, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, ReturnFnParamsCell,2,0);
                    TemptationMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, n_d, special_n_e, d_gridvals, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, e_vals, TemptationFnParamsCell,2,0);
                    aprime=repelem(loweredge,1,1,1,level1iidiff(ii),1,1)+N_a1*a2Bind;
                    entireRHS_ii=ReturnMatrix_ii_e+TemptationMatrix_ii_e+DiscountedEV(reshape(aprime,[N_d*1*N_a2,level1iidiff(ii)*N_a2]));
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V(curraindex,e_c,jj)=shiftdim(Vtempii-MostTempting_ii,1);
                    % maxindex needs to be reworked:
                    %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                    dind=(rem(maxindex-1,N_d)+1);
                    a1primeind=0; %1-1; % already includes -1
                    a2primeind=ceil(maxindex/N_d)-1; % already includes -1 % divide by (N_d*1)
                    maxindexfix=dind+N_d*a1primeind+N_d*N_a1*a2primeind; % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    allind=dind+N_d*a2primeind+N_d*N_a2*repelem(a2ind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                    Policy(curraindex,e_c,jj)=shiftdim(maxindexfix+N_d*(loweredge(allind)-1),1);
                end
            end
        end
    end

end


%%
Policy=shiftdim(Policy,-1);

end
