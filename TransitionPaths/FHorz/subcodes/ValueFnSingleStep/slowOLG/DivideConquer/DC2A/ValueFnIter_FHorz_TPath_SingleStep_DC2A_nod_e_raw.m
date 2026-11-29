function [V, Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_DC2A_nod_e_raw(V,n_a,n_z,n_e,N_j, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% The V input is next period value fn (across all ages), the V output is this period.
% divide-and-conquer in the first endo state
% lowmemory: =0 vectorize, =1 loop over e, =2 loop over e and z

N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(n_e);

Policy=zeros(N_a,N_z,N_e,N_j,'gpuArray'); % joint (a1prime,a2prime) index at each (a,z,e,j) cell
% THE THIRD OUTPUT is for vfoptions.localsearch, on a SEED sweep (vfoptions.localsearchseed, set by
% Step1): the a1prime argmax FOR EACH a2prime, [N_a2,N_a,N_z,N_e,N_j], as LocalSearch/..._LSseed2A_nod_e_raw
% returns it. At the level-1 a1 points that is maxindex1. Between them it is an EXTRA per-a2prime max over
% the level-2 RHS (fold is (a1prime,a2prime), so reshape to [maxgap+1,N_a2,...]); when maxgap==0 it is
% loweredge. As in ../ValueFnIter_FHorz_TPath_SingleStep_DC1_raw, the max that sets V/Policy is NOT changed.
% Only built when asked for.
if nargout>2
    aprimeReferencePolicyNew=zeros(n_a(2),N_a,N_z,N_e,N_j,'gpuArray');
end

Vnext=sum(V.*shiftdim(pi_e_J,-2),3); % Take expectations over e: Vnext(...,jj+1) is read for current age jj, so weight V at age jj+1 by pi_e_J(:,jj+1), the distribution of the e realized in period jj+1; first column is never read

%%
n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=n_a2;
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% n-Monotonicity
level1ii=round(linspace(1,N_a1,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

% precompute
a2ind=gpuArray(0:1:N_a2-1); % already includes -1
if vfoptions.lowmemory==0
    zind=shiftdim(gpuArray(0:1:N_z-1),-1); % already includes -1
    eind=shiftdim(gpuArray(0:1:N_e-1),-2); % already includes -1
    zBind=shiftdim(gpuArray(0:1:N_z-1),-3); % already includes -1
elseif vfoptions.lowmemory==1
    zind=shiftdim(gpuArray(0:1:N_z-1),-1); % already includes -1
    zBind=shiftdim(gpuArray(0:1:N_z-1),-3); % already includes -1
    special_n_e=ones(1,length(n_e),'gpuArray');
elseif vfoptions.lowmemory==2
    special_n_z=ones(1,length(n_z),'gpuArray');
    special_n_e=ones(1,length(n_e),'gpuArray');
elseif vfoptions.lowmemory>=3
    error('vfoptions.lowmemory>=3 not supported for ValueFnIter_FHorz_TPath_SingleStep_DC2A_nod_e_raw')
end

%% j=N_j: terminal age has no continuation in TPath
% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, N_j);

if vfoptions.lowmemory==0
    % n-Monotonicity
    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, n_z, n_e, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1);

    %Calc the max and it's index
    [~,maxindex1]=max(ReturnMatrix_ii,[],1);

    % Now, get and store the full (d,aprime)
    [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii,[N_a1*N_a2,vfoptions.level1n*N_a2,N_z,N_e]),[],1);
    % Store
    curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem(a2ind',vfoptions.level1n,1);
    V(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
    Policy(curraindex,:,:,N_j)=shiftdim(maxindex2,1);
    if nargout>2
        aprimeReferencePolicyNew(:,curraindex,:,:,N_j)=reshape(maxindex1,[N_a2,vfoptions.level1n*N_a2,N_z,N_e]); % seed reference, see top
    end

    % Attempt for improved version
    maxgap=squeeze(max(max(max(max(maxindex1(1,:,2:end,:,:,:)-maxindex1(1,:,1:end-1,:,:,:),[],6),[],5),[],4),[],2));
    for ii=1:(vfoptions.level1n-1)
        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem(a2ind',level1iidiff(ii),1);
        if maxgap(ii)>0
            loweredge=min(maxindex1(1,:,ii,:,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
            % loweredge is 1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
            aprimeindexes=loweredge+(0:1:maxgap(ii))';
            % aprime possibilities are (maxgap(ii)+1)-n_a2-by-1-by-n_a2-by-n_z-by-n_e
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, n_z, n_e, a1_grid(aprimeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
            [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
            V(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
            % maxindex needs to be reworked:
            %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
            a1primeind=rem(maxindex-1,maxgap(ii)+1)+1;
            a2primeind=ceil(maxindex/(maxgap(ii)+1));
            maxindexfix=a1primeind+N_a1*(a2primeind-1); % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
            %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
            allind=a2primeind+N_a2*repelem(a2ind,1,level1iidiff(ii))+N_a2*N_a2*zind+N_a2*N_a2*N_z*eind; % loweredge is 1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
            Policy(curraindex,:,:,N_j)=shiftdim(maxindexfix+loweredge(allind)-1,1);
            if nargout>2
                [~,aprimeoffset]=max(reshape(ReturnMatrix_ii,[maxgap(ii)+1,N_a2,level1iidiff(ii),N_a2,N_z,N_e]),[],1); % per-a2prime max, see top
                aprimeReferencePolicyNew(:,curraindex,:,:,N_j)=reshape(loweredge+aprimeoffset-1,[N_a2,level1iidiff(ii)*N_a2,N_z,N_e]);
            end
        else
            loweredge=maxindex1(1,:,ii,:,:,:);
            % Just use aprime(ii) for everything
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, n_z, n_e, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
            [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
            V(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
            % maxindex needs to be reworked:
            %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
            a1primeind=1;
            a2primeind=maxindex;
            maxindexfix=a1primeind+N_a1*(a2primeind-1); % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
            %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
            allind=a2primeind+N_a2*repelem(a2ind,1,level1iidiff(ii))+N_a2*N_a2*zind+N_a2*N_a2*N_z*eind; % loweredge is 1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
            Policy(curraindex,:,:,N_j)=shiftdim(maxindexfix+loweredge(allind)-1,1);
            if nargout>2
                aprimeReferencePolicyNew(:,curraindex,:,:,N_j)=reshape(repmat(loweredge,1,1,level1iidiff(ii),1,1,1),[N_a2,level1iidiff(ii)*N_a2,N_z,N_e]); % one a1prime per a2prime, see top
            end
        end
    end

elseif vfoptions.lowmemory==1
    for e_c=1:N_e
        e_vals=e_gridvals_J(e_c,:,N_j);
        % n-Monotonicity
        ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, n_z, special_n_e, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_gridvals_J(:,:,N_j), e_vals, ReturnFnParamsCell,1);

        %Calc the max and it's index
        [~,maxindex1]=max(ReturnMatrix_ii_e,[],1);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii_e,[N_a1*N_a2,vfoptions.level1n*N_a2,N_z]),[],1);
        % Store
        curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem(a2ind',vfoptions.level1n,1);
        V(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
        Policy(curraindex,:,e_c,N_j)=shiftdim(maxindex2,1);
        if nargout>2
            aprimeReferencePolicyNew(:,curraindex,:,e_c,N_j)=reshape(maxindex1,[N_a2,vfoptions.level1n*N_a2,N_z]); % seed reference, see top
        end

        % Attempt for improved version
        maxgap=squeeze(max(max(max(maxindex1(1,:,2:end,:,:)-maxindex1(1,:,1:end-1,:,:),[],5),[],4),[],2));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem(a2ind',level1iidiff(ii),1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(1,:,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is 1-by-n_a2-by-1-by-n_a2-by-n_z
                aprimeindexes=loweredge+(0:1:maxgap(ii))';
                % aprime possibilities are (maxgap(ii)+1)-n_a2-by-1-by-n_a2-by-n_z
                ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, n_z, special_n_e, a1_grid(aprimeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, z_gridvals_J(:,:,N_j), e_vals, ReturnFnParamsCell,2);
                [Vtempii,maxindex]=max(ReturnMatrix_ii_e,[],1);
                V(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                % maxindex needs to be reworked:
                %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                a1primeind=rem(maxindex-1,maxgap(ii)+1)+1;
                a2primeind=ceil(maxindex/(maxgap(ii)+1));
                maxindexfix=a1primeind+N_a1*(a2primeind-1); % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                allind=a2primeind+N_a2*repelem(a2ind,1,level1iidiff(ii))+N_a2*N_a2*zind; % loweredge is 1-by-n_a2-by-1-by-n_a2-by-n_z
                Policy(curraindex,:,e_c,N_j)=shiftdim(maxindexfix+loweredge(allind)-1,1);
                if nargout>2
                    [~,aprimeoffset]=max(reshape(ReturnMatrix_ii_e,[maxgap(ii)+1,N_a2,level1iidiff(ii),N_a2,N_z]),[],1); % per-a2prime max, see top
                    aprimeReferencePolicyNew(:,curraindex,:,e_c,N_j)=reshape(loweredge+aprimeoffset-1,[N_a2,level1iidiff(ii)*N_a2,N_z]);
                end
            else
                loweredge=maxindex1(1,:,ii,:,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, n_z, special_n_e, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, z_gridvals_J(:,:,N_j), e_vals, ReturnFnParamsCell,2);
                [Vtempii,maxindex]=max(ReturnMatrix_ii_e,[],1);
                V(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                % maxindex needs to be reworked:
                %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                a1primeind=1;
                a2primeind=maxindex;
                maxindexfix=a1primeind+N_a1*(a2primeind-1); % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                allind=a2primeind+N_a2*repelem(a2ind,1,level1iidiff(ii))+N_a2*N_a2*zind; % loweredge is 1-by-n_a2-by-1-by-n_a2-by-n_z
                Policy(curraindex,:,e_c,N_j)=shiftdim(maxindexfix+loweredge(allind)-1,1);
                if nargout>2
                    aprimeReferencePolicyNew(:,curraindex,:,e_c,N_j)=reshape(repmat(loweredge,1,1,level1iidiff(ii),1,1),[N_a2,level1iidiff(ii)*N_a2,N_z]); % one a1prime per a2prime, see top
                end
            end
        end
    end

elseif vfoptions.lowmemory==2
    for z_c=1:N_z
        z_vals=z_gridvals_J(z_c,:,N_j);
        for e_c=1:N_e
            e_vals=e_gridvals_J(e_c,:,N_j);
            % n-Monotonicity
            ReturnMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, special_n_z, special_n_e, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_vals, e_vals, ReturnFnParamsCell,1);

            %Calc the max and it's index
            [~,maxindex1]=max(ReturnMatrix_ii_ze,[],1);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii_ze,[N_a1*N_a2,vfoptions.level1n*N_a2]),[],1);
            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem(a2ind',vfoptions.level1n,1);
            V(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
            Policy(curraindex,z_c,e_c,N_j)=shiftdim(maxindex2,1);
            if nargout>2
                aprimeReferencePolicyNew(:,curraindex,z_c,e_c,N_j)=reshape(maxindex1,[N_a2,vfoptions.level1n*N_a2]); % seed reference, see top
            end

            % Attempt for improved version
            maxgap=squeeze(max(max(maxindex1(1,:,2:end,:)-maxindex1(1,:,1:end-1,:),[],4),[],2));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem(a2ind',level1iidiff(ii),1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,:,ii,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-n_a2-by-1-by-n_a2
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are (maxgap(ii)+1)-n_a2-by-1-by-n_a2
                    ReturnMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, special_n_z, special_n_e, a1_grid(aprimeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, z_vals, e_vals, ReturnFnParamsCell,2);
                    [Vtempii,maxindex]=max(ReturnMatrix_ii_ze,[],1);
                    V(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                    % maxindex needs to be reworked:
                    %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                    a1primeind=rem(maxindex-1,maxgap(ii)+1)+1;
                    a2primeind=ceil(maxindex/(maxgap(ii)+1));
                    maxindexfix=a1primeind+N_a1*(a2primeind-1); % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    allind=a2primeind+N_a2*repelem(a2ind,1,level1iidiff(ii)); % loweredge is 1-by-n_a2-by-1-by-n_a2
                    Policy(curraindex,z_c,e_c,N_j)=shiftdim(maxindexfix+loweredge(allind)-1,1);
                    if nargout>2
                        [~,aprimeoffset]=max(reshape(ReturnMatrix_ii_ze,[maxgap(ii)+1,N_a2,level1iidiff(ii),N_a2]),[],1); % per-a2prime max, see top
                        aprimeReferencePolicyNew(:,curraindex,z_c,e_c,N_j)=reshape(loweredge+aprimeoffset-1,[N_a2,level1iidiff(ii)*N_a2]);
                    end
                else
                    loweredge=maxindex1(1,:,ii,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, special_n_z, special_n_e, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, z_vals, e_vals, ReturnFnParamsCell,2);
                    [Vtempii,maxindex]=max(ReturnMatrix_ii_ze,[],1);
                    V(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                    % maxindex needs to be reworked:
                    %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                    a1primeind=1;
                    a2primeind=maxindex;
                    maxindexfix=a1primeind+N_a1*(a2primeind-1); % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    allind=a2primeind+N_a2*repelem(a2ind,1,level1iidiff(ii)); % loweredge is 1-by-n_a2-by-1-by-n_a2
                    Policy(curraindex,z_c,e_c,N_j)=shiftdim(maxindexfix+loweredge(allind)-1,1);
                    if nargout>2
                        aprimeReferencePolicyNew(:,curraindex,z_c,e_c,N_j)=reshape(repmat(loweredge,1,1,level1iidiff(ii),1),[N_a2,level1iidiff(ii)*N_a2]); % one a1prime per a2prime, see top
                    end
                end
            end
        end
    end
end


%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    EV=Vnext(:,:,1,jj+1); % e-expectation pre-computed
    EVinf=(EV==-Inf);
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=EV*pi_z_J(:,:,jj)';
    EV(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
    EV=reshape(EV,[N_a,1,N_z]); % sum over z', leaving a singular second dimension
    DiscountedEV=DiscountFactorParamsVec*reshape(EV,[N_a1,N_a2,1,1,N_z]);  % autoexpand (a,z)

    if vfoptions.lowmemory==0
        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, n_z, n_e, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,1);

        entireRHS_ii=ReturnMatrix_ii+DiscountedEV;

        %Calc the max and it's index
        [~,maxindex1]=max(entireRHS_ii,[],1);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_a1*N_a2,vfoptions.level1n*N_a2,N_z,N_e]),[],1);
        % Store
        curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem(a2ind',vfoptions.level1n,1);
        V(curraindex,:,:,jj)=shiftdim(Vtempii,1);
        Policy(curraindex,:,:,jj)=shiftdim(maxindex2,1);
        if nargout>2
            aprimeReferencePolicyNew(:,curraindex,:,:,jj)=reshape(maxindex1,[N_a2,vfoptions.level1n*N_a2,N_z,N_e]); % seed reference, see top
        end

        % Attempt for improved version
        maxgap=squeeze(max(max(max(max(maxindex1(1,:,2:end,:,:,:)-maxindex1(1,:,1:end-1,:,:,:),[],6),[],5),[],4),[],2));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem(a2ind',level1iidiff(ii),1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(1,:,ii,:,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is 1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                aprimeindexes=loweredge+(0:1:maxgap(ii))';
                % aprime possibilities are (maxgap(ii)+1)-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, n_z, n_e, a1_grid(aprimeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,2);
                aprimez=repelem(aprimeindexes,1,1,level1iidiff(ii),1,1)+N_a1*a2ind+N_a*zBind;
                entireRHS_ii=ReturnMatrix_ii+DiscountedEV(reshape(aprimez,[(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2,N_z,N_e]));
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,:,:,jj)=shiftdim(Vtempii,1);
                % maxindex needs to be reworked:
                %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                a1primeind=rem(maxindex-1,maxgap(ii)+1)+1;
                a2primeind=ceil(maxindex/(maxgap(ii)+1));
                maxindexfix=a1primeind+N_a1*(a2primeind-1); % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                allind=a2primeind+N_a2*repelem(a2ind,1,level1iidiff(ii))+N_a2*N_a2*zind+N_a2*N_a2*N_z*eind; % loweredge is 1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                Policy(curraindex,:,:,jj)=shiftdim(maxindexfix+loweredge(allind)-1,1);
                if nargout>2
                    [~,aprimeoffset]=max(reshape(entireRHS_ii,[maxgap(ii)+1,N_a2,level1iidiff(ii),N_a2,N_z,N_e]),[],1); % per-a2prime max, see top
                    aprimeReferencePolicyNew(:,curraindex,:,:,jj)=reshape(loweredge+aprimeoffset-1,[N_a2,level1iidiff(ii)*N_a2,N_z,N_e]);
                end
            else
                loweredge=maxindex1(1,:,ii,:,:,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, n_z, n_e, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,2);
                aprimez=repelem(loweredge,1,1,level1iidiff(ii),1,1)+N_a1*a2ind+N_a*zBind;
                entireRHS_ii=ReturnMatrix_ii+DiscountedEV(reshape(aprimez,[1*N_a2,level1iidiff(ii)*N_a2,N_z,N_e]));
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,:,:,jj)=shiftdim(Vtempii,1);
                % maxindex needs to be reworked:
                %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                a1primeind=1;
                a2primeind=maxindex;
                maxindexfix=a1primeind+N_a1*(a2primeind-1); % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                allind=a2primeind+N_a2*repelem(a2ind,1,level1iidiff(ii))+N_a2*N_a2*zind+N_a2*N_a2*N_z*eind; % loweredge is 1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                Policy(curraindex,:,:,jj)=shiftdim(maxindexfix+loweredge(allind)-1,1);
                if nargout>2
                    aprimeReferencePolicyNew(:,curraindex,:,:,jj)=reshape(repmat(loweredge,1,1,level1iidiff(ii),1,1,1),[N_a2,level1iidiff(ii)*N_a2,N_z,N_e]); % one a1prime per a2prime, see top
                end
            end
        end

    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_vals=e_gridvals_J(e_c,:,jj);
            % n-Monotonicity
            ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, n_z, special_n_e, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_gridvals_J(:,:,jj), e_vals, ReturnFnParamsCell,1);

            entireRHS_ii=ReturnMatrix_ii_e+DiscountedEV;

            %Calc the max and it's index
            [~,maxindex1]=max(entireRHS_ii,[],1);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_a1*N_a2,vfoptions.level1n*N_a2,N_z]),[],1);
            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem(a2ind',vfoptions.level1n,1);
            V(curraindex,:,e_c,jj)=shiftdim(Vtempii,1);
            Policy(curraindex,:,e_c,jj)=shiftdim(maxindex2,1);
            if nargout>2
                aprimeReferencePolicyNew(:,curraindex,:,e_c,jj)=reshape(maxindex1,[N_a2,vfoptions.level1n*N_a2,N_z]); % seed reference, see top
            end

            % Attempt for improved version
            maxgap=squeeze(max(max(max(maxindex1(1,:,2:end,:,:)-maxindex1(1,:,1:end-1,:,:),[],5),[],4),[],2));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem(a2ind',level1iidiff(ii),1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,:,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-n_a2-by-1-by-n_a2-by-n_z
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are (maxgap(ii)+1)-n_a2-by-1-by-n_a2-by-n_z
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, n_z, special_n_e, a1_grid(aprimeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, z_gridvals_J(:,:,jj), e_vals, ReturnFnParamsCell,2);
                    aprimez=repelem(aprimeindexes,1,1,level1iidiff(ii),1,1)+N_a1*a2ind+N_a*zBind;
                    entireRHS_ii=ReturnMatrix_ii_e+DiscountedEV(reshape(aprimez,[(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2,N_z]));
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V(curraindex,:,e_c,jj)=shiftdim(Vtempii,1);
                    % maxindex needs to be reworked:
                    %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                    a1primeind=rem(maxindex-1,maxgap(ii)+1)+1;
                    a2primeind=ceil(maxindex/(maxgap(ii)+1));
                    maxindexfix=a1primeind+N_a1*(a2primeind-1); % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    allind=a2primeind+N_a2*repelem(a2ind,1,level1iidiff(ii))+N_a2*N_a2*zind; % loweredge is 1-by-n_a2-by-1-by-n_a2-by-n_z
                    Policy(curraindex,:,e_c,jj)=shiftdim(maxindexfix+loweredge(allind)-1,1);
                    if nargout>2
                        [~,aprimeoffset]=max(reshape(entireRHS_ii,[maxgap(ii)+1,N_a2,level1iidiff(ii),N_a2,N_z]),[],1); % per-a2prime max, see top
                        aprimeReferencePolicyNew(:,curraindex,:,e_c,jj)=reshape(loweredge+aprimeoffset-1,[N_a2,level1iidiff(ii)*N_a2,N_z]);
                    end
                else
                    loweredge=maxindex1(1,:,ii,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, n_z, special_n_e, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, z_gridvals_J(:,:,jj), e_vals, ReturnFnParamsCell,2);
                    aprimez=repelem(loweredge,1,1,level1iidiff(ii),1,1)+N_a1*a2ind+N_a*zBind;
                    entireRHS_ii=ReturnMatrix_ii_e+DiscountedEV(reshape(aprimez,[1*N_a2,level1iidiff(ii)*N_a2,N_z]));
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V(curraindex,:,e_c,jj)=shiftdim(Vtempii,1);
                    % maxindex needs to be reworked:
                    %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                    a1primeind=1;
                    a2primeind=maxindex;
                    maxindexfix=a1primeind+N_a1*(a2primeind-1); % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    allind=a2primeind+N_a2*repelem(a2ind,1,level1iidiff(ii))+N_a2*N_a2*zind; % loweredge is 1-by-n_a2-by-1-by-n_a2-by-n_z
                    Policy(curraindex,:,e_c,jj)=shiftdim(maxindexfix+loweredge(allind)-1,1);
                    if nargout>2
                        aprimeReferencePolicyNew(:,curraindex,:,e_c,jj)=reshape(repmat(loweredge,1,1,level1iidiff(ii),1,1),[N_a2,level1iidiff(ii)*N_a2,N_z]); % one a1prime per a2prime, see top
                    end
                end
            end
        end

    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            z_vals=z_gridvals_J(z_c,:,jj);
            DiscountedEV_z=DiscountedEV(:,:,:,:,z_c);
            for e_c=1:N_e
                e_vals=e_gridvals_J(e_c,:,jj);
                % n-Monotonicity
                ReturnMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, special_n_z, special_n_e, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_vals, e_vals, ReturnFnParamsCell,1);

                entireRHS_ii=ReturnMatrix_ii_ze+DiscountedEV_z;

                %Calc the max and it's index
                [~,maxindex1]=max(entireRHS_ii,[],1);

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_a1*N_a2,vfoptions.level1n*N_a2]),[],1);
                % Store
                curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem(a2ind',vfoptions.level1n,1);
                V(curraindex,z_c,e_c,jj)=shiftdim(Vtempii,1);
                Policy(curraindex,z_c,e_c,jj)=shiftdim(maxindex2,1);
                if nargout>2
                    aprimeReferencePolicyNew(:,curraindex,z_c,e_c,jj)=reshape(maxindex1,[N_a2,vfoptions.level1n*N_a2]); % seed reference, see top
                end

                % Attempt for improved version
                maxgap=squeeze(max(max(maxindex1(1,:,2:end,:)-maxindex1(1,:,1:end-1,:),[],4),[],2));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem(a2ind',level1iidiff(ii),1);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,:,ii,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is 1-by-n_a2-by-1-by-n_a2
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        % aprime possibilities are (maxgap(ii)+1)-n_a2-by-1-by-n_a2
                        ReturnMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, special_n_z, special_n_e, a1_grid(aprimeindexes), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, z_vals, e_vals, ReturnFnParamsCell,2);
                        aprime=repelem(aprimeindexes,1,1,level1iidiff(ii),1,1)+N_a1*a2ind;
                        entireRHS_ii=ReturnMatrix_ii_ze+DiscountedEV_z(reshape(aprime,[(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2]));
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        V(curraindex,z_c,e_c,jj)=shiftdim(Vtempii,1);
                        % maxindex needs to be reworked:
                        %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                        a1primeind=rem(maxindex-1,maxgap(ii)+1)+1;
                        a2primeind=ceil(maxindex/(maxgap(ii)+1));
                        maxindexfix=a1primeind+N_a1*(a2primeind-1); % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        allind=a2primeind+N_a2*repelem(a2ind,1,level1iidiff(ii)); % loweredge is 1-by-n_a2-by-1-by-n_a2
                        Policy(curraindex,z_c,e_c,jj)=shiftdim(maxindexfix+loweredge(allind)-1,1);
                        if nargout>2
                            [~,aprimeoffset]=max(reshape(entireRHS_ii,[maxgap(ii)+1,N_a2,level1iidiff(ii),N_a2]),[],1); % per-a2prime max, see top
                            aprimeReferencePolicyNew(:,curraindex,z_c,e_c,jj)=reshape(loweredge+aprimeoffset-1,[N_a2,level1iidiff(ii)*N_a2]);
                        end
                    else
                        loweredge=maxindex1(1,:,ii,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn, special_n_z, special_n_e, a1_grid(loweredge), a2_grid, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, z_vals, e_vals, ReturnFnParamsCell,2);
                        aprime=repelem(loweredge,1,1,level1iidiff(ii),1,1)+N_a1*a2ind;
                        entireRHS_ii=ReturnMatrix_ii_ze+DiscountedEV_z(reshape(aprime,[1*N_a2,level1iidiff(ii)*N_a2]));
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        V(curraindex,z_c,e_c,jj)=shiftdim(Vtempii,1);
                        % maxindex needs to be reworked:
                        %  the a2prime is only an 'after maxgap(ii)+1, but needs to be after N_a1'
                        a1primeind=1;
                        a2primeind=maxindex;
                        maxindexfix=a1primeind+N_a1*(a2primeind-1); % put maxindex back together, using N_a1 to determine a2prime, rather than using (maxgap(ii)+1) which is what it originally was in maxindex
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        allind=a2primeind+N_a2*repelem(a2ind,1,level1iidiff(ii)); % loweredge is 1-by-n_a2-by-1-by-n_a2
                        Policy(curraindex,z_c,e_c,jj)=shiftdim(maxindexfix+loweredge(allind)-1,1);
                        if nargout>2
                            aprimeReferencePolicyNew(:,curraindex,z_c,e_c,jj)=reshape(repmat(loweredge,1,1,level1iidiff(ii),1),[N_a2,level1iidiff(ii)*N_a2]); % one a1prime per a2prime, see top
                        end
                    end
                end
            end
        end
    end

end

Policy=shiftdim(Policy,-1);

end
