function [V,Policy]=ValueFnIter_FHorz_GulPesendorfer_SemiExo_DC2A_GI2A_e_raw(n_d1, n_d2, n_a, n_z, n_semiz, n_e, N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, TemptationFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, TemptationFnParamNames, vfoptions)
% Gul-Pesendorfer with a semi-exogenous state, divide-and-conquer plus the grid interpolation
% layer, two endogenous states: DC and interpolation both act on a1 only, a2prime is fully
% scanned. The tempted objective u+v+beta*EV goes through the standard per-d2 machinery (an
% inner DC+GI solve per d2 value, then a max over d2, so the windows/argmax are those of the
% TEMPTED objective); the most-tempting term is the max of v over the FINE grid (the choice
% set under GI), found by its own two-stage scheme: v's coarse a1prime argmax (conditional on
% a2prime) is computed EXACTLY over the full a1prime grid (full-column temptation matrices
% one a-slab at a time -- never a window max, and no monotonicity assumption on v), then
% refined on the fine a1prime points around it, taking the max over the joint
% (d1,a1prime-fine,a2prime) first dim. A per-d2 fine max is collected alongside each inner
% solve and the max over d2 is subtracted from V after the outer max (the '-max v' term is
% constant w.r.t. the choice given the state, so the subtraction after the d2-max is exact).
% SemiExo + DC2A_GI2A (two-endo grid interpolation + divide-and-conquer on first endo), with d1, with z, with e. bothz=[semiz,z].

n_bothz=[n_semiz,n_z];

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=N_d1*N_d2;
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=N_semiz*N_z;
N_e=prod(n_e);

V=zeros(N_a,N_bothz,N_e,N_j,'gpuArray');
Policy=zeros(6,N_a,N_bothz,N_e,N_j,'gpuArray');
Policy(6,:,:,:,:)=2; % L2 flag: 1=all to lower, 2=usual, 3=all to upper

%% Split a
n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

level1ii=round(linspace(1,N_a1,vfoptions.level1n));

n2short=vfoptions.ngridinterp;
n2long=vfoptions.ngridinterp*2+3;
a1prime_grid=interp1(1:1:N_a1,a1_grid,linspace(1,N_a1,N_a1+(N_a1-1)*n2short))';
N_a1fine=length(a1prime_grid);

%% Combine d1 and d2 grids
special_n_d=[n_d1,ones(1,length(n_d2))];
d_gridvals=[repmat(d1_gridvals,N_d2,1),repelem(d2_gridvals,N_d1,1)];
d12_gridvals=permute(reshape(d_gridvals,[N_d1,N_d2,length(n_d1)+length(n_d2)]),[1,3,2]);

%% Indexing helpers
a2ind=shiftdim(gpuArray(0:1:N_a2-1),-1);
bothzind=gpuArray(0:1:N_bothz-1);
eind=shiftdim(gpuArray(0:1:N_e-1),-1);
bothzBind=shiftdim(gpuArray(0:1:N_bothz-1),-4);
a12ind=gpuArray(0:1:N_a1*N_a2-1)';

% lowmemory: which shocks are looped vs vectorised (spec: =1 loop e; =2 outer z/inner e, vec semiz; =3 joint bothz/inner e)
if vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory==2
    special_n_z=ones(1,length(n_z));
    special_n_e=ones(1,length(n_e));
    semizind =gpuArray(0:1:N_semiz-1); % semiz-block analogue of bothzind (L2); row [1,N_semiz] to align with shiftdim'd maxindex (semiz on dim2) + column a12ind
    semizBind=shiftdim(gpuArray(0:1:N_semiz-1),-4); % semiz-block analogue of bothzBind (L2)
elseif vfoptions.lowmemory==3
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
    special_n_e=ones(1,length(n_e));
end

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

pi_e_J=shiftdim(pi_e_J,-2);

%% Preallocate
V_ford2=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
d1_ford2=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
mid_ford2=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
L2a1_ford2=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
L2a2_ford2=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
L2flag_ford2=2*ones(N_a,N_bothz,N_e,N_d2,'gpuArray');
MostTempting_ford2=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray'); % per-d2 full (d1,a1prime-fine,a2prime) max of the temptation

%% j=N_j
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, N_j);
TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames, N_j);

if ~isfield(vfoptions,'V_Jplus1')

  if vfoptions.lowmemory==0
    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);
        midpoints_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_bothz,N_e,'gpuArray');
        midpointsT_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_bothz,N_e,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 1, 0);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell, 1, 0);
        [~,maxindex1]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],2);
        midpoints_jj(:,1,:,level1ii,:,:,:)=maxindex1;

        % v's own coarse argmax at the level-1 stations (full a1prime grid)
        [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
        midpointsT_jj(:,1,:,level1ii,:,:,:)=maxindexT1;

        maxgap=squeeze(max(max(max(max(max(maxindex1(:,1,:,2:end,:,:,:)-maxindex1(:,1,:,1:end-1,:,:,:),[],7),[],6),[],5),[],3),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            % v's coarse argmax over the FULL a1prime grid for these a1 (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell, 1, 0);
            [~,maxindexT]=max(TemptationMatrix_full,[],2);
            midpointsT_jj(:,1,:,curraindex,:,:,:)=maxindexT;
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,:,ii,:,:,:),N_a1-maxgap(ii));
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 3, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell, 3, 0);
                [~,maxindex]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],2);
                midpoints_jj(:,1,:,curraindex,:,:,:)=maxindex+(loweredge-1);
            else
                loweredge=maxindex1(:,1,:,ii,:,:,:);
                midpoints_jj(:,1,:,curraindex,:,:,:)=repelem(loweredge,1,1,1,length(curraindex),1,1,1);
            end
        end

        midpoints_jj=max(min(midpoints_jj,n_a1-1),2);
        a1primeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 2, 0);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell, 2, 0);
        Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
        [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
        maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
        maxindexL2a=ceil(maxindexL2/N_d1);
        maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
        maxindexL2a2=ceil(maxindexL2a/n2long);

        % Most-tempting term: fine refinement of v around v's own coarse argmax
        midpointsT_jj=max(min(midpointsT_jj,n_a1-1),2);
        a1primeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short);
        TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell, 2, 0);
        MostTempting=max(TemptationMatrix_Tii,[],1);
        MostTempting_ford2(:,:,:,d2_c)=shiftdim(MostTempting,1); % full (d1,a1prime-fine,a2prime) for this d2

        V_ford2(:,:,:,d2_c)=shiftdim(Vtempii,1);
        d1_ford2(:,:,:,d2_c)=shiftdim(maxindexL2d1,1);
        mid_ford2(:,:,:,d2_c)=midpoints_jj(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind+N_d1*N_a2*N_a*N_bothz*eind);
        L2a1_ford2(:,:,:,d2_c)=shiftdim(maxindexL2a1,1);
        L2a2_ford2(:,:,:,d2_c)=shiftdim(maxindexL2a2,1);

        % L2 flag for this d2
        d1f=shiftdim(maxindexL2d1,1); a1f=shiftdim(maxindexL2a1,1); a2f=shiftdim(maxindexL2a2,1);
        linidx_lower = d1f                   + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        linidx_upper = d1f + N_d1*(n2long-1) + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
        isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
        inLowerStrict = (a1f >= 2)         & (a1f <= n2short+1);
        inUpperStrict = (a1f >= n2short+3) & (a1f <= n2long-1);
        L2flag_ford2(:,:,:,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
    end

  elseif vfoptions.lowmemory==1 % loop e, vectorise bothz
    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            midpoints_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_bothz,'gpuArray');
            midpointsT_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_bothz,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 1, 0);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell, 1, 0);
            [~,maxindex1]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],2);
            midpoints_jj(:,1,:,level1ii,:,:)=maxindex1;

            % v's own coarse argmax at the level-1 stations (full a1prime grid)
            [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
            midpointsT_jj(:,1,:,level1ii,:,:)=maxindexT1;

            maxgap=squeeze(max(max(max(max(maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:),[],6),[],5),[],3),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % v's coarse argmax over the FULL a1prime grid for these a1 (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell, 1, 0);
                [~,maxindexT]=max(TemptationMatrix_full,[],2);
                midpointsT_jj(:,1,:,curraindex,:,:)=maxindexT;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii));
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 3, 0);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell, 3, 0);
                    [~,maxindex]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],2);
                    midpoints_jj(:,1,:,curraindex,:,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(:,1,:,ii,:,:);
                    midpoints_jj(:,1,:,curraindex,:,:)=repelem(loweredge,1,1,1,length(curraindex),1,1);
                end
            end

            midpoints_jj=max(min(midpoints_jj,n_a1-1),2);
            a1primeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 2, 0);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell, 2, 0);
            Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
            [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
            maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
            maxindexL2a=ceil(maxindexL2/N_d1);
            maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
            maxindexL2a2=ceil(maxindexL2a/n2long);

            % Most-tempting term: fine refinement of v around v's own coarse argmax
            midpointsT_jj=max(min(midpointsT_jj,n_a1-1),2);
            a1primeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short);
            TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell, 2, 0);
            MostTempting=max(TemptationMatrix_Tii,[],1);
            MostTempting_ford2(:,:,e_c,d2_c)=shiftdim(MostTempting,1); % full (d1,a1prime-fine,a2prime) for this d2

            V_ford2(:,:,e_c,d2_c)=shiftdim(Vtempii,1);
            d1_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2d1,1);
            mid_ford2(:,:,e_c,d2_c)=midpoints_jj(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind);
            L2a1_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2a1,1);
            L2a2_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2a2,1);

            % L2 flag for this d2,e
            d1f=shiftdim(maxindexL2d1,1); a1f=shiftdim(maxindexL2a1,1); a2f=shiftdim(maxindexL2a2,1);
            linidx_lower = d1f                   + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            linidx_upper = d1f + N_d1*(n2long-1) + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
            isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
            inLowerStrict = (a1f >= 2)         & (a1f <= n2short+1);
            inUpperStrict = (a1f >= n2short+3) & (a1f <= n2long-1);
            L2flag_ford2(:,:,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
        end
    end

  elseif vfoptions.lowmemory==2 % outer z / inner e, vectorise semiz
    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);
        for z_c=1:N_z
            semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
            z_valblock=bothz_gridvals_J(semizblock,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                midpoints_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_semiz,'gpuArray');
                midpointsT_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_semiz,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_valblock, e_val, ReturnFnParamsCell, 1, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_valblock, e_val, TemptationFnParamsCell, 1, 0);
                [~,maxindex1]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],2);
                midpoints_jj(:,1,:,level1ii,:,:)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full a1prime grid)
                [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
                midpointsT_jj(:,1,:,level1ii,:,:)=maxindexT1;

                maxgap=squeeze(max(max(max(max(maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:),[],6),[],5),[],3),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL a1prime grid for these a1 (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(curraindex), a2_grid, z_valblock, e_val, TemptationFnParamsCell, 1, 0);
                    [~,maxindexT]=max(TemptationMatrix_full,[],2);
                    midpointsT_jj(:,1,:,curraindex,:,:)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii));
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, z_valblock, e_val, ReturnFnParamsCell, 3, 0);
                        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, z_valblock, e_val, TemptationFnParamsCell, 3, 0);
                        [~,maxindex]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],2);
                        midpoints_jj(:,1,:,curraindex,:,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(:,1,:,ii,:,:);
                        midpoints_jj(:,1,:,curraindex,:,:)=repelem(loweredge,1,1,1,length(curraindex),1,1);
                    end
                end

                midpoints_jj=max(min(midpoints_jj,n_a1-1),2);
                a1primeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_valblock, e_val, ReturnFnParamsCell, 2, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_valblock, e_val, TemptationFnParamsCell, 2, 0);
                Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
                maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
                maxindexL2a=ceil(maxindexL2/N_d1);
                maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
                maxindexL2a2=ceil(maxindexL2a/n2long);

                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_jj=max(min(midpointsT_jj,n_a1-1),2);
                a1primeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short);
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, z_valblock, e_val, TemptationFnParamsCell, 2, 0);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                MostTempting_ford2(:,semizblock,e_c,d2_c)=shiftdim(MostTempting,1); % full (d1,a1prime-fine,a2prime) for this d2

                V_ford2(:,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                d1_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2d1,1);
                mid_ford2(:,semizblock,e_c,d2_c)=midpoints_jj(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*semizind);
                L2a1_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a1,1);
                L2a2_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a2,1);

                % L2 flag for this d2,z,e
                d1f=shiftdim(maxindexL2d1,1); a1f=shiftdim(maxindexL2a1,1); a2f=shiftdim(maxindexL2a2,1);
                linidx_lower = d1f                   + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                linidx_upper = d1f + N_d1*(n2long-1) + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
                isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
                inLowerStrict = (a1f >= 2)         & (a1f <= n2short+1);
                inUpperStrict = (a1f >= n2short+3) & (a1f <= n2long-1);
                L2flag_ford2(:,semizblock,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
            end
        end
    end

  elseif vfoptions.lowmemory==3 % joint bothz / inner e
    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);
        for z_c=1:N_bothz
            z_val=bothz_gridvals_J(z_c,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                midpoints_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,'gpuArray');
                midpointsT_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_val, e_val, ReturnFnParamsCell, 1, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_val, e_val, TemptationFnParamsCell, 1, 0);
                [~,maxindex1]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],2);
                midpoints_jj(:,1,:,level1ii,:)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full a1prime grid)
                [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
                midpointsT_jj(:,1,:,level1ii,:)=maxindexT1;

                maxgap=squeeze(max(max(max(maxindex1(:,1,:,2:end,:)-maxindex1(:,1,:,1:end-1,:),[],5),[],3),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL a1prime grid for these a1 (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(curraindex), a2_grid, z_val, e_val, TemptationFnParamsCell, 1, 0);
                    [~,maxindexT]=max(TemptationMatrix_full,[],2);
                    midpointsT_jj(:,1,:,curraindex,:)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,:,ii,:),N_a1-maxgap(ii));
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, z_val, e_val, ReturnFnParamsCell, 3, 0);
                        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, z_val, e_val, TemptationFnParamsCell, 3, 0);
                        [~,maxindex]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],2);
                        midpoints_jj(:,1,:,curraindex,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(:,1,:,ii,:);
                        midpoints_jj(:,1,:,curraindex,:)=repelem(loweredge,1,1,1,length(curraindex),1);
                    end
                end

                midpoints_jj=max(min(midpoints_jj,n_a1-1),2);
                a1primeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_val, e_val, ReturnFnParamsCell, 2, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_val, e_val, TemptationFnParamsCell, 2, 0);
                Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
                maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
                maxindexL2a=ceil(maxindexL2/N_d1);
                maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
                maxindexL2a2=ceil(maxindexL2a/n2long);

                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_jj=max(min(midpointsT_jj,n_a1-1),2);
                a1primeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short);
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, z_val, e_val, TemptationFnParamsCell, 2, 0);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                MostTempting_ford2(:,z_c,e_c,d2_c)=shiftdim(MostTempting,1); % full (d1,a1prime-fine,a2prime) for this d2

                V_ford2(:,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                d1_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2d1,1);
                mid_ford2(:,z_c,e_c,d2_c)=midpoints_jj(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind);
                L2a1_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a1,1);
                L2a2_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a2,1);

                % L2 flag for this d2,z,e
                d1f=shiftdim(maxindexL2d1,1); a1f=shiftdim(maxindexL2a1,1); a2f=shiftdim(maxindexL2a2,1);
                linidx_lower = d1f                   + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind;
                linidx_upper = d1f + N_d1*(n2long-1) + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind;
                isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
                isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
                inLowerStrict = (a1f >= 2)         & (a1f <= n2short+1);
                inUpperStrict = (a1f >= n2short+3) & (a1f <= n2long-1);
                L2flag_ford2(:,z_c,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
            end
        end
    end
  end

    [V_jj,d2_max]=max(V_ford2,[],4);
    V(:,:,:,N_j)=V_jj-max(MostTempting_ford2,[],4); % subtract the full (d1,d2,a1prime-fine,a2prime) most-tempting term
    Policy(2,:,:,:,N_j)=shiftdim(d2_max,-1);
    M=N_a*N_bothz*N_e;
    d2_max_lin=reshape(d2_max,[M,1]);
    idx=(1:M)'+M*(d2_max_lin-1);
    Policy(1,:,:,:,N_j)=reshape(d1_ford2(idx), [1,N_a,N_bothz,N_e]);
    Policy(3,:,:,:,N_j)=reshape(mid_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(4,:,:,:,N_j)=reshape(L2a2_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(5,:,:,:,N_j)=reshape(L2a1_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(6,:,:,:,N_j)=reshape(L2flag_ford2(idx),[1,N_a,N_bothz,N_e]);
else
    DiscountFactorParamsVec=prod(CreateVectorFromParams(Parameters, DiscountFactorParamNames, N_j));
    V_next=sum(reshape(vfoptions.V_Jplus1,[N_a,N_bothz,N_e]).*pi_e_J(1,1,:,N_j+1),3);

    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);
        pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d2_c,N_j));

      if vfoptions.lowmemory==0
        midpoints_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_bothz,N_e,'gpuArray');
        midpointsT_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_bothz,N_e,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

        EVinf=(V_next==-Inf);
        EV=V_next;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_bothz';
        EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_bothz]);
        DiscountedEV=DiscountFactorParamsVec*reshape(EV,[N_a1,N_a2,1,1,N_bothz]);
        DiscountedEVinterp=interp1(a1_grid,DiscountedEV,a1prime_grid);

        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 1, 0);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell, 1, 0);
        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+shiftdim(DiscountedEV,-1);
        [~,maxindex1]=max(entireRHS_ii,[],2);
        midpoints_jj(:,1,:,level1ii,:,:,:)=maxindex1;

        % v's own coarse argmax at the level-1 stations (full a1prime grid)
        [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
        midpointsT_jj(:,1,:,level1ii,:,:,:)=maxindexT1;

        maxgap=squeeze(max(max(max(max(max(maxindex1(:,1,:,2:end,:,:,:)-maxindex1(:,1,:,1:end-1,:,:,:),[],7),[],6),[],5),[],3),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            % v's coarse argmax over the FULL a1prime grid for these a1 (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell, 1, 0);
            [~,maxindexT]=max(TemptationMatrix_full,[],2);
            midpointsT_jj(:,1,:,curraindex,:,:,:)=maxindexT;
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,:,ii,:,:,:),N_a1-maxgap(ii));
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 3, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell, 3, 0);
                aprime=a1primeindexes+N_a1*a2ind+N_a1*N_a2*bothzBind;
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV(reshape(aprime,[N_d1,(maxgap(ii)+1),N_a2,1,N_a2,N_bothz,N_e]));
                [~,maxindex]=max(entireRHS_ii,[],2);
                midpoints_jj(:,1,:,curraindex,:,:,:)=maxindex+(loweredge-1);
            else
                loweredge=maxindex1(:,1,:,ii,:,:,:);
                midpoints_jj(:,1,:,curraindex,:,:,:)=repelem(loweredge,1,1,1,length(curraindex),1,1,1);
            end
        end

        midpoints_jj=max(min(midpoints_jj,n_a1-1),2);
        a1primeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 2, 0);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell, 2, 0);
        Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
        aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*bothzBind;
        entireRHS_ii=Ftemp_ii+reshape(DiscountedEVinterp(aprime),[N_d1*n2long*N_a2,N_a,N_bothz,N_e]);
        [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
        maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
        maxindexL2a=ceil(maxindexL2/N_d1);
        maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
        maxindexL2a2=ceil(maxindexL2a/n2long);

        % Most-tempting term: fine refinement of v around v's own coarse argmax
        midpointsT_jj=max(min(midpointsT_jj,n_a1-1),2);
        a1primeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short);
        TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell, 2, 0);
        MostTempting=max(TemptationMatrix_Tii,[],1);
        MostTempting_ford2(:,:,:,d2_c)=shiftdim(MostTempting,1); % full (d1,a1prime-fine,a2prime) for this d2

        V_ford2(:,:,:,d2_c)=shiftdim(Vtempii,1);
        d1_ford2(:,:,:,d2_c)=shiftdim(maxindexL2d1,1);
        mid_ford2(:,:,:,d2_c)=midpoints_jj(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind+N_d1*N_a2*N_a*N_bothz*eind);
        L2a1_ford2(:,:,:,d2_c)=shiftdim(maxindexL2a1,1);
        L2a2_ford2(:,:,:,d2_c)=shiftdim(maxindexL2a2,1);

        % L2 flag for this d2
        d1f=shiftdim(maxindexL2d1,1); a1f=shiftdim(maxindexL2a1,1); a2f=shiftdim(maxindexL2a2,1);
        linidx_lower = d1f                   + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        linidx_upper = d1f + N_d1*(n2long-1) + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
        isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
        inLowerStrict = (a1f >= 2)         & (a1f <= n2short+1);
        inUpperStrict = (a1f >= n2short+3) & (a1f <= n2long-1);
        L2flag_ford2(:,:,:,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

      elseif vfoptions.lowmemory==1 % loop e, vectorise bothz
        EVinf=(V_next==-Inf);
        EV=V_next;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_bothz';
        EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_bothz]);
        DiscountedEV=DiscountFactorParamsVec*reshape(EV,[N_a1,N_a2,1,1,N_bothz]);
        DiscountedEVinterp=interp1(a1_grid,DiscountedEV,a1prime_grid);
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            midpoints_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_bothz,'gpuArray');
            midpointsT_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_bothz,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 1, 0);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell, 1, 0);
            entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+shiftdim(DiscountedEV,-1);
            [~,maxindex1]=max(entireRHS_ii,[],2);
            midpoints_jj(:,1,:,level1ii,:,:)=maxindex1;

            % v's own coarse argmax at the level-1 stations (full a1prime grid)
            [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
            midpointsT_jj(:,1,:,level1ii,:,:)=maxindexT1;

            maxgap=squeeze(max(max(max(max(maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:),[],6),[],5),[],3),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % v's coarse argmax over the FULL a1prime grid for these a1 (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell, 1, 0);
                [~,maxindexT]=max(TemptationMatrix_full,[],2);
                midpointsT_jj(:,1,:,curraindex,:,:)=maxindexT;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii));
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 3, 0);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell, 3, 0);
                    aprime=a1primeindexes+N_a1*a2ind+N_a1*N_a2*bothzBind;
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV(reshape(aprime,[N_d1,(maxgap(ii)+1),N_a2,1,N_a2,N_bothz]));
                    [~,maxindex]=max(entireRHS_ii,[],2);
                    midpoints_jj(:,1,:,curraindex,:,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(:,1,:,ii,:,:);
                    midpoints_jj(:,1,:,curraindex,:,:)=repelem(loweredge,1,1,1,length(curraindex),1,1);
                end
            end

            midpoints_jj=max(min(midpoints_jj,n_a1-1),2);
            a1primeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 2, 0);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell, 2, 0);
            Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
            aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*bothzBind;
            entireRHS_ii=Ftemp_ii+reshape(DiscountedEVinterp(aprime),[N_d1*n2long*N_a2,N_a,N_bothz]);
            [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
            maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
            maxindexL2a=ceil(maxindexL2/N_d1);
            maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
            maxindexL2a2=ceil(maxindexL2a/n2long);

            % Most-tempting term: fine refinement of v around v's own coarse argmax
            midpointsT_jj=max(min(midpointsT_jj,n_a1-1),2);
            a1primeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short);
            TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell, 2, 0);
            MostTempting=max(TemptationMatrix_Tii,[],1);
            MostTempting_ford2(:,:,e_c,d2_c)=shiftdim(MostTempting,1); % full (d1,a1prime-fine,a2prime) for this d2

            V_ford2(:,:,e_c,d2_c)=shiftdim(Vtempii,1);
            d1_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2d1,1);
            mid_ford2(:,:,e_c,d2_c)=midpoints_jj(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind);
            L2a1_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2a1,1);
            L2a2_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2a2,1);

            % L2 flag for this d2,e
            d1f=shiftdim(maxindexL2d1,1); a1f=shiftdim(maxindexL2a1,1); a2f=shiftdim(maxindexL2a2,1);
            linidx_lower = d1f                   + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            linidx_upper = d1f + N_d1*(n2long-1) + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
            isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
            inLowerStrict = (a1f >= 2)         & (a1f <= n2short+1);
            inUpperStrict = (a1f >= n2short+3) & (a1f <= n2long-1);
            L2flag_ford2(:,:,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
        end

      elseif vfoptions.lowmemory==2 % outer z / inner e, vectorise semiz
        for z_c=1:N_z
            semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
            z_valblock=bothz_gridvals_J(semizblock,:,N_j);
            EVinf=(V_next==-Inf);
            EV_d2z=V_next;
            EV_d2z(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2z=EV_d2z*pi_bothz(semizblock,:)';
            EV_d2z(EVinf*(pi_bothz(semizblock,:)'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2z=reshape(EV_d2z,[N_a,1,N_semiz]);
            DiscountedEV_d2z=DiscountFactorParamsVec*reshape(EV_d2z,[N_a1,N_a2,1,1,N_semiz]);
            DiscountedEV_d2zinterp=interp1(a1_grid,DiscountedEV_d2z,a1prime_grid);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                midpoints_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_semiz,'gpuArray');
                midpointsT_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_semiz,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_valblock, e_val, ReturnFnParamsCell, 1, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_valblock, e_val, TemptationFnParamsCell, 1, 0);
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+shiftdim(DiscountedEV_d2z,-1);
                [~,maxindex1]=max(entireRHS_ii,[],2);
                midpoints_jj(:,1,:,level1ii,:,:)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full a1prime grid)
                [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
                midpointsT_jj(:,1,:,level1ii,:,:)=maxindexT1;

                maxgap=squeeze(max(max(max(max(maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:),[],6),[],5),[],3),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL a1prime grid for these a1 (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(curraindex), a2_grid, z_valblock, e_val, TemptationFnParamsCell, 1, 0);
                    [~,maxindexT]=max(TemptationMatrix_full,[],2);
                    midpointsT_jj(:,1,:,curraindex,:,:)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii));
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, z_valblock, e_val, ReturnFnParamsCell, 3, 0);
                        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, z_valblock, e_val, TemptationFnParamsCell, 3, 0);
                        aprime=a1primeindexes+N_a1*a2ind+N_a1*N_a2*semizBind;
                        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV_d2z(reshape(aprime,[N_d1,(maxgap(ii)+1),N_a2,1,N_a2,N_semiz]));
                        [~,maxindex]=max(entireRHS_ii,[],2);
                        midpoints_jj(:,1,:,curraindex,:,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(:,1,:,ii,:,:);
                        midpoints_jj(:,1,:,curraindex,:,:)=repelem(loweredge,1,1,1,length(curraindex),1,1);
                    end
                end

                midpoints_jj=max(min(midpoints_jj,n_a1-1),2);
                a1primeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_valblock, e_val, ReturnFnParamsCell, 2, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_valblock, e_val, TemptationFnParamsCell, 2, 0);
                Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*semizBind;
                entireRHS_ii=Ftemp_ii+reshape(DiscountedEV_d2zinterp(aprime),[N_d1*n2long*N_a2,N_a,N_semiz]);
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
                maxindexL2a=ceil(maxindexL2/N_d1);
                maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
                maxindexL2a2=ceil(maxindexL2a/n2long);

                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_jj=max(min(midpointsT_jj,n_a1-1),2);
                a1primeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short);
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, z_valblock, e_val, TemptationFnParamsCell, 2, 0);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                MostTempting_ford2(:,semizblock,e_c,d2_c)=shiftdim(MostTempting,1); % full (d1,a1prime-fine,a2prime) for this d2

                V_ford2(:,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                d1_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2d1,1);
                mid_ford2(:,semizblock,e_c,d2_c)=midpoints_jj(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*semizind);
                L2a1_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a1,1);
                L2a2_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a2,1);

                % L2 flag for this d2,z,e
                d1f=shiftdim(maxindexL2d1,1); a1f=shiftdim(maxindexL2a1,1); a2f=shiftdim(maxindexL2a2,1);
                linidx_lower = d1f                   + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                linidx_upper = d1f + N_d1*(n2long-1) + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
                isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
                inLowerStrict = (a1f >= 2)         & (a1f <= n2short+1);
                inUpperStrict = (a1f >= n2short+3) & (a1f <= n2long-1);
                L2flag_ford2(:,semizblock,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
            end
        end

      elseif vfoptions.lowmemory==3 % joint bothz / inner e
        for z_c=1:N_bothz
            z_val=bothz_gridvals_J(z_c,:,N_j);
            EV_d2z=V_next.*shiftdim(pi_bothz(z_c,:)',-1);
            EV_d2z(isnan(EV_d2z))=0;
            EV_d2z=sum(EV_d2z,2);
            DiscountedEV_d2z=DiscountFactorParamsVec*reshape(EV_d2z,[N_a1,N_a2]);
            DiscountedEV_d2zinterp=interp1(a1_grid,DiscountedEV_d2z,a1prime_grid);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                midpoints_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,'gpuArray');
                midpointsT_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_val, e_val, ReturnFnParamsCell, 1, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_val, e_val, TemptationFnParamsCell, 1, 0);
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+shiftdim(DiscountedEV_d2z,-1);
                [~,maxindex1]=max(entireRHS_ii,[],2);
                midpoints_jj(:,1,:,level1ii,:)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full a1prime grid)
                [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
                midpointsT_jj(:,1,:,level1ii,:)=maxindexT1;

                maxgap=squeeze(max(max(max(maxindex1(:,1,:,2:end,:)-maxindex1(:,1,:,1:end-1,:),[],5),[],3),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL a1prime grid for these a1 (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(curraindex), a2_grid, z_val, e_val, TemptationFnParamsCell, 1, 0);
                    [~,maxindexT]=max(TemptationMatrix_full,[],2);
                    midpointsT_jj(:,1,:,curraindex,:)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,:,ii,:),N_a1-maxgap(ii));
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, z_val, e_val, ReturnFnParamsCell, 3, 0);
                        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, z_val, e_val, TemptationFnParamsCell, 3, 0);
                        aprime=a1primeindexes+N_a1*a2ind;
                        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV_d2z(reshape(aprime,[N_d1,(maxgap(ii)+1),N_a2,1,N_a2]));
                        [~,maxindex]=max(entireRHS_ii,[],2);
                        midpoints_jj(:,1,:,curraindex,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(:,1,:,ii,:);
                        midpoints_jj(:,1,:,curraindex,:)=repelem(loweredge,1,1,1,length(curraindex),1);
                    end
                end

                midpoints_jj=max(min(midpoints_jj,n_a1-1),2);
                a1primeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_val, e_val, ReturnFnParamsCell, 2, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_val, e_val, TemptationFnParamsCell, 2, 0);
                Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                aprime=a1primeindexes+N_a1fine*a2ind;
                entireRHS_ii=Ftemp_ii+reshape(DiscountedEV_d2zinterp(aprime),[N_d1*n2long*N_a2,N_a]);
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
                maxindexL2a=ceil(maxindexL2/N_d1);
                maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
                maxindexL2a2=ceil(maxindexL2a/n2long);

                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_jj=max(min(midpointsT_jj,n_a1-1),2);
                a1primeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short);
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, z_val, e_val, TemptationFnParamsCell, 2, 0);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                MostTempting_ford2(:,z_c,e_c,d2_c)=shiftdim(MostTempting,1); % full (d1,a1prime-fine,a2prime) for this d2

                V_ford2(:,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                d1_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2d1,1);
                mid_ford2(:,z_c,e_c,d2_c)=midpoints_jj(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind);
                L2a1_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a1,1);
                L2a2_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a2,1);

                % L2 flag for this d2,z,e
                d1f=shiftdim(maxindexL2d1,1); a1f=shiftdim(maxindexL2a1,1); a2f=shiftdim(maxindexL2a2,1);
                linidx_lower = d1f                   + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind;
                linidx_upper = d1f + N_d1*(n2long-1) + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind;
                isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
                isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
                inLowerStrict = (a1f >= 2)         & (a1f <= n2short+1);
                inUpperStrict = (a1f >= n2short+3) & (a1f <= n2long-1);
                L2flag_ford2(:,z_c,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
            end
        end
      end
    end

    [V_jj,d2_max]=max(V_ford2,[],4);
    V(:,:,:,N_j)=V_jj-max(MostTempting_ford2,[],4); % subtract the full (d1,d2,a1prime-fine,a2prime) most-tempting term
    Policy(2,:,:,:,N_j)=shiftdim(d2_max,-1);
    M=N_a*N_bothz*N_e;
    d2_max_lin=reshape(d2_max,[M,1]);
    idx=(1:M)'+M*(d2_max_lin-1);
    Policy(1,:,:,:,N_j)=reshape(d1_ford2(idx), [1,N_a,N_bothz,N_e]);
    Policy(3,:,:,:,N_j)=reshape(mid_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(4,:,:,:,N_j)=reshape(L2a2_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(5,:,:,:,N_j)=reshape(L2a1_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(6,:,:,:,N_j)=reshape(L2flag_ford2(idx),[1,N_a,N_bothz,N_e]);
end

%% Backward iteration
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i (counting backwards to 1) \n',jj, N_j)
    end

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, jj);
    TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames, jj);
    DiscountFactorParamsVec=prod(CreateVectorFromParams(Parameters, DiscountFactorParamNames, jj));

    V_next=sum(V(:,:,:,jj+1).*pi_e_J(1,1,:,jj+1),3);

    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);
        pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj));

      if vfoptions.lowmemory==0
        midpoints_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_bothz,N_e,'gpuArray');
        midpointsT_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_bothz,N_e,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

        EVinf=(V_next==-Inf);
        EV=V_next;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_bothz';
        EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_bothz]);
        DiscountedEV=DiscountFactorParamsVec*reshape(EV,[N_a1,N_a2,1,1,N_bothz]);
        DiscountedEVinterp=interp1(a1_grid,DiscountedEV,a1prime_grid);

        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 1, 0);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell, 1, 0);
        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+shiftdim(DiscountedEV,-1);
        [~,maxindex1]=max(entireRHS_ii,[],2);
        midpoints_jj(:,1,:,level1ii,:,:,:)=maxindex1;

        % v's own coarse argmax at the level-1 stations (full a1prime grid)
        [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
        midpointsT_jj(:,1,:,level1ii,:,:,:)=maxindexT1;

        maxgap=squeeze(max(max(max(max(max(maxindex1(:,1,:,2:end,:,:,:)-maxindex1(:,1,:,1:end-1,:,:,:),[],7),[],6),[],5),[],3),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            % v's coarse argmax over the FULL a1prime grid for these a1 (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell, 1, 0);
            [~,maxindexT]=max(TemptationMatrix_full,[],2);
            midpointsT_jj(:,1,:,curraindex,:,:,:)=maxindexT;
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,:,ii,:,:,:),N_a1-maxgap(ii));
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 3, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell, 3, 0);
                aprime=a1primeindexes+N_a1*a2ind+N_a1*N_a2*bothzBind;
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV(reshape(aprime,[N_d1,(maxgap(ii)+1),N_a2,1,N_a2,N_bothz,N_e]));
                [~,maxindex]=max(entireRHS_ii,[],2);
                midpoints_jj(:,1,:,curraindex,:,:,:)=maxindex+(loweredge-1);
            else
                loweredge=maxindex1(:,1,:,ii,:,:,:);
                midpoints_jj(:,1,:,curraindex,:,:,:)=repelem(loweredge,1,1,1,length(curraindex),1,1,1);
            end
        end

        midpoints_jj=max(min(midpoints_jj,n_a1-1),2);
        a1primeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 2, 0);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell, 2, 0);
        Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
        aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*bothzBind;
        entireRHS_ii=Ftemp_ii+reshape(DiscountedEVinterp(aprime),[N_d1*n2long*N_a2,N_a,N_bothz,N_e]);
        [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
        maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
        maxindexL2a=ceil(maxindexL2/N_d1);
        maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
        maxindexL2a2=ceil(maxindexL2a/n2long);

        % Most-tempting term: fine refinement of v around v's own coarse argmax
        midpointsT_jj=max(min(midpointsT_jj,n_a1-1),2);
        a1primeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short);
        TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell, 2, 0);
        MostTempting=max(TemptationMatrix_Tii,[],1);
        MostTempting_ford2(:,:,:,d2_c)=shiftdim(MostTempting,1); % full (d1,a1prime-fine,a2prime) for this d2

        V_ford2(:,:,:,d2_c)=shiftdim(Vtempii,1);
        d1_ford2(:,:,:,d2_c)=shiftdim(maxindexL2d1,1);
        mid_ford2(:,:,:,d2_c)=midpoints_jj(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind+N_d1*N_a2*N_a*N_bothz*eind);
        L2a1_ford2(:,:,:,d2_c)=shiftdim(maxindexL2a1,1);
        L2a2_ford2(:,:,:,d2_c)=shiftdim(maxindexL2a2,1);

        % L2 flag for this d2
        d1f=shiftdim(maxindexL2d1,1); a1f=shiftdim(maxindexL2a1,1); a2f=shiftdim(maxindexL2a2,1);
        linidx_lower = d1f                   + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        linidx_upper = d1f + N_d1*(n2long-1) + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
        isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
        inLowerStrict = (a1f >= 2)         & (a1f <= n2short+1);
        inUpperStrict = (a1f >= n2short+3) & (a1f <= n2long-1);
        L2flag_ford2(:,:,:,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

      elseif vfoptions.lowmemory==1 % loop e, vectorise bothz
        EVinf=(V_next==-Inf);
        EV=V_next;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_bothz';
        EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_bothz]);
        DiscountedEV=DiscountFactorParamsVec*reshape(EV,[N_a1,N_a2,1,1,N_bothz]);
        DiscountedEVinterp=interp1(a1_grid,DiscountedEV,a1prime_grid);
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);
            midpoints_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_bothz,'gpuArray');
            midpointsT_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_bothz,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 1, 0);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell, 1, 0);
            entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+shiftdim(DiscountedEV,-1);
            [~,maxindex1]=max(entireRHS_ii,[],2);
            midpoints_jj(:,1,:,level1ii,:,:)=maxindex1;

            % v's own coarse argmax at the level-1 stations (full a1prime grid)
            [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
            midpointsT_jj(:,1,:,level1ii,:,:)=maxindexT1;

            maxgap=squeeze(max(max(max(max(maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:),[],6),[],5),[],3),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % v's coarse argmax over the FULL a1prime grid for these a1 (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell, 1, 0);
                [~,maxindexT]=max(TemptationMatrix_full,[],2);
                midpointsT_jj(:,1,:,curraindex,:,:)=maxindexT;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii));
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 3, 0);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell, 3, 0);
                    aprime=a1primeindexes+N_a1*a2ind+N_a1*N_a2*bothzBind;
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV(reshape(aprime,[N_d1,(maxgap(ii)+1),N_a2,1,N_a2,N_bothz]));
                    [~,maxindex]=max(entireRHS_ii,[],2);
                    midpoints_jj(:,1,:,curraindex,:,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(:,1,:,ii,:,:);
                    midpoints_jj(:,1,:,curraindex,:,:)=repelem(loweredge,1,1,1,length(curraindex),1,1);
                end
            end

            midpoints_jj=max(min(midpoints_jj,n_a1-1),2);
            a1primeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 2, 0);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell, 2, 0);
            Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
            aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*bothzBind;
            entireRHS_ii=Ftemp_ii+reshape(DiscountedEVinterp(aprime),[N_d1*n2long*N_a2,N_a,N_bothz]);
            [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
            maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
            maxindexL2a=ceil(maxindexL2/N_d1);
            maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
            maxindexL2a2=ceil(maxindexL2a/n2long);

            % Most-tempting term: fine refinement of v around v's own coarse argmax
            midpointsT_jj=max(min(midpointsT_jj,n_a1-1),2);
            a1primeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short);
            TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell, 2, 0);
            MostTempting=max(TemptationMatrix_Tii,[],1);
            MostTempting_ford2(:,:,e_c,d2_c)=shiftdim(MostTempting,1); % full (d1,a1prime-fine,a2prime) for this d2

            V_ford2(:,:,e_c,d2_c)=shiftdim(Vtempii,1);
            d1_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2d1,1);
            mid_ford2(:,:,e_c,d2_c)=midpoints_jj(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind);
            L2a1_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2a1,1);
            L2a2_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2a2,1);

            % L2 flag for this d2,e
            d1f=shiftdim(maxindexL2d1,1); a1f=shiftdim(maxindexL2a1,1); a2f=shiftdim(maxindexL2a2,1);
            linidx_lower = d1f                   + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            linidx_upper = d1f + N_d1*(n2long-1) + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
            isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
            inLowerStrict = (a1f >= 2)         & (a1f <= n2short+1);
            inUpperStrict = (a1f >= n2short+3) & (a1f <= n2long-1);
            L2flag_ford2(:,:,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
        end

      elseif vfoptions.lowmemory==2 % outer z / inner e, vectorise semiz
        for z_c=1:N_z
            semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
            z_valblock=bothz_gridvals_J(semizblock,:,jj);
            EVinf=(V_next==-Inf);
            EV_d2z=V_next;
            EV_d2z(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2z=EV_d2z*pi_bothz(semizblock,:)';
            EV_d2z(EVinf*(pi_bothz(semizblock,:)'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2z=reshape(EV_d2z,[N_a,1,N_semiz]);
            DiscountedEV_d2z=DiscountFactorParamsVec*reshape(EV_d2z,[N_a1,N_a2,1,1,N_semiz]);
            DiscountedEV_d2zinterp=interp1(a1_grid,DiscountedEV_d2z,a1prime_grid);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                midpoints_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_semiz,'gpuArray');
                midpointsT_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,N_semiz,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_valblock, e_val, ReturnFnParamsCell, 1, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_valblock, e_val, TemptationFnParamsCell, 1, 0);
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+shiftdim(DiscountedEV_d2z,-1);
                [~,maxindex1]=max(entireRHS_ii,[],2);
                midpoints_jj(:,1,:,level1ii,:,:)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full a1prime grid)
                [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
                midpointsT_jj(:,1,:,level1ii,:,:)=maxindexT1;

                maxgap=squeeze(max(max(max(max(maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:),[],6),[],5),[],3),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL a1prime grid for these a1 (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(curraindex), a2_grid, z_valblock, e_val, TemptationFnParamsCell, 1, 0);
                    [~,maxindexT]=max(TemptationMatrix_full,[],2);
                    midpointsT_jj(:,1,:,curraindex,:,:)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii));
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, z_valblock, e_val, ReturnFnParamsCell, 3, 0);
                        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, z_valblock, e_val, TemptationFnParamsCell, 3, 0);
                        aprime=a1primeindexes+N_a1*a2ind+N_a1*N_a2*semizBind;
                        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV_d2z(reshape(aprime,[N_d1,(maxgap(ii)+1),N_a2,1,N_a2,N_semiz]));
                        [~,maxindex]=max(entireRHS_ii,[],2);
                        midpoints_jj(:,1,:,curraindex,:,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(:,1,:,ii,:,:);
                        midpoints_jj(:,1,:,curraindex,:,:)=repelem(loweredge,1,1,1,length(curraindex),1,1);
                    end
                end

                midpoints_jj=max(min(midpoints_jj,n_a1-1),2);
                a1primeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_valblock, e_val, ReturnFnParamsCell, 2, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_valblock, e_val, TemptationFnParamsCell, 2, 0);
                Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*semizBind;
                entireRHS_ii=Ftemp_ii+reshape(DiscountedEV_d2zinterp(aprime),[N_d1*n2long*N_a2,N_a,N_semiz]);
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
                maxindexL2a=ceil(maxindexL2/N_d1);
                maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
                maxindexL2a2=ceil(maxindexL2a/n2long);

                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_jj=max(min(midpointsT_jj,n_a1-1),2);
                a1primeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short);
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, z_valblock, e_val, TemptationFnParamsCell, 2, 0);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                MostTempting_ford2(:,semizblock,e_c,d2_c)=shiftdim(MostTempting,1); % full (d1,a1prime-fine,a2prime) for this d2

                V_ford2(:,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                d1_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2d1,1);
                mid_ford2(:,semizblock,e_c,d2_c)=midpoints_jj(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*semizind);
                L2a1_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a1,1);
                L2a2_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a2,1);

                % L2 flag for this d2,z,e
                d1f=shiftdim(maxindexL2d1,1); a1f=shiftdim(maxindexL2a1,1); a2f=shiftdim(maxindexL2a2,1);
                linidx_lower = d1f                   + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                linidx_upper = d1f + N_d1*(n2long-1) + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
                isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
                inLowerStrict = (a1f >= 2)         & (a1f <= n2short+1);
                inUpperStrict = (a1f >= n2short+3) & (a1f <= n2long-1);
                L2flag_ford2(:,semizblock,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
            end
        end

      elseif vfoptions.lowmemory==3 % joint bothz / inner e
        for z_c=1:N_bothz
            z_val=bothz_gridvals_J(z_c,:,jj);
            EV_d2z=V_next.*shiftdim(pi_bothz(z_c,:)',-1);
            EV_d2z(isnan(EV_d2z))=0;
            EV_d2z=sum(EV_d2z,2);
            DiscountedEV_d2z=DiscountFactorParamsVec*reshape(EV_d2z,[N_a1,N_a2]);
            DiscountedEV_d2zinterp=interp1(a1_grid,DiscountedEV_d2z,a1prime_grid);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                midpoints_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,'gpuArray');
                midpointsT_jj=zeros(N_d1,1,N_a2,N_a1,N_a2,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_val, e_val, ReturnFnParamsCell, 1, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(level1ii), a2_grid, z_val, e_val, TemptationFnParamsCell, 1, 0);
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+shiftdim(DiscountedEV_d2z,-1);
                [~,maxindex1]=max(entireRHS_ii,[],2);
                midpoints_jj(:,1,:,level1ii,:)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full a1prime grid)
                [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
                midpointsT_jj(:,1,:,level1ii,:)=maxindexT1;

                maxgap=squeeze(max(max(max(maxindex1(:,1,:,2:end,:)-maxindex1(:,1,:,1:end-1,:),[],5),[],3),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL a1prime grid for these a1 (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid(curraindex), a2_grid, z_val, e_val, TemptationFnParamsCell, 1, 0);
                    [~,maxindexT]=max(TemptationMatrix_full,[],2);
                    midpointsT_jj(:,1,:,curraindex,:)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,:,ii,:),N_a1-maxgap(ii));
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, z_val, e_val, ReturnFnParamsCell, 3, 0);
                        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid(curraindex), a2_grid, z_val, e_val, TemptationFnParamsCell, 3, 0);
                        aprime=a1primeindexes+N_a1*a2ind;
                        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountedEV_d2z(reshape(aprime,[N_d1,(maxgap(ii)+1),N_a2,1,N_a2]));
                        [~,maxindex]=max(entireRHS_ii,[],2);
                        midpoints_jj(:,1,:,curraindex,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(:,1,:,ii,:);
                        midpoints_jj(:,1,:,curraindex,:)=repelem(loweredge,1,1,1,length(curraindex),1);
                    end
                end

                midpoints_jj=max(min(midpoints_jj,n_a1-1),2);
                a1primeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_val, e_val, ReturnFnParamsCell, 2, 0);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_val, e_val, TemptationFnParamsCell, 2, 0);
                Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                aprime=a1primeindexes+N_a1fine*a2ind;
                entireRHS_ii=Ftemp_ii+reshape(DiscountedEV_d2zinterp(aprime),[N_d1*n2long*N_a2,N_a]);
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
                maxindexL2a=ceil(maxindexL2/N_d1);
                maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
                maxindexL2a2=ceil(maxindexL2a/n2long);

                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_jj=max(min(midpointsT_jj,n_a1-1),2);
                a1primeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short);
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A_e(TemptationFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, z_val, e_val, TemptationFnParamsCell, 2, 0);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                MostTempting_ford2(:,z_c,e_c,d2_c)=shiftdim(MostTempting,1); % full (d1,a1prime-fine,a2prime) for this d2

                V_ford2(:,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                d1_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2d1,1);
                mid_ford2(:,z_c,e_c,d2_c)=midpoints_jj(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind);
                L2a1_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a1,1);
                L2a2_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a2,1);

                % L2 flag for this d2,z,e
                d1f=shiftdim(maxindexL2d1,1); a1f=shiftdim(maxindexL2a1,1); a2f=shiftdim(maxindexL2a2,1);
                linidx_lower = d1f                   + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind;
                linidx_upper = d1f + N_d1*(n2long-1) + N_d1*n2long*(a2f-1) + N_d1*n2long*N_a2*a12ind;
                isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
                isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
                inLowerStrict = (a1f >= 2)         & (a1f <= n2short+1);
                inUpperStrict = (a1f >= n2short+3) & (a1f <= n2long-1);
                L2flag_ford2(:,z_c,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
            end
        end
      end
    end

    [V_jj,d2_max]=max(V_ford2,[],4);
    V(:,:,:,jj)=V_jj-max(MostTempting_ford2,[],4); % subtract the full (d1,d2,a1prime-fine,a2prime) most-tempting term
    Policy(2,:,:,:,jj)=shiftdim(d2_max,-1);
    M=N_a*N_bothz*N_e;
    d2_max_lin=reshape(d2_max,[M,1]);
    idx=(1:M)'+M*(d2_max_lin-1);
    Policy(1,:,:,:,jj)=reshape(d1_ford2(idx), [1,N_a,N_bothz,N_e]);
    Policy(3,:,:,:,jj)=reshape(mid_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(4,:,:,:,jj)=reshape(L2a2_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(5,:,:,:,jj)=reshape(L2a1_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(6,:,:,:,jj)=reshape(L2flag_ford2(idx),[1,N_a,N_bothz,N_e]);
end


%% Convert Policy(3) from midpoint to lower grid point, Policy(5) from -n2short-1:1+n2short to 1:n2short+2
adjust=(Policy(5,:,:,:,:)<1+n2short+1);
Policy(3,:,:,:,:)=Policy(3,:,:,:,:)-adjust;
Policy(5,:,:,:,:)=Policy(5,:,:,:,:)-(n2short+1)*(~adjust);

% Policy=Policy(1,:,:,:,:)+N_d1*(Policy(2,:,:,:,:)-1)+N_d*(Policy(3,:,:,:,:)-1)+N_d*N_a1*(Policy(4,:,:,:,:)-1)+N_d*N_a1*N_a2*(Policy(5,:,:,:,:)-1)+N_d*N_a1*N_a2*(n2short+2)*(Policy(6,:,:,:,:)-1);


end
