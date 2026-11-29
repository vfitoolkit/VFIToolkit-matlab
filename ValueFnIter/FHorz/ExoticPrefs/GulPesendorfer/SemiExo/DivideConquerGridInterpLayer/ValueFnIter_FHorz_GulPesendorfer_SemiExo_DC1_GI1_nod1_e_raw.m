function [V,Policy]=ValueFnIter_FHorz_GulPesendorfer_SemiExo_DC1_GI1_nod1_e_raw(n_d2,n_a,n_z,n_semiz, n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J,pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, TemptationFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, TemptationFnParamNames, vfoptions)
% Gul-Pesendorfer with a semi-exogenous state, divide-and-conquer plus the grid interpolation
% layer. The tempted objective u+v+beta*EV goes through the standard per-d2 machinery (an
% inner DC+GI solve per d2 value, then a max over d2, so the windows/argmax are those of the
% TEMPTED objective); the most-tempting term is the max of v over the FINE grid (the choice
% set under GI), found by its own two-stage scheme: v's coarse argmax is computed EXACTLY
% over the full aprime grid (full-column temptation matrices one a-slab at a time -- never a
% window max, and no monotonicity assumption on v), then refined on the fine points around
% it. A per-d2 fine max is collected alongside each inner solve and the max over d2 is
% subtracted from V after the outer max (the '-max v' term is constant w.r.t. the choice
% given the state, so the subtraction after the d2-max is exact).

n_bothz=[n_semiz,n_z]; % These are the return function arguments

N_d2=prod(n_d2);
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);
N_e=prod(n_e);

V=zeros(N_a,N_semiz*N_z,N_e,N_j,'gpuArray');
% For semiz it turns out to be easier to go straight to constructing policy that stores d,d2,aprime seperately
Policy=zeros(4,N_a,N_semiz*N_z,N_e,N_j,'gpuArray'); % first dim indexes the optimal choice for d2,aprime and aprime2 (in GI layer)
Policy(4,:,:,:,:)=2; % L2 flag: 1=all to lower, 2=usual, 3=all to upper

%%
special_n_d2=ones(1,length(n_d2));

if vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory==2
    special_n_z=ones(1,length(n_z));
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory==3
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
    special_n_e=ones(1,length(n_e));
end

aind=gpuArray(0:1:N_a-1); % already includes -1
bothzind=shiftdim(gpuArray(0:1:N_bothz-1),-1); % already includes -1
semizind=shiftdim(gpuArray(0:1:N_semiz-1),-1); % already includes -1
eind=shiftdim(gpuArray(0:1:N_e-1),-2); % already includes -1

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

% Preallocate
V_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
Policy_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
midpoint_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
PolicyL2flag_ford2_jj=2*ones(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
MostTempting_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray'); % per-d2 full (aprime-fine) max of the temptation
% Preallocate
if vfoptions.lowmemory==0
    midpoints_jj=zeros(1,N_a,N_semiz*N_z,N_e,'gpuArray');
    midpointsT_jj=zeros(1,N_a,N_semiz*N_z,N_e,'gpuArray'); % v's own coarse argmax (for the most-tempting term)
elseif vfoptions.lowmemory==1 % loops over e
    midpoints_jj=zeros(1,N_a,N_semiz*N_z,'gpuArray');
    midpointsT_jj=zeros(1,N_a,N_semiz*N_z,'gpuArray'); % v's own coarse argmax (for the most-tempting term)
elseif vfoptions.lowmemory==2 % outer z / inner e, vectorize semiz
    midpoints_jj=zeros(1,N_a,N_semiz,'gpuArray');
    midpointsT_jj=zeros(1,N_a,N_semiz,'gpuArray'); % v's own coarse argmax (for the most-tempting term)
elseif vfoptions.lowmemory==3 % joint bothz, inner e
    midpoints_jj=zeros(1,N_a,'gpuArray');
    midpointsT_jj=zeros(1,N_a,'gpuArray'); % v's own coarse argmax (for the most-tempting term)
end

pi_e_J=shiftdim(pi_e_J,-2); % Move to third dimension

% n-Monotonicity
level1ii=round(linspace(1,n_a,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

% Grid interpolation
% vfoptions.ngridinterp=9;
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=vfoptions.ngridinterp*2+3; % total number of aprime points we end up looking at in second layer
aprime_grid=interp1(1:1:N_a,a_grid,linspace(1,N_a,N_a+(N_a-1)*n2short));
n2aprime=length(aprime_grid);

% For debugging, uncomment next two lines, with this 'aprime_grid' you
% should get exact same value fn as without interpolation (as it doesn't
% really interpolate, it just repeats points)
% aprime_grid=repelem(a_grid,1+n2short,1);
% aprime_grid=aprime_grid(1:(N_a+(N_a-1)*n2short));

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);
TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')

    if vfoptions.lowmemory==0
        midpoints_Nj=zeros(N_d2,1,N_a,N_semiz*N_z,N_e,'gpuArray');
        midpointsT_Nj=zeros(N_d2,1,N_a,N_semiz*N_z,N_e,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d2, n_bothz, n_e, d2_gridvals, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, n_d2, n_bothz, n_e, d2_gridvals, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1);
        % Treat standard problem as just being the first layer
        [~,maxindex1]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],2);

        % Just keep the 'midpoint' version of maxindex1 [as GI]
        midpoints_Nj(:,1,level1ii,:,:)=maxindex1;

        % v's own coarse argmax at the level-1 stations (full aprime grid)
        [~,maxindexT1]=max(TemptationMatrix_ii,[],2);
        midpointsT_Nj(:,1,level1ii,:,:)=maxindexT1;

        % Second level based on monotonicity
        maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            % v's coarse argmax over the FULL aprime grid for these a (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, n_d2, n_bothz, n_e, d2_gridvals, a_grid, a_grid(curraindex), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1);
            [~,maxindexT]=max(TemptationMatrix_full,[],2);
            midpointsT_Nj(:,1,curraindex,:,:)=maxindexT;
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,ii,:,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is n_d-by-1-by-n_bothz-by-n_e
                aprimeindexes=loweredge+(0:1:maxgap(ii));
                % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_bothz-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d2, n_bothz, n_e, d2_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,6);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, n_d2, n_bothz, n_e, d2_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,6);
                [~,maxindex]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],2);
                midpoints_Nj(:,1,curraindex,:,:)=maxindex+(loweredge-1);
            else
                loweredge=maxindex1(:,1,ii,:,:);
                midpoints_Nj(:,1,curraindex,:,:)=repelem(loweredge,1,1,length(curraindex),1,1); % unfortunately doesn't autofill
            end
        end

        % Turn this into the 'midpoint'
        midpoints_Nj=max(min(midpoints_Nj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
        % midpoint is n_d-1-by-n_a-by-n_z-by-n_e
        aprimeindexes=(midpoints_Nj+(midpoints_Nj-1)*n2short)+(-n2short-1:1:1+n2short); % aprime points either side of midpoint
        % aprime possibilities are n_d-by-n2long-by-n_a-by-n_z-by-n_e
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn,n_d2,n_bothz,n_e,d2_gridvals,aprime_grid(aprimeindexes),a_grid,bothz_gridvals_J(:,:,N_j),e_gridvals_J(:,:,N_j),ReturnFnParamsCell,2);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn,n_d2,n_bothz,n_e,d2_gridvals,aprime_grid(aprimeindexes),a_grid,bothz_gridvals_J(:,:,N_j),e_gridvals_J(:,:,N_j),TemptationFnParamsCell,2);
        Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
        [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
        % Most-tempting term: fine refinement of v around v's own coarse argmax
        midpointsT_Nj=max(min(midpointsT_Nj,n_a-1),2);
        aprimeindexesT=(midpointsT_Nj+(midpointsT_Nj-1)*n2short)+(-n2short-1:1:1+n2short);
        TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn,n_d2,n_bothz,n_e,d2_gridvals,aprime_grid(aprimeindexesT),a_grid,bothz_gridvals_J(:,:,N_j),e_gridvals_J(:,:,N_j),TemptationFnParamsCell,2);
        MostTempting=max(TemptationMatrix_Tii,[],1);
        V(:,:,:,N_j)=shiftdim(Vtempii-MostTempting,1);
        d_ind=rem(maxindexL2-1,N_d2)+1;
        allind=d_ind+N_d2*aind+N_d2*N_a*bothzind+N_d2*N_a*N_bothz*eind; % midpoint is n_d-by-1-by-n_a-by-n_z-by-n_e
        Policy(1,:,:,:,N_j)=d_ind; % d2
        Policy(2,:,:,:,N_j)=shiftdim(squeeze(midpoints_Nj(allind)),-1); % midpoint
        Policy(3,:,:,:,N_j)=shiftdim(ceil(maxindexL2/N_d2),-1); % aprimeL2ind

        % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
        L2offset = ceil(maxindexL2/N_d2);
        linidx_lower = d_ind                   + N_d2*n2long*aind + N_d2*n2long*N_a*bothzind + N_d2*n2long*N_a*N_bothz*eind;
        linidx_upper = d_ind + N_d2*(n2long-1) + N_d2*n2long*aind + N_d2*n2long*N_a*bothzind + N_d2*n2long*N_a*N_bothz*eind;
        isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
        isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
        inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
        inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
        Policy(4,:,:,:,N_j) = shiftdim(squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper)),-1);

    elseif vfoptions.lowmemory==1

        midpoints_Nj=zeros(N_d2,1,N_a,N_semiz*N_z,'gpuArray');
        midpointsT_Nj=zeros(N_d2,1,N_a,N_semiz*N_z,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            % n-Monotonicity
            ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d2, n_bothz, special_n_e, d2_gridvals, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,1);
            TemptationMatrix_ii_e=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, n_d2, n_bothz, special_n_e, d2_gridvals, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,1);
            % Treat standard problem as just being the first layer
            [~,maxindex1]=max(ReturnMatrix_ii_e+TemptationMatrix_ii_e,[],2);

            % Just keep the 'midpoint' version of maxindex1 [as GI]
            midpoints_Nj(:,1,level1ii,:)=maxindex1;

            % v's own coarse argmax at the level-1 stations (full aprime grid)
            [~,maxindexT1]=max(TemptationMatrix_ii_e,[],2);
            midpointsT_Nj(:,1,level1ii,:)=maxindexT1;

            % Second level based on monotonicity
            maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, n_d2, n_bothz, special_n_e, d2_gridvals, a_grid, a_grid(curraindex), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,1);
                [~,maxindexT]=max(TemptationMatrix_full,[],2);
                midpointsT_Nj(:,1,curraindex,:)=maxindexT;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d-by-1-by-n_bothz
                    aprimeindexes=loweredge+(0:1:maxgap(ii));
                    % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_bothz
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d2, n_bothz, special_n_e, d2_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,6);
                    TemptationMatrix_ii_e=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, n_d2, n_bothz, special_n_e, d2_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,6);
                    [~,maxindex]=max(ReturnMatrix_ii_e+TemptationMatrix_ii_e,[],2);
                    midpoints_Nj(:,1,curraindex,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(:,1,ii,:);
                    midpoints_Nj(:,1,curraindex,:)=repelem(loweredge,1,1,length(curraindex),1); % unfortunately doesn't autofill
                end
            end

            % Turn this into the 'midpoint'
            midpoints_Nj=max(min(midpoints_Nj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
            % midpoint is n_d-1-by-n_a-by-n_z
            aprimeindexes=(midpoints_Nj+(midpoints_Nj-1)*n2short)+(-n2short-1:1:1+n2short); % aprime points either side of midpoint
            % aprime possibilities are n_d-by-n2long-by-n_a-by-n_z
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn,n_d2,n_bothz,special_n_e,d2_gridvals,aprime_grid(aprimeindexes),a_grid,bothz_gridvals_J(:,:,N_j),e_val,ReturnFnParamsCell,2);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn,n_d2,n_bothz,special_n_e,d2_gridvals,aprime_grid(aprimeindexes),a_grid,bothz_gridvals_J(:,:,N_j),e_val,TemptationFnParamsCell,2);
            Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
            [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
            % Most-tempting term: fine refinement of v around v's own coarse argmax
            midpointsT_Nj=max(min(midpointsT_Nj,n_a-1),2);
            aprimeindexesT=(midpointsT_Nj+(midpointsT_Nj-1)*n2short)+(-n2short-1:1:1+n2short);
            TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn,n_d2,n_bothz,special_n_e,d2_gridvals,aprime_grid(aprimeindexesT),a_grid,bothz_gridvals_J(:,:,N_j),e_val,TemptationFnParamsCell,2);
            MostTempting=max(TemptationMatrix_Tii,[],1);
            V(:,:,e_c,N_j)=shiftdim(Vtempii-MostTempting,1);
            d_ind=rem(maxindexL2-1,N_d2)+1;
            allind=d_ind+N_d2*aind+N_d2*N_a*bothzind; % midpoint is n_d-by-1-by-n_a-by-n_z
            Policy(1,:,:,e_c,N_j)=d_ind; % d2
            Policy(2,:,:,e_c,N_j)=shiftdim(squeeze(midpoints_Nj(allind)),-1); % midpoint
            Policy(3,:,:,e_c,N_j)=shiftdim(ceil(maxindexL2/N_d2),-1); % aprimeL2ind

            % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
            L2offset = ceil(maxindexL2/N_d2);
            linidx_lower = d_ind                   + N_d2*n2long*aind + N_d2*n2long*N_a*bothzind;
            linidx_upper = d_ind + N_d2*(n2long-1) + N_d2*n2long*aind + N_d2*n2long*N_a*bothzind;
            isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
            isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
            inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
            inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
            Policy(4,:,:,e_c,N_j) = shiftdim(squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper)),-1);
        end

    elseif vfoptions.lowmemory==2 % outer z / inner e, vectorize semiz

        midpoints_Nj=zeros(N_d2,1,N_a,N_semiz,'gpuArray');
        midpointsT_Nj=zeros(N_d2,1,N_a,N_semiz,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

        for z_c=1:N_z
            semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
            z_valblock=bothz_gridvals_J(semizblock,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                % n-Monotonicity
                ReturnMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d2, [n_semiz,special_n_z], special_n_e, d2_gridvals, a_grid, a_grid(level1ii), z_valblock, e_val, ReturnFnParamsCell,1);
                TemptationMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, n_d2, [n_semiz,special_n_z], special_n_e, d2_gridvals, a_grid, a_grid(level1ii), z_valblock, e_val, TemptationFnParamsCell,1);
                % Treat standard problem as just being the first layer
                [~,maxindex1]=max(ReturnMatrix_ii_ze+TemptationMatrix_ii_ze,[],2);

                % Just keep the 'midpoint' version of maxindex1 [as GI]
                midpoints_Nj(:,1,level1ii,:)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full aprime grid)
                [~,maxindexT1]=max(TemptationMatrix_ii_ze,[],2);
                midpointsT_Nj(:,1,level1ii,:)=maxindexT1;

                % Second level based on monotonicity
                maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, n_d2, [n_semiz,special_n_z], special_n_e, d2_gridvals, a_grid, a_grid(curraindex), z_valblock, e_val, TemptationFnParamsCell,1);
                    [~,maxindexT]=max(TemptationMatrix_full,[],2);
                    midpointsT_Nj(:,1,curraindex,:)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is n_d-by-1-by-n_semiz
                        aprimeindexes=loweredge+(0:1:maxgap(ii));
                        % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_semiz
                        ReturnMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d2, [n_semiz,special_n_z], special_n_e, d2_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,6);
                        TemptationMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, n_d2, [n_semiz,special_n_z], special_n_e, d2_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, TemptationFnParamsCell,6);
                        [~,maxindex]=max(ReturnMatrix_ii_ze+TemptationMatrix_ii_ze,[],2);
                        midpoints_Nj(:,1,curraindex,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(:,1,ii,:);
                        midpoints_Nj(:,1,curraindex,:)=repelem(loweredge,1,1,length(curraindex),1); % unfortunately doesn't autofill
                    end
                end

                % Turn this into the 'midpoint'
                midpoints_Nj=max(min(midpoints_Nj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
                % midpoint is n_d-1-by-n_a-by-n_semiz
                aprimeindexes=(midpoints_Nj+(midpoints_Nj-1)*n2short)+(-n2short-1:1:1+n2short); % aprime points either side of midpoint
                % aprime possibilities are n_d-by-n2long-by-n_a-by-n_semiz
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn,n_d2,[n_semiz,special_n_z],special_n_e,d2_gridvals,aprime_grid(aprimeindexes),a_grid,z_valblock,e_val,ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn,n_d2,[n_semiz,special_n_z],special_n_e,d2_gridvals,aprime_grid(aprimeindexes),a_grid,z_valblock,e_val,TemptationFnParamsCell,2);
                Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_Nj=max(min(midpointsT_Nj,n_a-1),2);
                aprimeindexesT=(midpointsT_Nj+(midpointsT_Nj-1)*n2short)+(-n2short-1:1:1+n2short);
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn,n_d2,[n_semiz,special_n_z],special_n_e,d2_gridvals,aprime_grid(aprimeindexesT),a_grid,z_valblock,e_val,TemptationFnParamsCell,2);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                V(:,semizblock,e_c,N_j)=shiftdim(Vtempii-MostTempting,1);
                d_ind=rem(maxindexL2-1,N_d2)+1;
                allind=d_ind+N_d2*aind+N_d2*N_a*semizind; % midpoint is n_d-by-1-by-n_a-by-n_semiz
                Policy(1,:,semizblock,e_c,N_j)=d_ind; % d2
                Policy(2,:,semizblock,e_c,N_j)=shiftdim(squeeze(midpoints_Nj(allind)),-1); % midpoint
                Policy(3,:,semizblock,e_c,N_j)=shiftdim(ceil(maxindexL2/N_d2),-1); % aprimeL2ind

                % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
                L2offset = ceil(maxindexL2/N_d2);
                linidx_lower = d_ind                   + N_d2*n2long*aind + N_d2*n2long*N_a*semizind;
                linidx_upper = d_ind + N_d2*(n2long-1) + N_d2*n2long*aind + N_d2*n2long*N_a*semizind;
                isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
                isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
                inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
                inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
                Policy(4,:,semizblock,e_c,N_j) = shiftdim(squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper)),-1);
            end
        end

    elseif vfoptions.lowmemory==3 % joint bothz, inner e

        midpoints_Nj=zeros(N_d2,1,N_a,'gpuArray');
        midpointsT_Nj=zeros(N_d2,1,N_a,'gpuArray'); % v's own coarse argmax (for the most-tempting term)

        for z_c=1:N_bothz
            z_val=bothz_gridvals_J(z_c,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                % n-Monotonicity
                ReturnMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d2, special_n_bothz, special_n_e, d2_gridvals, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,1);
                TemptationMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, n_d2, special_n_bothz, special_n_e, d2_gridvals, a_grid, a_grid(level1ii), z_val, e_val, TemptationFnParamsCell,1);
                % Treat standard problem as just being the first layer
                [~,maxindex1]=max(ReturnMatrix_ii_ze+TemptationMatrix_ii_ze,[],2);

                % Just keep the 'midpoint' version of maxindex1 [as GI]
                midpoints_Nj(:,1,level1ii)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full aprime grid)
                [~,maxindexT1]=max(TemptationMatrix_ii_ze,[],2);
                midpointsT_Nj(:,1,level1ii)=maxindexT1;

                % Second level based on monotonicity
                maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, n_d2, special_n_bothz, special_n_e, d2_gridvals, a_grid, a_grid(curraindex), z_val, e_val, TemptationFnParamsCell,1);
                    [~,maxindexT]=max(TemptationMatrix_full,[],2);
                    midpointsT_Nj(:,1,curraindex)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,ii),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is n_d-by-1
                        aprimeindexes=loweredge+(0:1:maxgap(ii));
                        % aprime possibilities are n_d-by-maxgap(ii)+1
                        ReturnMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d2, special_n_bothz, special_n_e, d2_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,6);
                        TemptationMatrix_ii_ze=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, n_d2, special_n_bothz, special_n_e, d2_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, TemptationFnParamsCell,6);
                        [~,maxindex]=max(ReturnMatrix_ii_ze+TemptationMatrix_ii_ze,[],2);
                        midpoints_Nj(:,1,curraindex)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(:,1,ii);
                        midpoints_Nj(:,1,curraindex)=repelem(loweredge,1,1,length(curraindex)); % unfortunately doesn't autofill
                    end
                end

                % Turn this into the 'midpoint'
                midpoints_Nj=max(min(midpoints_Nj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
                % midpoint is n_d-1-by-n_a
                aprimeindexes=(midpoints_Nj+(midpoints_Nj-1)*n2short)+(-n2short-1:1:1+n2short); % aprime points either side of midpoint
                % aprime possibilities are n_d-by-n2long-by-n_a
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn,n_d2,special_n_bothz,special_n_e,d2_gridvals,aprime_grid(aprimeindexes),a_grid,z_val,e_val,ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn,n_d2,special_n_bothz,special_n_e,d2_gridvals,aprime_grid(aprimeindexes),a_grid,z_val,e_val,TemptationFnParamsCell,2);
                Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_Nj=max(min(midpointsT_Nj,n_a-1),2);
                aprimeindexesT=(midpointsT_Nj+(midpointsT_Nj-1)*n2short)+(-n2short-1:1:1+n2short);
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn,n_d2,special_n_bothz,special_n_e,d2_gridvals,aprime_grid(aprimeindexesT),a_grid,z_val,e_val,TemptationFnParamsCell,2);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                V(:,z_c,e_c,N_j)=shiftdim(Vtempii-MostTempting,1);
                d_ind=rem(maxindexL2-1,N_d2)+1;
                allind=d_ind+N_d2*aind; % midpoint is n_d-by-1-by-n_a
                Policy(1,:,z_c,e_c,N_j)=d_ind; % d2
                Policy(2,:,z_c,e_c,N_j)=shiftdim(squeeze(midpoints_Nj(allind)),-1); % midpoint
                Policy(3,:,z_c,e_c,N_j)=shiftdim(ceil(maxindexL2/N_d2),-1); % aprimeL2ind

                % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
                L2offset = ceil(maxindexL2/N_d2);
                linidx_lower = d_ind                   + N_d2*n2long*aind;
                linidx_upper = d_ind + N_d2*(n2long-1) + N_d2*n2long*aind;
                isInfLower = (Ftemp_ii(linidx_lower) == -Inf);
                isInfUpper = (Ftemp_ii(linidx_upper) == -Inf);
                inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
                inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
                Policy(4,:,z_c,e_c,N_j) = shiftdim(squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper)),-1);
            end
        end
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

            EVinterp_d2=interp1(a_grid,EV_d2,aprime_grid);

            % n-Monotonicity
            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,4);
            TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,4);
            entireRHS_d2ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii+DiscountFactorParamsVec*EV_d2;
            % Treat standard problem as just being the first layer
            [~,maxindex1]=max(entireRHS_d2ii,[],1); % no d1

            % Just keep the 'midpoint' version of maxindex1 [as GI]
            midpoints_jj(1,level1ii,:,:)=maxindex1;

            % v's own coarse argmax at the level-1 stations (full aprime grid)
            [~,maxindexT1]=max(TemptationMatrix_d2ii,[],1);
            midpointsT_jj(1,level1ii,:,:)=maxindexT1;

            % Second level based on monotonicity
            maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(curraindex), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,4);
                [~,maxindexT]=max(TemptationMatrix_full,[],1);
                midpointsT_jj(1,curraindex,:,:)=maxindexT;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-n_bothz-by-n_e
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are maxgap(ii)+1-by-1-by-n_bothz-by-n_e
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,5);
                    aprimez=aprimeindexes+N_a*bothzind;
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz,N_e]); % autoexpand level1iidiff(ii) in 2nd-dim
                    [~,maxindex]=max(entireRHS_ii,[],1);
                    midpoints_jj(1,curraindex,:,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(1,ii,:,:);
                    midpoints_jj(1,curraindex,:,:)=repelem(loweredge,1,length(curraindex),1); % unfortunately doesn't autofill
                end
            end

            % Turn maxindex into the 'midpoint'
            midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
            % midpoint is 1-by-n_a-by-n_bothz-by-n_e
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
            % aprime possibilities are n2long-by-n_a-by-n_bothz-by-n_e
            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, aprime_grid(aprimeindexes), a_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
            TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, aprime_grid(aprimeindexes), a_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,5);
            Ftemp_ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii;
            aprimez=aprimeindexes+n2aprime*bothzind; % the current aprime
            entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp_d2(aprimez),[n2long,N_a,N_bothz,N_e]);
            [Vtemp,maxindex]=max(entireRHS_ii,[],1);

            % Most-tempting term: fine refinement of v around v's own coarse argmax
            midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
            aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
            TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, aprime_grid(aprimeindexesT), a_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,5);
            MostTempting=max(TemptationMatrix_Tii,[],1);
            MostTempting_ford2_jj(:,:,:,d2_c)=shiftdim(MostTempting,1); % full (aprime-fine) for this d2

            V_ford2_jj(:,:,:,d2_c)=shiftdim(Vtemp,1);
            Policy_ford2_jj(:,:,:,d2_c)=shiftdim(maxindex,1);

            midpoint_ford2_jj(:,:,:,d2_c)=squeeze(midpoints_jj); % no d1

            % L2 flag for this d2
            isInfLower    = (Ftemp_ii(1,     :,:,:) == -Inf);
            isInfUpper    = (Ftemp_ii(n2long,:,:,:) == -Inf);
            inLowerStrict = (maxindex >= 2)         & (maxindex <= n2short+1);
            inUpperStrict = (maxindex >= n2short+3) & (maxindex <= n2long-1);
            PolicyL2flag_ford2_jj(:,:,:,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));

        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime-fine) most-tempting term
        Policy(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprimeL2_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy(2,:,:,:,N_j)=reshape(midpoint_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]); % midpoint
        Policy(3,:,:,:,N_j)=aprimeL2_ind; % aprimeL2ind
        Policy(4,:,:,:,N_j)=reshape(PolicyL2flag_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);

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

            EVinterp_d2=interp1(a_grid,EV_d2,aprime_grid);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);

                % n-Monotonicity
                ReturnMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,4);
                TemptationMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,4);
                entireRHS_d2ii=ReturnMatrix_d2iie+TemptationMatrix_d2iie+DiscountFactorParamsVec*EV_d2;
                % Treat standard problem as just being the first layer
                [~,maxindex1]=max(entireRHS_d2ii,[],1); % no d1

                % Just keep the 'midpoint' version of maxindex1 [as GI]
                midpoints_jj(1,level1ii,:,:)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full aprime grid)
                [~,maxindexT1]=max(TemptationMatrix_d2iie,[],1);
                midpointsT_jj(1,level1ii,:,:)=maxindexT1;

                % Second level based on monotonicity
                maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(curraindex), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,4);
                    [~,maxindexT]=max(TemptationMatrix_full,[],1);
                    midpointsT_jj(1,curraindex,:)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is 1-by-1-by-n_bothz
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        % aprime possibilities are maxgap(ii)+1-by-1-by-n_bothz
                        ReturnMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        TemptationMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,5);
                        aprimez=aprimeindexes+N_a*bothzind;
                        entireRHS_ii=ReturnMatrix_iie+TemptationMatrix_iie+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz]); % autoexpand level1iidiff(ii) in 2nd-dim
                        [~,maxindex]=max(entireRHS_ii,[],1);
                        midpoints_jj(1,curraindex,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(1,ii,:);
                        midpoints_jj(1,curraindex,:)=repelem(loweredge,1,length(curraindex),1); % unfortunately doesn't autofill
                    end
                end

                % Turn maxindex into the 'midpoint'
                midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
                % midpoint is 1-by-n_a-by-n_bothz
                aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
                % aprime possibilities are n2long-by-n_a-by-n_bothz
                ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, aprime_grid(aprimeindexes), a_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, aprime_grid(aprimeindexes), a_grid, bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,5);
                Ftemp_ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii;
                aprimez=aprimeindexes+n2aprime*bothzind; % the current aprime
                entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp_d2(aprimez),[n2long,N_a,N_bothz]);
                [Vtemp,maxindex]=max(entireRHS_ii,[],1);

                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
                aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, aprime_grid(aprimeindexesT), a_grid, bothz_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,5);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                MostTempting_ford2_jj(:,:,e_c,d2_c)=shiftdim(MostTempting,1); % full (aprime-fine) for this d2

                V_ford2_jj(:,:,e_c,d2_c)=shiftdim(Vtemp,1);
                Policy_ford2_jj(:,:,e_c,d2_c)=shiftdim(maxindex,1);

                midpoint_ford2_jj(:,:,e_c,d2_c)=squeeze(midpoints_jj); % no d1

                % L2 flag for this (d2, e_c)
                isInfLower    = (Ftemp_ii(1,     :,:) == -Inf);
                isInfUpper    = (Ftemp_ii(n2long,:,:) == -Inf);
                inLowerStrict = (maxindex >= 2)         & (maxindex <= n2short+1);
                inUpperStrict = (maxindex >= n2short+3) & (maxindex <= n2long-1);
                PolicyL2flag_ford2_jj(:,:,e_c,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));
            end

        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime-fine) most-tempting term
        Policy(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprimeL2_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy(2,:,:,:,N_j)=reshape(midpoint_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]); % midpoint
        Policy(3,:,:,:,N_j)=aprimeL2_ind; % aprimeL2ind
        Policy(4,:,:,:,N_j)=reshape(PolicyL2flag_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);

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

                EVinterp_d2z=interp1(a_grid,EV_d2z,aprime_grid);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);

                    % n-Monotonicity
                    ReturnMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, ReturnFnParamsCell,4);
                    TemptationMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, TemptationFnParamsCell,4);
                    entireRHS_d2ii=ReturnMatrix_d2iie+TemptationMatrix_d2iie+DiscountFactorParamsVec*EV_d2z;
                    % Treat standard problem as just being the first layer
                    [~,maxindex1]=max(entireRHS_d2ii,[],1); % no d1

                    % Just keep the 'midpoint' version of maxindex1 [as GI]
                    midpoints_jj(1,level1ii,:)=maxindex1;

                    % v's own coarse argmax at the level-1 stations (full aprime grid)
                    [~,maxindexT1]=max(TemptationMatrix_d2iie,[],1);
                    midpointsT_jj(1,level1ii,:)=maxindexT1;

                    % Second level based on monotonicity
                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                        TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(curraindex), z_valblock, e_val, TemptationFnParamsCell,4);
                        [~,maxindexT]=max(TemptationMatrix_full,[],1);
                        midpointsT_jj(1,curraindex,:)=maxindexT;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is 1-by-1-by-n_semiz
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            % aprime possibilities are maxgap(ii)+1-by-1-by-n_semiz
                            ReturnMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, TemptationFnParamsCell,5);
                            aprimez=aprimeindexes+N_a*semizind;
                            entireRHS_ii=ReturnMatrix_iie+TemptationMatrix_iie+DiscountFactorParamsVec*reshape(EV_d2z(aprimez),[(maxgap(ii)+1),1,N_semiz]); % autoexpand level1iidiff(ii) in 2nd-dim
                            [~,maxindex]=max(entireRHS_ii,[],1);
                            midpoints_jj(1,curraindex,:)=maxindex+(loweredge-1);
                        else
                            loweredge=maxindex1(1,ii,:);
                            midpoints_jj(1,curraindex,:)=repelem(loweredge,1,length(curraindex),1); % unfortunately doesn't autofill
                        end
                    end

                    % Turn maxindex into the 'midpoint'
                    midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
                    % midpoint is 1-by-n_a-by-n_semiz
                    aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
                    % aprime possibilities are n2long-by-n_a-by-n_semiz
                    ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, aprime_grid(aprimeindexes), a_grid, z_valblock, e_val, ReturnFnParamsCell,5);
                    TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, aprime_grid(aprimeindexes), a_grid, z_valblock, e_val, TemptationFnParamsCell,5);
                    Ftemp_ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii;
                    aprimez=aprimeindexes+n2aprime*semizind; % the current aprime
                    entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp_d2z(aprimez),[n2long,N_a,N_semiz]);
                    [Vtemp,maxindex]=max(entireRHS_ii,[],1);

                    % Most-tempting term: fine refinement of v around v's own coarse argmax
                    midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
                    aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
                    TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, aprime_grid(aprimeindexesT), a_grid, z_valblock, e_val, TemptationFnParamsCell,5);
                    MostTempting=max(TemptationMatrix_Tii,[],1);
                    MostTempting_ford2_jj(:,semizblock,e_c,d2_c)=shiftdim(MostTempting,1); % full (aprime-fine) for this d2

                    V_ford2_jj(:,semizblock,e_c,d2_c)=shiftdim(Vtemp,1);
                    Policy_ford2_jj(:,semizblock,e_c,d2_c)=shiftdim(maxindex,1);

                    midpoint_ford2_jj(:,semizblock,e_c,d2_c)=squeeze(midpoints_jj); % no d1

                    % L2 flag for this (d2, e_c)
                    isInfLower    = (Ftemp_ii(1,     :,:) == -Inf);
                    isInfUpper    = (Ftemp_ii(n2long,:,:) == -Inf);
                    inLowerStrict = (maxindex >= 2)         & (maxindex <= n2short+1);
                    inUpperStrict = (maxindex >= n2short+3) & (maxindex <= n2long-1);
                    PolicyL2flag_ford2_jj(:,semizblock,e_c,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));
                end
            end

        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime-fine) most-tempting term
        Policy(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprimeL2_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy(2,:,:,:,N_j)=reshape(midpoint_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]); % midpoint
        Policy(3,:,:,:,N_j)=aprimeL2_ind; % aprimeL2ind
        Policy(4,:,:,:,N_j)=reshape(PolicyL2flag_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);

    elseif vfoptions.lowmemory==3 % joint bothz, inner e
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d2_c,N_j));

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                EV_d2z=EV.*shiftdim(pi_bothz(z_c,:)',-1);
                EV_d2z(isnan(EV_d2z))=0; %multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
                EV_d2z=sum(EV_d2z,2);

                EVinterp_d2z=interp1(a_grid,EV_d2z,aprime_grid);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);

                    % n-Monotonicity
                    ReturnMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,4);
                    TemptationMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, TemptationFnParamsCell,4);
                    entireRHS_d2ii=ReturnMatrix_d2iie+TemptationMatrix_d2iie+DiscountFactorParamsVec*EV_d2z;
                    % Treat standard problem as just being the first layer
                    [~,maxindex1]=max(entireRHS_d2ii,[],1); % no d1

                    % Just keep the 'midpoint' version of maxindex1 [as GI]
                    midpoints_jj(1,level1ii)=maxindex1;

                    % v's own coarse argmax at the level-1 stations (full aprime grid)
                    [~,maxindexT1]=max(TemptationMatrix_d2iie,[],1);
                    midpointsT_jj(1,level1ii)=maxindexT1;

                    % Second level based on monotonicity
                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                        TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(curraindex), z_val, e_val, TemptationFnParamsCell,4);
                        [~,maxindexT]=max(TemptationMatrix_full,[],1);
                        midpointsT_jj(1,curraindex)=maxindexT;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is 1-by-1
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            % aprime possibilities are maxgap(ii)+1-by-1
                            ReturnMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, TemptationFnParamsCell,5);
                            entireRHS_ii=ReturnMatrix_iie+TemptationMatrix_iie+DiscountFactorParamsVec*reshape(EV_d2z(aprimeindexes),[(maxgap(ii)+1),1]); % autoexpand level1iidiff(ii) in 2nd-dim
                            [~,maxindex]=max(entireRHS_ii,[],1);
                            midpoints_jj(1,curraindex)=maxindex+(loweredge-1);
                        else
                            loweredge=maxindex1(1,ii,:);
                            midpoints_jj(1,curraindex)=repelem(loweredge,1,length(curraindex),1); % unfortunately doesn't autofill
                        end
                    end

                    % Turn maxindex into the 'midpoint'
                    midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
                    % midpoint is 1-by-n_a
                    aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
                    % aprime possibilities are n2long-by-n_a
                    ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, aprime_grid(aprimeindexes), a_grid, z_val, e_val, ReturnFnParamsCell,5);
                    TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, aprime_grid(aprimeindexes), a_grid, z_val, e_val, TemptationFnParamsCell,5);
                    Ftemp_ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii;
                    entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp_d2z(aprimeindexes),[n2long,N_a]);
                    [Vtemp,maxindex]=max(entireRHS_ii,[],1);

                    % Most-tempting term: fine refinement of v around v's own coarse argmax
                    midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
                    aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
                    TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, aprime_grid(aprimeindexesT), a_grid, z_val, e_val, TemptationFnParamsCell,5);
                    MostTempting=max(TemptationMatrix_Tii,[],1);
                    MostTempting_ford2_jj(:,z_c,e_c,d2_c)=shiftdim(MostTempting,1); % full (aprime-fine) for this d2

                    V_ford2_jj(:,z_c,e_c,d2_c)=shiftdim(Vtemp,1);
                    Policy_ford2_jj(:,z_c,e_c,d2_c)=shiftdim(maxindex,1);

                    midpoint_ford2_jj(:,z_c,e_c,d2_c)=squeeze(midpoints_jj); % no d1

                    % L2 flag for this (d2, e_c)
                    isInfLower    = (Ftemp_ii(1,     :) == -Inf);
                    isInfUpper    = (Ftemp_ii(n2long,:) == -Inf);
                    inLowerStrict = (maxindex >= 2)         & (maxindex <= n2short+1);
                    inUpperStrict = (maxindex >= n2short+3) & (maxindex <= n2long-1);
                    PolicyL2flag_ford2_jj(:,z_c,e_c,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));
                end
            end

        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,N_j)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime-fine) most-tempting term
        Policy(1,:,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprimeL2_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy(2,:,:,:,N_j)=reshape(midpoint_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]); % midpoint
        Policy(3,:,:,:,N_j)=aprimeL2_ind; % aprimeL2ind
        Policy(4,:,:,:,N_j)=reshape(PolicyL2flag_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);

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

            EVinterp_d2=interp1(a_grid,EV_d2,aprime_grid);

            % n-Monotonicity
            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,4);
            TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,4);
            entireRHS_d2ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii+DiscountFactorParamsVec*EV_d2;
            % Treat standard problem as just being the first layer
            [~,maxindex1]=max(entireRHS_d2ii,[],1); % no d1

            % Just keep the 'midpoint' version of maxindex1 [as GI]
            midpoints_jj(1,level1ii,:,:)=maxindex1;

            % v's own coarse argmax at the level-1 stations (full aprime grid)
            [~,maxindexT1]=max(TemptationMatrix_d2ii,[],1);
            midpointsT_jj(1,level1ii,:,:)=maxindexT1;

            % Second level based on monotonicity
            maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(curraindex), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,4);
                [~,maxindexT]=max(TemptationMatrix_full,[],1);
                midpointsT_jj(1,curraindex,:,:)=maxindexT;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d1-by-1-by-n_bothz-by-n_e
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_bothz-by-n_e
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,5);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,5);
                    aprimez=aprimeindexes+N_a*bothzind;
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz,N_e]); % autoexpand level1iidiff(ii) in 2nd-dim
                    [~,maxindex]=max(entireRHS_ii,[],1);
                    midpoints_jj(1,curraindex,:,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(1,ii,:,:);
                    midpoints_jj(1,curraindex,:,:)=repelem(loweredge,1,length(curraindex),1); % unfortunately doesn't autofill
                end
            end

            % Turn maxindex into the 'midpoint'
            midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
            % midpoint is 1-by-n_a-by-n_bothz-by-n_e
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
            % aprime possibilities are n2long-by-n_a-by-n_bothz-by-n_e
            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, aprime_grid(aprimeindexes), a_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,5);
            TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, aprime_grid(aprimeindexes), a_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,5);
            Ftemp_ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii;
            aprimez=aprimeindexes+n2aprime*bothzind; % the current aprime
            entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp_d2(aprimez),[n2long,N_a,N_bothz,N_e]);
            [Vtemp,maxindex]=max(entireRHS_ii,[],1);

            % Most-tempting term: fine refinement of v around v's own coarse argmax
            midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
            aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
            TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, n_e, d2_val, aprime_grid(aprimeindexesT), a_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,5);
            MostTempting=max(TemptationMatrix_Tii,[],1);
            MostTempting_ford2_jj(:,:,:,d2_c)=shiftdim(MostTempting,1); % full (aprime-fine) for this d2

            V_ford2_jj(:,:,:,d2_c)=shiftdim(Vtemp,1);
            Policy_ford2_jj(:,:,:,d2_c)=shiftdim(maxindex,1);

            midpoint_ford2_jj(:,:,:,d2_c)=squeeze(midpoints_jj); % no d1

            % L2 flag for this d2
            isInfLower    = (Ftemp_ii(1,     :,:,:) == -Inf);
            isInfUpper    = (Ftemp_ii(n2long,:,:,:) == -Inf);
            inLowerStrict = (maxindex >= 2)         & (maxindex <= n2short+1);
            inUpperStrict = (maxindex >= n2short+3) & (maxindex <= n2long-1);
            PolicyL2flag_ford2_jj(:,:,:,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));

        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,jj)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime-fine) most-tempting term
        Policy(1,:,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprimeL2_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy(2,:,:,:,jj)=reshape(midpoint_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]); % midpoint
        Policy(3,:,:,:,jj)=aprimeL2_ind; % aprimeL2ind
        Policy(4,:,:,:,jj)=reshape(PolicyL2flag_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);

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

            EVinterp_d2=interp1(a_grid,EV_d2,aprime_grid);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);

                % n-Monotonicity
                ReturnMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,4);
                TemptationMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,4);
                entireRHS_d2ii=ReturnMatrix_d2iie+TemptationMatrix_d2iie+DiscountFactorParamsVec*EV_d2;

                % Treat standard problem as just being the first layer
                [~,maxindex1]=max(entireRHS_d2ii,[],1); % no d1

                % Just keep the 'midpoint' version of maxindex1 [as GI]
                midpoints_jj(1,level1ii,:,:)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full aprime grid)
                [~,maxindexT1]=max(TemptationMatrix_d2iie,[],1);
                midpointsT_jj(1,level1ii,:,:)=maxindexT1;

                % Second level based on monotonicity
                maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(curraindex), bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,4);
                    [~,maxindexT]=max(TemptationMatrix_full,[],1);
                    midpointsT_jj(1,curraindex,:)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is 1-by-1-by-n_bothz
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        % aprime possibilities are maxgap(ii)+1-by-1-by-n_bothz
                        ReturnMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,5);
                        TemptationMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,5);
                        aprimez=aprimeindexes+N_a*bothzind;
                        entireRHS_ii=ReturnMatrix_iie+TemptationMatrix_iie+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz]); % autoexpand level1iidiff(ii) in 2nd-dim
                        [~,maxindex]=max(entireRHS_ii,[],1);
                        midpoints_jj(1,curraindex,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(1,ii,:);
                        midpoints_jj(1,curraindex,:)=repelem(loweredge,1,length(curraindex),1); % unfortunately doesn't autofill
                    end
                end

                % Turn maxindex into the 'midpoint'
                midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
                % midpoint is 1-by-n_a-by-n_bothz
                aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
                % aprime possibilities are n2long-by-n_a-by-n_bothz
                ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, aprime_grid(aprimeindexes), a_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,5);
                TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, aprime_grid(aprimeindexes), a_grid, bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,5);
                Ftemp_ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii;
                aprimez=aprimeindexes+n2aprime*bothzind; % the current aprime
                entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp_d2(aprimez),[n2long,N_a,N_bothz]);
                [Vtemp,maxindex]=max(entireRHS_ii,[],1);

                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
                aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, n_bothz, special_n_e, d2_val, aprime_grid(aprimeindexesT), a_grid, bothz_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,5);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                MostTempting_ford2_jj(:,:,e_c,d2_c)=shiftdim(MostTempting,1); % full (aprime-fine) for this d2

                V_ford2_jj(:,:,e_c,d2_c)=shiftdim(Vtemp,1);
                Policy_ford2_jj(:,:,e_c,d2_c)=shiftdim(maxindex,1);

                midpoint_ford2_jj(:,:,e_c,d2_c)=squeeze(midpoints_jj); % no d1

                % L2 flag for this (d2, e_c)
                isInfLower    = (Ftemp_ii(1,     :,:) == -Inf);
                isInfUpper    = (Ftemp_ii(n2long,:,:) == -Inf);
                inLowerStrict = (maxindex >= 2)         & (maxindex <= n2short+1);
                inUpperStrict = (maxindex >= n2short+3) & (maxindex <= n2long-1);
                PolicyL2flag_ford2_jj(:,:,e_c,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));
            end

        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,jj)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime-fine) most-tempting term
        Policy(1,:,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprimeL2_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy(2,:,:,:,jj)=reshape(midpoint_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]); % midpoint
        Policy(3,:,:,:,jj)=aprimeL2_ind; % aprimeL2ind
        Policy(4,:,:,:,jj)=reshape(PolicyL2flag_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);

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

                EVinterp_d2z=interp1(a_grid,EV_d2z,aprime_grid);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);

                    % n-Monotonicity
                    ReturnMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, ReturnFnParamsCell,4);
                    TemptationMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, TemptationFnParamsCell,4);
                    entireRHS_d2ii=ReturnMatrix_d2iie+TemptationMatrix_d2iie+DiscountFactorParamsVec*EV_d2z;

                    % Treat standard problem as just being the first layer
                    [~,maxindex1]=max(entireRHS_d2ii,[],1); % no d1

                    % Just keep the 'midpoint' version of maxindex1 [as GI]
                    midpoints_jj(1,level1ii,:)=maxindex1;

                    % v's own coarse argmax at the level-1 stations (full aprime grid)
                    [~,maxindexT1]=max(TemptationMatrix_d2iie,[],1);
                    midpointsT_jj(1,level1ii,:)=maxindexT1;

                    % Second level based on monotonicity
                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                        TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(curraindex), z_valblock, e_val, TemptationFnParamsCell,4);
                        [~,maxindexT]=max(TemptationMatrix_full,[],1);
                        midpointsT_jj(1,curraindex,:)=maxindexT;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is 1-by-1-by-n_semiz
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            % aprime possibilities are maxgap(ii)+1-by-1-by-n_semiz
                            ReturnMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, TemptationFnParamsCell,5);
                            aprimez=aprimeindexes+N_a*semizind;
                            entireRHS_ii=ReturnMatrix_iie+TemptationMatrix_iie+DiscountFactorParamsVec*reshape(EV_d2z(aprimez),[(maxgap(ii)+1),1,N_semiz]); % autoexpand level1iidiff(ii) in 2nd-dim
                            [~,maxindex]=max(entireRHS_ii,[],1);
                            midpoints_jj(1,curraindex,:)=maxindex+(loweredge-1);
                        else
                            loweredge=maxindex1(1,ii,:);
                            midpoints_jj(1,curraindex,:)=repelem(loweredge,1,length(curraindex),1); % unfortunately doesn't autofill
                        end
                    end

                    % Turn maxindex into the 'midpoint'
                    midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
                    % midpoint is 1-by-n_a-by-n_semiz
                    aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
                    % aprime possibilities are n2long-by-n_a-by-n_semiz
                    ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, aprime_grid(aprimeindexes), a_grid, z_valblock, e_val, ReturnFnParamsCell,5);
                    TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, aprime_grid(aprimeindexes), a_grid, z_valblock, e_val, TemptationFnParamsCell,5);
                    Ftemp_ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii;
                    aprimez=aprimeindexes+n2aprime*semizind; % the current aprime
                    entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp_d2z(aprimez),[n2long,N_a,N_semiz]);
                    [Vtemp,maxindex]=max(entireRHS_ii,[],1);

                    % Most-tempting term: fine refinement of v around v's own coarse argmax
                    midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
                    aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
                    TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, aprime_grid(aprimeindexesT), a_grid, z_valblock, e_val, TemptationFnParamsCell,5);
                    MostTempting=max(TemptationMatrix_Tii,[],1);
                    MostTempting_ford2_jj(:,semizblock,e_c,d2_c)=shiftdim(MostTempting,1); % full (aprime-fine) for this d2

                    V_ford2_jj(:,semizblock,e_c,d2_c)=shiftdim(Vtemp,1);
                    Policy_ford2_jj(:,semizblock,e_c,d2_c)=shiftdim(maxindex,1);

                    midpoint_ford2_jj(:,semizblock,e_c,d2_c)=squeeze(midpoints_jj); % no d1

                    % L2 flag for this (d2, e_c)
                    isInfLower    = (Ftemp_ii(1,     :,:) == -Inf);
                    isInfUpper    = (Ftemp_ii(n2long,:,:) == -Inf);
                    inLowerStrict = (maxindex >= 2)         & (maxindex <= n2short+1);
                    inUpperStrict = (maxindex >= n2short+3) & (maxindex <= n2long-1);
                    PolicyL2flag_ford2_jj(:,semizblock,e_c,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));
                end
            end

        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,jj)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime-fine) most-tempting term
        Policy(1,:,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprimeL2_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy(2,:,:,:,jj)=reshape(midpoint_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]); % midpoint
        Policy(3,:,:,:,jj)=aprimeL2_ind; % aprimeL2ind
        Policy(4,:,:,:,jj)=reshape(PolicyL2flag_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);

    elseif vfoptions.lowmemory==3 % joint bothz, inner e
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj));

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,jj);
                EV_d2z=EV.*shiftdim(pi_bothz(z_c,:)',-1);
                EV_d2z(isnan(EV_d2z))=0; %multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
                EV_d2z=sum(EV_d2z,2);

                EVinterp_d2z=interp1(a_grid,EV_d2z,aprime_grid);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);

                    % n-Monotonicity
                    ReturnMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,4);
                    TemptationMatrix_d2iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, TemptationFnParamsCell,4);
                    entireRHS_d2ii=ReturnMatrix_d2iie+TemptationMatrix_d2iie+DiscountFactorParamsVec*EV_d2z;

                    % Treat standard problem as just being the first layer
                    [~,maxindex1]=max(entireRHS_d2ii,[],1); % no d1

                    % Just keep the 'midpoint' version of maxindex1 [as GI]
                    midpoints_jj(1,level1ii)=maxindex1;

                    % v's own coarse argmax at the level-1 stations (full aprime grid)
                    [~,maxindexT1]=max(TemptationMatrix_d2iie,[],1);
                    midpointsT_jj(1,level1ii)=maxindexT1;

                    % Second level based on monotonicity
                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                        TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(curraindex), z_val, e_val, TemptationFnParamsCell,4);
                        [~,maxindexT]=max(TemptationMatrix_full,[],1);
                        midpointsT_jj(1,curraindex)=maxindexT;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is 1-by-1
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            % aprime possibilities are maxgap(ii)+1-by-1
                            ReturnMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            TemptationMatrix_iie=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, TemptationFnParamsCell,5);
                            entireRHS_ii=ReturnMatrix_iie+TemptationMatrix_iie+DiscountFactorParamsVec*reshape(EV_d2z(aprimeindexes),[(maxgap(ii)+1),1]); % autoexpand level1iidiff(ii) in 2nd-dim
                            [~,maxindex]=max(entireRHS_ii,[],1);
                            midpoints_jj(1,curraindex)=maxindex+(loweredge-1);
                        else
                            loweredge=maxindex1(1,ii,:);
                            midpoints_jj(1,curraindex)=repelem(loweredge,1,length(curraindex),1); % unfortunately doesn't autofill
                        end
                    end

                    % Turn maxindex into the 'midpoint'
                    midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
                    % midpoint is 1-by-n_a
                    aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
                    % aprime possibilities are n2long-by-n_a
                    ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, aprime_grid(aprimeindexes), a_grid, z_val, e_val, ReturnFnParamsCell,5);
                    TemptationMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, aprime_grid(aprimeindexes), a_grid, z_val, e_val, TemptationFnParamsCell,5);
                    Ftemp_ii=ReturnMatrix_d2ii+TemptationMatrix_d2ii;
                    entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp_d2z(aprimeindexes),[n2long,N_a]);
                    [Vtemp,maxindex]=max(entireRHS_ii,[],1);

                    % Most-tempting term: fine refinement of v around v's own coarse argmax
                    midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
                    aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
                    TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_e(TemptationFn, special_n_d2, special_n_bothz, special_n_e, d2_val, aprime_grid(aprimeindexesT), a_grid, z_val, e_val, TemptationFnParamsCell,5);
                    MostTempting=max(TemptationMatrix_Tii,[],1);
                    MostTempting_ford2_jj(:,z_c,e_c,d2_c)=shiftdim(MostTempting,1); % full (aprime-fine) for this d2

                    V_ford2_jj(:,z_c,e_c,d2_c)=shiftdim(Vtemp,1);
                    Policy_ford2_jj(:,z_c,e_c,d2_c)=shiftdim(maxindex,1);

                    midpoint_ford2_jj(:,z_c,e_c,d2_c)=squeeze(midpoints_jj); % no d1

                    % L2 flag for this (d2, e_c)
                    isInfLower    = (Ftemp_ii(1,     :) == -Inf);
                    isInfUpper    = (Ftemp_ii(n2long,:) == -Inf);
                    inLowerStrict = (maxindex >= 2)         & (maxindex <= n2short+1);
                    inUpperStrict = (maxindex >= n2short+3) & (maxindex <= n2long-1);
                    PolicyL2flag_ford2_jj(:,z_c,e_c,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));
                end
            end

        end
        % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
        [V_jj,maxindex]=max(V_ford2_jj,[],4); % max over d2
        V(:,:,:,jj)=V_jj-max(MostTempting_ford2_jj,[],4); % subtract the full (d2,aprime-fine) most-tempting term
        Policy(1,:,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
        maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
        aprimeL2_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
        Policy(2,:,:,:,jj)=reshape(midpoint_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]); % midpoint
        Policy(3,:,:,:,jj)=aprimeL2_ind; % aprimeL2ind
        Policy(4,:,:,:,jj)=reshape(PolicyL2flag_ford2_jj((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);

    end
end


%% Currently Policy(2,:) is the midpoint, and Policy(3,:) the second layer
% (which ranges -n2short-1:1:1+n2short). It is much easier to use later if
% we switch Policy(2,:) to 'lower grid point' and then have Policy(3,:)
% counting 0:nshort+1 up from this.
adjust=(Policy(3,:,:,:,:)<1+n2short+1); % if second layer is choosing below midpoint
Policy(2,:,:,:,:)=Policy(2,:,:,:,:)-adjust; % lower grid point
Policy(3,:,:,:,:)=Policy(3,:,:,:,:)-(n2short+1)*(~adjust); % from 1 (lower grid point) to 1+n2short+1 (upper grid point)

% Policy=squeeze(Policy(1,:,:,:,:)+N_d2*(Policy(2,:,:,:,:)-1)+N_d2*N_a*(Policy(3,:,:,:,:)-1)+N_d2*N_a*(n2short+2)*(Policy(4,:,:,:,:)-1));

end
