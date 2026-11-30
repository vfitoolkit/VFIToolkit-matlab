function [V, Policy]=ValueFnIter_FHorz_GulPesendorfer_DC1_GI1_nod_e_raw(n_a,n_z,n_e,N_j, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, TemptationFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, TemptationFnParamNames, vfoptions)
% Gul-Pesendorfer with divide-and-conquer plus the grid interpolation layer. The DC pass runs
% on the tempted objective u+v+beta*EV and produces the midpoints for the GI refinement; the
% most-tempting term is the max of v over the FINE grid (the choice set under GI), found by
% its own two-stage scheme: v's coarse argmax is computed EXACTLY over the full aprime grid
% (full-column temptation matrices one a-slab at a time -- never a window max, and no
% monotonicity assumption on v), then refined on the fine points around it. The most-tempting
% term is subtracted from V after the max.

N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(n_e);

V=zeros(N_a,N_z,N_e,N_j,'gpuArray');
Policy=zeros(3,N_a,N_z,N_e,N_j,'gpuArray'); % first dim indexes the optimal choice for aprime and aprime2 (in GI layer)
Policy(3,:,:,:,:)=2; % 1=all weight to lower coarse pt, 2=usual linear weights, 3=all weight to upper coarse pt
% When ReturnFn is -Inf on one of the course grid points, we will allow fine index between that and the neighbouring course grid point, but we use L2flag to record this and so later avoid that -Inf point when simulating/iteration

%%
if vfoptions.lowmemory>=1
    special_n_e=ones(1,length(n_e));
end
if vfoptions.lowmemory==2
    special_n_z=ones(1,length(n_z));
end

% Preallocate
if vfoptions.lowmemory==0
    midpoints_jj=zeros(1,N_a,N_z,N_e,'gpuArray');
    midpointsT_jj=zeros(1,N_a,N_z,N_e,'gpuArray'); % v's own coarse argmax (for the most-tempting term)
elseif vfoptions.lowmemory==1 % loops over e
    midpoints_jj=zeros(1,N_a,N_z,'gpuArray');
    midpointsT_jj=zeros(1,N_a,N_z,'gpuArray'); % v's own coarse argmax (for the most-tempting term)
elseif vfoptions.lowmemory==2 % loops over z,e
    midpoints_jj=zeros(1,N_a,'gpuArray');
    midpointsT_jj=zeros(1,N_a,'gpuArray'); % v's own coarse argmax (for the most-tempting term)
end

% n-Monotonicity
level1ii=round(linspace(1,n_a,vfoptions.level1n));
% level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

zind=shiftdim((0:1:N_z-1),-1);

% Grid interpolation
% vfoptions.ngridinterp=9;
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=vfoptions.ngridinterp*2+3; % total number of aprime points we end up looking at in second layer
aprime_grid=interp1(1:1:N_a,a_grid,linspace(1,N_a,N_a+(N_a-1)*n2short));
n2aprime=length(aprime_grid);

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, N_j);
TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames, N_j);

pi_e_J=shiftdim(pi_e_J,-2); % Move to third dimension

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1);

        %Calc the max and it's index
        [~,maxindex1]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],1);

        % Just keep the 'midpoint' version of maxindex1 [as GI]
        midpoints_jj(1,level1ii,:,:)=maxindex1;

        % v's own coarse argmax at the level-1 stations (full aprime grid)
        [~,maxindexT1]=max(TemptationMatrix_ii,[],1);
        midpointsT_jj(1,level1ii,:,:)=maxindexT1;

        % Attempt for improved version
        maxgap=max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3);
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            % v's coarse argmax over the FULL aprime grid for these a (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, n_e, a_grid, a_grid(curraindex), z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1);
            [~,maxindexT]=max(TemptationMatrix_full,[],1);
            midpointsT_jj(1,curraindex,:,:)=maxindexT;
            if maxgap(ii)>0
                loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is 1-by-1-by-n_z-by-n_e
                aprimeindexes=loweredge+(0:1:maxgap(ii))';
                % aprime possibilities are maxgap(ii)+1-by-1-by-n_z-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,2);
                [~,maxindex]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],1);
                midpoints_jj(1,curraindex,:,:)=maxindex+loweredge-1;
            else
                loweredge=maxindex1(1,ii,:,:);
                midpoints_jj(1,curraindex,:,:)=repelem(loweredge,1,length(curraindex),1,1);
            end
        end

        % Turn this into the 'midpoint'
        midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
        % midpoint is 1-by-n_a-by-n_z-by-n_e
        aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
        % aprime possibilities are n2long-by-n_a-by-n_z-by-n_e
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,N_j),e_gridvals_J(:,:,N_j),ReturnFnParamsCell,2);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,n_z,n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,N_j),e_gridvals_J(:,:,N_j),TemptationFnParamsCell,2);
        Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
        [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
        % Most-tempting term: fine refinement of v around v's own coarse argmax
        midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
        aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
        TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,n_z,n_e,aprime_grid(aprimeindexesT),a_grid,z_gridvals_J(:,:,N_j),e_gridvals_J(:,:,N_j),TemptationFnParamsCell,2);
        MostTempting=max(TemptationMatrix_Tii,[],1);
        V(:,:,:,N_j)=shiftdim(Vtempii-MostTempting,1);
        Policy(1,:,:,:,N_j)=shiftdim(squeeze(midpoints_jj),-1); % midpoint
        Policy(2,:,:,:,N_j)=shiftdim(maxindexL2,-1); % aprimeL2ind
        % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
        isInfLower    = (Ftemp_ii(1,     :,:,:) == -Inf);
        isInfUpper    = (Ftemp_ii(n2long,:,:,:) == -Inf);
        inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
        inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
        Policy(3,:,:,:,N_j) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            % n-Monotonicity
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, special_n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,1);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, special_n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,1);

            %Calc the max and it's index
            [~,maxindex1]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],1);

            % Just keep the 'midpoint' version of maxindex1 [as GI]
            midpoints_jj(1,level1ii,:)=maxindex1;

            % v's own coarse argmax at the level-1 stations (full aprime grid)
            [~,maxindexT1]=max(TemptationMatrix_ii,[],1);
            midpointsT_jj(1,level1ii,:)=maxindexT1;

            % Attempt for improved version
            maxgap=max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3);
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, special_n_e, a_grid, a_grid(curraindex), z_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,1);
                [~,maxindexT]=max(TemptationMatrix_full,[],1);
                midpointsT_jj(1,curraindex,:)=maxindexT;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-1-by-n_z
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are maxgap(ii)+1-by-1-by-n_z
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,2);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,2);
                    [~,maxindex]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],1);
                    midpoints_jj(1,curraindex,:)=maxindex+loweredge-1;
                else
                    loweredge=maxindex1(1,ii,:);
                    midpoints_jj(1,curraindex,:)=repelem(loweredge,1,length(curraindex),1);
                end
            end

            % Turn this into the 'midpoint'
            midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
            % midpoint is 1-by-n_a-by-n_z
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
            % aprime possibilities are n2long-by-n_a-by-n_z
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,N_j),e_val,ReturnFnParamsCell,2);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,N_j),e_val,TemptationFnParamsCell,2);
            Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
            [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
            % Most-tempting term: fine refinement of v around v's own coarse argmax
            midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
            aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
            TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,n_z,special_n_e,aprime_grid(aprimeindexesT),a_grid,z_gridvals_J(:,:,N_j),e_val,TemptationFnParamsCell,2);
            MostTempting=max(TemptationMatrix_Tii,[],1);
            V(:,:,e_c,N_j)=shiftdim(Vtempii-MostTempting,1);
            Policy(1,:,:,e_c,N_j)=shiftdim(squeeze(midpoints_jj),-1); % midpoint
            Policy(2,:,:,e_c,N_j)=shiftdim(maxindexL2,-1); % aprimeL2ind
            % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
            isInfLower    = (Ftemp_ii(1,     :,:) == -Inf);
            isInfUpper    = (Ftemp_ii(n2long,:,:) == -Inf);
            inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
            inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
            Policy(3,:,:,e_c,N_j) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
        end

    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                % n-Monotonicity
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, special_n_z, special_n_e, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,1);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, special_n_z, special_n_e, a_grid, a_grid(level1ii), z_val, e_val, TemptationFnParamsCell,1);

                %Calc the max and it's index
                [~,maxindex1]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],1);

                % Just keep the 'midpoint' version of maxindex1 [as GI]
                midpoints_jj(1,level1ii)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full aprime grid)
                [~,maxindexT1]=max(TemptationMatrix_ii,[],1);
                midpointsT_jj(1,level1ii)=maxindexT1;

                % Attempt for improved version
                maxgap=maxindex1(1,2:end)-maxindex1(1,1:end-1);
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, special_n_z, special_n_e, a_grid, a_grid(curraindex), z_val, e_val, TemptationFnParamsCell,1);
                    [~,maxindexT]=max(TemptationMatrix_full,[],1);
                    midpointsT_jj(1,curraindex)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is 1-by-1
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        % aprime possibilities are maxgap(ii)+1-by-1
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, special_n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,2);
                        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, special_n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, TemptationFnParamsCell,2);
                        [~,maxindex]=max(ReturnMatrix_ii+TemptationMatrix_ii,[],1);
                        midpoints_jj(1,curraindex)=maxindex+loweredge-1;
                    else
                        loweredge=maxindex1(1,ii);
                        midpoints_jj(1,curraindex)=repelem(loweredge,1,length(curraindex));
                    end
                end

                % Turn this into the 'midpoint'
                midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
                % midpoint is 1-by-n_a
                aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
                % aprime possibilities are n2long-by-n_a
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,special_n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_val,e_val,ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,special_n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_val,e_val,TemptationFnParamsCell,2);
                Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
                aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,special_n_z,special_n_e,aprime_grid(aprimeindexesT),a_grid,z_val,e_val,TemptationFnParamsCell,2);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                V(:,z_c,e_c,N_j)=shiftdim(Vtempii-MostTempting,1);
                Policy(1,:,z_c,e_c,N_j)=shiftdim(squeeze(midpoints_jj),-1); % midpoint
                Policy(2,:,z_c,e_c,N_j)=shiftdim(maxindexL2,-1); % aprimeL2ind
                % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
                isInfLower    = (Ftemp_ii(1,     :) == -Inf);
                isInfUpper    = (Ftemp_ii(n2long,:) == -Inf);
                inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
                inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
                Policy(3,:,z_c,e_c,N_j) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

            end
        end
    end
else
    % Using V_Jplus1
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    EV=sum(reshape(vfoptions.V_Jplus1,[N_a,N_z,N_e]).*pi_e_J(1,1,:,N_j+1),3); % Using V_Jplus1

    EVinf=(EV==-Inf);
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=EV*pi_z_J(:,:,N_j)';
    EV(EVinf*(pi_z_J(:,:,N_j)'>0)>0)=-Inf; % exact -Inf restoration
    EV=reshape(EV,[N_a,1,N_z]); % sum over z', leaving a singular second dimension


    if vfoptions.lowmemory==0
        % Interpolate EV over aprime_grid
        EVinterp=interp1(a_grid,EV,aprime_grid);
        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1);

        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV;

        % Calc the max and it's index
        [~,maxindex1]=max(entireRHS_ii,[],1);

        % Just keep the 'midpoint' version of maxindex1 [as GI]
        midpoints_jj(1,level1ii,:,:)=maxindex1;

        % v's own coarse argmax at the level-1 stations (full aprime grid)
        [~,maxindexT1]=max(TemptationMatrix_ii,[],1);
        midpointsT_jj(1,level1ii,:,:)=maxindexT1;

        % Attempt for improved version
        maxgap=max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3);
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            % v's coarse argmax over the FULL aprime grid for these a (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, n_e, a_grid, a_grid(curraindex), z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,1);
            [~,maxindexT]=max(TemptationMatrix_full,[],1);
            midpointsT_jj(1,curraindex,:,:)=maxindexT;
            if maxgap(ii)>0
                loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is 1-by-1-by-n_z-by-n_e
                aprimeindexes=loweredge+(0:1:maxgap(ii))';
                % aprime possibilities are maxgap(ii)+1-by-1-by-n_z-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), TemptationFnParamsCell,2);
                aprimez=aprimeindexes+N_a*zind;
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV(aprimez(:)),[maxgap(ii)+1,1,N_z,N_e]); % autoexpand level1iidiff(ii) in 2nd-dim
                [~,maxindex]=max(entireRHS_ii,[],1);
                midpoints_jj(1,curraindex,:,:)=maxindex+loweredge-1;
            else
                loweredge=maxindex1(1,ii,:,:);
                midpoints_jj(1,curraindex,:,:)=repelem(loweredge,1,length(curraindex),1,1);
            end
        end

        % Turn this into the 'midpoint'
        midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
        % midpoint is 1-by-n_a-by-n_z-by-n_e
        aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
        % aprime possibilities are n2long-by-n_a-by-n_z-by-n_e
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,N_j),e_gridvals_J(:,:,N_j),ReturnFnParamsCell,2);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,n_z,n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,N_j),e_gridvals_J(:,:,N_j),TemptationFnParamsCell,2);
        Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
        aprimez=aprimeindexes+n2aprime*zind;
        entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp(aprimez(:)),[n2long,N_a,N_z,N_e]);
        [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
        % Most-tempting term: fine refinement of v around v's own coarse argmax
        midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
        aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
        TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,n_z,n_e,aprime_grid(aprimeindexesT),a_grid,z_gridvals_J(:,:,N_j),e_gridvals_J(:,:,N_j),TemptationFnParamsCell,2);
        MostTempting=max(TemptationMatrix_Tii,[],1);
        V(:,:,:,N_j)=shiftdim(Vtempii-MostTempting,1);
        Policy(1,:,:,:,N_j)=shiftdim(squeeze(midpoints_jj),-1); % midpoint
        Policy(2,:,:,:,N_j)=shiftdim(maxindexL2,-1); % aprimeL2ind
        % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
        isInfLower    = (Ftemp_ii(1,     :,:,:) == -Inf);
        isInfUpper    = (Ftemp_ii(n2long,:,:,:) == -Inf);
        inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
        inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
        Policy(3,:,:,:,N_j) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);


    elseif vfoptions.lowmemory==1
        % Interpolate EV over aprime_grid
        EVinterp=interp1(a_grid,EV,aprime_grid);
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            % n-Monotonicity
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, special_n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,1);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, special_n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,1);

            entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV;

            % Calc the max and it's index
            [~,maxindex1]=max(entireRHS_ii,[],1);

            % Just keep the 'midpoint' version of maxindex1 [as GI]
            midpoints_jj(1,level1ii,:)=maxindex1;

            % v's own coarse argmax at the level-1 stations (full aprime grid)
            [~,maxindexT1]=max(TemptationMatrix_ii,[],1);
            midpointsT_jj(1,level1ii,:)=maxindexT1;

            % Attempt for improved version
            maxgap=max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3);
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, special_n_e, a_grid, a_grid(curraindex), z_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,1);
                [~,maxindexT]=max(TemptationMatrix_full,[],1);
                midpointsT_jj(1,curraindex,:)=maxindexT;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-1-by-n_z
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are maxgap(ii)+1-by-1-by-n_z
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,2);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,N_j), e_val, TemptationFnParamsCell,2);
                    aprimez=aprimeindexes+N_a*zind;
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV(aprimez(:)),[maxgap(ii)+1,1,N_z]); % autoexpand level1iidiff(ii) in 2nd-dim
                    [~,maxindex]=max(entireRHS_ii,[],1);
                    midpoints_jj(1,curraindex,:)=maxindex+loweredge-1;
                else
                    loweredge=maxindex1(1,ii,:);
                    midpoints_jj(1,curraindex,:)=repelem(loweredge,1,length(curraindex),1);
                end
            end

            % Turn this into the 'midpoint'
            midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
            % midpoint is 1-by-n_a-by-n_z
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
            % aprime possibilities are n2long-by-n_a-by-n_z
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,N_j),e_val,ReturnFnParamsCell,2);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,N_j),e_val,TemptationFnParamsCell,2);
            Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
            aprimez=aprimeindexes+n2aprime*zind;
            entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp(aprimez(:)),[n2long,N_a,N_z]);
            [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
            % Most-tempting term: fine refinement of v around v's own coarse argmax
            midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
            aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
            TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,n_z,special_n_e,aprime_grid(aprimeindexesT),a_grid,z_gridvals_J(:,:,N_j),e_val,TemptationFnParamsCell,2);
            MostTempting=max(TemptationMatrix_Tii,[],1);
            V(:,:,e_c,N_j)=shiftdim(Vtempii-MostTempting,1);
            Policy(1,:,:,e_c,N_j)=shiftdim(squeeze(midpoints_jj),-1); % midpoint
            Policy(2,:,:,e_c,N_j)=shiftdim(maxindexL2,-1); % aprimeL2ind
            % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
            isInfLower    = (Ftemp_ii(1,     :,:) == -Inf);
            isInfUpper    = (Ftemp_ii(n2long,:,:) == -Inf);
            inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
            inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
            Policy(3,:,:,e_c,N_j) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
        end

    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,N_j);
            EV_z=EV(:,:,z_c);
            EVinterp_z=interp1(a_grid,EV(:,:,z_c),aprime_grid(:)); % interpolate this shock only (lowmemory never holds every shock at once)
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                % n-Monotonicity
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, special_n_z, special_n_e, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,1);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, special_n_z, special_n_e, a_grid, a_grid(level1ii), z_val, e_val, TemptationFnParamsCell,1);

                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV_z;

                %Calc the max and it's index
                [~,maxindex1]=max(entireRHS_ii,[],1);

                % Just keep the 'midpoint' version of maxindex1 [as GI]
                midpoints_jj(1,level1ii)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full aprime grid)
                [~,maxindexT1]=max(TemptationMatrix_ii,[],1);
                midpointsT_jj(1,level1ii)=maxindexT1;

                % Attempt for improved version
                maxgap=maxindex1(1,2:end)-maxindex1(1,1:end-1);
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, special_n_z, special_n_e, a_grid, a_grid(curraindex), z_val, e_val, TemptationFnParamsCell,1);
                    [~,maxindexT]=max(TemptationMatrix_full,[],1);
                    midpointsT_jj(1,curraindex)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is 1-by-1
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        % aprime possibilities are maxgap(ii)+1-by-1
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, special_n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,2);
                        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, special_n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, TemptationFnParamsCell,2);
                        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV_z(aprimeindexes(:)); % autoexpand level1iidiff(ii) in 2nd-dim
                        [~,maxindex]=max(entireRHS_ii,[],1);
                        midpoints_jj(1,curraindex)=maxindex+loweredge-1;
                    else
                        loweredge=maxindex1(1,ii);
                        midpoints_jj(1,curraindex)=repelem(loweredge,1,length(curraindex));
                    end
                end

                % Turn this into the 'midpoint'
                midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
                % midpoint is 1-by-n_a
                aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
                % aprime possibilities are n2long-by-n_a
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,special_n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_val,e_val,ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,special_n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_val,e_val,TemptationFnParamsCell,2);
                Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp_z(aprimeindexes(:)),[n2long,N_a]);
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
                aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,special_n_z,special_n_e,aprime_grid(aprimeindexesT),a_grid,z_val,e_val,TemptationFnParamsCell,2);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                V(:,z_c,e_c,N_j)=shiftdim(Vtempii-MostTempting,1);
                Policy(1,:,z_c,e_c,N_j)=shiftdim(squeeze(midpoints_jj),-1); % midpoint
                Policy(2,:,z_c,e_c,N_j)=shiftdim(maxindexL2,-1); % aprimeL2ind
                % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
                isInfLower    = (Ftemp_ii(1,     :) == -Inf);
                isInfUpper    = (Ftemp_ii(n2long,:) == -Inf);
                inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
                inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
                Policy(3,:,z_c,e_c,N_j) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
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

    EV=sum(V(:,:,:,jj+1).*pi_e_J(1,1,:,jj+1),3);

    EVinf=(EV==-Inf);
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=EV*pi_z_J(:,:,jj)';
    EV(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
    EV=reshape(EV,[N_a,1,N_z]); % sum over z', leaving a singular second dimension


    if vfoptions.lowmemory==0
        % Interpolate EV over aprime_grid
        EVinterp=interp1(a_grid,EV,aprime_grid);
        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,1);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,1);

        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV;

        %Calc the max and it's index
        [~,maxindex1]=max(entireRHS_ii,[],1);

        % Just keep the 'midpoint' version of maxindex1 [as GI]
        midpoints_jj(1,level1ii,:,:)=maxindex1;

        % v's own coarse argmax at the level-1 stations (full aprime grid)
        [~,maxindexT1]=max(TemptationMatrix_ii,[],1);
        midpointsT_jj(1,level1ii,:,:)=maxindexT1;

        % Attempt for improved version
        maxgap=max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3);
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            % v's coarse argmax over the FULL aprime grid for these a (never just the window)
            TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, n_e, a_grid, a_grid(curraindex), z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,1);
            [~,maxindexT]=max(TemptationMatrix_full,[],1);
            midpointsT_jj(1,curraindex,:,:)=maxindexT;
            if maxgap(ii)>0
                loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is 1-by-1-by-n_z-by-n_e
                aprimeindexes=loweredge+(0:1:maxgap(ii))';
                % aprime possibilities are maxgap(ii)+1-by-1-by-n_z-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), TemptationFnParamsCell,2);
                aprimez=aprimeindexes+N_a*zind;
                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV(aprimez(:)),[maxgap(ii)+1,1,N_z,N_e]); % autoexpand level1iidiff(ii) in 2nd-dim
                [~,maxindex]=max(entireRHS_ii,[],1);
                midpoints_jj(1,curraindex,:,:)=maxindex+loweredge-1;
            else % maxgap(ii)==0
                loweredge=maxindex1(1,ii,:,:);
                midpoints_jj(1,curraindex,:,:)=repelem(loweredge,1,length(curraindex),1,1);
            end
        end

        % Turn this into the 'midpoint'
        midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
        % midpoint is 1-by-n_a-by-n_z-by-n_e
        aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
        % aprime possibilities are n2long-by-n_a-by-n_z-by-n_e
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,jj),e_gridvals_J(:,:,jj),ReturnFnParamsCell,2);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,n_z,n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,jj),e_gridvals_J(:,:,jj),TemptationFnParamsCell,2);
        Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
        aprimez=aprimeindexes+n2aprime*zind;
        entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp(aprimez(:)),[n2long,N_a,N_z,N_e]);
        [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
        % Most-tempting term: fine refinement of v around v's own coarse argmax
        midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
        aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
        TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,n_z,n_e,aprime_grid(aprimeindexesT),a_grid,z_gridvals_J(:,:,jj),e_gridvals_J(:,:,jj),TemptationFnParamsCell,2);
        MostTempting=max(TemptationMatrix_Tii,[],1);
        V(:,:,:,jj)=shiftdim(Vtempii-MostTempting,1);
        Policy(1,:,:,:,jj)=shiftdim(squeeze(midpoints_jj),-1); % midpoint
        Policy(2,:,:,:,jj)=shiftdim(maxindexL2,-1); % aprimeL2ind
        % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
        isInfLower    = (Ftemp_ii(1,     :,:,:) == -Inf);
        isInfUpper    = (Ftemp_ii(n2long,:,:,:) == -Inf);
        inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
        inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
        Policy(3,:,:,:,jj) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

    elseif vfoptions.lowmemory==1
        % Interpolate EV over aprime_grid
        EVinterp=interp1(a_grid,EV,aprime_grid);
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);
            % n-Monotonicity
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, special_n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,1);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, special_n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,1);

            entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV;

            %Calc the max and it's index
            [~,maxindex1]=max(entireRHS_ii,[],1);

            % Just keep the 'midpoint' version of maxindex1 [as GI]
            midpoints_jj(1,level1ii,:)=maxindex1;

            % v's own coarse argmax at the level-1 stations (full aprime grid)
            [~,maxindexT1]=max(TemptationMatrix_ii,[],1);
            midpointsT_jj(1,level1ii,:)=maxindexT1;

            % Attempt for improved version
            maxgap=max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3);
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, special_n_e, a_grid, a_grid(curraindex), z_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,1);
                [~,maxindexT]=max(TemptationMatrix_full,[],1);
                midpointsT_jj(1,curraindex,:)=maxindexT;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-1-by-n_z
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are maxgap(ii)+1-by-1-by-n_z
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,2);
                    TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,jj), e_val, TemptationFnParamsCell,2);
                    aprimez=aprimeindexes+N_a*zind;
                    entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*reshape(EV(aprimez(:)),[maxgap(ii)+1,1,N_z]); % autoexpand level1iidiff(ii) in 2nd-dim
                    [~,maxindex]=max(entireRHS_ii,[],1);
                    midpoints_jj(1,curraindex,:)=maxindex+loweredge-1;
                else % maxgap(ii)==0
                    loweredge=maxindex1(1,ii,:);
                    midpoints_jj(1,curraindex,:)=repelem(loweredge,1,length(curraindex),1);
                end
            end

            % Turn this into the 'midpoint'
            midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
            % midpoint is 1-by-n_a-by-n_z
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
            % aprime possibilities are n2long-by-n_a-by-n_z
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,jj),e_val,ReturnFnParamsCell,2);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,jj),e_val,TemptationFnParamsCell,2);
            Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
            aprimez=aprimeindexes+n2aprime*zind;
            entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp(aprimez(:)),[n2long,N_a,N_z]);
            [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
            % Most-tempting term: fine refinement of v around v's own coarse argmax
            midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
            aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
            TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,n_z,special_n_e,aprime_grid(aprimeindexesT),a_grid,z_gridvals_J(:,:,jj),e_val,TemptationFnParamsCell,2);
            MostTempting=max(TemptationMatrix_Tii,[],1);
            V(:,:,e_c,jj)=shiftdim(Vtempii-MostTempting,1);
            Policy(1,:,:,e_c,jj)=shiftdim(squeeze(midpoints_jj),-1); % midpoint
            Policy(2,:,:,e_c,jj)=shiftdim(maxindexL2,-1); % aprimeL2ind
            % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
            isInfLower    = (Ftemp_ii(1,     :,:) == -Inf);
            isInfUpper    = (Ftemp_ii(n2long,:,:) == -Inf);
            inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
            inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
            Policy(3,:,:,e_c,jj) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

        end
    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,jj);
            EV_z=EV(:,:,z_c);
            EVinterp_z=interp1(a_grid,EV(:,:,z_c),aprime_grid(:)); % interpolate this shock only (lowmemory never holds every shock at once)
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                % n-Monotonicity
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, special_n_z, special_n_e, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,1);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, special_n_z, special_n_e, a_grid, a_grid(level1ii), z_val, e_val, TemptationFnParamsCell,1);

                entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV_z;

                %Calc the max and it's index
                [~,maxindex1]=max(entireRHS_ii,[],1);

                % Just keep the 'midpoint' version of maxindex1 [as GI]
                midpoints_jj(1,level1ii)=maxindex1;

                % v's own coarse argmax at the level-1 stations (full aprime grid)
                [~,maxindexT1]=max(TemptationMatrix_ii,[],1);
                midpointsT_jj(1,level1ii)=maxindexT1;

                % Attempt for improved version
                maxgap=maxindex1(1,2:end)-maxindex1(1,1:end-1);
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    % v's coarse argmax over the FULL aprime grid for these a (never just the window)
                    TemptationMatrix_full=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, special_n_z, special_n_e, a_grid, a_grid(curraindex), z_val, e_val, TemptationFnParamsCell,1);
                    [~,maxindexT]=max(TemptationMatrix_full,[],1);
                    midpointsT_jj(1,curraindex)=maxindexT;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is 1-by-1
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        % aprime possibilities are maxgap(ii)+1-by-1
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, special_n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,2);
                        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn, special_n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, TemptationFnParamsCell,2);
                        entireRHS_ii=ReturnMatrix_ii+TemptationMatrix_ii+DiscountFactorParamsVec*EV_z(aprimeindexes(:)); % autoexpand level1iidiff(ii) in 2nd-dim
                        [~,maxindex]=max(entireRHS_ii,[],1);
                        midpoints_jj(1,curraindex)=maxindex+(loweredge-1);
                    else % maxgap(ii)==0
                        loweredge=maxindex1(1,ii);
                        midpoints_jj(1,curraindex)=repelem(loweredge,1,length(curraindex));
                    end
                end

                % Turn this into the 'midpoint'
                midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
                % midpoint is 1-by-n_a
                aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
                % aprime possibilities are n2long-by-n_a
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,special_n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_val,e_val,ReturnFnParamsCell,2);
                TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,special_n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_val,e_val,TemptationFnParamsCell,2);
                Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
                % aprimez=aprimeindexes;
                entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp_z(aprimeindexes(:)),[n2long,N_a]);
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                % Most-tempting term: fine refinement of v around v's own coarse argmax
                midpointsT_jj=max(min(midpointsT_jj,n_a-1),2);
                aprimeindexesT=(midpointsT_jj+(midpointsT_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
                TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC1_nod_e(TemptationFn,special_n_z,special_n_e,aprime_grid(aprimeindexesT),a_grid,z_val,e_val,TemptationFnParamsCell,2);
                MostTempting=max(TemptationMatrix_Tii,[],1);
                V(:,z_c,e_c,jj)=shiftdim(Vtempii-MostTempting,1);
                Policy(1,:,z_c,e_c,jj)=shiftdim(squeeze(midpoints_jj),-1); % midpoint
                Policy(2,:,z_c,e_c,jj)=shiftdim(maxindexL2,-1); % aprimeL2ind
                % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
                isInfLower    = (Ftemp_ii(1,     :) == -Inf);
                isInfUpper    = (Ftemp_ii(n2long,:) == -Inf);
                inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
                inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
                Policy(3,:,z_c,e_c,jj) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

            end
        end
    end
end



% Currently Policy(1,:) is the midpoint, and Policy(2,:) the second layer
% (which ranges -n2short-1:1:1+n2short). It is much easier to use later if
% we switch Policy(1,:) to 'lower grid point' and then have Policy(2,:)
% counting 0:nshort+1 up from this.
adjust=(Policy(2,:,:,:,:)<1+n2short+1); % if second layer is choosing below midpoint
Policy(1,:,:,:,:)=Policy(1,:,:,:,:)-adjust; % lower grid point
Policy(2,:,:,:,:)=Policy(2,:,:,:,:)-(n2short+1)*(~adjust); % from 1 (lower grid point) to 1+n2short+1 (upper grid point)


end
