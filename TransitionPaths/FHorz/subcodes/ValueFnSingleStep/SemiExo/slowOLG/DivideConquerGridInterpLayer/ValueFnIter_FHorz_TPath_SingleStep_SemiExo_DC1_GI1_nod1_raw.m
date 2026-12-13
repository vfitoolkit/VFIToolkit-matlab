function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_DC1_GI1_nod1_raw(V,n_d2,n_a,n_z,n_semiz,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)

n_bothz=[n_semiz,n_z];

N_d2=prod(n_d2);
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);

% For semiz it turns out to be easier to go straight to constructing policy that stores d,d2,aprime seperately
Policy=zeros(3,N_a,N_semiz*N_z,N_j,'gpuArray'); % first dim indexes the optimal choice for d2,aprime and aprime2 (in GI layer)
PolicyL2flag=2*ones(1,N_a,N_semiz*N_z,N_j,'gpuArray'); % L2 flag: 1=all to lower, 2=usual, 3=all to upper
% THE THIRD OUTPUT is for vfoptions.localsearch, on a SEED sweep (vfoptions.localsearchseed, set by
% Step1): the COARSE aprime per (d2,a,bothz,j) that this raw builds its GI layer around, i.e. the
% clamped DC midpoint (midpoints_Nj, midpoints_jj per d2), in [N_d2,N_a,N_bothz,N_j]. Only built when
% asked for.
if nargout>2
    aprimeReferencePolicyNew=zeros(N_d2,N_a,N_semiz*N_z,N_j,'gpuArray');
end

%%
special_n_d2=ones(1,length(n_d2));

aind=gpuArray(0:1:N_a-1);
bothzind=shiftdim(gpuArray(0:1:N_bothz-1),-1);

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

% Preallocate
V_ford2_jj=zeros(N_a,N_semiz*N_z,N_d2,'gpuArray');
Policy_ford2_jj=zeros(N_a,N_semiz*N_z,N_d2,'gpuArray');
midpoint_ford2_jj=zeros(N_a,N_semiz*N_z,N_d2,'gpuArray');
PolicyL2flag_ford2_jj=2*ones(N_a,N_semiz*N_z,N_d2,'gpuArray');
% Preallocate
midpoints_jj=zeros(1,N_a,N_semiz*N_z,'gpuArray');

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


% lowmemory=1 loops over bothz (inside the loop over d2 for j<N_j; at j=N_j, which takes all of d2 at once,
% just over bothz), as ValueFnIter_FHorz_TPath_SingleStep_SemiExo_nod1_raw does (and as the fastOLG DC1_GI1
% nod1 raw does). It is BIT-IDENTICAL to lowmemory=0 (V, Policy and the third output): only the return
% matrices are built per bothz; EV and its interpolation are the same, taken once per d2 and sliced. To keep
% the DC search set the same, the level-1 pass runs over every bothz first and keeps maxindex1 for all of
% them, so maxgap is the same max over bothz (and d2 at j=N_j) as lowmemory=0 (a per-bothz maxgap, as the
% fastOLG DC1 raws use, would give a different search set); then the level-2 pass and the grid interpolation
% layer run per bothz. The midpoints are kept for all bothz (no bigger than V).
if vfoptions.lowmemory>=2
    error('vfoptions.lowmemory=2 not supported with semi-exogenous states')
end
if vfoptions.lowmemory==1
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
end

% Temporarily save the time period of V that is being replaced
Vtemp_j=V(:,:,N_j);

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);


if vfoptions.lowmemory==0
    midpoints_Nj=zeros(N_d2,1,N_a,N_semiz*N_z,'gpuArray');

    % n-Monotonicity
    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1(ReturnFn, n_d2, n_bothz, d2_gridvals, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), ReturnFnParamsCell,1);
    % Treat standard problem as just being the first layer
    [~,maxindex1]=max(ReturnMatrix_ii,[],2);

    % Just keep the 'midpoint' version of maxindex1 [as GI]
    midpoints_Nj(:,1,level1ii,:)=maxindex1;

    % Second level based on monotonicity
    maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
    for ii=1:(vfoptions.level1n-1)
        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
        if maxgap(ii)>0
            loweredge=min(maxindex1(:,1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
            % loweredge is n_d-by-1-by-n_z
            aprimeindexes=loweredge+(0:1:maxgap(ii));
            % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_z
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1(ReturnFn, n_d2, n_bothz, d2_gridvals, reshape(a_grid(aprimeindexes),size(aprimeindexes)), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), ReturnFnParamsCell,3);
            [~,maxindex]=max(ReturnMatrix_ii,[],2);
            midpoints_Nj(:,1,curraindex,:)=maxindex+(loweredge-1);
        else
            loweredge=maxindex1(:,1,ii,:);
            midpoints_Nj(:,1,curraindex,:)=repelem(loweredge,1,1,length(curraindex),1); % unfortunately doesn't autofill
        end
    end

    % Turn this into the 'midpoint'
    midpoints_Nj=max(min(midpoints_Nj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
    if nargout>2
        aprimeReferencePolicyNew(:,:,:,N_j)=reshape(midpoints_Nj,[N_d2,N_a,N_bothz]); % seed reference, see top
    end
    % midpoint is n_d-1-by-n_a-by-n_z
    aprimeindexes=(midpoints_Nj+(midpoints_Nj-1)*n2short)+(-n2short-1:1:1+n2short); % aprime points either side of midpoint
    % aprime possibilities are n_d-by-n2long-by-n_a-by-n_bothz
    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1(ReturnFn,n_d2,n_bothz,d2_gridvals,reshape(aprime_grid(aprimeindexes),size(aprimeindexes)),a_grid,bothz_gridvals_J(:,:,N_j),ReturnFnParamsCell,2);
    [Vtempii,maxindexL2]=max(ReturnMatrix_ii,[],1);
    V(:,:,N_j)=shiftdim(Vtempii,1);
    d_ind=rem(maxindexL2-1,N_d2)+1;
    allind=d_ind+N_d2*aind+N_d2*N_a*bothzind; % midpoint is n_d-by-1-by-n_a-by-n_bothz
    Policy(1,:,:,N_j)=d_ind; % d2
    Policy(2,:,:,N_j)=shiftdim(squeeze(midpoints_Nj(allind)),-1); % midpoint
    Policy(3,:,:,N_j)=shiftdim(ceil(maxindexL2/N_d2),-1); % aprimeL2ind

    % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
    L2offset = ceil(maxindexL2/N_d2);
    linidx_lower = d_ind                   + N_d2*n2long*aind + N_d2*n2long*N_a*bothzind;
    linidx_upper = d_ind + N_d2*(n2long-1) + N_d2*n2long*aind + N_d2*n2long*N_a*bothzind;
    isInfLower = (ReturnMatrix_ii(linidx_lower) == -Inf);
    isInfUpper = (ReturnMatrix_ii(linidx_upper) == -Inf);
    inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
    inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
    PolicyL2flag(1,:,:,N_j) = shiftdim(squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper)),-1);

elseif vfoptions.lowmemory==1
    midpoints_Nj=zeros(N_d2,1,N_a,N_semiz*N_z,'gpuArray');

    % n-Monotonicity, level 1 per bothz; maxindex1 is kept for all bothz, for the joint maxgap
    maxindex1=zeros(N_d2,1,vfoptions.level1n,N_bothz,'gpuArray');
    for z_c=1:N_bothz
        z_val=bothz_gridvals_J(z_c,:,N_j);
        ReturnMatrix_iiz=CreateReturnFnMatrix_Disc_DC1(ReturnFn, n_d2, special_n_bothz, d2_gridvals, a_grid, a_grid(level1ii), z_val, ReturnFnParamsCell,1);
        % Treat standard problem as just being the first layer
        [~,maxindex1_z]=max(ReturnMatrix_iiz,[],2);
        maxindex1(:,1,:,z_c)=maxindex1_z;
    end

    % Just keep the 'midpoint' version of maxindex1 [as GI]
    midpoints_Nj(:,1,level1ii,:)=maxindex1;

    % Second level based on monotonicity (maxgap over d2 and ALL bothz, as lowmemory=0)
    maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
    for ii=1:(vfoptions.level1n-1)
        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
        if maxgap(ii)>0
            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                loweredge=min(maxindex1(:,1,ii,z_c),n_a-maxgap(ii)); % maxindex1(ii,z_c), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is n_d-by-1
                aprimeindexes=loweredge+(0:1:maxgap(ii));
                % aprime possibilities are n_d-by-maxgap(ii)+1
                ReturnMatrix_iiz=CreateReturnFnMatrix_Disc_DC1(ReturnFn, n_d2, special_n_bothz, d2_gridvals, reshape(a_grid(aprimeindexes),size(aprimeindexes)), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, ReturnFnParamsCell,3);
                [~,maxindex]=max(ReturnMatrix_iiz,[],2);
                midpoints_Nj(:,1,curraindex,z_c)=maxindex+(loweredge-1);
            end
        else
            % No return matrix here, so all bothz at once, exactly as lowmemory=0
            loweredge=maxindex1(:,1,ii,:);
            midpoints_Nj(:,1,curraindex,:)=repelem(loweredge,1,1,length(curraindex),1); % unfortunately doesn't autofill
        end
    end

    % Turn this into the 'midpoint'
    midpoints_Nj=max(min(midpoints_Nj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
    if nargout>2
        aprimeReferencePolicyNew(:,:,:,N_j)=reshape(midpoints_Nj,[N_d2,N_a,N_bothz]); % seed reference, see top
    end
    for z_c=1:N_bothz
        z_val=bothz_gridvals_J(z_c,:,N_j);
        % midpoint is n_d-1-by-n_a, for this bothz
        aprimeindexes=(midpoints_Nj(:,1,:,z_c)+(midpoints_Nj(:,1,:,z_c)-1)*n2short)+(-n2short-1:1:1+n2short); % aprime points either side of midpoint
        % aprime possibilities are n_d-by-n2long-by-n_a
        ReturnMatrix_iiz=CreateReturnFnMatrix_Disc_DC1(ReturnFn,n_d2,special_n_bothz,d2_gridvals,reshape(aprime_grid(aprimeindexes),size(aprimeindexes)),a_grid,z_val,ReturnFnParamsCell,2);
        [Vtempii,maxindexL2]=max(ReturnMatrix_iiz,[],1);
        V(:,z_c,N_j)=reshape(Vtempii,[N_a,1]);
        d_ind=rem(maxindexL2-1,N_d2)+1;
        allind=d_ind+N_d2*aind+N_d2*N_a*(z_c-1); % midpoint is n_d-by-1-by-n_a-by-n_bothz
        Policy(1,:,z_c,N_j)=reshape(d_ind,[1,N_a]); % d2
        Policy(2,:,z_c,N_j)=reshape(midpoints_Nj(allind),[1,N_a]); % midpoint
        Policy(3,:,z_c,N_j)=reshape(ceil(maxindexL2/N_d2),[1,N_a]); % aprimeL2ind

        % L2 flag to later avoid -Inf ReturnFn (1=all to lower, 2=usual, 3=all to upper)
        L2offset = ceil(maxindexL2/N_d2);
        linidx_lower = d_ind                   + N_d2*n2long*aind;
        linidx_upper = d_ind + N_d2*(n2long-1) + N_d2*n2long*aind;
        isInfLower = (ReturnMatrix_iiz(linidx_lower) == -Inf);
        isInfUpper = (ReturnMatrix_iiz(linidx_upper) == -Inf);
        inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
        inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
        PolicyL2flag(1,:,z_c,N_j) = reshape(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper),[1,N_a]);
    end
end


%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    VKronNext_j=Vtemp_j; % Has been presaved before it was replaced
    Vtemp_j=V(:,:,jj); % Grab this before it is replaced/updated

    EV=VKronNext_j;

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj)); % reverse order

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % sum over z', leaving a singular second dimension

            EVinterp=interp1(a_grid,EV_d2,aprime_grid);

            % n-Monotonicity
            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d2, n_bothz, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,jj), ReturnFnParamsCell,4);
            entireRHS_d2ii=ReturnMatrix_d2ii+DiscountFactorParamsVec*EV_d2;
            % Treat standard problem as just being the first layer
            [~,maxindex1]=max(entireRHS_d2ii,[],1); % no d1

            % Just keep the 'midpoint' version of maxindex1 [as GI]
            midpoints_jj(1,level1ii,:,:)=maxindex1;

            % Second level based on monotonicity
            maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is 1-by-1-by-n_z
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    % aprime possibilities are maxgap(ii)+1-by-1-by-n_z
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d2, n_bothz, d2_val, reshape(a_grid(aprimeindexes),size(aprimeindexes)), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), ReturnFnParamsCell,5);
                    aprimez=aprimeindexes+N_a*bothzind;
                    entireRHS_ii=ReturnMatrix_ii+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz]); % autoexpand level1iidiff(ii) in 2nd-dim
                    [~,maxindex]=max(entireRHS_ii,[],1);
                    midpoints_jj(1,curraindex,:,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(1,ii,:);
                    midpoints_jj(1,curraindex,:,:)=repelem(loweredge,1,length(curraindex),1); % unfortunately doesn't autofill
                end
            end

            % Turn maxindex into the 'midpoint'
            midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
            if nargout>2
                aprimeReferencePolicyNew(d2_c,:,:,jj)=reshape(midpoints_jj,[1,N_a,N_bothz]); % seed reference, see top
            end
            % midpoint is 1-by-n_a-by-n_bothz
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
            % aprime possibilities are n2long-by-n_a-by-n_bothz
            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d2, n_bothz, d2_val, reshape(aprime_grid(aprimeindexes),size(aprimeindexes)), a_grid, bothz_gridvals_J(:,:,jj), ReturnFnParamsCell,5);
            aprimez=aprimeindexes+n2aprime*bothzind; % the current aprime
            entireRHS_ii=ReturnMatrix_d2ii+DiscountFactorParamsVec*reshape(EVinterp(aprimez),[n2long,N_a,N_bothz]);
            [Vtemp,maxindex]=max(entireRHS_ii,[],1);

            V_ford2_jj(:,:,d2_c)=shiftdim(Vtemp,1);
            Policy_ford2_jj(:,:,d2_c)=shiftdim(maxindex,1);

            allind=(1:1:N_a)+N_a*bothzind; % loweredge is 1-by-n_a-by-n_bothz
            midpoint_ford2_jj(:,:,d2_c)=squeeze(midpoints_jj(allind));

            % L2 flag for this d2
            isInfLower    = (ReturnMatrix_d2ii(1,     :,:) == -Inf);
            isInfUpper    = (ReturnMatrix_d2ii(n2long,:,:) == -Inf);
            inLowerStrict = (maxindex >= 2)         & (maxindex <= n2short+1);
            inUpperStrict = (maxindex >= n2short+3) & (maxindex <= n2long-1);
            PolicyL2flag_ford2_jj(:,:,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));

        end
    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj)); % reverse order

            % The same EV as lowmemory=0, for all bothz at once; sliced per bothz below
            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % sum over z', leaving a singular second dimension

            EVinterp=interp1(a_grid,EV_d2,aprime_grid);

            % n-Monotonicity, level 1 per bothz; maxindex1 is kept for all bothz, for the joint maxgap
            maxindex1=zeros(1,vfoptions.level1n,N_bothz,'gpuArray');
            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,jj);
                ReturnMatrix_d2iiz=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d2, special_n_bothz, d2_val, a_grid, a_grid(level1ii), z_val, ReturnFnParamsCell,4);
                entireRHS_d2iiz=ReturnMatrix_d2iiz+DiscountFactorParamsVec*EV_d2(:,1,z_c);
                % Treat standard problem as just being the first layer
                [~,maxindex1_z]=max(entireRHS_d2iiz,[],1); % no d1
                maxindex1(1,:,z_c)=maxindex1_z;
            end

            % Just keep the 'midpoint' version of maxindex1 [as GI]
            midpoints_jj(1,level1ii,:,:)=maxindex1;

            % Second level based on monotonicity (maxgap over ALL bothz, as lowmemory=0)
            maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    for z_c=1:N_bothz
                        z_val=bothz_gridvals_J(z_c,:,jj);
                        loweredge=min(maxindex1(1,ii,z_c),n_a-maxgap(ii)); % maxindex1(ii,z_c), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is 1-by-1
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        % aprime possibilities are maxgap(ii)+1-by-1
                        ReturnMatrix_iiz=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d2, special_n_bothz, d2_val, reshape(a_grid(aprimeindexes),size(aprimeindexes)), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, ReturnFnParamsCell,5);
                        entireRHS_iiz=ReturnMatrix_iiz+DiscountFactorParamsVec*reshape(EV_d2(aprimeindexes+N_a*(z_c-1)),[(maxgap(ii)+1),1]); % autoexpand level1iidiff(ii) in 2nd-dim
                        [~,maxindex]=max(entireRHS_iiz,[],1);
                        midpoints_jj(1,curraindex,z_c)=maxindex+(loweredge-1);
                    end
                else
                    % No return matrix here, so all bothz at once, exactly as lowmemory=0
                    loweredge=maxindex1(1,ii,:);
                    midpoints_jj(1,curraindex,:,:)=repelem(loweredge,1,length(curraindex),1); % unfortunately doesn't autofill
                end
            end

            % Turn maxindex into the 'midpoint'
            midpoints_jj=max(min(midpoints_jj,n_a-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
            if nargout>2
                aprimeReferencePolicyNew(d2_c,:,:,jj)=reshape(midpoints_jj,[1,N_a,N_bothz]); % seed reference, see top
            end
            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,jj);
                % midpoint is 1-by-n_a, for this bothz
                aprimeindexes=(midpoints_jj(1,:,z_c)+(midpoints_jj(1,:,z_c)-1)*n2short)+(-n2short-1:1:1+n2short)'; % aprime points either side of midpoint
                % aprime possibilities are n2long-by-n_a
                ReturnMatrix_d2iiz=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d2, special_n_bothz, d2_val, reshape(aprime_grid(aprimeindexes),size(aprimeindexes)), a_grid, z_val, ReturnFnParamsCell,5);
                entireRHS_iiz=ReturnMatrix_d2iiz+DiscountFactorParamsVec*reshape(EVinterp(aprimeindexes+n2aprime*(z_c-1)),[n2long,N_a]);
                [Vtemp,maxindex]=max(entireRHS_iiz,[],1);

                V_ford2_jj(:,z_c,d2_c)=reshape(Vtemp,[N_a,1]);
                Policy_ford2_jj(:,z_c,d2_c)=reshape(maxindex,[N_a,1]);

                midpoint_ford2_jj(:,z_c,d2_c)=reshape(midpoints_jj(1,:,z_c),[N_a,1]);

                % L2 flag for this d2
                isInfLower    = (ReturnMatrix_d2iiz(1,     :) == -Inf);
                isInfUpper    = (ReturnMatrix_d2iiz(n2long,:) == -Inf);
                inLowerStrict = (maxindex >= 2)         & (maxindex <= n2short+1);
                inUpperStrict = (maxindex >= n2short+3) & (maxindex <= n2long-1);
                PolicyL2flag_ford2_jj(:,z_c,d2_c) = reshape(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper),[N_a,1]);
            end
        end
    end
    % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
    [V_jj,maxindex]=max(V_ford2_jj,[],3); % max over d2
    V(:,:,jj)=V_jj;
    Policy(1,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
    maxindex=reshape(maxindex,[N_a*N_semiz*N_z,1]); % This is the value of d that corresponds, make it this shape for addition just below
    aprimeL2_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z)'+(N_a*N_semiz*N_z)*(maxindex-1)),[1,N_a,N_semiz*N_z]);
    Policy(2,:,:,jj)=reshape(midpoint_ford2_jj((1:1:N_a*N_semiz*N_z)'+(N_a*N_semiz*N_z)*(maxindex-1)),[1,N_a,N_semiz*N_z]); % midpoint
    Policy(3,:,:,jj)=aprimeL2_ind; % aprimeL2ind
    PolicyL2flag(1,:,:,jj)=reshape(PolicyL2flag_ford2_jj((1:1:N_a*N_semiz*N_z)'+(N_a*N_semiz*N_z)*(maxindex-1)),[1,N_a,N_semiz*N_z]);

end

%% Currently Policy(2,:) is the midpoint, and Policy(3,:) the second layer
% (which ranges -n2short-1:1:1+n2short). It is much easier to use later if
% we switch Policy(2,:) to 'lower grid point' and then have Policy(3,:)
% counting 0:nshort+1 up from this.
adjust=(Policy(3,:,:,:)<1+n2short+1); % if second layer is choosing below midpoint
Policy(2,:,:,:)=Policy(2,:,:,:)-adjust; % lower grid point
Policy(3,:,:,:)=adjust.*Policy(3,:,:,:)+(1-adjust).*(Policy(3,:,:,:)-n2short-1); % from 1 (lower grid point) to 1+n2short+1 (upper grid point)

Policy=[Policy; PolicyL2flag];

% Policy=squeeze(Policy(1,:,:,:)+N_d2*(Policy(2,:,:,:)-1)+N_d2*N_a*(Policy(3,:,:,:)-1)+N_d2*N_a*(n2short+2)*(PolicyL2flag-1));

end
