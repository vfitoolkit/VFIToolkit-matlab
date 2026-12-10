function [V,Policy]=ValueFnIter_FHorz_ResidAsset_DC1_GI1_raw(n_d,n_a,n_r,n_z,N_j, d_grid, a_grid, r_grid, z_gridvals_J, pi_z_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions)
% Divide-and-conquer and then a grid interpolation layer, on aprime (the standard endogenous state). With z (no e, no semiz).
% First layer: maximise on the coarse grid by divide-and-conquer (for each value of (r,z)), as in
% ValueFnIter_FHorz_ResidAsset_DC1_raw, but keeping the aprime for each d.
% Second layer: n2long fine aprime points around the first-layer choice. At a fine aprime, rprime is
% evaluated at that fine aprime and this period's z, rprime=rprimeFn(d,aprimefine,a,z), and the expectation
% over zprime of next period V is interpolated linearly in aprime (onto the fine grid) and then linearly in r
% (onto rprime).
% lowmemory=1 loops over z (the ReturnFn evaluations are done one z at a time).

N_d=prod(n_d);
N_a=prod(n_a);
N_r=prod(n_r);
N_z=prod(n_z);
d_gridvals=CreateGridvals(n_d,d_grid,1);

V=zeros(N_a*N_r*N_z,N_j,'gpuArray');
Policy=zeros(4,N_a*N_r*N_z,N_j,'gpuArray'); % d, aprime midpoint, aprimeL2ind, L2flag; rest of dimensions a,r,z
Policy(4,:,:)=2; % L2 flag: 1=all weight to lower coarse aprime, 2=usual linear weights, 3=all weight to upper coarse aprime

%%
r_grid=gpuArray(r_grid);
a_gridvals=CreateGridvals(n_a,a_grid,1);

% Grid interpolation
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=vfoptions.ngridinterp*2+3; % total number of aprime points we end up looking at in second layer
aprime_grid=interp1(1:1:n_a(1),a_gridvals,linspace(1,n_a(1),n_a(1)+(n_a(1)-1)*n2short));
N_aprime=length(aprime_grid);

% n-Monotonicity
level1ii=round(linspace(1,n_a,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

aprimeIndexes=repelem(repmat((1:1:N_a)',N_a*N_z,1),N_d,1); % aprime over (d,aprime,a,z)
zIndexes=repelem((1:1:N_z)',N_d*N_a*N_a,1); % z (this period) over (d,aprime,a,z)

% lowmemory: blocks of z for the ReturnFn evaluations
if vfoptions.lowmemory==0
    zblocks={1:1:N_z};
elseif vfoptions.lowmemory==1
    zblocks=num2cell(1:1:N_z);
else
    error('vfoptions.lowmemory can only be 0 or 1 for residual assets')
end

%% Iterate backwards through j.
for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);

    nocontinuation=(jj==N_j && ~isfield(vfoptions,'V_Jplus1'));
    if nocontinuation
        DiscountedEV=zeros(N_d,N_a,N_a,1,N_z,'gpuArray'); % no continuation value
    else
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        if jj==N_j
            EVpre=reshape(vfoptions.V_Jplus1,[N_a*N_r,N_z]);    % First, switch V_Jplus1 into Kron form
        else
            EVpre=reshape(V(:,jj+1),[N_a*N_r,N_z]);
        end
        % Expectation over zprime: EVpre is over (aprime,r,z)
        EVinf=(EVpre==-Inf);
        EVpre(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EVpre=EVpre*pi_z_J(:,:,jj)';
        EVpre(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration

        % Residual asset, on the coarse grid:
        % EVpre is over (aprime,r,z)
        % Need to convert to be over (d,aprime,a,z)
        [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_Case1(rprimeFn, n_d, n_a, n_r, n_z, d_gridvals, a_grid, r_grid, z_gridvals_J(:,:,jj), rprimeFnParamsCell);  % Note, is actually rprime_grid (but r_grid is anyway same for all ages)
        % Note: rprimeIndex is [N_d*N_a*N_a*N_z,1], and rprimeProbs is [N_d*N_a*N_a*N_z,1]

        % lower r index (size is N_d*N_a*N_a*N_z)
        fullindex=aprimeIndexes+N_a*(rprimeIndexes-1)+N_a*N_r*(zIndexes-1); % index for (a',r',z), as function of (d,a',a,z)
        Vindex1=EVpre(fullindex);
        % upper r index
        fullindex=aprimeIndexes+N_a*rprimeIndexes+N_a*N_r*(zIndexes-1); % index for (a',r',z), as function of (d,a',a,z)
        Vindex2=EVpre(fullindex);
        % So now we have expected next period value function, but with state (d,a',a,z)
        Vindex1=Vindex1.*rprimeProbs;
        Vindex1(rprimeProbs==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
        Vindex2=Vindex2.*(1-rprimeProbs);
        Vindex2(rprimeProbs==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
        EV=Vindex1+Vindex2;

        DiscountedEV=DiscountFactorParamsVec*reshape(EV,[N_d,N_a,N_a,1,N_z]); % (d,aprime,a,1,z)

        % Interpolate EVpre over aprime_grid, so it is over (aprimefine,r,z)
        EVpreinterp=interp1(a_gridvals,reshape(EVpre,[N_a,N_r*N_z]),aprime_grid); % [N_aprime,N_r*N_z]
    end

    for zb=1:length(zblocks)
        zinds=zblocks{zb};
        N_zb=length(zinds);
        z_vals=z_gridvals_J(zinds,:,jj);
        rzidx=reshape((0:1:N_r-1)'+N_r*(zinds-1),[N_r*N_zb,1]); % (r,z) of this block, already includes -1
        stateidx=reshape((1:1:N_a)'+N_a*rzidx',[N_a*N_r*N_zb,1]); % the (a,r,z) of this block
        zindglobal=shiftdim(zinds(:),-4); % [1,1,1,1,N_zb]
        aind=gpuArray(0:1:N_a*N_r*N_zb-1); % already includes -1; over (a,r,z) of this block

        % First layer: coarse grid, by divide-and-conquer
        midpoint=zeros(N_d,1,N_a,N_r,N_zb,'gpuArray');
        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_d, n_a, vfoptions.level1n, n_r, N_zb, d_gridvals, a_gridvals, a_gridvals(level1ii), r_grid, z_vals, ReturnFnParamsCell,1); % [N_d,N_aprime,level1n,N_r,N_zb]; Level=1

        entireRHS_ii=ReturnMatrix_ii+DiscountedEV(:,:,level1ii,1,zinds); % autofill 4th dim to N_r

        % aprime conditional on (d,1,a,r,z)
        [~,maxindex1]=max(entireRHS_ii,[],2);

        midpoint(:,1,level1ii,:,:)=maxindex1;

        % Attempt for improved version
        maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=(level1ii(ii)+1:1:level1ii(ii+1)-1)'; % just a
            asegind=shiftdim(curraindex,-2); % [1,1,level1iidiff(ii)]
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,ii,:,:),N_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is n_d-by-1-by-1-by-n_r-by-N_zb
                aprimeindexes=loweredge+(0:1:maxgap(ii));
                % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_r-by-N_zb
                ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_d, maxgap(ii)+1, level1iidiff(ii), n_r, N_zb, d_gridvals, reshape(a_gridvals(aprimeindexes),size(aprimeindexes)), a_gridvals(curraindex), r_grid, z_vals, ReturnFnParamsCell,3); % [N_d,maxgap+1,level1iidiff,N_r,N_zb]; Level=3
                daprimea=(1:1:N_d)'+N_d*(aprimeindexes-1)+N_d*N_a*(asegind-1)+N_d*N_a*N_a*(zindglobal-1); % [N_d,maxgap+1,level1iidiff,N_r,N_zb]; linear index into DiscountedEV [N_d,N_a,N_a,1,N_z]
                entireRHS_ii=ReturnMatrix_ii+DiscountedEV(daprimea);
                [~,maxindex]=max(entireRHS_ii,[],2); % just aprime
                midpoint(:,1,curraindex,:,:)=maxindex+(loweredge-1);
            else
                loweredge=maxindex1(:,1,ii,:,:);
                midpoint(:,1,curraindex,:,:)=repelem(loweredge,1,1,level1iidiff(ii),1,1);
            end
        end

        % Turn this into the 'midpoint'
        midpoint=max(min(midpoint,n_a(1)-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
        % midpoint is n_d-by-1-by-n_a-by-n_r-by-N_zb
        aprimeindexesfine=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short); % aprime points either side of midpoint, fine index
        % aprime possibilities are n_d-by-n2long-by-n_a-by-n_r-by-N_zb

        % Second layer: fine grid
        ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_d, n2long, n_a, n_r, N_zb, d_gridvals, aprime_grid(aprimeindexesfine), a_gridvals, r_grid, z_vals, ReturnFnParamsCell,2); % [N_d*n2long,N_a*N_r*N_zb]; Level=2

        if nocontinuation
            entireRHS_ii=ReturnMatrix_ii;
        else
            % rprime at the fine aprime
            [rprimeIndexesfine,rprimeProbsfine]=CreateResidualAssetFnMatrix_GI(rprimeFn, n_d, d_gridvals, aprime_grid(aprimeindexesfine), a_gridvals, z_vals, r_grid, rprimeFnParamsCell); % [N_d,n2long,N_a,N_r,N_zb]
            % lower and upper r index, into EVpreinterp [N_aprime,N_r*N_z]
            Vindex1=EVpreinterp(aprimeindexesfine+N_aprime*(rprimeIndexesfine-1)+N_aprime*N_r*(zindglobal-1));
            Vindex2=EVpreinterp(aprimeindexesfine+N_aprime*rprimeIndexesfine+N_aprime*N_r*(zindglobal-1));
            Vindex1=Vindex1.*rprimeProbsfine;
            Vindex1(rprimeProbsfine==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
            Vindex2=Vindex2.*(1-rprimeProbsfine);
            Vindex2(rprimeProbsfine==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
            EVfine=Vindex1+Vindex2; % [N_d,n2long,N_a,N_r,N_zb]

            entireRHS_ii=ReturnMatrix_ii+DiscountFactorParamsVec*reshape(EVfine,[N_d*n2long,N_a*N_r*N_zb]);
        end

        [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
        V(stateidx,jj)=shiftdim(Vtempii,1);
        d_ind=rem(maxindexL2-1,N_d)+1;
        allind=d_ind+N_d*aind; % midpoint is n_d-by-1-by-n_a-by-n_r-by-N_zb
        Policy(1,stateidx,jj)=d_ind; % d
        Policy(2,stateidx,jj)=reshape(midpoint(allind),[1,N_a*N_r*N_zb]); % aprime midpoint
        Policy(3,stateidx,jj)=ceil(maxindexL2/N_d); % aprimeL2ind
        % L2 flag: detect -Inf on the coarse aprime neighbour we'd put weight on (at chosen d)
        L2offset      = ceil(maxindexL2/N_d);
        linidx_lower  = d_ind                  + N_d*n2long*aind;
        linidx_upper  = d_ind + N_d*(n2long-1) + N_d*n2long*aind;
        isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
        isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
        inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
        inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
        Policy(4,stateidx,jj) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
    end
end


%% Currently Policy(2,:) is the midpoint, and Policy(3,:) the second layer index from 1 to n2long
% we switch Policy(2,:) to 'lower grid point' and then have Policy(3,:)
% counting 0:nshort+1 up from this.
adjust=(Policy(3,:,:)<1+n2short+1); % if second layer is choosing below midpoint
Policy(2,:,:)=Policy(2,:,:)-adjust; % lower grid point
Policy(3,:,:)=Policy(3,:,:)-(n2short+1)*(~adjust); % from 1 (lower grid point) to 1+n2short+1 (upper grid point)

end
