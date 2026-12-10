function [V,Policy]=ValueFnIter_FHorz_ResidAsset_GI1_noz_raw(n_d,n_a,n_r,N_j, d_grid, a_grid, r_grid, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions)
% Grid interpolation layer on aprime (the standard endogenous state). No exogenous state (no z, no e, no semiz).
% First layer: maximise on the coarse grid, exactly as in ValueFnIter_FHorz_ResidAsset_noz_raw.
% Second layer: n2long fine aprime points around the first-layer choice. At a fine aprime, rprime is
% evaluated at that fine aprime, rprime=rprimeFn(d,aprimefine,a), and next period V is interpolated
% linearly in aprime (onto the fine grid) and then linearly in r (onto rprime).

N_d=prod(n_d);
N_a=prod(n_a);
N_r=prod(n_r);
d_gridvals=CreateGridvals(n_d,d_grid,1);

V=zeros(N_a*N_r,N_j,'gpuArray');
Policy=zeros(4,N_a*N_r,N_j,'gpuArray'); % d, aprime midpoint, aprimeL2ind, L2flag; rest of dimensions a,r
Policy(4,:,:)=2; % L2 flag: 1=all weight to lower coarse aprime, 2=usual linear weights, 3=all weight to upper coarse aprime

%%
r_grid=gpuArray(r_grid);
a_gridvals=CreateGridvals(n_a,a_grid,1);

% Grid interpolation
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=vfoptions.ngridinterp*2+3; % total number of aprime points we end up looking at in second layer
aprime_grid=interp1(1:1:n_a(1),a_gridvals,linspace(1,n_a(1),n_a(1)+(n_a(1)-1)*n2short));
N_aprime=length(aprime_grid);

aind=gpuArray(0:1:N_a*N_r-1); % already includes -1; over (a,r)
aprimeIndexes=repelem(repmat((1:1:N_a)',N_a,1),N_d,1); % aprime over (d,aprime,a)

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
        DiscountedEV=zeros(N_d,N_a,N_a,'gpuArray'); % no continuation value
    else
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        if jj==N_j
            EVpre=reshape(vfoptions.V_Jplus1,[N_a,N_r]);    % First, switch V_Jplus1 into Kron form
        else
            EVpre=reshape(V(:,jj+1),[N_a,N_r]);
        end

        % Residual asset, on the coarse grid:
        % EVpre is over (aprime,r)
        % Need to convert to be over (d,aprime,a)
        [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_Case1(rprimeFn, n_d, n_a, n_r, 0, d_gridvals, a_grid, r_grid, [], rprimeFnParamsCell);  % Note, is actually rprime_grid (but r_grid is anyway same for all ages)
        % Note: rprimeIndex is [N_d*N_a*N_a,1], and rprimeProbs is [N_d*N_a*N_a,1]

        % lower r index (size is N_d*N_a*N_a)
        fullindex=aprimeIndexes+N_a*(rprimeIndexes-1); % index for (a',r'), as function of (d,a',a)
        Vindex1=EVpre(fullindex);
        % upper r index
        fullindex=aprimeIndexes+N_a*rprimeIndexes; % index for (a',r'), as function of (d,a',a)
        Vindex2=EVpre(fullindex);
        % So now we have next period value function, but with state (d,a',a)
        Vindex1=Vindex1.*rprimeProbs;
        Vindex1(rprimeProbs==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
        Vindex2=Vindex2.*(1-rprimeProbs);
        Vindex2(rprimeProbs==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
        EV=Vindex1+Vindex2;

        DiscountedEV=DiscountFactorParamsVec*reshape(EV,[N_d,N_a,N_a]); % (d,aprime,a)

        % Interpolate EVpre over aprime_grid, so it is over (aprimefine,r)
        EVpreinterp=interp1(a_gridvals,EVpre,aprime_grid); % [N_aprime,N_r]
    end

    % First layer: coarse grid
    ReturnMatrix=CreateReturnFnMatrix_ResidAsset_Disc_noz(ReturnFn, n_d, n_a, n_a, n_r, d_gridvals, a_gridvals, a_gridvals, r_grid, ReturnFnParamsCell,1); % [N_d,N_aprime,N_a,N_r]; Level=1

    entireRHS=ReturnMatrix+DiscountedEV; % autofill 4th dim to N_r

    % Calc the max and it's index
    [~,maxindex]=max(entireRHS,[],2);

    % Turn this into the 'midpoint'
    midpoint=max(min(maxindex,n_a(1)-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
    % midpoint is n_d-by-1-by-n_a-by-n_r
    aprimeindexesfine=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short); % aprime points either side of midpoint, fine index
    % aprime possibilities are n_d-by-n2long-by-n_a-by-n_r

    % Second layer: fine grid
    ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_noz(ReturnFn, n_d, n2long, n_a, n_r, d_gridvals, aprime_grid(aprimeindexesfine), a_gridvals, r_grid, ReturnFnParamsCell,2); % [N_d*n2long,N_a*N_r]; Level=2

    if nocontinuation
        entireRHS_ii=ReturnMatrix_ii;
    else
        % rprime at the fine aprime
        [rprimeIndexesfine,rprimeProbsfine]=CreateResidualAssetFnMatrix_GI_noz(rprimeFn, n_d, d_gridvals, aprime_grid(aprimeindexesfine), a_gridvals, r_grid, rprimeFnParamsCell); % [N_d,n2long,N_a,N_r]
        % lower and upper r index, into EVpreinterp [N_aprime,N_r]
        Vindex1=EVpreinterp(aprimeindexesfine+N_aprime*(rprimeIndexesfine-1));
        Vindex2=EVpreinterp(aprimeindexesfine+N_aprime*rprimeIndexesfine);
        Vindex1=Vindex1.*rprimeProbsfine;
        Vindex1(rprimeProbsfine==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
        Vindex2=Vindex2.*(1-rprimeProbsfine);
        Vindex2(rprimeProbsfine==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
        EVfine=Vindex1+Vindex2; % [N_d,n2long,N_a,N_r]

        entireRHS_ii=ReturnMatrix_ii+DiscountFactorParamsVec*reshape(EVfine,[N_d*n2long,N_a*N_r]);
    end

    [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
    V(:,jj)=shiftdim(Vtempii,1);
    d_ind=rem(maxindexL2-1,N_d)+1;
    allind=d_ind+N_d*aind; % midpoint is n_d-by-1-by-n_a-by-n_r
    Policy(1,:,jj)=d_ind; % d
    Policy(2,:,jj)=shiftdim(squeeze(midpoint(allind)),-1); % aprime midpoint
    Policy(3,:,jj)=shiftdim(ceil(maxindexL2/N_d),-1); % aprimeL2ind
    % L2 flag: detect -Inf on the coarse aprime neighbour we'd put weight on (at chosen d)
    L2offset      = ceil(maxindexL2/N_d);
    linidx_lower  = d_ind                  + N_d*n2long*aind;
    linidx_upper  = d_ind + N_d*(n2long-1) + N_d*n2long*aind;
    isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
    isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
    inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
    inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
    Policy(4,:,jj) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), -1);
end


%% Currently Policy(2,:) is the midpoint, and Policy(3,:) the second layer index from 1 to n2long
% we switch Policy(2,:) to 'lower grid point' and then have Policy(3,:)
% counting 0:nshort+1 up from this.
adjust=(Policy(3,:,:)<1+n2short+1); % if second layer is choosing below midpoint
Policy(2,:,:)=Policy(2,:,:)-adjust; % lower grid point
Policy(3,:,:)=Policy(3,:,:)-(n2short+1)*(~adjust); % from 1 (lower grid point) to 1+n2short+1 (upper grid point)

end
