function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_LS2A_GI2A_nod_e_raw(V,n_a,n_z,n_e,N_j, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with TWO endogenous states AND the grid interpolation layer (in a1), finite horizon, slowOLG,
% without a decision variable, with an iid e. The V input is next period value fn (across all ages), the V
% output is this period. The restricted twin of ValueFnIter_FHorz_TPath_SingleStep_GI2A_nod_e_raw. GI2A's first
% layer is a coarse max over a1prime for each (a2prime,a1,a2,z,e); here that layer is restricted to a window of
% 2*nlocalsearch+1 coarse a1prime points around aprimeReferencePolicy, CONDITIONAL ON a2prime, and its answer
% IS the new reference (unclamped). The second layer is then GI2A's own, around that answer clamped to
% [loweredge+1,loweredge+2n-1] (so the fine cell stays inside the window), and the max over
% (a1prime fine,a2prime) is taken jointly, as GI2A does.
%
% THE REFERENCE is a COARSE a1prime index per (a2prime,a1,a2,z,e,j), [N_a2,N_a,N_z,N_e,N_j].
% j=N_j uses EV=0 and EVinterp=0 with a zero discount factor, so R+0 is R exactly.
%
% Policy comes out in the SAME form as the unrestricted GI2A_nod_e raw: (lower coarse a1prime, a2prime, L2,
% L2flag), so the dispatcher's UnKron applies unchanged.

N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(n_e);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[1,N_a2,N_a1,N_a2,N_z,N_e,N_j]); % (1,a2prime,a1,a2,z,e,j)

% Grid interpolation
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=vfoptions.ngridinterp*2+3; % total number of aprime points we end up looking at in second layer
a1prime_grid=interp1(1:1:N_a1,a1_grid,linspace(1,N_a1,N_a1+(N_a1-1)*n2short))';
N_a1fine=length(a1prime_grid);

Policy=zeros(3,N_a,N_z,N_e,N_j,'gpuArray'); % first dim is (a1prime midpoint,a2prime,a1prime L2)
PolicyL2flag=2*ones(1,N_a,N_z,N_e,N_j,'gpuArray'); % 1=all weight to lower coarse a1, 2=usual linear weights, 3=all weight to upper coarse a1
aprimeReferencePolicyNew=zeros(N_a2,N_a,N_z,N_e,N_j,'gpuArray');

% precompute
a2ind=gpuArray(0:1:N_a2-1); % a2prime, in dim 2; already includes -1
zind=shiftdim(gpuArray(0:1:N_z-1),-1); % already includes -1
eind=shiftdim(gpuArray(0:1:N_e-1),-2); % already includes -1
zBind=shiftdim(gpuArray(0:1:N_z-1),-3); % z, in dim 5; already includes -1
a12ind=repmat(gpuArray(0:1:N_a1-1),1,N_a2)+N_a1*repelem(gpuArray(0:1:N_a2-1),1,N_a1);

pi_e_J=shiftdim(pi_e_J,-2); % Move to third dimension

%% The window, in COARSE a1prime points, one per (a2prime,a1,a2,z,e,j)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a1-2*n); % [1,N_a2,N_a1,N_a2,N_z,N_e,N_j]

%% Iterate backwards through j, starting from j=N_j
% Temporarily save the time period of V that is being replaced
Vtemp_j=V(:,:,:,N_j);

for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);

    if jj==N_j
        % terminal age has no continuation in TPath
        DiscountFactorParamsVec=0;
        EV=zeros(N_a1,N_a2,1,1,N_z,'gpuArray');
        EVinterp=zeros(N_a1fine,N_a2,1,1,N_z,'gpuArray');
    else
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        VKronNext_j=Vtemp_j; % Has been presaved before it was replaced
        Vtemp_j=V(:,:,:,jj); % Grab this before it is replaced/updated

        EV=sum(VKronNext_j.*pi_e_J(1,1,:,jj+1),3);

        EVinf=(EV==-Inf);
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_z_J(:,:,jj)';
        EV(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_z]); % sum over z', leaving a singular second dimension

        EV=reshape(EV,[N_a1,N_a2,1,1,N_z]);
        % Interpolate EV over aprime_grid
        EVinterp=interp1(a1_grid,EV,a1prime_grid);
    end

    loweredge_j=loweredge(:,:,:,:,:,:,jj); % [1,N_a2,N_a1,N_a2,N_z,N_e]

    %% LAYER 1: the coarse max over the window, per a2prime, on the COARSE EV
    coarseindexes=loweredge_j+(0:1:2*n)'; % [2n+1,N_a2,N_a1,N_a2,N_z,N_e], coarse a1prime indices
    ReturnMatrix1=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn,n_z,n_e,a1_grid(coarseindexes),a2_grid,a1_grid,a2_grid,z_gridvals_J(:,:,jj),e_gridvals_J(:,:,jj),ReturnFnParamsCell,2);
    coarsez=coarseindexes+N_a1*a2ind+N_a1*N_a2*zBind; % linear index into EV, which is [N_a1,N_a2,1,1,N_z] (EV does not depend on e)
    entireRHS1=reshape(ReturnMatrix1,[2*n+1,N_a2,N_a,N_z,N_e])+DiscountFactorParamsVec*reshape(EV(coarsez),[2*n+1,N_a2,N_a,N_z,N_e]);
    [~,offset1]=max(entireRHS1,[],1);                                 % [1,N_a2,N_a,N_z,N_e]
    % COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
    coarseoffset=reshape(offset1,[1,N_a2,N_a1,N_a2,N_z,N_e])-1;       % 0 to 2n, steps above loweredge, per a2prime

    % The new reference: THE LAYER 1 ANSWER per a2prime, taken straight, UNCLAMPED
    aprimeReferencePolicyNew(:,:,:,:,jj)=reshape(loweredge_j+coarseoffset,[N_a2,N_a,N_z,N_e]);

    %% LAYER 2: GI2A's interpolation layer, one coarse cell either side of the clamped midpoint, per a2prime
    midpoint=loweredge_j+min(max(coarseoffset,1),2*n-1);              % [1,N_a2,N_a1,N_a2,N_z,N_e]
    a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short)'; % [n2long,N_a2,N_a1,N_a2,N_z,N_e], fine a1prime indices
    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_nod_e(ReturnFn,n_z,n_e,a1prime_grid(a1primeindexes),a2_grid, a1_grid, a2_grid,z_gridvals_J(:,:,jj),e_gridvals_J(:,:,jj),  ReturnFnParamsCell,2);
    aprimez=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*zBind;
    entireRHS_ii=ReturnMatrix_ii+DiscountFactorParamsVec*reshape(EVinterp(aprimez),[n2long*N_a2,N_a,N_z,N_e]);
    [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
    maxindexL2a1=rem(maxindexL2-1,n2long)+1;
    maxindexL2a2=ceil(maxindexL2/n2long);

    % L2 flag: detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen a2prime), GI2A_nod_e's lines
    linidx_lower  = 1                  + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind + n2long*N_a2*N_a*zind + n2long*N_a2*N_a*N_z*eind;
    linidx_upper  = n2long*maxindexL2a2                          + n2long*N_a2*a12ind + n2long*N_a2*N_a*zind + n2long*N_a2*N_a*N_z*eind;
    isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
    isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
    inLowerStrict = (maxindexL2a1 >= 2)         & (maxindexL2a1 <= n2short+1);
    inUpperStrict = (maxindexL2a1 >= n2short+3) & (maxindexL2a1 <= n2long-1);
    PolicyL2flag(1,:,:,:,jj) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

    V(:,:,:,jj)=shiftdim(Vtempii,1);
    Policy(1,:,:,:,jj)=reshape(midpoint(maxindexL2a2+N_a2*a12ind+N_a2*N_a*zind+N_a2*N_a*N_z*eind),[1,N_a,N_z,N_e]); % a1prime midpoint
    Policy(2,:,:,:,jj)=maxindexL2a2; % a2prime
    Policy(3,:,:,:,jj)=maxindexL2a1; % a1primeL2ind
end

%% Currently Policy(1,:) is the midpoint, and Policy(3,:) the second layer
% (which ranges -n2short-1:1:1+n2short). As in GI2A_nod_e, switch Policy(1,:) to 'lower grid point' and have
% Policy(3,:) counting 0:nshort+1 up from this.
adjust=(Policy(3,:,:,:,:)<1+n2short+1); % if second layer is choosing below midpoint
Policy(1,:,:,:,:)=Policy(1,:,:,:,:)-adjust; % lower grid point
Policy(3,:,:,:,:)=adjust.*Policy(3,:,:,:,:)+(1-adjust).*(Policy(3,:,:,:,:)-n2short-1); % from 1 (lower grid point) to 1+n2short+1 (upper grid point)

Policy=[Policy;PolicyL2flag];

% NOTE ON THE ENCODING, inherited from the standard GI raw: the window's top fine point can come out as
% either (loweredge+2n, 1) or (loweredge+2n-1, n2short+2). Anything comparing these raws must use the
% DECODED fine point (1+n2short)*(P1-1)+L2 and never the raw channels.

end
