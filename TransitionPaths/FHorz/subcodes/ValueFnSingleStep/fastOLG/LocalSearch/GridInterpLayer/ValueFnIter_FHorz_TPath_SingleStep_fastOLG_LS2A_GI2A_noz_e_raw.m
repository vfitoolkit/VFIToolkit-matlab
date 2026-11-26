function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LS2A_GI2A_noz_e_raw(V,n_d,n_a,n_e,N_j, d_gridvals, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with TWO endogenous states AND the grid interpolation layer (in a1), finite horizon, fastOLG
% (all ages at once), no z, with e, with a decision variable. fastOLG layout (noz_e): V is (a*j)-by-e,
% Policy is (channels,a,j,e). The restricted twin of ValueFnIter_FHorz_TPath_SingleStep_fastOLG_GI2A_noz_e_raw:
% GI2A's first layer is restricted to a window of 2*nlocalsearch+1 coarse a1prime points around
% aprimeReferencePolicy, CONDITIONAL ON (d,a2prime), and its answer IS the new reference (unclamped). The
% second layer is GI2A's own, around that answer clamped to [loweredge+1,loweredge+2n-1], and the max over
% (d,a1prime fine,a2prime) is taken jointly, as GI2A does.
%
% THE REFERENCE is a COARSE a1prime index per (d,a2prime,a1,a2,j,e), [N_d*N_a2,N_a,N_j,N_e], d fastest.
% j=N_j: EV and EVinterp are zero there, as in the unrestricted raw.
%
% Policy comes out in the SAME form as the unrestricted fastOLG GI2A_noz_e raw: 5 channels (d, lower coarse
% a1prime, a2prime, L2, L2flag), so the dispatcher's UnKron applies unchanged.

N_d=prod(n_d);
N_a=prod(n_a);
N_e=prod(n_e);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[N_d,1,N_a2,N_a1,N_a2,N_j,N_e]); % (d,1,a2prime,a1,a2,j,e)

% Policy: 5 channels (d, a1prime_lower, a2prime, L2ind, L2flag), as the unrestricted GI2A_noz_e raw
Policy=zeros(5,N_a,N_j,N_e,'gpuArray');

%% Grid interpolation
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=vfoptions.ngridinterp*2+3; % total number of aprime points we end up looking at in second layer
a1prime_grid=interp1(1:1:N_a1,a1_grid,linspace(1,N_a1,N_a1+(N_a1-1)*n2short))';
N_a1fine=length(a1prime_grid);

% Pre-shift e_gridvals_J so the fastOLG DC2A return-fn helper (treating e as
% its 'z') can index it directly: helper expects [1,1,1,1,1,N_j,N_z=N_e,l_z=l_e].
e_gridvals_J=shiftdim(e_gridvals_J,-5); % [1,1,1,1,1,N_j,N_e,l_e]

% precompute index helpers (all 0-based)
% For broadcasting against a [N_d, n, N_a2, N_a1, N_a2, N_j, N_e] array:
a2ind=shiftdim(gpuArray(0:1:N_a2-1),-1);  % (1,1,N_a2)             -> a2prime axis (dim 3)
jind =shiftdim(gpuArray(0:1:N_j-1),-4);   % (1,1,1,1,1,N_j)        -> j axis (dim 6)

% (a1,a2) flat index for picking midpoint per (a1,a2)
a12ind=repmat(gpuArray(0:1:N_a1-1),1,N_a2)+N_a1*repelem(gpuArray(0:1:N_a2-1),1,N_a1);

% Policy-time (a,j,e) flat indices: Policy layout is (channel, N_a, N_j, N_e).
aBind=gpuArray(0:1:N_a-1);                % (1,N_a)
jBind=shiftdim(gpuArray(0:1:N_j-1),-1);   % (1,1,N_j)
eind =shiftdim(gpuArray(0:1:N_e-1),-2);   % (1,1,1,N_e)

%% Age-matrix params and discount
DiscountFactor_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);

ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j);

%% Build next-period expected value (V-shift trick, no reverse_j loop)
% V is (N_a*N_j, N_e); e is i.i.d., so EV depends only on (a',j) once we
% integrate over e' using pi_e_J.
EVpre=[sum(V(N_a+1:end,:).*pi_e_J(N_a+1:end,:),2); zeros(N_a,1,'gpuArray')]; % zeros at j=N_j (terminal age has no continuation in TPath)
EV=reshape(EVpre,[N_a1,N_a2,1,1,N_j]); % (a1prime,a2prime,1,1,j)

% Interpolate EV over a1prime_grid (interp1 acts on the first dim)
EVinterp=interp1(a1_grid,EV,a1prime_grid); % (N_a1fine, N_a2, 1, 1, N_j)

DiscountedEV=reshape(DiscountFactor_J,[1,1,1,1,N_j]).*EV;             % (N_a1, N_a2, 1, 1, N_j)
DiscountedEVinterp=reshape(DiscountFactor_J,[1,1,1,1,N_j]).*EVinterp; % (N_a1fine, N_a2, 1, 1, N_j)

%% The window, in COARSE a1prime points, one per (d,a2prime,a1,a2,j,e)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a1-2*n); % [N_d,1,N_a2,N_a1,N_a2,N_j,N_e]

%% LAYER 1: the coarse max over the window, per (d,a2prime), on the COARSE EV
coarseindexes=loweredge+(0:1:2*n); % [N_d,2n+1,N_a2,N_a1,N_a2,N_j,N_e], coarse a1prime indices
ReturnMatrix1=CreateReturnFnMatrix_fastOLG_Disc_DC2A(ReturnFn, n_d, n_e, N_j, d_gridvals, a1_grid(coarseindexes), a2_grid, a1_grid, a2_grid, e_gridvals_J, ReturnFnParamsAgeMatrix, 2);
% E[V] does not depend on e (i.i.d.), but the window does, so the lookup is per-e
coarsej=coarseindexes+N_a1*a2ind+N_a1*N_a2*jind; % linear index into DiscountedEV, which is [N_a1,N_a2,1,1,N_j]
entireRHS1=reshape(ReturnMatrix1,[N_d,2*n+1,N_a2,N_a,N_j,N_e])+reshape(DiscountedEV(coarsej),[N_d,2*n+1,N_a2,N_a,N_j,N_e]);
[~,offset1]=max(entireRHS1,[],2);                                   % [N_d,1,N_a2,N_a,N_j,N_e]
% COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
coarseoffset=reshape(offset1,[N_d,1,N_a2,N_a1,N_a2,N_j,N_e])-1;     % 0 to 2n, steps above loweredge, per (d,a2prime)

% The new reference: THE LAYER 1 ANSWER per (d,a2prime), taken straight, UNCLAMPED
aprimeReferencePolicyNew=reshape(loweredge+coarseoffset,[N_d*N_a2,N_a,N_j,N_e]);

%% LAYER 2: GI2A's interpolation layer, one coarse cell either side of the clamped midpoint, per (d,a2prime)
midpoint=loweredge+min(max(coarseoffset,1),2*n-1);                % [N_d,1,N_a2,N_a1,N_a2,N_j,N_e]
a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short); % [N_d,n2long,N_a2,N_a1,N_a2,N_j,N_e], fine a1prime indices
ReturnMatrix_ii=CreateReturnFnMatrix_fastOLG_Disc_DC2A(ReturnFn, n_d, n_e, N_j, d_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, e_gridvals_J, ReturnFnParamsAgeMatrix, 2);
% Shape: (N_d*n2long*N_a2, N_a, N_j, N_e)

% Index into EVinterp (N_a1fine, N_a2, 1, 1, N_j) — strides: 1, N_a1fine, _, _, N_a1fine*N_a2.
% E[V] does not depend on e' (i.i.d.), but aprime does (midpoint inherits e), so the lookup is per-e.
aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*jind;
entireRHS_ii=ReturnMatrix_ii+reshape(DiscountedEVinterp(aprime),[N_d*n2long*N_a2,N_a,N_j,N_e]);

[Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
maxindexL2d=rem(maxindexL2-1,N_d)+1;
maxindexL2a=ceil(maxindexL2/N_d);
maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
maxindexL2a2=ceil(maxindexL2a/n2long);

V=reshape(Vtempii,[N_a*N_j,N_e]);

% Map back to midpoint per (a,j,e): linear index into midpoint(d,1,a2prime,a1,a2,j,e) treated as (d,a2prime,a,j,e)
midpoint_pick=maxindexL2d+N_d*(maxindexL2a2-1)+N_d*N_a2*a12ind+N_d*N_a2*N_a*jBind+N_d*N_a2*N_a*N_j*eind;
% midpoint_pick shape: (1, N_a, N_j, N_e)
a1prime_midpoint=reshape(midpoint(midpoint_pick),[1,N_a,N_j,N_e]); % (1, N_a, N_j, N_e)

% L2 flag: detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d, a2prime), GI2A's lines
linidx_lower = maxindexL2d                  + N_d*n2long*(maxindexL2a2-1) + N_d*n2long*N_a2*aBind + N_d*n2long*N_a2*N_a*jBind + N_d*n2long*N_a2*N_a*N_j*eind;
linidx_upper = maxindexL2d + N_d*(n2long-1) + N_d*n2long*(maxindexL2a2-1) + N_d*n2long*N_a2*aBind + N_d*n2long*N_a2*N_a*jBind + N_d*n2long*N_a2*N_a*N_j*eind;
isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
inLowerStrict = (maxindexL2a1 >= 2)         & (maxindexL2a1 <= n2short+1);
inUpperStrict = (maxindexL2a1 >= n2short+3) & (maxindexL2a1 <= n2long-1);
PolicyL2flag  = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper); % shape (1, N_a, N_j, N_e)

%% Fold a1prime midpoint and L2ind into 'lower grid point + offset' convention, as GI2A
adjust=(maxindexL2a1<1+n2short+1);
a1prime_lower=a1prime_midpoint-adjust;
a1prime_L2  =adjust.*maxindexL2a1+(1-adjust).*(maxindexL2a1-n2short-1);

%% Pack Policy (5 channels: d, a1prime_lower, a2prime, L2ind, L2flag)
Policy(1,:,:,:)=maxindexL2d;
Policy(2,:,:,:)=a1prime_lower;
Policy(3,:,:,:)=maxindexL2a2;
Policy(4,:,:,:)=a1prime_L2;
Policy(5,:,:,:)=PolicyL2flag;

% NOTE ON THE ENCODING, inherited from the standard GI raw: the window's top fine point can come out as
% either (loweredge+2n, 1) or (loweredge+2n-1, n2short+2). Anything comparing these raws must use the
% DECODED fine point (1+n2short)*(P1-1)+L2 and never the raw channels.

end
