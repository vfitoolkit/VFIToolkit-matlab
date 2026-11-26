function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo_LS1_GI1_raw(V,n_d1,n_d2,n_a,n_z,n_semiz,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with a semi-exogenous state AND the grid interpolation layer, finite horizon, fastOLG (all
% ages at once), with z, with d1 (and d2, which drives the semi-exogenous transition).
% fastOLG is done as (a,j,bothz), bothz=(semiz,z) with semiz fastest: V is (a,j)-by-bothz, Policy is (4,a,j,bothz).
% The restricted twin of ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo_GI1_raw, built the way
% fastOLG/LocalSearch/GridInterpLayer/ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LS1_GI1_raw restricts the
% fastOLG GI raw, in TWO LAYERS, BOTH CONDITIONAL ON d=(d1,d2): a coarse max over the window per d (whose
% answer IS the new reference, unclamped), then the interpolation layer per d around that argmax clamped
% to [loweredge+1,loweredge+2n-1], and only then the max over d. EV and EVinterp depend on d2 (each d2 has
% its own semiz transition), so both are gathered per d from the twin's (d1,d2)-stacked arrays.
%
% THE REFERENCE is a COARSE aprime index per (d,a,j,bothz), [N_d,N_a,N_j,N_bothz], N_d=N_d1*N_d2 with d1
% fastest (the order of d_gridvals).
% pi_z_J and pi_semiz_J have N_j slices, the j=N_j slice being the zero row appended by the TPath setup,
% and EVpre is zero at j=N_j, so EV and EVinterp are zero there, as in the unrestricted raw.
%
% Policy comes out in the SAME form as the unrestricted raw: (d, lower coarse point, L2, L2flag), with d
% the joint (d1,d2) index, d1 fastest, so the dispatcher's UnKron applies unchanged. That raw takes ONE
% max over the folded (d,L2); this takes the per-d max then the max over d. Same V; ties can name a
% different d.

n_d=[n_d1,n_d2];
N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=N_d1*N_d2;
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
n_bothz=[n_semiz,n_z]; % These are the return function arguments
N_bothz=N_semiz*N_z;

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[N_d,N_a,N_j,N_bothz]);

d_gridvals=[repmat(d1_gridvals,N_d2,1),repelem(d2_gridvals,N_d1,1)];
bothz_gridvals_J=cat(3,repmat(semiz_gridvals_J,1,N_z,1),repelem(z_gridvals_J,1,N_semiz,1)); % (j,N_bothz,l_semiz+l_z), semiz indexes fastest
bothz_gridvals_J=shiftdim(bothz_gridvals_J,-3); % [1,1,1,N_j,N_bothz,l_bothz]

%% Grid interpolation
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=2*n2short+3;            % the interpolation layer's search set, exactly as in the standard GI raw
aprime_grid=interp1(1:1:N_a,a_grid,linspace(1,N_a,N_a+(N_a-1)*n2short));
n2aprime=length(aprime_grid);

dind=gpuArray(0:1:N_d-1)';
jind=shiftdim(gpuArray(0:1:N_j-1),-2);
zind=shiftdim(gpuArray(0:1:N_bothz-1),-3);

%% First, create the big 'next period (of transition path) expected value fn.
DiscountFactor_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

if vfoptions.EVpre==0
    EVpre=zeros(N_a,1,N_j,N_bothz);
    EVpre(:,1,1:N_j-1,:)=reshape(V(N_a+1:end,:),[N_a,1,N_j-1,N_bothz]); % I use zeros in j=N_j so that can just use the transition probabilities to create expectations
elseif vfoptions.EVpre==1
    % EVpre==1 is the Matched Expectations Path, where the input V is already the expected next-period value fn, integrated over all next-period exogenous shocks. That is not possible with semi-exogenous states: the semiz transition depends on the decision d2, so the expectation over semiz' can only be taken here, not by the caller
    error('vfoptions.EVpre=1 (Matched Expectations Path) is not supported with semi-exogenous states (the semiz transition depends on d2, so the caller cannot take the expectation over semiz'')')
end

% Expectations over the semi-exogenous state depend on d2: compute them for each d2 and stack over d2
EV=zeros(N_a,1,N_j,N_bothz,N_d2,'gpuArray');
for d2_c=1:N_d2
    pi_bothz=reshape(reshape(pi_z_J,[N_j,1,N_z,1,N_z]).*reshape(pi_semiz_J(:,:,:,d2_c),[N_j,N_semiz,1,N_semiz,1]),[N_j,N_bothz,N_bothz]); % (j,bothz',bothz) [semiz indexes fastest]
    EVinf=(EVpre==-Inf);
    EV_d2=EVpre;
    EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV_d2=pagemtimes(permute(reshape(EV_d2,[N_a,N_j,N_bothz]),[1,3,2]),permute(pi_bothz,[2,3,1])); % one matmul per age: (rows,z,j)
    EV_d2(pagemtimes(permute(reshape(cast(EVinf,'like',EV_d2),[N_a,N_j,N_bothz]),[1,3,2]),cast(permute(pi_bothz,[2,3,1])>0,'like',EV_d2))>0)=-Inf; % exact -Inf restoration
    EV(:,1,:,:,d2_c)=reshape(permute(EV_d2,[1,3,2]),[N_a,1,N_j,N_bothz]); % (aprime,1,j,bothz)
end

% Interpolate EV over aprime_grid (interp1 operates along the first dimension)
EVinterp=interp1(a_grid,EV,aprime_grid); % (n2aprime,1,N_j,N_bothz,N_d2)

% Discounting is applied to the whole EV and EVinterp and THEN gathered, the same order the unrestricted
% fastOLG GI raw uses
DiscountedEV=reshape(DiscountFactor_J,[1,1,N_j]).*EV;
DiscountedEV=repelem(permute(DiscountedEV,[5,1,2,3,4]),N_d1,1,1,1,1); % [N_d,N_aprime,1,N_j,N_bothz] (depends on d2: d1 indexes fastest, then d2)

DiscountedEVinterp=reshape(DiscountFactor_J,[1,1,N_j]).*EVinterp;
DiscountedEVinterp=repelem(permute(DiscountedEVinterp,[5,1,2,3,4]),N_d1,1,1,1,1); % [N_d,n2aprime,1,N_j,N_bothz]

Policy=zeros(4,N_a,N_j,N_bothz,'gpuArray'); % d, lower coarse point, L2, L2flag

%% The window, in COARSE grid points, one per (d,a,j,bothz)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a-2*n); % [N_d,N_a,N_j,N_bothz], a coarse index

%% LAYER 1: the coarse max over the window, per d, on the COARSE EV
coarseindexes=reshape(loweredge,[N_d,1,N_a,N_j,N_bothz])+(0:1:2*n); % [N_d,2n+1,N_a,N_j,N_bothz], coarse indices
% Level 3 returns [N_d,N_aprime,N_a,N_j,N_bothz] without folding d and aprime together (aprime not shifted)
ReturnMatrix1=CreateReturnFnMatrix_fastOLG_Disc_DC1(ReturnFn, n_d, n_bothz, N_j, d_gridvals, a_grid(coarseindexes), a_grid, bothz_gridvals_J, ReturnFnParamsAgeMatrix,3);
coarsejz=1+dind+N_d*(coarseindexes-1)+N_d*N_a*jind+N_d*N_a*N_j*zind; % linear index into DiscountedEV, [N_d,N_a,1,N_j,N_bothz]
entireRHS1=ReturnMatrix1+DiscountedEV(coarsejz);
[~,offset1]=max(entireRHS1,[],2);                          % [N_d,1,N_a,N_j,N_bothz]
% COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
coarseoffset=reshape(offset1,[N_d,N_a,N_j,N_bothz])-1;     % 0 to 2n, steps above loweredge, per d

% The new reference: THE LAYER 1 ANSWER per d, taken straight, UNCLAMPED
aprimeReferencePolicyNew=loweredge+coarseoffset;           % [N_d,N_a,N_j,N_bothz]

%% LAYER 2: the interpolation layer, one coarse cell either side of the clamped midpoint, per d
midpoint=loweredge+min(max(coarseoffset,1),2*n-1);         % [N_d,N_a,N_j,N_bothz]
aprimeindexes=reshape(midpoint+(midpoint-1)*n2short,[N_d,1,N_a,N_j,N_bothz])+(-n2short-1:1:1+n2short); % [N_d,n2long,N_a,N_j,N_bothz]
ReturnMatrix2=CreateReturnFnMatrix_fastOLG_Disc_DC1(ReturnFn, n_d, n_bothz, N_j, d_gridvals, aprime_grid(aprimeindexes), a_grid, bothz_gridvals_J, ReturnFnParamsAgeMatrix,3);
aprimejz=1+dind+N_d*(aprimeindexes-1)+N_d*n2aprime*jind+N_d*n2aprime*N_j*zind; % linear index into DiscountedEVinterp, [N_d,n2aprime,1,N_j,N_bothz]
entireRHS2=ReturnMatrix2+DiscountedEVinterp(aprimejz);
[Vd,offsetL2]=max(entireRHS2,[],2);                        % [N_d,1,N_a,N_j,N_bothz]
L2d=reshape(offsetL2,[N_d,N_a,N_j,N_bothz]);               % 1 to n2long, per d

%% Then the max over d
[Vtemp,dstar]=max(reshape(Vd,[N_d,N_a,N_j,N_bothz]),[],1); % [1,N_a,N_j,N_bothz]
V=reshape(Vtemp,[N_a*N_j,N_bothz]);
dstar=reshape(dstar,[N_a,N_j,N_bothz]);

% Everything below is read AT THE CHOSEN d. Reshaped because with N_d=1 L2d and midpoint can be
% vectors and a vector indexed by a vector takes the SOURCE's orientation.
lin=dstar+N_d*(0:1:N_a-1)'+N_d*N_a*(0:1:N_j-1)+N_d*N_a*N_j*shiftdim((0:1:N_bothz-1),-1); % [N_a,N_j,N_bothz], into an [N_d,N_a,N_j,N_bothz] array
L2star=reshape(L2d(lin),size(lin));
midstar=reshape(midpoint(lin),size(lin));

%% L2 flag, for the cell the chosen d landed in
% The standard GI raw's rule, with the two cell endpoints at window positions 1 and n2long in the
% chosen d's row of ReturnMatrix2. Computed from L2star BEFORE the re-spelling below.
base=dstar+N_d*n2long*(0:1:N_a-1)'+N_d*n2long*N_a*(0:1:N_j-1)+N_d*n2long*N_a*N_j*shiftdim((0:1:N_bothz-1),-1); % window position 1, at the chosen d
isInfLower=(ReturnMatrix2(base)==-Inf);
isInfUpper=(ReturnMatrix2(base+N_d*(n2long-1))==-Inf);
inLowerStrict=(L2star>=2)         & (L2star<=n2short+1);
inUpperStrict=(L2star>=n2short+3) & (L2star<=n2long-1);
Policy(4,:,:,:)=shiftdim(2+(inLowerStrict & isInfLower)-(inUpperStrict & isInfUpper),-1);

%% Policy, re-spelled from (midpoint, offset within n2long) to (lower coarse point, L2)
% The standard GI raw's lines. L2 ends up in [1,n2short+2].
adjust=(L2star<1+n2short+1);
Policy(1,:,:,:)=shiftdim(dstar,-1); % d, the joint (d1,d2) index, d1 fastest
Policy(2,:,:,:)=shiftdim(midstar-adjust,-1);
Policy(3,:,:,:)=shiftdim(adjust.*L2star+(1-adjust).*(L2star-n2short-1),-1);

% NOTE ON THE ENCODING, inherited from the standard GI raw: the window's top fine point can come out as
% either (loweredge+2n, 1) or (loweredge+2n-1, n2short+2). Anything comparing these raws must use the
% DECODED fine point (1+n2short)*(P1-1)+L2 and never the raw channels.

end
