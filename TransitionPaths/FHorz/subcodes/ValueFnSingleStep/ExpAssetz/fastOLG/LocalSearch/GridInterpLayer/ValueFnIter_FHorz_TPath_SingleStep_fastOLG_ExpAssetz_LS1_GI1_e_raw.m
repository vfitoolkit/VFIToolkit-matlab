function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_LS1_GI1_e_raw(V,n_d1,n_d2,n_a1,n_a2,n_z,n_e,N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J,e_gridvals_J, pi_z_J,pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with grid interpolation, finite horizon, fastOLG (all ages at once), experience asset (aprimeFn depends on z), with d1, with z, with e.
% fastOLG is done as (a,j,z,e). The V input is next period value fn (across all ages), the V output is this period.
% This is slowOLG/LocalSearch/GridInterpLayer/ValueFnIter_FHorz_TPath_SingleStep_ExpAssetz_LS1_GI1_raw with every age
% in one kernel, on the EV of GridInterpLayer/ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_GI1_e_raw (its EVpre==0 lines, its discounting and
% its interpolation, copied unchanged; discount BEFORE interpolating):
%   LAYER 1: the coarse a1prime max over a window of 2*nlocalsearch+1 COARSE grid points around
%            aprimeReferencePolicy, per d, on the coarse EV. That argmax, unclamped, is the new reference.
%   LAYER 2: the interpolation layer, one coarse cell either side of the clamped midpoint, per d, as the GI raw;
%            then the max over d. Each d reads the EV of its own d2.
% EV's z dim is the CURRENT z: a2prime depends on (d2,a2,z) and the expectation over zprime is already taken
% inside EV, so EV has the same shape as with a plain experience asset and the gather index is the same.
% j=N_j: EV is zero there, exactly as in that raw.
%
% THE REFERENCE: [N_d,N_a,N_j,N_z,N_e], N_d=N_d1*N_d2 (d1 fastest), N_a=N_a1*N_a2 (a1 fastest), entries COARSE a1prime indices.
% Policy is [4,N_a,N_j,N_z,N_e] as the GI raw: d, lower coarse a1prime, L2, L2flag.

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=N_d1*N_d2;
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a=N_a1*N_a2;
N_z=prod(n_z);
N_e=prod(n_e);

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

% ONLY THE vfoptions.EVpre==0 PATH. Local search is reachable only from a transition path, where
% EVpre=0 (EVpre=1 is the Matched Expectations Path, which never sets localsearch).
if vfoptions.EVpre~=0
    error('vfoptions.localsearch requires vfoptions.EVpre=0 (ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_LS1_GI1_e_raw)')
end

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[N_d,N_a,N_j,N_z,N_e]);

z_gridvals_J_zlj=permute(z_gridvals_J,[2,3,1]); % [N_z,l_z,N_j] for CreateExperienceAssetzFnMatrix_J
z_gridvals_J=shiftdim(z_gridvals_J,-4); % [1,1,1,1,N_j,N_z,l_z]
e_gridvals_J=reshape(e_gridvals_J,[1,1,1,1,1,N_j,N_e,length(n_e)]); % [1,1,1,1,1,N_j,N_e,l_e]; ExogShockSetup leaves it as (N_j,1,N_e,l_e), so reshape drops the middle singleton so N_e/l_e land on dims 7/8 (slicing assumes this)

% Grid interpolation
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=2*n2short+3;            % the interpolation layer's search set, exactly as in the standard GI raw
a1prime_grid=interp1(1:1:n_a1(1),a1_gridvals,linspace(1,n_a1(1),n_a1(1)+(n_a1(1)-1)*n2short));
N_a1prime=length(a1prime_grid);

d2ind=repelem(gpuArray(1:1:N_d2)',N_d1,1); % the d2 of each d=(d1,d2), [N_d,1]
a2ind=shiftdim(gpuArray(0:1:N_a2-1),-2); % [1,1,1,N_a2], already includes -1
jind=shiftdim(gpuArray(0:1:N_j-1),-3); % [1,1,1,1,N_j], already includes -1
zind=shiftdim(gpuArray(0:1:N_z-1),-4); % [1,1,1,1,1,N_z], already includes -1

%% First, create the big 'next period (of transition path) expected value fn.
DiscountFactorParamsVec=CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j);
DiscountFactorParamsVec=prod(DiscountFactorParamsVec,2);
DiscountFactorParamsVec=shiftdim(DiscountFactorParamsVec,-4);

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

% EV, exactly as in the GI raw (its EVpre==0 branch)
pi_z_J=cat(1,pi_z_J,zeros(1,N_z,N_z,'gpuArray')); % append a j=N_j slot of zeros: there is no continuation value in the final period (input pi_z_J has N_j-1 slices, the transitions from periods 1..N_j-1)
aprimeFnParamsVec=CreateAgeMatrixFromParams(Parameters, aprimeFnParamNames,N_j);
[a2primeIndex,a2primeProbs]=CreateExperienceAssetzFnMatrix_J(aprimeFn, n_d2, n_a2, n_z, N_j, d2_gridvals, a2_grid, z_gridvals_J_zlj, aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
% Note: aprimeIndex is [N_d2,N_a2,N_z,N_j], whereas aprimeProbs is [N_d2,N_a2,N_z,N_j]   (N_z here is the current z)
a2primeIndex=permute(a2primeIndex,[1,2,4,3]); % [N_d2,N_a2,N_j,N_z]
a2primeProbs=permute(a2primeProbs,[1,2,4,3]); % [N_d2,N_a2,N_j,N_z]

aprimeIndex=repelem((1:1:N_a1)',N_d2,1,1)+N_a1*repmat((a2primeIndex-1),N_a1,1,1,1); % [N_d2*N_a1,N_a2,N_j,N_z], autofill the [1,N_a1,N_j,N_z] dimensions for the first part
aprimeplus1Index=repelem((1:1:N_a1)',N_d2,1,1)+N_a1*repmat(a2primeIndex,N_a1,1,1,1); % [N_d2*N_a1,N_a2,N_j,N_z], autofill the [1,N_a1,N_j,N_z] dimensions for the first part
aprimeProbs=repmat(a2primeProbs,N_a1,1,1,1,N_z);  % [N_d2*N_a1,N_a2,N_j,N_z,N_zprime]    (current z dim already present, just add zprime)

EVpre=[sum(V(N_a+1:end,:,:).*pi_e_J(N_a+1:end,:,:),3); zeros(N_a,N_z,'gpuArray')]; % pi_e_J already kron-expanded to (a-j,1,e) upstream; j=N_j zero-padded

% Need to add the indexes for j to the aprimeIndex, remember fastOLG so V is (a,j)-by-z
Vlower=reshape(EVpre(aprimeIndex+shiftdim(N_a*gpuArray(0:1:N_j-1),-1),:),[N_d2*N_a1,N_a2,N_j,N_z,N_z]); % (d2*a1prime,a2,j,z,zprime)
Vupper=reshape(EVpre(aprimeplus1Index+shiftdim(N_a*gpuArray(0:1:N_j-1),-1),:),[N_d2*N_a1,N_a2,N_j,N_z,N_z]);
% Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
skipinterp=(Vlower==Vupper);
aprimeProbs(skipinterp)=0; % effectively skips interpolation

% Switch EV from being in terms of a2prime to being in terms of d2 and a2
EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper; % (d2*a1prime,a2,N_j,z,zprime)
EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
EV(aprimeProbs==1)=Vlower(aprimeProbs==1);
% Already applied the probabilities from interpolating onto grid

EV=EV.*shiftdim(permute(pi_z_J,[1,3,2]),-2); % pi_z_J is (j,zprime,z); permute&shift to [1,1,j,z,zprime] -- current z is dim 4
EV(isnan(EV))=0; %multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
EV=reshape(sum(EV,5),[N_d2*N_a1,N_a2,N_j,N_z]); % (aprime,1,j,z), 2nd dim will be autofilled with a

DiscountedEV=DiscountFactorParamsVec.*reshape(EV,[N_d2,N_a1,1,N_a2,N_j,N_z]);
% Interpolate EV over a1prime_grid
DiscountedEVinterp=permute(interp1(a1_gridvals,permute(DiscountedEV,[2,1,3,4,5,6]),a1prime_grid),[2,1,3,4,5,6]);   % [N_d2,N_a1prime,1,N_a2,N_j,N_z]

%% The window, in COARSE grid points, one per (d,a1,a2,j,z,e)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a1-2*n); % [N_d,N_a,N_j,N_z,N_e], a coarse a1prime index

%% LAYER 1: the coarse max over the window, per d, on the COARSE EV
coarseindexes=reshape(loweredge,[N_d,1,N_a1,N_a2,N_j,N_z,N_e])+(0:1:2*n); % [N_d,2n+1,N_a1,N_a2,N_j,N_z,N_e], coarse indices
% Level 3 takes the a1prime values as given and returns [N_d,N_a1prime,N_a1,N_a2,N_j,N_z,N_e], d unfolded (Refine=0)
ReturnMatrix1=CreateReturnFnMatrix_fastOLG_ExpAsset_Disc_e(ReturnFn, n_d1,n_d2, 2*n+1, n_a1,n_a2, n_z,n_e,N_j, d_gridvals, reshape(a1_gridvals(coarseindexes),size(coarseindexes)), a1_gridvals, a2_grid, z_gridvals_J, e_gridvals_J, ReturnFnParamsAgeMatrix,3,0);
% DiscountedEV is [N_d2,N_a1,1,N_a2,N_j,N_z], so linear in (d2,a1prime,a2,j,z) (e autofills from the index array)
d2coarsea2jz=d2ind+N_d2*(coarseindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*jind+N_d2*N_a1*N_a2*N_j*zind;
entireRHS1=ReturnMatrix1+reshape(DiscountedEV(d2coarsea2jz),size(d2coarsea2jz));
[~,offset1]=max(entireRHS1,[],2);                      % [N_d,1,N_a1,N_a2,N_j,N_z,N_e]
% COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
coarseoffset=reshape(offset1,[N_d,N_a,N_j,N_z,N_e])-1;         % 0 to 2n, steps above loweredge, per d
% The new reference: THE LAYER 1 ANSWER per d, taken straight, UNCLAMPED
aprimeReferencePolicyNew=loweredge+coarseoffset;

%% LAYER 2: the interpolation layer, one coarse cell either side of the clamped midpoint, per d
midpoint=loweredge+min(max(coarseoffset,1),2*n-1);   % [N_d,N_a,N_j,N_z,N_e]
a1primeindexes=reshape(midpoint+(midpoint-1)*n2short,[N_d,1,N_a1,N_a2,N_j,N_z,N_e])+(-n2short-1:1:1+n2short); % [N_d,n2long,N_a1,N_a2,N_j,N_z,N_e], fine indices
ReturnMatrix2=CreateReturnFnMatrix_fastOLG_ExpAsset_Disc_e(ReturnFn, n_d1,n_d2, n2long, n_a1,n_a2, n_z,n_e,N_j, d_gridvals, reshape(a1prime_grid(a1primeindexes),size(a1primeindexes)), a1_gridvals, a2_grid, z_gridvals_J, e_gridvals_J, ReturnFnParamsAgeMatrix,3,0);
% DiscountedEVinterp is [N_d2,N_a1prime,1,N_a2,N_j,N_z]
d2finea2jz=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1prime*a2ind+N_d2*N_a1prime*N_a2*jind+N_d2*N_a1prime*N_a2*N_j*zind;
entireRHS2=ReturnMatrix2+reshape(DiscountedEVinterp(d2finea2jz),size(d2finea2jz));
[Vd,offsetL2]=max(entireRHS2,[],2);                    % [N_d,1,N_a1,N_a2,N_j,N_z,N_e]
L2d=reshape(offsetL2,[N_d,N_a,N_j,N_z,N_e]);                % 1 to n2long, per d

%% Then the max over d
[Vtemp,dstar]=max(reshape(Vd,[N_d,N_a,N_j,N_z,N_e]),[],1);     % [1,N_a,N_j,N_z,N_e]
V=reshape(Vtemp,[N_a*N_j,N_z,N_e]);
dstar=reshape(dstar,[N_a,N_j,N_z,N_e]);

% Everything below is read AT THE CHOSEN d. Reshaped because with N_d=1 L2d and midpoint can be
% vectors and a vector indexed by a vector takes the SOURCE's orientation.
sidx=reshape(gpuArray(0:1:numel(dstar)-1),size(dstar)); % 0-based linear state index, (a,j,z,e)
lin=dstar+N_d*sidx;                                    % into an [N_d,N_a,N_j,N_z,N_e] array
L2star=reshape(L2d(lin),size(dstar));
midstar=reshape(midpoint(lin),size(dstar));

%% L2 flag, for the cell the chosen d landed in
% The standard GI raw's rule, with the two cell endpoints at window positions 1 and n2long in the
% chosen d's row of ReturnMatrix2. Computed from L2star BEFORE the re-spelling below.
base=dstar+N_d*n2long*sidx;                            % window position 1, at the chosen d
isInfLower=reshape(ReturnMatrix2(base)==-Inf,size(dstar));
isInfUpper=reshape(ReturnMatrix2(base+N_d*(n2long-1))==-Inf,size(dstar));
inLowerStrict=(L2star>=2)         & (L2star<=n2short+1);
inUpperStrict=(L2star>=n2short+3) & (L2star<=n2long-1);
L2flag=2+(inLowerStrict & isInfLower)-(inUpperStrict & isInfUpper);

%% Policy, re-spelled from (midpoint, offset within n2long) to (lower coarse point, L2)
% The standard GI raw's lines. L2 ends up in [1,n2short+2].
adjust=(L2star<1+n2short+1);
Policy=zeros(4,N_a,N_j,N_z,N_e,'gpuArray'); % d, lower coarse point, L2, L2flag
Policy(1,:)=reshape(dstar,1,[]);
Policy(2,:)=reshape(midstar-adjust,1,[]);
Policy(3,:)=reshape(adjust.*L2star+(1-adjust).*(L2star-n2short-1),1,[]);
Policy(4,:)=reshape(L2flag,1,[]);

% NOTE ON THE ENCODING, inherited from the standard GI raw: the window's top fine point can come out as
% either (loweredge+2n, 1) or (loweredge+2n-1, n2short+2). Anything comparing these raws must use the
% DECODED fine point (1+n2short)*(P1-1)+L2 and never the raw channels.

end
