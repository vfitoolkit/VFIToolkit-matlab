function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_LS1_e_raw(V,n_d1,n_d2,n_a1,n_a2,n_z,n_e,N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J,e_gridvals_J, pi_z_J,pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search, finite horizon, fastOLG (all ages at once), experience asset (aprimeFn depends on z), with d1, with z, with e.
% fastOLG is done as (a,j,z,e). The V input is next period value fn (across all ages), the V output is this period.
% This is slowOLG/LocalSearch/ValueFnIter_FHorz_TPath_SingleStep_ExpAssetz_LS1_raw with every age in one kernel
% (as fastOLG/LocalSearch/ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LS1_raw is to its slowOLG raw): a1prime is
% restricted to a window of 2*nlocalsearch+1 grid points around aprimeReferencePolicy, d is searched in FULL,
% the reference is CONDITIONAL ON d, and the max is taken in two stages (over a1prime per d, which is the new
% reference, then over d). a2prime is not a choice: aprimeFn sets it from (d2,a2,z), so EV is built exactly as in
% ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_e_raw (its EVpre==0 lines, copied unchanged), over (d2,a1prime,a2,j,z), and only then gathered at the window.
% EV's z dim is the CURRENT z: a2prime depends on (d2,a2,z) and the expectation over zprime is already taken
% inside EV, so EV has the same shape as with a plain experience asset and the gather index is the same.
% j=N_j: EV is zero there via the zero slice appended to pi_z_J, exactly as in that raw.
%
% THE REFERENCE: [N_d,N_a,N_j,N_z,N_e], N_d=N_d1*N_d2 (d1 fastest), N_a=N_a1*N_a2 (a1 fastest), entries a1prime indices.
%
% Policy comes out in the SAME Kron form and shape as that raw, [1,N_a*N_j,N_z,N_e], the folded (d,a1prime) index with d fastest,
% so the dispatcher's UnKron applies unchanged. Tie-breaking differs from the folded raw (lowest d among the per-d
% maxima, rather than linear order); two names for one value, V is unaffected.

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
    error('vfoptions.localsearch requires vfoptions.EVpre=0 (ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAssetz_LS1_e_raw)')
end

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[N_d,N_a,N_j,N_z,N_e]);

z_gridvals_J_zlj=permute(z_gridvals_J,[2,3,1]); % [N_z,l_z,N_j] for CreateExperienceAssetzFnMatrix_J
z_gridvals_J=shiftdim(z_gridvals_J,-4); % [1,1,1,1,N_j,N_z,l_z]
e_gridvals_J=reshape(e_gridvals_J,[1,1,1,1,1,N_j,N_e,length(n_e)]); % [1,1,1,1,1,N_j,N_e,l_e]; ExogShockSetup leaves it as (N_j,1,N_e,l_e), so reshape drops the middle singleton so N_e/l_e land on dims 7/8 (slicing assumes this)

d2ind=repelem(gpuArray(1:1:N_d2)',N_d1,1); % the d2 of each d=(d1,d2), [N_d,1]
a2ind=shiftdim(gpuArray(0:1:N_a2-1),-2); % [1,1,1,N_a2], already includes -1
jind=shiftdim(gpuArray(0:1:N_j-1),-3); % [1,1,1,1,N_j], already includes -1
zind=shiftdim(gpuArray(0:1:N_z-1),-4); % [1,1,1,1,1,N_z], already includes -1

%% First, create the big 'next period (of transition path) expected value fn.
DiscountFactorParamsVec=CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j);
DiscountFactorParamsVec=prod(DiscountFactorParamsVec,2);
DiscountFactorParamsVec=shiftdim(DiscountFactorParamsVec,-2);

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

% EV, exactly as in the unrestricted raw (its EVpre==0 branch)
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

% (d2,a1prime,a2,j,z): the same products as the unrestricted raw's repelem(EV,...,N_a1,...), which only copies across d1 and a1
DiscountedEV=DiscountFactorParamsVec.*EV;

%% The window, one per (d,a1,a2,j,z,e)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a1-2*n); % [N_d,N_a,N_j,N_z,N_e], an a1prime index
a1primeindexes=reshape(loweredge,[N_d,1,N_a1,N_a2,N_j,N_z,N_e])+(0:1:2*n); % [N_d,2n+1,N_a1,N_a2,N_j,N_z,N_e], d fastest

%% Return matrix on the window only
% Level 3 takes the a1prime values as given and returns [N_d,N_a1prime,N_a1,N_a2,N_j,N_z,N_e], d unfolded (Refine=0)
ReturnMatrix=CreateReturnFnMatrix_fastOLG_ExpAsset_Disc_e(ReturnFn, n_d1,n_d2, 2*n+1, n_a1,n_a2, n_z,n_e,N_j, d_gridvals, reshape(a1_gridvals(a1primeindexes),size(a1primeindexes)), a1_gridvals, a2_grid, z_gridvals_J, e_gridvals_J, ReturnFnParamsAgeMatrix,3,0);

% DiscountedEV is (d2,a1prime,a2,j,z): each d reads the EV of its own d2 (e autofills from the index array)
d2a1primea2jz=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*jind+N_d2*N_a1*N_a2*N_j*zind; % [N_d,2n+1,N_a1,N_a2,N_j,N_z,N_e]
entireRHS=ReturnMatrix+reshape(DiscountedEV(d2a1primea2jz),size(d2a1primea2jz));

%% Two maxima: over a1prime per d (the new reference), then over d
[Vd,offset1]=max(entireRHS,[],2);                               % [N_d,1,N_a1,N_a2,N_j,N_z,N_e]
% COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
coarseoffset=reshape(offset1,[N_d,N_a,N_j,N_z,N_e])-1;              % 0 to 2n, steps above loweredge, per d
aprimeReferencePolicyNew=loweredge+coarseoffset;               % [N_d,N_a,N_j,N_z,N_e]

[Vtemp,dstar]=max(reshape(Vd,[N_d,N_a,N_j,N_z,N_e]),[],1);          % [1,N_a,N_j,N_z,N_e]
V=reshape(Vtemp,[N_a*N_j,N_z,N_e]);
dstar=reshape(dstar,[N_a,N_j,N_z,N_e]);

% a1prime at the chosen d. The lookup must use dstar and not the state index. Reshaped because with N_d=1 the
% source can be a vector, and a vector indexed by a vector takes the SOURCE's orientation.
sidx=reshape(gpuArray(0:1:numel(dstar)-1),size(dstar)); % 0-based linear state index, (a,j,z,e)
a1primestar=reshape(aprimeReferencePolicyNew(dstar+N_d*sidx),size(dstar));

%% Output shape for policy, the same as the unrestricted raw
% The folded (d,a1prime) index, d fastest, as the unrestricted raw's repelem(EV,N_d1,N_a1,...) layout
Policy=reshape(dstar+N_d*(a1primestar-1),[1,N_a*N_j,N_z,N_e]);

end
