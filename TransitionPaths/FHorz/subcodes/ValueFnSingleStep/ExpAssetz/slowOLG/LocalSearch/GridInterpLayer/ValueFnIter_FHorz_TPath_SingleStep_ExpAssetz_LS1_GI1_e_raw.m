function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_ExpAssetz_LS1_GI1_e_raw(V,n_d1,n_d2,n_a1,n_a2,n_z,n_e,N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with grid interpolation, finite horizon, slowOLG, experience asset whose aprimeFn also depends on
% z (experienceassetz), with d1, with e. The V input is next period value fn (across all ages), the V output is
% this period.
% As ValueFnIter_FHorz_TPath_SingleStep_ExpAssetz_LS1_GI1_raw, with the i.i.d. e, on the EV of
% ValueFnIter_FHorz_TPath_SingleStep_ExpAssetz_GI1_e_raw:
%   LAYER 1: the coarse a1prime max over a window of 2*nlocalsearch+1 COARSE grid points around
%            aprimeReferencePolicy, per d, on the coarse EV. That argmax, unclamped, is the new reference.
%   LAYER 2: the interpolation layer, one coarse cell either side of the clamped midpoint, per d, as the GI raw
%            (whose midpoint is the full-grid coarse argmax clamped to [2,N_a1-1]); then the max over d.
% EV is built, discounted and interpolated exactly as in the GI raw (expectation over e first; discount BEFORE
% interpolating), over (d2,a1prime,a2,z) with z the CURRENT z: each d reads the EV of its own d2, at its own
% (a2,z). EV does not depend on e; the window does.
%
% THE REFERENCE: [N_d,N_a,N_z,N_e,N_j], N_d=N_d1*N_d2 (d1 fastest), entries COARSE a1prime indices.
% Policy is [4,N_a,N_z,N_e,N_j] as the GI raw: d, lower coarse a1prime, L2, L2flag.

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=N_d1*N_d2;
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a=N_a1*N_a2;
N_z=prod(n_z);
N_e=prod(n_e);

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[N_d,N_a,N_z,N_e,N_j]);

a2_gridvals=CreateGridvals(n_a2,a2_grid,1);

% Grid interpolation
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=2*n2short+3;            % the interpolation layer's search set, exactly as in the standard GI raw
a1prime_grid=interp1(1:1:n_a1(1),a1_gridvals,linspace(1,n_a1(1),n_a1(1)+(n_a1(1)-1)*n2short));
N_a1prime=length(a1prime_grid);

Policy=zeros(4,N_a,N_z,N_e,N_j,'gpuArray'); % d, lower coarse point, L2, L2flag
aprimeReferencePolicyNew=zeros(N_d,N_a,N_z,N_e,N_j,'gpuArray');

d2ind=repelem(gpuArray(1:1:N_d2)',N_d1,1); % the d2 of each d=(d1,d2), [N_d,1]
a2ind=shiftdim(gpuArray(0:1:N_a2-1),-2); % [1,1,1,N_a2], already includes -1
zind=shiftdim(gpuArray(0:1:N_z-1),-3); % [1,1,1,1,N_z], already includes -1
% (no e index into EV: EV does not depend on e, the e dim of the window index broadcasts)

%% The window, in COARSE grid points, one per (d,a,z,e,j)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a1-2*n); % [N_d,N_a,N_z,N_e,N_j], a coarse a1prime index

%% Iterate backwards through j, starting from j=N_j
% Temporarily save the time period of V that is being replaced
Vtemp_j=V(:,:,:,N_j);

for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);

    if jj==N_j
        % terminal age has no continuation in TPath
        DiscountedEV=zeros(N_d2,N_a1,1,N_a2,N_z,'gpuArray');
        DiscountedEVinterp=zeros(N_d2,N_a1prime,1,N_a2,N_z,'gpuArray');
    else
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        VKronNext_j=Vtemp_j; % Has been presaved before it was replaced
        Vtemp_j=V(:,:,:,jj); % Grab this before it is replaced/updated

        % EV, exactly as in the GI raw
        aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
        [a2primeIndex,a2primeProbs]=CreateExperienceAssetzFnMatrix(aprimeFn, n_d2, n_a2, n_z, d2_gridvals, a2_grid, z_gridvals_J(:,:,jj), aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
        % Note: aprimeIndex is [N_d2,N_a2,N_z], whereas aprimeProbs is [N_d2,N_a2,N_z]   (N_z here is the current z)

        aprimeIndex=repelem(gpuArray(1:1:N_a1)',N_d2,N_a2,N_z)+N_a1*repmat(a2primeIndex-1,N_a1,1,1); % [N_d2*N_a1,N_a2,N_z]
        aprimeplus1Index=repelem(gpuArray(1:1:N_a1)',N_d2,N_a2,N_z)+N_a1*repmat(a2primeIndex,N_a1,1,1); % [N_d2*N_a1,N_a2,N_z]
        aprimeProbs=repmat(a2primeProbs,N_a1,1,1,N_z); % [N_d2*N_a1,N_a2,N_z]    (z dim already present, no repmat over z; but need to add zprime)

        EV=sum(shiftdim(pi_e_J(:,jj+1),-2).*VKronNext_j,3);

        Vlower=reshape(EV(aprimeIndex(:),:),[N_d2*N_a1,N_a2,N_z,N_z]); % (d2*a1prime,a2,z,zprime)
        Vupper=reshape(EV(aprimeplus1Index(:),:),[N_d2*N_a1,N_a2,N_z,N_z]);
        % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
        skipinterp=(Vlower==Vupper);
        aprimeProbs(skipinterp)=0; % effectively skips interpolation

        % Switch EV from being in terms of a2prime to being in terms of d2 and a2
        EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper; % (d2*a1prime,a2,z,zprime)
        EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
        EV(aprimeProbs==1)=Vlower(aprimeProbs==1);
        % Already applied the probabilities from interpolating onto grid

        EV=EV.*shiftdim(pi_z_J(:,:,jj),-2); % pi shaped [1,1,z,zprime] -- no transpose since current z is dim 3
        EV(isnan(EV))=0; % remove nan created where value fn is -Inf but probability is zero
        EV=reshape(sum(EV,4),[N_d2*N_a1,N_a2,N_z]); % no squeeze: with N_a2=1 it would drop the a2 dim
        % EV is over (d2*a1prime,a2,z), z the current z

        DiscountedEV=DiscountFactorParamsVec*reshape(EV,[N_d2,N_a1,1,N_a2,N_z]);
        % Interpolate EV over aprime_grid
        DiscountedEVinterp=permute(interp1(a1_gridvals,permute(DiscountedEV,[2,1,3,4,5]),a1prime_grid),[2,1,3,4,5]); % [N_d2,N_a1prime,1,N_a2,N_z]
    end

    loweredge_j=loweredge(:,:,:,:,jj); % [N_d,N_a,N_z,N_e]

    %% LAYER 1: the coarse max over the window, per d, on the COARSE EV
    coarseindexes=reshape(loweredge_j,[N_d,1,N_a1,N_a2,N_z,N_e])+(0:1:2*n); % [N_d,2n+1,N_a1,N_a2,N_z,N_e], coarse indices
    % Level 3 takes the a1prime values as given and returns [N_d,N_a1prime,N_a1,N_a2,N_z,N_e], d unfolded
    ReturnMatrix1=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d2, 2*n+1, n_a1,n_a2,n_z,n_e, d_gridvals, reshape(a1_gridvals(coarseindexes),size(coarseindexes)), a1_gridvals, a2_gridvals, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3,0);
    % DiscountedEV is [N_d2,N_a1,1,N_a2,N_z] (current z), so the linear index is d2 + a1prime + a2 + z (same for every e)
    d2coarsea2z=d2ind+N_d2*(coarseindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*zind; % [N_d,2n+1,N_a1,N_a2,N_z,N_e]
    entireRHS1=ReturnMatrix1+DiscountedEV(d2coarsea2z);
    [~,offset1]=max(entireRHS1,[],2);                      % [N_d,1,N_a1,N_a2,N_z,N_e]
    % COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
    coarseoffset=reshape(offset1,[N_d,N_a,N_z,N_e])-1;     % 0 to 2n, steps above loweredge, per d
    % The new reference: THE LAYER 1 ANSWER per d, taken straight, UNCLAMPED
    aprimeReferencePolicyNew(:,:,:,:,jj)=loweredge_j+coarseoffset;

    %% LAYER 2: the interpolation layer, one coarse cell either side of the clamped midpoint, per d
    midpoint=loweredge_j+min(max(coarseoffset,1),2*n-1);   % [N_d,N_a,N_z,N_e]
    a1primeindexes=reshape(midpoint+(midpoint-1)*n2short,[N_d,1,N_a1,N_a2,N_z,N_e])+(-n2short-1:1:1+n2short); % [N_d,n2long,N_a1,N_a2,N_z,N_e], fine indices
    ReturnMatrix2=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d2, n2long, n_a1,n_a2,n_z,n_e, d_gridvals, reshape(a1prime_grid(a1primeindexes),size(a1primeindexes)), a1_gridvals, a2_gridvals, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3,0);
    % DiscountedEVinterp is [N_d2,N_a1prime,1,N_a2,N_z] (current z)
    d2finea2z=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1prime*a2ind+N_d2*N_a1prime*N_a2*zind; % [N_d,n2long,N_a1,N_a2,N_z,N_e]
    entireRHS2=ReturnMatrix2+DiscountedEVinterp(d2finea2z);
    [Vd,offsetL2]=max(entireRHS2,[],2);                    % [N_d,1,N_a1,N_a2,N_z,N_e]
    L2d=reshape(offsetL2,[N_d,N_a,N_z,N_e]);               % 1 to n2long, per d

    %% Then the max over d
    [Vtemp,dstar]=max(reshape(Vd,[N_d,N_a,N_z,N_e]),[],1); % [1,N_a,N_z,N_e]
    V(:,:,:,jj)=reshape(Vtemp,[N_a,N_z,N_e]);
    dstar=reshape(dstar,[N_a,N_z,N_e]);

    % Everything below is read AT THE CHOSEN d. Reshaped because with N_d=1 L2d and midpoint can be
    % vectors and a vector indexed by a vector takes the SOURCE's orientation.
    lin=dstar+N_d*(0:1:N_a-1)'+N_d*N_a*(0:1:N_z-1)+N_d*N_a*N_z*shiftdim(0:1:N_e-1,-1); % [N_a,N_z,N_e], into an [N_d,N_a,N_z,N_e] array
    L2star=reshape(L2d(lin),size(lin));
    midstar=reshape(midpoint(lin),size(lin));

    %% L2 flag, for the cell the chosen d landed in
    % The standard GI raw's rule, with the two cell endpoints at window positions 1 and n2long in the
    % chosen d's row of ReturnMatrix2. Computed from L2star BEFORE the re-spelling below.
    base=dstar+N_d*n2long*(0:1:N_a-1)'+N_d*n2long*N_a*(0:1:N_z-1)+N_d*n2long*N_a*N_z*shiftdim(0:1:N_e-1,-1); % window position 1, at the chosen d
    linidx_lower=base;
    linidx_upper=base+N_d*(n2long-1);
    isInfLower=(ReturnMatrix2(linidx_lower)==-Inf);
    isInfUpper=(ReturnMatrix2(linidx_upper)==-Inf);
    inLowerStrict=(L2star>=2)         & (L2star<=n2short+1);
    inUpperStrict=(L2star>=n2short+3) & (L2star<=n2long-1);
    Policy(4,:,:,:,jj)=shiftdim(2+(inLowerStrict & isInfLower)-(inUpperStrict & isInfUpper),-1);

    %% Policy, re-spelled from (midpoint, offset within n2long) to (lower coarse point, L2)
    % The standard GI raw's lines. L2 ends up in [1,n2short+2].
    adjust=(L2star<1+n2short+1);
    Policy(1,:,:,:,jj)=shiftdim(dstar,-1);
    Policy(2,:,:,:,jj)=shiftdim(midstar-adjust,-1);
    Policy(3,:,:,:,jj)=shiftdim(adjust.*L2star+(1-adjust).*(L2star-n2short-1),-1);
end

% NOTE ON THE ENCODING, inherited from the standard GI raw: the window's top fine point can come out as
% either (loweredge+2n, 1) or (loweredge+2n-1, n2short+2). Anything comparing these raws must use the
% DECODED fine point (1+n2short)*(P1-1)+L2 and never the raw channels.

end
