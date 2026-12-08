function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_ExpAssetz_LS1_e_raw(V,n_d1,n_d2,n_a1,n_a2,n_z,n_e,N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search, finite horizon, slowOLG, experience asset whose aprimeFn also depends on z (experienceassetz),
% with d1, with e. The V input is next period value fn (across all ages), the V output is this period.
% As ValueFnIter_FHorz_TPath_SingleStep_ExpAssetz_LS1_raw, with the i.i.d. e: a1prime is restricted to a
% window of 2*nlocalsearch+1 grid points around aprimeReferencePolicy, d=(d1,d2) is searched in FULL, the
% reference is CONDITIONAL ON d, and the max is taken in two stages (over a1prime per d, which is the new
% reference, then over d).
% a2prime is not a choice: aprimeFn sets it from (d2,a2,z), so EV is built exactly as in the unrestricted
% ValueFnIter_FHorz_TPath_SingleStep_ExpAssetz_e_raw (expectation over e first, then the a2prime
% interpolation, then the expectation over zprime), over (d2,a1prime,a2,z) with z the CURRENT z, and only then
% gathered at the window. EV does not depend on e; the window does.
%
% THE REFERENCE: [N_d,N_a,N_z,N_e,N_j], N_d=N_d1*N_d2 (d1 fastest), N_a=N_a1*N_a2 (a1 fastest), entries
% a1prime indices. j=N_j uses EV=0, as in the unrestricted raw.
%
% Policy comes out in the SAME Kron form as the unrestricted raw, the folded (d1,d2,a1prime) index with d
% fastest, [1,N_a,N_z,N_e,N_j], so the dispatcher's UnKron applies unchanged.
% Tie-breaking differs from the folded raw (lowest d among the per-d maxima, rather than linear order);
% two names for one value, V is unaffected.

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

Policy=zeros(N_a,N_z,N_e,N_j,'gpuArray');
aprimeReferencePolicyNew=zeros(N_d,N_a,N_z,N_e,N_j,'gpuArray');

a2_gridvals=CreateGridvals(n_a2,a2_grid,1);

d2ind=repelem(gpuArray(1:1:N_d2)',N_d1,1); % the d2 of each d=(d1,d2), [N_d,1]
a2ind=shiftdim(gpuArray(0:1:N_a2-1),-2); % [1,1,1,N_a2], already includes -1
zind=shiftdim(gpuArray(0:1:N_z-1),-3); % [1,1,1,1,N_z], already includes -1
% (no e index into EV: EV does not depend on e, the e dim of the window index broadcasts)

%% The window, one per (d,a,z,e,j)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a1-2*n); % [N_d,N_a,N_z,N_e,N_j], an a1prime index

%% Iterate backwards through j, starting from j=N_j
% Temporarily save the time period of V that is being replaced
Vtemp_j=V(:,:,:,N_j);

for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);

    if jj==N_j
        % terminal age has no continuation in TPath
        DiscountedEV=zeros(N_d2*N_a1,N_a2,N_z,'gpuArray');
    else
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        VKronNext_j=Vtemp_j; % Has been presaved before it was replaced
        Vtemp_j=V(:,:,:,jj); % Grab this before it is replaced/updated

        % EV, exactly as in the unrestricted raw
        aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
        [a2primeIndex,a2primeProbs]=CreateExperienceAssetzFnMatrix(aprimeFn, n_d2, n_a2, n_z, d2_gridvals, a2_grid, z_gridvals_J(:,:,jj), aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
        % Note: aprimeIndex is [N_d2,N_a2,N_z], whereas aprimeProbs is [N_d2,N_a2,N_z]   (N_z here is the current z)

        aprimeIndex=repelem((1:1:N_a1)',N_d2,N_a2,N_z)+N_a1*repmat(a2primeIndex-1,N_a1,1,1); % [N_d2*N_a1,N_a2,N_z]
        aprimeplus1Index=repelem((1:1:N_a1)',N_d2,N_a2,N_z)+N_a1*repmat(a2primeIndex,N_a1,1,1); % [N_d2*N_a1,N_a2,N_z]
        aprimeProbs=repmat(a2primeProbs,N_a1,1,1,N_z); % [N_d2*N_a1,N_a2,N_z]    (z dim already present, no repmat over z; but need to add zprime)

        EVpre=sum(shiftdim(pi_e_J(:,jj+1),-2).*VKronNext_j,3); % Expectations over e [pi_e_J(:,jj+1) is the distribution of the e realized in period jj+1]

        Vlower=reshape(EVpre(aprimeIndex(:),:),[N_d2*N_a1,N_a2,N_z,N_z]); % (d2*a1prime,a2,z,zprime)
        Vupper=reshape(EVpre(aprimeplus1Index(:),:),[N_d2*N_a1,N_a2,N_z,N_z]);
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
        DiscountedEV=DiscountFactorParamsVec*reshape(EV,[N_d2*N_a1,N_a2,N_z]); % (d2,a1prime,a2,z)
    end

    loweredge_j=loweredge(:,:,:,:,jj); % [N_d,N_a,N_z,N_e]
    a1primeindexes=reshape(loweredge_j,[N_d,1,N_a1,N_a2,N_z,N_e])+(0:1:2*n); % [N_d,2n+1,N_a1,N_a2,N_z,N_e], d fastest

    %% Return matrix on the window only
    % Level 3 takes the a1prime values as given and returns [N_d,N_a1prime,N_a1,N_a2,N_z,N_e], d unfolded
    ReturnMatrix=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d2, 2*n+1, n_a1,n_a2,n_z,n_e, d_gridvals, reshape(a1_gridvals(a1primeindexes),size(a1primeindexes)), a1_gridvals, a2_gridvals, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3,0);

    % DiscountedEV is (d2,a1prime,a2,z), z the current z: each d reads the EV of its own d2, at its own (a2,z);
    % the index carries the e dim of a1primeindexes, so the same EV is read for every e
    d2a1primea2z=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*zind; % [N_d,2n+1,N_a1,N_a2,N_z,N_e]
    entireRHS=ReturnMatrix+DiscountedEV(d2a1primea2z);

    %% Two maxima: over a1prime per d (the new reference), then over d
    [Vd,offset1]=max(entireRHS,[],2);                               % [N_d,1,N_a1,N_a2,N_z,N_e]
    % COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
    coarseoffset=reshape(offset1,[N_d,N_a,N_z,N_e])-1;              % 0 to 2n, steps above loweredge, per d
    aprimeRefNew_j=loweredge_j+coarseoffset;

    [Vtemp,dstar]=max(reshape(Vd,[N_d,N_a,N_z,N_e]),[],1);          % [1,N_a,N_z,N_e]
    V(:,:,:,jj)=reshape(Vtemp,[N_a,N_z,N_e]);
    dstar=reshape(dstar,[N_a,N_z,N_e]);

    % a1prime at the chosen d. The lookup must use dstar and not the state index. Reshaped because with
    % N_d=1 the source can be a vector, and a vector indexed by a vector takes the SOURCE's orientation.
    a1primestar=reshape(aprimeRefNew_j(dstar+N_d*(0:1:N_a-1)'+N_d*N_a*(0:1:N_z-1)+N_d*N_a*N_z*shiftdim(0:1:N_e-1,-1)),[N_a,N_z,N_e]); % [N_a,N_z,N_e]

    % The folded (d1,d2,a1prime) index, d fastest, as the unrestricted raw's repelem(EV,N_d1,N_a1,1) layout
    Policy(:,:,:,jj)=dstar+N_d*(a1primestar-1);
    aprimeReferencePolicyNew(:,:,:,:,jj)=aprimeRefNew_j;
end

%% Output shape for policy, the same as the unrestricted raw
Policy=shiftdim(Policy,-1);

end
