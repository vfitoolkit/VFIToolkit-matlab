function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_ExpAssetz_LSseed_nod1_raw(V,n_d2,n_a1,n_a2,n_z,N_j, d2_gridvals,a1_gridvals,a2_grid,z_gridvals_J, pi_z_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames,aprimeFnParamNames, vfoptions)
% The SEED sweep for vfoptions.localsearch, experience asset whose aprimeFn also depends on z (experienceassetz),
% slowOLG, without d1: EXACTLY the unrestricted ValueFnIter_FHorz_TPath_SingleStep_ExpAssetz_nod1_raw
% (lowmemory=0), and in addition, as the third output, the a1prime argmax PER d (d=d2), [N_d2,N_a,N_z,N_j], which
% is what the local search sweeps centre their windows on. V and Policy are those of the unrestricted raw.
% A seed sweep is a FULL sweep, so it honours exactly the lowmemory branches of the unrestricted raw:
% lowmemory=1 loops over z. The EV (including the z-dependent a2prime interpolation, which is indexed by CURRENT z
% in dim 3) is built for all z exactly as at lowmemory=0 and then sliced by current z, so only the return matrix
% and the RHS are per z; the max (and the per-d argmax over a1prime) is taken over the same column, so V, Policy
% and the third output are bit-identical to lowmemory=0. lowmemory>=2 errors (the unrestricted raw has no such
% branch).

N_d2=prod(n_d2);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a=N_a1*N_a2;
N_z=prod(n_z);

Policy=zeros(N_a,N_z,N_j,'gpuArray'); %first dim indexes the optimal choice for d and a1prime rest of dimensions a,z
aprimeReferencePolicyNew=zeros(N_d2,N_a,N_z,N_j,'gpuArray');

%%
% n_a1prime=n_a1;
% a1prime_gridvals=a1_gridvals;
a2_gridvals=CreateGridvals(n_a2,a2_grid,1);

if vfoptions.lowmemory==1
    special_n_z=ones(1,length(n_z));
elseif vfoptions.lowmemory>=2
    error('vfoptions.lowmemory=K not supported for ValueFnIter_FHorz_TPath_SingleStep_ExpAssetz_LSseed_nod1_raw')
end

%% j=N_j

% Temporarily save the time period of V that is being replaced
Vtemp_j=V(:,:,N_j);

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if vfoptions.lowmemory==0
    ReturnMatrix=CreateReturnFnMatrix_ExpAsset_Disc(ReturnFn, 0, n_d2, n_a1, n_a1,n_a2, n_z, d2_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, z_gridvals_J(:,:,N_j), ReturnFnParamsCell,0,0); % Level=0, Refine=0
    %Calc the max and it's index
    [Vtemp,maxindex]=max(ReturnMatrix,[],1);
    V(:,:,N_j)=Vtemp;
    Policy(:,:,N_j)=maxindex;
    % The seed reference: the a1prime argmax per d (the fold is d2 fastest)
    [~,a1primeperd]=max(reshape(ReturnMatrix,[N_d2,N_a1,N_a,N_z]),[],2);
    aprimeReferencePolicyNew(:,:,:,N_j)=reshape(a1primeperd,[N_d2,N_a,N_z]);
elseif vfoptions.lowmemory==1
    for z_c=1:N_z
        z_val=z_gridvals_J(z_c,:,N_j);
        ReturnMatrix_z=CreateReturnFnMatrix_ExpAsset_Disc(ReturnFn, 0, n_d2, n_a1, n_a1,n_a2, special_n_z, d2_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, z_val, ReturnFnParamsCell,0,0); % Level=0, Refine=0
        %Calc the max and it's index
        [Vtemp,maxindex]=max(ReturnMatrix_z,[],1);
        V(:,z_c,N_j)=Vtemp;
        Policy(:,z_c,N_j)=maxindex;
        % The seed reference: the a1prime argmax per d (the fold is d2 fastest)
        [~,a1primeperd]=max(reshape(ReturnMatrix_z,[N_d2,N_a1,N_a]),[],2);
        aprimeReferencePolicyNew(:,:,z_c,N_j)=reshape(a1primeperd,[N_d2,N_a]);
    end
end

%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    VKronNext_j=Vtemp_j; % Has been presaved before it was replaced
    Vtemp_j=V(:,:,jj); % Grab this before it is replaced/updated

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [a2primeIndex,a2primeProbs]=CreateExperienceAssetzFnMatrix(aprimeFn, n_d2, n_a2, n_z, d2_gridvals, a2_grid, z_gridvals_J(:,:,jj), aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
    % Note: aprimeIndex is [N_d2,N_a2,N_z], whereas aprimeProbs is [N_d2,N_a2,N_z]   (N_z here is the current z)

    aprimeIndex=repelem((1:1:N_a1)',N_d2,N_a2,N_z)+N_a1*repmat((a2primeIndex-1),N_a1,1,1); % [N_d2*N_a1,N_a2,N_z]
    aprimeplus1Index=repelem((1:1:N_a1)',N_d2,N_a2,N_z)+N_a1*repmat(a2primeIndex,N_a1,1,1); % [N_d2*N_a1,N_a2,N_z]
    aprimeProbs=repmat(a2primeProbs,N_a1,1,1,N_z);  % [N_d2*N_a1,N_a2,N_z]    (z dim already present, no repmat over z; but need to add zprime)

    Vlower=reshape(VKronNext_j(aprimeIndex(:),:),[N_d2*N_a1,N_a2,N_z,N_z]); % (d2*a1prime,a2,z,zprime)
    Vupper=reshape(VKronNext_j(aprimeplus1Index(:),:),[N_d2*N_a1,N_a2,N_z,N_z]);
    % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
    skipinterp=(Vlower==Vupper);
    aprimeProbs(skipinterp)=0; % effectively skips interpolation

    % Switch EV from being in terms of a2prime to being in terms of d2 and a2
    EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper; % (d2*a1prime,a2,z,zprime)
    EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
    EV(aprimeProbs==1)=Vlower(aprimeProbs==1);
    % Already applied the probabilities from interpolating onto grid

    EV=EV.*shiftdim(pi_z_J(:,:,jj),-2); % pi shaped [1,1,z,zprime] -- no transpose since current z is dim 3
    EV(isnan(EV))=0; %multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
    EV=reshape(sum(EV,4),[N_d2*N_a1,N_a2,N_z]); % no squeeze: with N_a2=1 it would drop the a2 dim % sum over zprime, leaving current z

    DiscountedEV=DiscountFactorParamsVec*repelem(EV,1,N_a1,1);

    if vfoptions.lowmemory==0
        ReturnMatrix=CreateReturnFnMatrix_ExpAsset_Disc(ReturnFn, 0, n_d2, n_a1, n_a1,n_a2, n_z, d2_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, z_gridvals_J(:,:,jj), ReturnFnParamsCell,0,0); % Level=0, Refine=0

        entireRHS=ReturnMatrix+DiscountedEV;

        %Calc the max and it's index
        [Vtemp,maxindex]=max(entireRHS,[],1);

        V(:,:,jj)=shiftdim(Vtemp,1);
        Policy(:,:,jj)=shiftdim(maxindex,1);

        % The seed reference: the a1prime argmax per d (the fold is d2 fastest)
        [~,a1primeperd]=max(reshape(entireRHS,[N_d2,N_a1,N_a,N_z]),[],2);
        aprimeReferencePolicyNew(:,:,:,jj)=reshape(a1primeperd,[N_d2,N_a,N_z]);

    elseif vfoptions.lowmemory==1
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,jj);
            DiscountedEV_z=DiscountedEV(:,:,z_c); % EV (and its a2prime interpolation) is indexed by current z in dim 3

            ReturnMatrix_z=CreateReturnFnMatrix_ExpAsset_Disc(ReturnFn, 0, n_d2, n_a1, n_a1,n_a2, special_n_z, d2_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, z_val, ReturnFnParamsCell,0,0); % Level=0, Refine=0

            entireRHS_z=ReturnMatrix_z+DiscountedEV_z;

            %Calc the max and it's index
            [Vtemp,maxindex]=max(entireRHS_z,[],1);
            V(:,z_c,jj)=Vtemp;
            Policy(:,z_c,jj)=maxindex;

            % The seed reference: the a1prime argmax per d (the fold is d2 fastest)
            [~,a1primeperd]=max(reshape(entireRHS_z,[N_d2,N_a1,N_a]),[],2);
            aprimeReferencePolicyNew(:,:,z_c,jj)=reshape(a1primeperd,[N_d2,N_a]);
        end
    end
end

Policy=shiftdim(Policy,-1);

end
