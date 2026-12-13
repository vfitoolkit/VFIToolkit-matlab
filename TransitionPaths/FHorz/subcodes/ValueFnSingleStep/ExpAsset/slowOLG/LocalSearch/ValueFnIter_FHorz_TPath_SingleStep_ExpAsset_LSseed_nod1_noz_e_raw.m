function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset_LSseed_nod1_noz_e_raw(V,n_d2,n_a1,n_a2,n_e, N_j, d2_gridvals,a1_gridvals,a2_grid, e_gridvals_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions)
% The SEED sweep for vfoptions.localsearch, experience asset, slowOLG, no d1 (d=d2), no z, with e: EXACTLY the
% unrestricted ValueFnIter_FHorz_TPath_SingleStep_ExpAsset_nod1_noz_e_raw, and in addition, as the
% third output, the a1prime argmax PER d=d2, [N_d,N_a,N_e,N_j] (N_d=N_d2), which is what the local
% search sweeps centre their windows on. V and Policy are those of the unrestricted raw.
% lowmemory: exactly the levels of the unrestricted raw, 0 and 1 (1 loops over e). Only the return matrix (and
% so the RHS) is built per e; EV, the max over the folded (d2,a1prime) and the a1prime argmax per d2 are the
% same arithmetic as at lowmemory=0, so V, Policy and aprimeReferencePolicyNew are bit-identical.

N_d2=prod(n_d2);
N_d=N_d2; % no d1
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a=N_a1*N_a2;
N_e=prod(n_e);

if vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory>1
    error('vfoptions.lowmemory=%i not supported for ValueFnIter_FHorz_TPath_SingleStep_ExpAsset_LSseed_nod1_noz_e_raw',vfoptions.lowmemory)
end

Policy=zeros(N_a,N_e,N_j,'gpuArray'); %first dim indexes the optimal choice for d and a1prime rest of dimensions a,z
aprimeReferencePolicyNew=zeros(N_d,N_a,N_e,N_j,'gpuArray');

%%
a2_gridvals=CreateGridvals(n_a2,a2_grid,1);

%% j=N_j

% Temporarily save the time period of V that is being replaced
Vtemp_j=V(:,:,N_j);

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if vfoptions.lowmemory==0
    ReturnMatrix=CreateReturnFnMatrix_ExpAsset_Disc(ReturnFn, 0,n_d2,n_a1,n_a1,n_a2,n_e,d2_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, e_gridvals_J(:,:,N_j), ReturnFnParamsCell,0,0); % Level=0, Refine=0
    %Calc the max and it's index
    [Vtemp,maxindex]=max(ReturnMatrix,[],1);
    V(:,:,N_j)=Vtemp;
    Policy(:,:,N_j)=maxindex;
    % The seed reference: the a1prime argmax per d (the fold is d fastest)
    [~,a1primeperd]=max(reshape(ReturnMatrix,[N_d,N_a1,N_a,N_e]),[],2);
    aprimeReferencePolicyNew(:,:,:,N_j)=reshape(a1primeperd,[N_d,N_a,N_e]);
elseif vfoptions.lowmemory==1
    for e_c=1:N_e
        e_val=e_gridvals_J(e_c,:,N_j);
        ReturnMatrix_e=CreateReturnFnMatrix_ExpAsset_Disc(ReturnFn, 0,n_d2,n_a1,n_a1,n_a2,special_n_e,d2_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, e_val, ReturnFnParamsCell,0,0); % Level=0, Refine=0
        %Calc the max and it's index
        [Vtemp,maxindex]=max(ReturnMatrix_e,[],1);
        V(:,e_c,N_j)=Vtemp;
        Policy(:,e_c,N_j)=maxindex;
        % The seed reference: the a1prime argmax per d (the fold is d fastest)
        [~,a1primeperd]=max(reshape(ReturnMatrix_e,[N_d,N_a1,N_a]),[],2);
        aprimeReferencePolicyNew(:,:,e_c,N_j)=reshape(a1primeperd,[N_d,N_a]);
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
    [a2primeIndex,a2primeProbs]=CreateExperienceAssetFnMatrix(aprimeFn, n_d2, n_a2, d2_gridvals, a2_grid, aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
    % Note: aprimeIndex is [N_d2,N_a2], whereas aprimeProbs is [N_d2,N_a2]

    aprimeIndex=repelem((1:1:N_a1)',N_d2,N_a2)+N_a1*repmat((a2primeIndex-1),N_a1,1); % [N_d2*N_a1,N_a2]
    aprimeplus1Index=repelem((1:1:N_a1)',N_d2,N_a2)+N_a1*repmat(a2primeIndex,N_a1,1); % [N_d2*N_a1,N_a2]
    aprimeProbs=repmat(a2primeProbs,N_a1,1,1);  % [N_d2*N_a1,N_a2]

    EVpre=sum(pi_e_J(:,jj+1)'.*VKronNext_j,2);    % Expectations over e

    Vlower=reshape(EVpre(aprimeIndex(:)),[N_d2*N_a1,N_a2]);
    Vupper=reshape(EVpre(aprimeplus1Index(:)),[N_d2*N_a1,N_a2]);
    % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
    skipinterp=(Vlower==Vupper);
    aprimeProbs(skipinterp)=0; % effectively skips interpolation

    % Switch EV from being in terms of a2prime to being in terms of d2 and a2
    EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper; % (d2,a1prime,a2,u,zprime)
    EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
    EV(aprimeProbs==1)=Vlower(aprimeProbs==1);
    % Already applied the probabilities from interpolating onto grid

    if vfoptions.lowmemory==0
        ReturnMatrix=CreateReturnFnMatrix_ExpAsset_Disc(ReturnFn, 0,n_d2,n_a1,n_a1,n_a2,n_e, d2_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, e_gridvals_J(:,:,jj), ReturnFnParamsCell,0,0); % Level=0, Refine=0

        entireRHS=ReturnMatrix+DiscountFactorParamsVec*repelem(EV,1,N_a1,1); % should autofill e dimension

        %Calc the max and it's index
        [Vtemp,maxindex]=max(entireRHS,[],1);

        V(:,:,jj)=shiftdim(Vtemp,1);
        Policy(:,:,jj)=shiftdim(maxindex,1);

        % The seed reference: the a1prime argmax per d (the fold is d fastest)
        [~,a1primeperd]=max(reshape(entireRHS,[N_d,N_a1,N_a,N_e]),[],2);
        aprimeReferencePolicyNew(:,:,:,jj)=reshape(a1primeperd,[N_d,N_a,N_e]);

    elseif vfoptions.lowmemory==1
        DiscountedEV=DiscountFactorParamsVec*repelem(EV,1,N_a1,1); % the same array as is added at lowmemory=0
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);
            ReturnMatrix_e=CreateReturnFnMatrix_ExpAsset_Disc(ReturnFn, 0,n_d2,n_a1,n_a1,n_a2,special_n_e, d2_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, e_val, ReturnFnParamsCell,0,0); % Level=0, Refine=0
            % (d2,a1prime,a)

            entireRHS_e=ReturnMatrix_e+DiscountedEV;

            %Calc the max and it's index
            [Vtemp,maxindex]=max(entireRHS_e,[],1);

            V(:,e_c,jj)=shiftdim(Vtemp,1);
            Policy(:,e_c,jj)=shiftdim(maxindex,1);

            % The seed reference: the a1prime argmax per d (the fold is d fastest)
            [~,a1primeperd]=max(reshape(entireRHS_e,[N_d,N_a1,N_a]),[],2);
            aprimeReferencePolicyNew(:,:,e_c,jj)=reshape(a1primeperd,[N_d,N_a]);
        end
    end
end

Policy=shiftdim(Policy,-1);

end
