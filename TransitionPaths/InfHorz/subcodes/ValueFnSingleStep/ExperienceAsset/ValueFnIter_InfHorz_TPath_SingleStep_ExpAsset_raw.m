function [V,Policy]=ValueFnIter_InfHorz_TPath_SingleStep_ExpAsset_raw(Vnext,n_d1,n_d2,n_a1, n_a2,n_z, d_gridvals, d2_gridvals, a1_gridvals, a2_grid, z_gridvals, pi_z, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames,aprimeFnParamNames, vfoptions)

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a=N_a1*N_a2;
N_z=prod(n_z);

V=zeros(N_a,N_z,'gpuArray');
PolicyTemp=zeros(1,N_a,N_z,'gpuArray');
Policy=zeros(3,N_a,N_z,'gpuArray'); % d1, d2, a1prime

%%
a2_gridvals=CreateGridvals(n_a2,a2_grid,1);
% n_a1prime=n_a1;
% a1prime_gridvals=a1_gridvals;

if vfoptions.lowmemory>0
    special_n_z=ones(1,length(n_z));
end

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames);
DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames);
DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames);
[a2primeIndex,a2primeProbs]=CreateExperienceAssetFnMatrix(aprimeFn, n_d2, n_a2, d2_gridvals, a2_grid, aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
% Note: aprimeIndex is [N_d2,N_a2], whereas aprimeProbs is [N_d2,N_a2]

aprimeIndex=repelem((1:1:N_a1)',N_d2,N_a2)+N_a1*repmat(a2primeIndex-1,N_a1,1,1); % [N_d2*N_a1,N_a2]
aprimeplus1Index=repelem((1:1:N_a1)',N_d2,N_a2)+N_a1*repmat(a2primeIndex,N_a1,1,1); % [N_d2*N_a1,N_a2]
aprimeProbs=repmat(a2primeProbs,N_a1,1,N_z); % [N_d2*N_a1,N_a2,N_z]

Vlower=reshape(Vnext(aprimeIndex(:),:),[N_d2*N_a1,N_a2,N_z]);
Vupper=reshape(Vnext(aprimeplus1Index(:),:),[N_d2*N_a1,N_a2,N_z]);
% Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
skipinterp=(Vlower==Vupper);
aprimeProbs(skipinterp)=0; % effectively skips interpolation

% Switch EV from being in terms of a2prime to being in terms of d2 and a2
EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper; % (d2,a1prime,a2,zprime)
EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
EV(aprimeProbs==1)=Vlower(aprimeProbs==1);
% Already applied the probabilities from interpolating onto grid

if vfoptions.lowmemory==0
    % EV is over (d2,a1prime,a2,zprime)
    EVinf=(EV==-Inf);
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=reshape(EV,[],size(pi_z',1))*pi_z'; % expectation over zprime as a matrix product, leading dims folded
    EV(reshape(EVinf,[],size(pi_z',1))*(pi_z'>0)>0)=-Inf; % exact -Inf restoration
    EV=squeeze(reshape(EV,[size(EVinf,1),size(EVinf,2),1,size(pi_z',2)]));
    % EV is over (d2,a1prime,a2,z)

    ReturnMatrix=CreateReturnFnMatrix_ExpAsset_Disc(ReturnFn, n_d1,n_d2, n_a1, n_a1,n_a2,n_z, d_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, z_gridvals, ReturnFnParamsCell,0,0); % Level=0, Refine=0
    % (d,aprime,a,z)

    entireRHS=ReturnMatrix+DiscountFactorParamsVec*repelem(EV,N_d1,N_a1);

    % Calc the max and it's index
    [Vtemp,maxindex]=max(entireRHS,[],1);

    V=shiftdim(Vtemp,1);
    PolicyTemp=maxindex;

elseif vfoptions.lowmemory==1

    for z_c=1:N_z
        ReturnMatrix_z=CreateReturnFnMatrix_ExpAsset_Disc(ReturnFn, n_d1,n_d2, n_a1, n_a1,n_a2,special_n_z, d_gridvals, a1_gridvals, a1_gridvals, a2_gridvals, z_gridvals, ReturnFnParamsCell,0,0); % Level=0, Refine=0

        % Calc the condl expectation term (except beta), which depends on z but not on control variables
        EV_z=EV.*shiftdim(pi_z(z_c,:)',-2);
        EV_z(isnan(EV_z))=0; %multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
        EV_z=sum(EV_z,3);

        entireRHS_z=ReturnMatrix_z+DiscountFactorParamsVec*repelem(EV_z,N_d1,N_a1,1);

        %Calc the max and it's index
        [Vtemp,maxindex]=max(entireRHS_z,[],1);
        V(:,z_c)=Vtemp;
        PolicyTemp(1,:,z_c)=maxindex;
    end
end

dind=rem(PolicyTemp-1,N_d1*N_d2)+1;
Policy(1,:,:)=rem(dind-1,N_d1)+1;
Policy(2,:,:)=ceil(dind/(N_d1));
Policy(3,:,:)=ceil(PolicyTemp/(N_d1*N_d2));

end
