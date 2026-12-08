function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAsset_DC1_noz_raw(V,n_d1,n_d2,n_a1,n_a2,N_j, d_gridvals,d2_gridvals,a1_gridvals,a2_grid, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions)
% fastOLG just means parallelize over "age" (j)

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=N_d1*N_d2;
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a=N_a1*N_a2;

%%
% n-Monotonicity
level1ii=round(linspace(1,n_a1,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

d2ind=repelem(gpuArray(1:1:N_d2)',N_d1,1); % [N_d,1]; maps full d-index to d2-component (d_gridvals has d1 fastest)
a2ind=shiftdim(gpuArray(0:1:N_a2-1),-2);
jind=shiftdim(gpuArray(0:1:N_j-1),-3);

%% First, create the big 'next period (of transition path) expected value fn.
% fastOLG will be N_d*N_aprime by N_a*N_j*N_z (note: N_aprime is just equal to N_a)

DiscountFactorParamsVec=CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j);
DiscountFactorParamsVec=prod(DiscountFactorParamsVec,2);
DiscountFactorParamsVec=shiftdim(DiscountFactorParamsVec,-2);

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

if vfoptions.EVpre==0
    aprimeFnParamsVec=CreateAgeMatrixFromParams(Parameters, aprimeFnParamNames,N_j);
    [a2primeIndex,a2primeProbs]=CreateExperienceAssetFnMatrix_J(aprimeFn, n_d2, n_a2, N_j, d2_gridvals, a2_grid, aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
    % Note: aprimeIndex is [N_d2,N_a2,N_j], whereas aprimeProbs is [N_d2,N_a2,N_j]

    aprimeIndex=repelem((1:1:N_a1)',N_d2,1,1)+N_a1*repmat((a2primeIndex-1),N_a1,1,1); % [N_d2*N_a1,N_a2,N_j], autofill the [1,N_a1,N_j] dimensions for the first part
    aprimeplus1Index=repelem((1:1:N_a1)',N_d2,1,1)+N_a1*repmat(a2primeIndex,N_a1,1,1); % [N_d2*N_a1,N_a2,N_j], autofill the [1,N_a1,N_j] dimensions for the first part
    aprimeProbs=repmat(a2primeProbs,N_a1,1,1);  % [N_d2*N_a1,N_a2,N_j]

    EVpre=[V(:,2:N_j), zeros(N_a,1,'gpuArray')]; % I use zeros in j=N_j so that can just use pi_z_J to create expectations
    % EVpre is (aprime,j)

    % Need to add the indexes for j to the aprimeIndex, remember fastOLG so V is (a,j)-by-1
    Vlower=reshape(EVpre(aprimeIndex+shiftdim(N_a*gpuArray(0:1:N_j-1),-1)),[N_d2*N_a1,N_a2,N_j]);
    Vupper=reshape(EVpre(aprimeplus1Index+shiftdim(N_a*gpuArray(0:1:N_j-1),-1)),[N_d2*N_a1,N_a2,N_j]);
    % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
    skipinterp=(Vlower==Vupper);
    aprimeProbs(skipinterp)=0; % effectively skips interpolation

    % Switch EV from being in terms of a2prime to being in terms of d2 and a2
    EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper; % (d2,a1prime,a2,N_j)
    EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
    EV(aprimeProbs==1)=Vlower(aprimeProbs==1);
    % Already applied the probabilities from interpolating onto grid

    EV=reshape(sum(EV,4),[N_d2*N_a1,N_a2,N_j]); % (aprime,1,j), 2nd dim will be autofilled with a
elseif vfoptions.EVpre==1
    % This is used for 'Matched Expecations Path'
    aprimeFnParamsVec=CreateAgeMatrixFromParams(Parameters, aprimeFnParamNames,N_j);
    [a2primeIndex,a2primeProbs]=CreateExperienceAssetFnMatrix_J(aprimeFn, n_d2, n_a2, N_j, d2_gridvals, a2_grid, aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
    % Note: aprimeIndex is [N_d2,N_a2,N_j], whereas aprimeProbs is [N_d2,N_a2,N_j]

    aprimeIndex=repelem((1:1:N_a1)',N_d2,1,1)+N_a1*repmat((a2primeIndex-1),N_a1,1,1); % [N_d2*N_a1,N_a2,N_j], autofill the [1,N_a1,N_j] dimensions for the first part
    aprimeplus1Index=repelem((1:1:N_a1)',N_d2,1,1)+N_a1*repmat(a2primeIndex,N_a1,1,1); % [N_d2*N_a1,N_a2,N_j], autofill the [1,N_a1,N_j] dimensions for the first part
    aprimeProbs=repmat(a2primeProbs,N_a1,1,1);  % [N_d2*N_a1,N_a2,N_j]

    % Need to add the indexes for j to the aprimeIndex, remember fastOLG so V is (a,j)-by-1
    Vlower=reshape(V(aprimeIndex+shiftdim(N_a*gpuArray(0:1:N_j-1),-1)),[N_d2*N_a1,N_a2,N_j]);
    Vupper=reshape(V(aprimeplus1Index+shiftdim(N_a*gpuArray(0:1:N_j-1),-1)),[N_d2*N_a1,N_a2,N_j]);
    % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
    skipinterp=(Vlower==Vupper);
    aprimeProbs(skipinterp)=0; % effectively skips interpolation

    % Switch EV from being in terms of a2prime to being in terms of d2 and a2
    EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper; % (d2,a1prime,a2,N_j)
    EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
    EV(aprimeProbs==1)=Vlower(aprimeProbs==1);
    % Already applied the probabilities from interpolating onto grid

    EV=reshape(sum(EV,4),[N_d2*N_a1,N_a2,N_j]); % (aprime,1,j), 2nd dim will be autofilled with a
end

DiscountedEV=reshape(DiscountFactorParamsVec,[1,1,1,1,N_j]).*reshape(EV,[N_d2,N_a1,1,N_a2,N_j]); % (d2,a1prime,1,a2,j)
% Note: does not contain d1

V=zeros(N_a,N_j,'gpuArray');
Policy=zeros(N_a,N_j,'gpuArray');
% THE THIRD OUTPUT is for vfoptions.localsearch, on a SEED sweep (vfoptions.localsearchseed, set by Step1):
% the a1prime argmax PER d. At the level-1 points of a1 that is maxindex1 (the argmax per d over the whole
% a1prime grid). Between them it is an EXTRA per-d max over the level-2 RHS (the fold is d fastest, so reshape to
% [N_d,maxgap+1,...]); when maxgap==0 it is loweredge.
% Shape [N_d,N_a,N_j], the fastOLG (a,j) order, d1 fastest in d. The max that sets V/Policy is NOT
% changed. Only built when asked for.
if nargout>2
    aprimeReferencePolicyNew=zeros(N_d1*N_d2,N_a,N_j,'gpuArray');
end

% n-Monotonicity
ReturnMatrix_ii=CreateReturnFnMatrix_fastOLG_ExpAsset_Disc_noz(ReturnFn, n_d1, n_d2, n_a1, vfoptions.level1n,n_a2,N_j, d_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_grid, ReturnFnParamsAgeMatrix,1,0); % Level=1, Refine=0
% Refine=0 → ReturnMatrix_ii is already [N_d,N_a1prime,N_a1,N_a2,N_j] (the shape we want entireRHS_ii in).
% DiscountedEV is [N_d2,N_a1prime,1,N_a2,N_j] (no d1); use repelem to broadcast d2 across d1 so dim 1 reaches N_d.

entireRHS_ii=ReturnMatrix_ii+repelem(DiscountedEV,N_d1,1,1,1,1);

% First, we want a1prime conditional on (d,1,a)
[~,maxindex1]=max(entireRHS_ii,[],2);

% Now, get and store the full (d,aprime)
[Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d*N_a1,vfoptions.level1n*N_a2,N_j]),[],1);

% Store
curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
V(curraindex,:,:)=shiftdim(Vtempii,1);
Policy(curraindex,:,:)=shiftdim(maxindex2,1);
if nargout>2
    aprimeReferencePolicyNew(:,curraindex,:)=reshape(maxindex1,[N_d1*N_d2,vfoptions.level1n*N_a2,N_j]); % seed reference, see top
end

% Attempt for improved version
maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
for ii=1:(vfoptions.level1n-1)
    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
    if maxgap(ii)>0
        loweredge=min(maxindex1(:,1,ii,:,:,:),n_a1-maxgap(ii)); % maxindex1(:,ii), but avoid going off top of grid when we add maxgap(ii) points
        aprimeindexes=loweredge+(0:1:maxgap(ii));
        % aprime possibilities are N_d-by-maxgap(ii)+1-by-1-by-N_j
        ReturnMatrix_ii=CreateReturnFnMatrix_fastOLG_ExpAsset_Disc_noz(ReturnFn, n_d1, n_d2, maxgap(ii)+1, level1iidiff(ii),n_a2,N_j, d_gridvals, reshape(a1_gridvals(aprimeindexes),size(aprimeindexes)), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, ReturnFnParamsAgeMatrix,2,0); % Level=2, Refine=0
        d2aprimejz=d2ind+N_d2*(aprimeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*jind; % with the current aprimeii(ii):aprimeii(ii+1)
        entireRHS_ii=ReturnMatrix_ii+repelem(reshape(DiscountedEV(d2aprimejz),[N_d*(maxgap(ii)+1),N_a2,N_j]),1,level1iidiff(ii),1,1);
        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
        V(curraindex,:,:)=shiftdim(Vtempii,1);
        % maxindex does not need reworking, as with expasset there is no a2prime
        % the a1prime is relative to loweredge(allind), need to 'add' the loweredge
        dind=(rem(maxindex-1,N_d)+1);
        allind=reshape(dind,[1,1,level1iidiff(ii),N_a2,N_j])+N_d*a2ind+N_d*N_a2*jind; % loweredge is n_d-by-1-by-1-by-n_a2-by-N_j
        allind=reshape(allind,[1,level1iidiff(ii)*N_a2,N_j]);
        Policy(curraindex,:,:)=shiftdim(maxindex+N_d*(loweredge(allind)-1),1);
        if nargout>2
            [~,a1primeoffset]=max(reshape(entireRHS_ii,[N_d1*N_d2,maxgap(ii)+1,level1iidiff(ii)*N_a2,N_j]),[],2); % per-d max, see top
            aprimeReferencePolicyNew(:,curraindex,:)=reshape(reshape(loweredge,[N_d1*N_d2,1,N_a2,N_j])+reshape(a1primeoffset,[N_d1*N_d2,level1iidiff(ii),N_a2,N_j])-1,[N_d1*N_d2,level1iidiff(ii)*N_a2,N_j]);
        end
    else
        loweredge=maxindex1(:,1,ii,:,:,:);
        % Just use aprime(ii) for everything
        ReturnMatrix_ii=CreateReturnFnMatrix_fastOLG_ExpAsset_Disc_noz(ReturnFn, n_d1, n_d2, 1, level1iidiff(ii),n_a2,N_j, d_gridvals, reshape(a1_gridvals(loweredge),size(loweredge)), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_grid, ReturnFnParamsAgeMatrix,2,0); % Level=2, Refine=0
        d2aprimejz=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*jind; % with the current aprimeii(ii):aprimeii(ii+1)
        entireRHS_ii=ReturnMatrix_ii+repelem(reshape(DiscountedEV(d2aprimejz),[N_d,N_a2,N_j]),1,level1iidiff(ii),1,1);
        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
        V(curraindex,:,:)=shiftdim(Vtempii,1);
        % maxindex does not need reworking, as with expasset there is no a2prime
        % the a1prime is relative to loweredge(allind), need to 'add' the loweredge
        dind=(rem(maxindex-1,N_d)+1);
        allind=reshape(dind,[1,1,level1iidiff(ii),N_a2,N_j])+N_d*a2ind+N_d*N_a2*jind; % loweredge is n_d-by-1-by-1-by-n_a2-by-N_j
        allind=reshape(allind,[1,level1iidiff(ii)*N_a2,N_j]);
        Policy(curraindex,:,:)=shiftdim(maxindex+N_d*(loweredge(allind)-1),1); % loweredge
        if nargout>2
            aprimeReferencePolicyNew(:,curraindex,:)=reshape(repmat(reshape(loweredge,[N_d1*N_d2,1,N_a2,N_j]),1,level1iidiff(ii)),[N_d1*N_d2,level1iidiff(ii)*N_a2,N_j]); % one a1prime per d, see top
        end
    end
end


%% fastOLG with z, so need to output to take certain shapes
V=reshape(V,[N_a*N_j,1]);
% Policy=reshape(Policy,[N_a,N_j]);

%% Output shape for policy
Policy=shiftdim(Policy,-1); % so first dim is just one point



end
