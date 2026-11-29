function [Vtilde,Policy,Valt,Policyalt]=ValueFnIter_FHorz_QuasiHyperbolicExpAsseteN_DC1_nod1_e_raw(n_d2,n_a1,n_a2,n_z,n_e,N_j, d2_gridvals, a1_gridvals, a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions, beta0)
% Naive quasi-hyperbolic discounting + ExperienceAssete, Divide-and-Conquer (DC1 over a1prime).
% d2 determines the experience asset a2 (aprimeFn depends on the current e), a1 is the standard endogenous state.
% Naive: two passes over the same candidate set,
%   Valt/Policyalt maximise  F + beta*EV        (the exponential value)
%   Vtilde/Policy  maximise  F + beta0*beta*EV  (the QH-perceived value)
% beta0 is received as a trailing input.
% The two discount factors generally pick different DC midpoints, so the beta pass uses maxgap_V and
% the beta0*beta pass uses maxgap; the level-1 return matrix is shared, level-2 matrices are *_dc.
% Backward EVpre uses Valt (the exponential continuation value).

N_d2=prod(n_d2);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a=N_a1*N_a2;
N_z=prod(n_z);
N_e=prod(n_e);

Valt=zeros(N_a,N_z,N_e,N_j,'gpuArray');
Vtilde=zeros(N_a,N_z,N_e,N_j,'gpuArray');
Policy=zeros(N_a,N_z,N_e,N_j,'gpuArray'); %first dim indexes the optimal choice for d and a1prime rest of dimensions a,z,e
Policyalt=zeros(N_a,N_z,N_e,N_j,'gpuArray'); % exponential discounter optimal choice (Valt is computed at this)

%%
a2_gridvals=CreateGridvals(n_a2,a2_grid,1);

if vfoptions.lowmemory==0
    % precompute
    eBind=shiftdim((0:1:N_e-1),-2); % already includes -1; for allind in Policy assignment
    % precompute
    zind=shiftdim((0:1:N_z-1),-3); % already includes -1
    zBind=shiftdim((0:1:N_z-1),-1); % already includes -1
elseif vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
    % precompute
    zind=shiftdim((0:1:N_z-1),-3); % already includes -1
    zBind=shiftdim((0:1:N_z-1),-1); % already includes -1
elseif vfoptions.lowmemory==2
    special_n_e=ones(1,length(n_e));
    special_n_z=ones(1,length(n_z));
end

% n-Monotonicity
level1ii=round(linspace(1,n_a1,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

a2Bind=gpuArray(0:1:N_a2-1);
a2ind=gpuArray(shiftdim((0:1:N_a2-1),-2));

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,n_a1,vfoptions.level1n,n_a2,n_z,n_e, d2_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1,0); % Level=1, Refine=0

        % First, we want a1prime conditional on (d,1,a)
        [~,maxindex1]=max(ReturnMatrix_ii,[],2);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii,[N_d2*N_a1,vfoptions.level1n*N_a2,N_z,N_e]),[],1);

        % Store
        curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
        Valt(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
        Policy(curraindex,:,:,N_j)=shiftdim(maxindex2,1);

        % Attempt for improved version
        maxgap=squeeze(max(max(max(max(maxindex1(:,1,2:end,:,:,:)-maxindex1(:,1,1:end-1,:,:,:),[],6),[],5),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,ii,:,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_z-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap(ii)+1,level1iidiff(ii),n_a2,n_z,n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2,0); % Level=2, Refine=0
                [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                Valt(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
                % maxindex does not need reworking, as with expasset there is no a2prime
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                dind=(rem(maxindex-1,N_d2)+1);
                allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind+N_d2*N_a2*N_z*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                Policy(curraindex,:,:,N_j)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
            else
                loweredge=maxindex1(:,1,ii,:,:,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,n_z,n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2,0); % Level=2, Refine=0
                [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                Valt(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
                % maxindex does not need reworking, as with expasset there is no a2prime
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                dind=(rem(maxindex-1,N_d2)+1);
                allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind+N_d2*N_a2*N_z*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                Policy(curraindex,:,:,N_j)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
            end
        end
    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            % n-Monotonicity
            ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,n_a1,vfoptions.level1n,n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

            % First, we want a1prime conditional on (d,1,a)
            [~,maxindex1]=max(ReturnMatrix_ii_e,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii_e,[N_d2*N_a1,vfoptions.level1n*N_a2,N_z]),[],1);

            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
            Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
            Policy(curraindex,:,e_c,N_j)=shiftdim(maxindex2,1);

            % Attempt for improved version
            maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_z
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap(ii)+1,level1iidiff(ii),n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,2,0); % Level=2, Refine=0
                    [Vtempii,maxindex]=max(ReturnMatrix_ii_e,[],1);
                    Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                    % maxindex does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    dind=(rem(maxindex-1,N_d2)+1);
                    allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                    Policy(curraindex,:,e_c,N_j)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
                else
                    loweredge=maxindex1(:,1,ii,:,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,2,0); % Level=2, Refine=0
                    [Vtempii,maxindex]=max(ReturnMatrix_ii_e,[],1);
                    Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                    % maxindex does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    dind=(rem(maxindex-1,N_d2)+1);
                    allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                    Policy(curraindex,:,e_c,N_j)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
                end
            end
        end
    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                % n-Monotonicity
                ReturnMatrix_ii_z=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,n_a1,vfoptions.level1n,n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_val, e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

                % First, we want a1prime conditional on (d,1,a)
                [~,maxindex1]=max(ReturnMatrix_ii_z,[],2);

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii_z,[N_d2*N_a1,vfoptions.level1n*N_a2]),[],1);

                % Store
                curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                Policy(curraindex,z_c,e_c,N_j)=shiftdim(maxindex2,1);

                % Attempt for improved version
                maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2
                        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap(ii)+1,level1iidiff(ii),n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,2,0); % Level=2, Refine=0
                        [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                        Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d2)+1);
                        allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-1-by-n_a2
                        Policy(curraindex,z_c,e_c,N_j)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
                    else
                        loweredge=maxindex1(:,1,ii,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,2,0); % Level=2, Refine=0
                        [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                        Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d2)+1);
                        allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-1-by-n_a2
                        Policy(curraindex,z_c,e_c,N_j)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
                    end
                end
            end
        end
    end
    Vtilde=Valt;
    Policyalt(:,:,:,N_j)=Policy(:,:,:,N_j); % terminal: QH and exponential discounter coincide
else
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,N_j);
    [a2primeIndex,a2primeProbs]=CreateExperienceAsseteFnMatrix(aprimeFn, n_d2, n_a2, n_e, d2_gridvals, a2_grid, e_gridvals_J(:,:,N_j), aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
    % Note: aprimeIndex is [N_d2,N_a2,N_e], whereas aprimeProbs is [N_d2,N_a2,N_e]   (N_e here is the current e)

    aprimeIndex=repelem((1:1:N_a1)',N_d2,N_a2,N_e)+N_a1*repmat(a2primeIndex-1,N_a1,1,1); % [N_d2*N_a1,N_a2,N_e]
    aprimeplus1Index=repelem((1:1:N_a1)',N_d2,N_a2,N_e)+N_a1*repmat(a2primeIndex,N_a1,1,1); % [N_d2*N_a1,N_a2,N_e]
    aprimeProbs=repmat(a2primeProbs,N_a1,1,1,N_z); % [N_d2*N_a1,N_a2,N_e,N_z]   (replicate over zprime)

    EVpre=sum(shiftdim(pi_e_J(:,N_j+1),-2).*reshape(vfoptions.V_Jplus1,[N_a,N_z,N_e]),3); % Integrate out eprime first

    Vlower=reshape(EVpre(aprimeIndex(:),:),[N_d2*N_a1,N_a2,N_e,N_z]); % (d2*a1prime,a2,e_cur,zprime)
    Vupper=reshape(EVpre(aprimeplus1Index(:),:),[N_d2*N_a1,N_a2,N_e,N_z]);
    % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
    skipinterp=(Vlower==Vupper);
    aprimeProbs(skipinterp)=0; % effectively skips interpolation

    % Switch EV from being in terms of a2prime to being in terms of d2 and a2
    EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper; % (d2*a1prime,a2,e_cur,zprime)
    EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
    EV(aprimeProbs==1)=Vlower(aprimeProbs==1);
    % Already applied the probabilities from interpolating onto grid

    EVinf=(EV==-Inf);
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=reshape(EV,[N_d2*N_a1*N_a2*N_e,N_z])*pi_z_J(:,:,N_j)';
    EV(reshape(EVinf,[N_d2*N_a1*N_a2*N_e,N_z])*(pi_z_J(:,:,N_j)'>0)>0)=-Inf; % exact -Inf restoration
    EV=reshape(EV,[N_d2*N_a1,N_a2,N_e,N_z]); % contract zprime -> (d2*a1prime,a2,e_cur,zcur)
    EV=permute(EV,[1,2,4,3]); % (d2*a1prime,a2,zcur,e_cur)  -- match (z,e) dim order

    DiscountedEV_alt=beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_z,N_e]); % (d2,a1prime,1,a2,z,e)   % exponential
    DiscountedEV_tilde=beta0beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_z,N_e]);   % QH-perceived

    if vfoptions.lowmemory==0

        % n-Monotonicity
        % Level1 return matrix (shared by both passes)
        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,n_a1,vfoptions.level1n,n_a2,n_z,n_e, d2_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1,0); % Level=1, Refine=0

        %% Valt (beta)

        entireRHS_ii=ReturnMatrix_ii+DiscountedEV_alt;

        % First, we want a1prime conditional on (d,1,a)
        [~,maxindex1]=max(entireRHS_ii,[],2);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii,[N_d2*N_a1,vfoptions.level1n*N_a2,N_z,N_e]),[],1);

        % Store
        curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
        Valt(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
        Policyalt(curraindex,:,:,N_j)=shiftdim(maxindex2alt,1);

        % Attempt for improved version
        maxgap_V=squeeze(max(max(max(max(maxindex1(:,1,2:end,:,:,:)-maxindex1(:,1,1:end-1,:,:,:),[],6),[],5),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
            if maxgap_V(ii)>0
                loweredge=min(maxindex1(:,1,ii,:,:,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2-by-n_z-by-n_e
                ReturnMatrix_ii_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap_V(ii)+1,level1iidiff(ii),n_a2,n_z,n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                d2aprimez=(1:1:N_d2)'+N_d2*(a1primeindexes-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3)+N_d2*N_a1*N_a2*N_z*shiftdim((0:1:N_e-1),-4); % [N_d2,maxgap_V+1,1,N_a2,N_z,N_e]; linear index into DiscountedEV_alt [N_d2,N_a1,1,N_a2,N_z,N_e]
                entireRHS_ii=reshape(ReturnMatrix_ii_dc+DiscountedEV_alt(d2aprimez),[N_d2*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2,N_z,N_e]);
                [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                Valt(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
                % maxindexalt does not need reworking, as with expasset there is no a2prime
                %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                dindalt=(rem(maxindexalt-1,N_d2)+1);
                allindalt=dindalt+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind+N_d2*N_a2*N_z*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                Policyalt(curraindex,:,:,N_j)=shiftdim(maxindexalt+N_d2*(loweredge(allindalt)-1),1);
            else
                loweredge=maxindex1(:,1,ii,:,:,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,n_z,n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                d2aprimez=(1:1:N_d2)'+N_d2*(loweredge-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3)+N_d2*N_a1*N_a2*N_z*shiftdim((0:1:N_e-1),-4); % [N_d2,1,1,N_a2,N_z,N_e]; linear index into DiscountedEV_alt [N_d2,N_a1,1,N_a2,N_z,N_e]
                entireRHS_ii=reshape(ReturnMatrix_ii_dc+DiscountedEV_alt(d2aprimez),[N_d2,level1iidiff(ii)*N_a2,N_z,N_e]);
                [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                Valt(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
                % maxindexalt does not need reworking, as with expasset there is no a2prime
                %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                dindalt=(rem(maxindexalt-1,N_d2)+1);
                allindalt=dindalt+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind+N_d2*N_a2*N_z*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                Policyalt(curraindex,:,:,N_j)=shiftdim(maxindexalt+N_d2*(loweredge(allindalt)-1),1);
            end
        end

        %% Vtilde (beta0*beta)

        entireRHS_ii=ReturnMatrix_ii+DiscountedEV_tilde;

        % First, we want a1prime conditional on (d,1,a)
        [~,maxindex1]=max(entireRHS_ii,[],2);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d2*N_a1,vfoptions.level1n*N_a2,N_z,N_e]),[],1);

        % Store
        curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
        Vtilde(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
        Policy(curraindex,:,:,N_j)=shiftdim(maxindex2,1);

        % Attempt for improved version
        maxgap=squeeze(max(max(max(max(maxindex1(:,1,2:end,:,:,:)-maxindex1(:,1,1:end-1,:,:,:),[],6),[],5),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,ii,:,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_z-by-n_e
                ReturnMatrix_ii_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap(ii)+1,level1iidiff(ii),n_a2,n_z,n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                d2aprimez=(1:1:N_d2)'+N_d2*(a1primeindexes-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3)+N_d2*N_a1*N_a2*N_z*shiftdim((0:1:N_e-1),-4); % [N_d2,maxgap+1,1,N_a2,N_z,N_e]; linear index into DiscountedEV_tilde [N_d2,N_a1,1,N_a2,N_z,N_e]
                entireRHS_ii=reshape(ReturnMatrix_ii_dc+DiscountedEV_tilde(d2aprimez),[N_d2*(maxgap(ii)+1),level1iidiff(ii)*N_a2,N_z,N_e]);
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                Vtilde(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
                % maxindex does not need reworking, as with expasset there is no a2prime
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                dind=(rem(maxindex-1,N_d2)+1);
                allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind+N_d2*N_a2*N_z*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                Policy(curraindex,:,:,N_j)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
            else
                loweredge=maxindex1(:,1,ii,:,:,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,n_z,n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                d2aprimez=(1:1:N_d2)'+N_d2*(loweredge-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3)+N_d2*N_a1*N_a2*N_z*shiftdim((0:1:N_e-1),-4); % [N_d2,1,1,N_a2,N_z,N_e]; linear index into DiscountedEV_tilde [N_d2,N_a1,1,N_a2,N_z,N_e]
                entireRHS_ii=reshape(ReturnMatrix_ii_dc+DiscountedEV_tilde(d2aprimez),[N_d2,level1iidiff(ii)*N_a2,N_z,N_e]);
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                Vtilde(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
                % maxindex does not need reworking, as with expasset there is no a2prime
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                dind=(rem(maxindex-1,N_d2)+1);
                allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind+N_d2*N_a2*N_z*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                Policy(curraindex,:,:,N_j)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
            end
        end

    elseif vfoptions.lowmemory==1

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            DiscountedEV_alt_e=DiscountedEV_alt(:,:,:,:,:,e_c);
            DiscountedEV_tilde_e=DiscountedEV_tilde(:,:,:,:,:,e_c);

            % n-Monotonicity
            % Level1 return matrix (shared by both passes)
            ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,n_a1,vfoptions.level1n,n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

            %% Valt (beta)

            entireRHS_ii_e=ReturnMatrix_ii_e+DiscountedEV_alt_e;

            % First, we want a1prime conditional on (d,1,a)
            [~,maxindex1]=max(entireRHS_ii_e,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii_e,[N_d2*N_a1,vfoptions.level1n*N_a2,N_z]),[],1);

            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
            Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
            Policyalt(curraindex,:,e_c,N_j)=shiftdim(maxindex2alt,1);

            % Attempt for improved version
            maxgap_V=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                if maxgap_V(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z
                    a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                    % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2-by-n_z
                    ReturnMatrix_ii_dc_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap_V(ii)+1,level1iidiff(ii),n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=(1:1:N_d2)'+N_d2*(a1primeindexes-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3); % [N_d2,maxgap_V+1,1,N_a2,N_z]; linear index into DiscountedEV_alt_e [N_d2,N_a1,1,N_a2,N_z]
                    entireRHS_ii_e=reshape(ReturnMatrix_ii_dc_e+DiscountedEV_alt_e(d2aprimez),[N_d2*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2,N_z]);
                    [Vtempii,maxindexalt]=max(entireRHS_ii_e,[],1);
                    Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                    % maxindexalt does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                    dindalt=(rem(maxindexalt-1,N_d2)+1);
                    allindalt=dindalt+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                    Policyalt(curraindex,:,e_c,N_j)=shiftdim(maxindexalt+N_d2*(loweredge(allindalt)-1),1);
                else
                    loweredge=maxindex1(:,1,ii,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_dc_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=(1:1:N_d2)'+N_d2*(loweredge-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3); % [N_d2,1,1,N_a2,N_z]; linear index into DiscountedEV_alt_e [N_d2,N_a1,1,N_a2,N_z]
                    entireRHS_ii_e=reshape(ReturnMatrix_ii_dc_e+DiscountedEV_alt_e(d2aprimez),[N_d2,level1iidiff(ii)*N_a2,N_z]);
                    [Vtempii,maxindexalt]=max(entireRHS_ii_e,[],1);
                    Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                    % maxindexalt does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                    dindalt=(rem(maxindexalt-1,N_d2)+1);
                    allindalt=dindalt+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                    Policyalt(curraindex,:,e_c,N_j)=shiftdim(maxindexalt+N_d2*(loweredge(allindalt)-1),1);
                end
            end

            %% Vtilde (beta0*beta)

            entireRHS_ii_e=ReturnMatrix_ii_e+DiscountedEV_tilde_e;

            % First, we want a1prime conditional on (d,1,a)
            [~,maxindex1]=max(entireRHS_ii_e,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(entireRHS_ii_e,[N_d2*N_a1,vfoptions.level1n*N_a2,N_z]),[],1);

            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
            Vtilde(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
            Policy(curraindex,:,e_c,N_j)=shiftdim(maxindex2,1);

            % Attempt for improved version
            maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_z
                    ReturnMatrix_ii_dc_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap(ii)+1,level1iidiff(ii),n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=(1:1:N_d2)'+N_d2*(a1primeindexes-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3); % [N_d2,maxgap+1,1,N_a2,N_z]; linear index into DiscountedEV_tilde_e [N_d2,N_a1,1,N_a2,N_z]
                    entireRHS_ii_e=reshape(ReturnMatrix_ii_dc_e+DiscountedEV_tilde_e(d2aprimez),[N_d2*(maxgap(ii)+1),level1iidiff(ii)*N_a2,N_z]);
                    [Vtempii,maxindex]=max(entireRHS_ii_e,[],1);
                    Vtilde(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                    % maxindex does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    dind=(rem(maxindex-1,N_d2)+1);
                    allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                    Policy(curraindex,:,e_c,N_j)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
                else
                    loweredge=maxindex1(:,1,ii,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_dc_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=(1:1:N_d2)'+N_d2*(loweredge-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3); % [N_d2,1,1,N_a2,N_z]; linear index into DiscountedEV_tilde_e [N_d2,N_a1,1,N_a2,N_z]
                    entireRHS_ii_e=reshape(ReturnMatrix_ii_dc_e+DiscountedEV_tilde_e(d2aprimez),[N_d2,level1iidiff(ii)*N_a2,N_z]);
                    [Vtempii,maxindex]=max(entireRHS_ii_e,[],1);
                    Vtilde(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                    % maxindex does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    dind=(rem(maxindex-1,N_d2)+1);
                    allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                    Policy(curraindex,:,e_c,N_j)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
                end
            end
        end
    elseif vfoptions.lowmemory==2

        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                DiscountedEV_alt_ze=DiscountedEV_alt(:,:,:,:,z_c,e_c);
                DiscountedEV_tilde_ze=DiscountedEV_tilde(:,:,:,:,z_c,e_c);

                % n-Monotonicity
                % Level1 return matrix (shared by both passes)
                ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,n_a1,vfoptions.level1n,n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_val, e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

                %% Valt (beta)

                entireRHS_ii_ze=ReturnMatrix_ii_ze+DiscountedEV_alt_ze;

                % First, we want a1prime conditional on (d,1,a)
                [~,maxindex1]=max(entireRHS_ii_ze,[],2);

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii_ze,[N_d2*N_a1,vfoptions.level1n*N_a2]),[],1);

                % Store
                curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                Policyalt(curraindex,z_c,e_c,N_j)=shiftdim(maxindex2alt,1);

                % Attempt for improved version
                maxgap_V=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                    if maxgap_V(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                        % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                        a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                        % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2
                        ReturnMatrix_ii_dc_z=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap_V(ii)+1,level1iidiff(ii),n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprime=(1:1:N_d2)'+N_d2*(a1primeindexes-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2); % [N_d2,maxgap_V+1,1,N_a2]; linear index into DiscountedEV_alt_ze [N_d2,N_a1,1,N_a2]
                        entireRHS_ii_z=reshape(ReturnMatrix_ii_dc_z+DiscountedEV_alt_ze(d2aprime),[N_d2*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2]);
                        [Vtempii,maxindexalt]=max(entireRHS_ii_z,[],1);
                        Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                        % maxindexalt does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                        dindalt=(rem(maxindexalt-1,N_d2)+1);
                        allindalt=dindalt+N_d2*repelem(a2Bind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-1-by-n_a2
                        Policyalt(curraindex,z_c,e_c,N_j)=shiftdim(maxindexalt+N_d2*(loweredge(allindalt)-1),1);
                    else
                        loweredge=maxindex1(:,1,ii,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_ii_dc_z=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprime=(1:1:N_d2)'+N_d2*(loweredge-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2); % [N_d2,1,1,N_a2]; linear index into DiscountedEV_alt_ze [N_d2,N_a1,1,N_a2]
                        entireRHS_ii_z=reshape(ReturnMatrix_ii_dc_z+DiscountedEV_alt_ze(d2aprime),[N_d2,level1iidiff(ii)*N_a2]);
                        [Vtempii,maxindexalt]=max(entireRHS_ii_z,[],1);
                        Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                        % maxindexalt does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                        dindalt=(rem(maxindexalt-1,N_d2)+1);
                        allindalt=dindalt+N_d2*repelem(a2Bind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-1-by-n_a2
                        Policyalt(curraindex,z_c,e_c,N_j)=shiftdim(maxindexalt+N_d2*(loweredge(allindalt)-1),1);
                    end
                end

                %% Vtilde (beta0*beta)

                entireRHS_ii_ze=ReturnMatrix_ii_ze+DiscountedEV_tilde_ze;

                % First, we want a1prime conditional on (d,1,a)
                [~,maxindex1]=max(entireRHS_ii_ze,[],2);

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2]=max(reshape(entireRHS_ii_ze,[N_d2*N_a1,vfoptions.level1n*N_a2]),[],1);

                % Store
                curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                Vtilde(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                Policy(curraindex,z_c,e_c,N_j)=shiftdim(maxindex2,1);

                % Attempt for improved version
                maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2
                        ReturnMatrix_ii_dc_z=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap(ii)+1,level1iidiff(ii),n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprime=(1:1:N_d2)'+N_d2*(a1primeindexes-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2); % [N_d2,maxgap+1,1,N_a2]; linear index into DiscountedEV_tilde_ze [N_d2,N_a1,1,N_a2]
                        entireRHS_ii_z=reshape(ReturnMatrix_ii_dc_z+DiscountedEV_tilde_ze(d2aprime),[N_d2*(maxgap(ii)+1),level1iidiff(ii)*N_a2]);
                        [Vtempii,maxindex]=max(entireRHS_ii_z,[],1);
                        Vtilde(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d2)+1);
                        allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-1-by-n_a2
                        Policy(curraindex,z_c,e_c,N_j)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
                    else
                        loweredge=maxindex1(:,1,ii,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_ii_dc_z=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprime=(1:1:N_d2)'+N_d2*(loweredge-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2); % [N_d2,1,1,N_a2]; linear index into DiscountedEV_tilde_ze [N_d2,N_a1,1,N_a2]
                        entireRHS_ii_z=reshape(ReturnMatrix_ii_dc_z+DiscountedEV_tilde_ze(d2aprime),[N_d2,level1iidiff(ii)*N_a2]);
                        [Vtempii,maxindex]=max(entireRHS_ii_z,[],1);
                        Vtilde(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d2)+1);
                        allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-1-by-n_a2
                        Policy(curraindex,z_c,e_c,N_j)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
                    end
                end
            end
        end
    end
end

%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [a2primeIndex,a2primeProbs]=CreateExperienceAsseteFnMatrix(aprimeFn, n_d2, n_a2, n_e, d2_gridvals, a2_grid, e_gridvals_J(:,:,jj), aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
    % Note: aprimeIndex is [N_d2,N_a2,N_e], whereas aprimeProbs is [N_d2,N_a2,N_e]   (N_e here is the current e)

    aprimeIndex=repelem((1:1:N_a1)',N_d2,N_a2,N_e)+N_a1*repmat(a2primeIndex-1,N_a1,1,1); % [N_d2*N_a1,N_a2,N_e]
    aprimeplus1Index=repelem((1:1:N_a1)',N_d2,N_a2,N_e)+N_a1*repmat(a2primeIndex,N_a1,1,1); % [N_d2*N_a1,N_a2,N_e]
    aprimeProbs=repmat(a2primeProbs,N_a1,1,1,N_z); % [N_d2*N_a1,N_a2,N_e,N_z]   (replicate over zprime)

    EVpre=sum(Valt(:,:,:,jj+1).*shiftdim(pi_e_J(:,jj+1),-2),3); % Integrate out eprime first

    Vlower=reshape(EVpre(aprimeIndex(:),:),[N_d2*N_a1,N_a2,N_e,N_z]); % (d2*a1prime,a2,e_cur,zprime)
    Vupper=reshape(EVpre(aprimeplus1Index(:),:),[N_d2*N_a1,N_a2,N_e,N_z]);
    % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
    skipinterp=(Vlower==Vupper);
    aprimeProbs(skipinterp)=0; % effectively skips interpolation

    % Switch EV from being in terms of a2prime to being in terms of d2 and a2
    EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper; % (d2*a1prime,a2,e_cur,zprime)
    EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
    EV(aprimeProbs==1)=Vlower(aprimeProbs==1);
    % Already applied the probabilities from interpolating onto grid

    EVinf=(EV==-Inf);
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=reshape(EV,[N_d2*N_a1*N_a2*N_e,N_z])*pi_z_J(:,:,jj)';
    EV(reshape(EVinf,[N_d2*N_a1*N_a2*N_e,N_z])*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
    EV=reshape(EV,[N_d2*N_a1,N_a2,N_e,N_z]); % contract zprime -> (d2*a1prime,a2,e_cur,zcur)
    EV=permute(EV,[1,2,4,3]); % (d2*a1prime,a2,zcur,e_cur)  -- match (z,e) dim order

    DiscountedEV_alt=beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_z,N_e]); % (d2,a1prime,1,a2,z,e)   % exponential
    DiscountedEV_tilde=beta0beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_z,N_e]);   % QH-perceived

    if vfoptions.lowmemory==0

        % n-Monotonicity
        % Level1 return matrix (shared by both passes)
        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,n_a1,vfoptions.level1n,n_a2,n_z,n_e, d2_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,1,0); % Level=1, Refine=0

        %% Valt (beta)

        entireRHS_ii=ReturnMatrix_ii+DiscountedEV_alt;

        % First, we want a1prime conditional on (d,1,a)
        [~,maxindex1]=max(entireRHS_ii,[],2);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii,[N_d2*N_a1,vfoptions.level1n*N_a2,N_z,N_e]),[],1);

        % Store
        curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
        Valt(curraindex,:,:,jj)=shiftdim(Vtempii,1);
        Policyalt(curraindex,:,:,jj)=shiftdim(maxindex2alt,1);

        % Attempt for improved version
        maxgap_V=squeeze(max(max(max(max(maxindex1(:,1,2:end,:,:,:)-maxindex1(:,1,1:end-1,:,:,:),[],6),[],5),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
            if maxgap_V(ii)>0
                loweredge=min(maxindex1(:,1,ii,:,:,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2-by-n_z-by-n_e
                ReturnMatrix_ii_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap_V(ii)+1,level1iidiff(ii),n_a2,n_z,n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                d2aprimez=(1:1:N_d2)'+N_d2*(a1primeindexes-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3)+N_d2*N_a1*N_a2*N_z*shiftdim((0:1:N_e-1),-4); % [N_d2,maxgap_V+1,1,N_a2,N_z,N_e]; linear index into DiscountedEV_alt [N_d2,N_a1,1,N_a2,N_z,N_e]
                entireRHS_ii=reshape(ReturnMatrix_ii_dc+DiscountedEV_alt(d2aprimez),[N_d2*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2,N_z,N_e]);
                [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                Valt(curraindex,:,:,jj)=shiftdim(Vtempii,1);
                % maxindexalt does not need reworking, as with expasset there is no a2prime
                %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                dindalt=(rem(maxindexalt-1,N_d2)+1);
                allindalt=dindalt+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind+N_d2*N_a2*N_z*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                Policyalt(curraindex,:,:,jj)=shiftdim(maxindexalt+N_d2*(loweredge(allindalt)-1),1);
            else
                loweredge=maxindex1(:,1,ii,:,:,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,n_z,n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                d2aprimez=(1:1:N_d2)'+N_d2*(loweredge-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3)+N_d2*N_a1*N_a2*N_z*shiftdim((0:1:N_e-1),-4); % [N_d2,1,1,N_a2,N_z,N_e]; linear index into DiscountedEV_alt [N_d2,N_a1,1,N_a2,N_z,N_e]
                entireRHS_ii=reshape(ReturnMatrix_ii_dc+DiscountedEV_alt(d2aprimez),[N_d2,level1iidiff(ii)*N_a2,N_z,N_e]);
                [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                Valt(curraindex,:,:,jj)=shiftdim(Vtempii,1);
                % maxindexalt does not need reworking, as with expasset there is no a2prime
                %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                dindalt=(rem(maxindexalt-1,N_d2)+1);
                allindalt=dindalt+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind+N_d2*N_a2*N_z*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                Policyalt(curraindex,:,:,jj)=shiftdim(maxindexalt+N_d2*(loweredge(allindalt)-1),1);
            end
        end

        %% Vtilde (beta0*beta)

        entireRHS_ii=ReturnMatrix_ii+DiscountedEV_tilde;

        % First, we want a1prime conditional on (d,1,a)
        [~,maxindex1]=max(entireRHS_ii,[],2);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d2*N_a1,vfoptions.level1n*N_a2,N_z,N_e]),[],1);

        % Store
        curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
        Vtilde(curraindex,:,:,jj)=shiftdim(Vtempii,1);
        Policy(curraindex,:,:,jj)=shiftdim(maxindex2,1);

        % Attempt for improved version
        maxgap=squeeze(max(max(max(max(maxindex1(:,1,2:end,:,:,:)-maxindex1(:,1,1:end-1,:,:,:),[],6),[],5),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,ii,:,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_z-by-n_e
                ReturnMatrix_ii_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap(ii)+1,level1iidiff(ii),n_a2,n_z,n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                d2aprimez=(1:1:N_d2)'+N_d2*(a1primeindexes-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3)+N_d2*N_a1*N_a2*N_z*shiftdim((0:1:N_e-1),-4); % [N_d2,maxgap+1,1,N_a2,N_z,N_e]; linear index into DiscountedEV_tilde [N_d2,N_a1,1,N_a2,N_z,N_e]
                entireRHS_ii=reshape(ReturnMatrix_ii_dc+DiscountedEV_tilde(d2aprimez),[N_d2*(maxgap(ii)+1),level1iidiff(ii)*N_a2,N_z,N_e]);
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                Vtilde(curraindex,:,:,jj)=shiftdim(Vtempii,1);
                % maxindex does not need reworking, as with expasset there is no a2prime
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                dind=(rem(maxindex-1,N_d2)+1);
                allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind+N_d2*N_a2*N_z*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                Policy(curraindex,:,:,jj)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
            else
                loweredge=maxindex1(:,1,ii,:,:,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,n_z,n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                d2aprimez=(1:1:N_d2)'+N_d2*(loweredge-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3)+N_d2*N_a1*N_a2*N_z*shiftdim((0:1:N_e-1),-4); % [N_d2,1,1,N_a2,N_z,N_e]; linear index into DiscountedEV_tilde [N_d2,N_a1,1,N_a2,N_z,N_e]
                entireRHS_ii=reshape(ReturnMatrix_ii_dc+DiscountedEV_tilde(d2aprimez),[N_d2,level1iidiff(ii)*N_a2,N_z,N_e]);
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                Vtilde(curraindex,:,:,jj)=shiftdim(Vtempii,1);
                % maxindex does not need reworking, as with expasset there is no a2prime
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                dind=(rem(maxindex-1,N_d2)+1);
                allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind+N_d2*N_a2*N_z*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                Policy(curraindex,:,:,jj)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
            end
        end

    elseif vfoptions.lowmemory==1

        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);
            DiscountedEV_alt_e=DiscountedEV_alt(:,:,:,:,:,e_c);
            DiscountedEV_tilde_e=DiscountedEV_tilde(:,:,:,:,:,e_c);

            % n-Monotonicity
            % Level1 return matrix (shared by both passes)
            ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,n_a1,vfoptions.level1n,n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

            %% Valt (beta)

            entireRHS_ii_e=ReturnMatrix_ii_e+DiscountedEV_alt_e;

            % First, we want a1prime conditional on (d,1,a)
            [~,maxindex1]=max(entireRHS_ii_e,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii_e,[N_d2*N_a1,vfoptions.level1n*N_a2,N_z]),[],1);

            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
            Valt(curraindex,:,e_c,jj)=shiftdim(Vtempii,1);
            Policyalt(curraindex,:,e_c,jj)=shiftdim(maxindex2alt,1);

            % Attempt for improved version
            maxgap_V=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                if maxgap_V(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z
                    a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                    % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2-by-n_z
                    ReturnMatrix_ii_dc_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap_V(ii)+1,level1iidiff(ii),n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=(1:1:N_d2)'+N_d2*(a1primeindexes-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3); % [N_d2,maxgap_V+1,1,N_a2,N_z]; linear index into DiscountedEV_alt_e [N_d2,N_a1,1,N_a2,N_z]
                    entireRHS_ii_e=reshape(ReturnMatrix_ii_dc_e+DiscountedEV_alt_e(d2aprimez),[N_d2*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2,N_z]);
                    [Vtempii,maxindexalt]=max(entireRHS_ii_e,[],1);
                    Valt(curraindex,:,e_c,jj)=shiftdim(Vtempii,1);
                    % maxindexalt does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                    dindalt=(rem(maxindexalt-1,N_d2)+1);
                    allindalt=dindalt+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                    Policyalt(curraindex,:,e_c,jj)=shiftdim(maxindexalt+N_d2*(loweredge(allindalt)-1),1);
                else
                    loweredge=maxindex1(:,1,ii,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_dc_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=(1:1:N_d2)'+N_d2*(loweredge-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3); % [N_d2,1,1,N_a2,N_z]; linear index into DiscountedEV_alt_e [N_d2,N_a1,1,N_a2,N_z]
                    entireRHS_ii_e=reshape(ReturnMatrix_ii_dc_e+DiscountedEV_alt_e(d2aprimez),[N_d2,level1iidiff(ii)*N_a2,N_z]);
                    [Vtempii,maxindexalt]=max(entireRHS_ii_e,[],1);
                    Valt(curraindex,:,e_c,jj)=shiftdim(Vtempii,1);
                    % maxindexalt does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                    dindalt=(rem(maxindexalt-1,N_d2)+1);
                    allindalt=dindalt+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                    Policyalt(curraindex,:,e_c,jj)=shiftdim(maxindexalt+N_d2*(loweredge(allindalt)-1),1);
                end
            end

            %% Vtilde (beta0*beta)

            entireRHS_ii_e=ReturnMatrix_ii_e+DiscountedEV_tilde_e;

            % First, we want a1prime conditional on (d,1,a)
            [~,maxindex1]=max(entireRHS_ii_e,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(entireRHS_ii_e,[N_d2*N_a1,vfoptions.level1n*N_a2,N_z]),[],1);

            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
            Vtilde(curraindex,:,e_c,jj)=shiftdim(Vtempii,1);
            Policy(curraindex,:,e_c,jj)=shiftdim(maxindex2,1);

            % Attempt for improved version
            maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_z
                    ReturnMatrix_ii_dc_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap(ii)+1,level1iidiff(ii),n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=(1:1:N_d2)'+N_d2*(a1primeindexes-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3); % [N_d2,maxgap+1,1,N_a2,N_z]; linear index into DiscountedEV_tilde_e [N_d2,N_a1,1,N_a2,N_z]
                    entireRHS_ii_e=reshape(ReturnMatrix_ii_dc_e+DiscountedEV_tilde_e(d2aprimez),[N_d2*(maxgap(ii)+1),level1iidiff(ii)*N_a2,N_z]);
                    [Vtempii,maxindex]=max(entireRHS_ii_e,[],1);
                    Vtilde(curraindex,:,e_c,jj)=shiftdim(Vtempii,1);
                    % maxindex does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    dind=(rem(maxindex-1,N_d2)+1);
                    allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                    Policy(curraindex,:,e_c,jj)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
                else
                    loweredge=maxindex1(:,1,ii,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_dc_e=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,n_z,special_n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=(1:1:N_d2)'+N_d2*(loweredge-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2)+N_d2*N_a1*N_a2*shiftdim((0:1:N_z-1),-3); % [N_d2,1,1,N_a2,N_z]; linear index into DiscountedEV_tilde_e [N_d2,N_a1,1,N_a2,N_z]
                    entireRHS_ii_e=reshape(ReturnMatrix_ii_dc_e+DiscountedEV_tilde_e(d2aprimez),[N_d2,level1iidiff(ii)*N_a2,N_z]);
                    [Vtempii,maxindex]=max(entireRHS_ii_e,[],1);
                    Vtilde(curraindex,:,e_c,jj)=shiftdim(Vtempii,1);
                    % maxindex does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    dind=(rem(maxindex-1,N_d2)+1);
                    allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii))+N_d2*N_a2*zBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                    Policy(curraindex,:,e_c,jj)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
                end
            end
        end

    elseif vfoptions.lowmemory==2

        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,jj);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                DiscountedEV_alt_ze=DiscountedEV_alt(:,:,:,:,z_c,e_c);
                DiscountedEV_tilde_ze=DiscountedEV_tilde(:,:,:,:,z_c,e_c);

                % n-Monotonicity
                % Level1 return matrix (shared by both passes)
                ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,n_a1,vfoptions.level1n,n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_val, e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

                %% Valt (beta)

                entireRHS_ii_ze=ReturnMatrix_ii_ze+DiscountedEV_alt_ze;

                % First, we want a1prime conditional on (d,1,a)
                [~,maxindex1]=max(entireRHS_ii_ze,[],2);

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii_ze,[N_d2*N_a1,vfoptions.level1n*N_a2]),[],1);

                % Store
                curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                Valt(curraindex,z_c,e_c,jj)=shiftdim(Vtempii,1);
                Policyalt(curraindex,z_c,e_c,jj)=shiftdim(maxindex2alt,1);

                % Attempt for improved version
                maxgap_V=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                    if maxgap_V(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                        % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                        a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                        % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2
                        ReturnMatrix_ii_dc_ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap_V(ii)+1,level1iidiff(ii),n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprime=(1:1:N_d2)'+N_d2*(a1primeindexes-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2); % [N_d2,maxgap_V+1,1,N_a2]; linear index into DiscountedEV_alt_ze [N_d2,N_a1,1,N_a2]
                        entireRHS_ii_ze=reshape(ReturnMatrix_ii_dc_ze+DiscountedEV_alt_ze(d2aprime),[N_d2*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2]);
                        [Vtempii,maxindexalt]=max(entireRHS_ii_ze,[],1);
                        Valt(curraindex,z_c,e_c,jj)=shiftdim(Vtempii,1);
                        % maxindexalt does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                        dindalt=(rem(maxindexalt-1,N_d2)+1);
                        allindalt=dindalt+N_d2*repelem(a2Bind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-1-by-n_a2
                        Policyalt(curraindex,z_c,e_c,jj)=shiftdim(maxindexalt+N_d2*(loweredge(allindalt)-1),1);
                    else
                        loweredge=maxindex1(:,1,ii,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_ii_dc_ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprime=(1:1:N_d2)'+N_d2*(loweredge-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2); % [N_d2,1,1,N_a2]; linear index into DiscountedEV_alt_ze [N_d2,N_a1,1,N_a2]
                        entireRHS_ii_ze=reshape(ReturnMatrix_ii_dc_ze+DiscountedEV_alt_ze(d2aprime),[N_d2,level1iidiff(ii)*N_a2]);
                        [Vtempii,maxindexalt]=max(entireRHS_ii_ze,[],1);
                        Valt(curraindex,z_c,e_c,jj)=shiftdim(Vtempii,1);
                        % maxindexalt does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                        dindalt=(rem(maxindexalt-1,N_d2)+1);
                        allindalt=dindalt+N_d2*repelem(a2Bind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-1-by-n_a2
                        Policyalt(curraindex,z_c,e_c,jj)=shiftdim(maxindexalt+N_d2*(loweredge(allindalt)-1),1);
                    end
                end

                %% Vtilde (beta0*beta)

                entireRHS_ii_ze=ReturnMatrix_ii_ze+DiscountedEV_tilde_ze;

                % First, we want a1prime conditional on (d,1,a)
                [~,maxindex1]=max(entireRHS_ii_ze,[],2);

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2]=max(reshape(entireRHS_ii_ze,[N_d2*N_a1,vfoptions.level1n*N_a2]),[],1);

                % Store
                curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                Vtilde(curraindex,z_c,e_c,jj)=shiftdim(Vtempii,1);
                Policy(curraindex,z_c,e_c,jj)=shiftdim(maxindex2,1);

                % Attempt for improved version
                maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2
                        ReturnMatrix_ii_dc_ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,maxgap(ii)+1,level1iidiff(ii),n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprime=(1:1:N_d2)'+N_d2*(a1primeindexes-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2); % [N_d2,maxgap+1,1,N_a2]; linear index into DiscountedEV_tilde_ze [N_d2,N_a1,1,N_a2]
                        entireRHS_ii_ze=reshape(ReturnMatrix_ii_dc_ze+DiscountedEV_tilde_ze(d2aprime),[N_d2*(maxgap(ii)+1),level1iidiff(ii)*N_a2]);
                        [Vtempii,maxindex]=max(entireRHS_ii_ze,[],1);
                        Vtilde(curraindex,z_c,e_c,jj)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d2)+1);
                        allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-1-by-n_a2
                        Policy(curraindex,z_c,e_c,jj)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
                    else
                        loweredge=maxindex1(:,1,ii,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_ii_dc_ze=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, 0,n_d2,1,level1iidiff(ii),n_a2,special_n_z,special_n_e, d2_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprime=(1:1:N_d2)'+N_d2*(loweredge-1)+N_d2*N_a1*shiftdim((0:1:N_a2-1),-2); % [N_d2,1,1,N_a2]; linear index into DiscountedEV_tilde_ze [N_d2,N_a1,1,N_a2]
                        entireRHS_ii_ze=reshape(ReturnMatrix_ii_dc_ze+DiscountedEV_tilde_ze(d2aprime),[N_d2,level1iidiff(ii)*N_a2]);
                        [Vtempii,maxindex]=max(entireRHS_ii_ze,[],1);
                        Vtilde(curraindex,z_c,e_c,jj)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d2)+1);
                        allind=dind+N_d2*repelem(a2Bind,1,level1iidiff(ii)); % loweredge is n_d-by-1-by-1-by-n_a2
                        Policy(curraindex,z_c,e_c,jj)=shiftdim(maxindex+N_d2*(loweredge(allind)-1),1);
                    end
                end
            end
        end
    end
end

%%
Policy=shiftdim(Policy,-1);
Policyalt=shiftdim(Policyalt,-1);



end
