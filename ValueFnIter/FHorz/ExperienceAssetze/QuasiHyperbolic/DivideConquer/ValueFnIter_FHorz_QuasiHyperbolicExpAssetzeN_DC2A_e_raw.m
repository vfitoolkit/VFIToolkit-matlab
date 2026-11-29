function [Vtilde,Policy,Valt,Policyalt]=ValueFnIter_FHorz_QuasiHyperbolicExpAssetzeN_DC2A_e_raw(n_d1, n_d2, n_a1, n_a2, n_a3, n_z, n_e, N_j, d_gridvals, d2_gridvals, a1_grid, a2_gridvals, a3_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions, beta0)
% Naive QH + ExpAssetze (z+e dep aprimeFn), DC2A pattern (with d1).
% lowmemory=0 full vectorization; lowmemory=1 loops z (e vectorized); lowmemory=2 nested z+e.

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=N_d1*N_d2;
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a3=prod(n_a3);
N_a=N_a1*N_a2*N_a3;
N_z=prod(n_z);
N_e=prod(n_e);

Valt=zeros(N_a,N_z,N_e,N_j,'gpuArray');
Vtilde=zeros(N_a,N_z,N_e,N_j,'gpuArray');
Policy=zeros(3,N_a,N_z,N_e,N_j,'gpuArray');
Policyalt=zeros(3,N_a,N_z,N_e,N_j,'gpuArray');

zind=shiftdim((0:1:N_z-1),-1);
eind=shiftdim((0:1:N_e-1),-2);
d2ind_vec=repelem((1:1:N_d2)',N_d1,1);

if vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory==2
    special_n_z=ones(1,length(n_z));
    special_n_e=ones(1,length(n_e));
end

level1ii=round(linspace(1,n_a1,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

%% j=N_j (terminal)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 1);
        [~,maxindex1]=max(ReturnMatrix_ii,[],2);
        [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_z,N_e]),[],1);
        curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                 + N_a1   *repmat(repelem((0:N_a2-1)',vfoptions.level1n,1),N_a3,1) ...
                 + N_a1*N_a2*repelem((0:N_a3-1)',vfoptions.level1n*N_a2,1);
        dind   =rem(maxindex2-1,N_d)+1;
        a1pind =rem(floor((maxindex2-1)/N_d),N_a1)+1;
        a2pind =floor((maxindex2-1)/(N_d*N_a1))+1;
        Valt(curraindex,:,:,N_j)       =shiftdim(Vtempii,1);
        Policyalt(1,curraindex,:,:,N_j)=dind;
        Policyalt(2,curraindex,:,:,N_j)=a1pind;
        Policyalt(3,curraindex,:,:,N_j)=a2pind;
        maxgap=squeeze(max(max(max(max(max(max( maxindex1(:,1,:,2:end,:,:,:,:)-maxindex1(:,1,:,1:end-1,:,:,:,:), [],8),[],7),[],6),[],5),[],3),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                     + N_a1   *repmat(repelem((0:N_a2-1)',level1iidiff(ii),1),N_a3,1) ...
                     + N_a1*N_a2*repelem((0:N_a3-1)',level1iidiff(ii)*N_a2,1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,:,ii,:,:,:,:),N_a1-maxgap(ii));
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 2);
                [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                Valt(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
                dind      =rem(maxindex-1,N_d)+1;
                a1localind=rem(floor((maxindex-1)/N_d),maxgap(ii)+1)+1;
                a2pind    =floor((maxindex-1)/(N_d*(maxgap(ii)+1)))+1;
                a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind + N_d*N_a2*N_a2*N_a3*N_z*eind;
                a1prime_rec=a1localind+loweredge(loweredge_idx)-1;
                Policyalt(1,curraindex,:,:,N_j)=dind;
                Policyalt(2,curraindex,:,:,N_j)=a1prime_rec;
                Policyalt(3,curraindex,:,:,N_j)=a2pind;
            else
                loweredge=maxindex1(:,1,:,ii,:,:,:,:);
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 2);
                [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                Valt(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
                dind   =rem(maxindex-1,N_d)+1;
                a2pind =floor((maxindex-1)/N_d)+1;
                a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind + N_d*N_a2*N_a2*N_a3*N_z*eind;
                Policyalt(1,curraindex,:,:,N_j)=dind;
                Policyalt(2,curraindex,:,:,N_j)=loweredge(loweredge_idx);
                Policyalt(3,curraindex,:,:,N_j)=a2pind;
            end
        end
    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 1);
            [~,maxindex1]=max(ReturnMatrix_ii_e,[],2);
            [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii_e,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_z,1]),[],1);
            curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                     + N_a1   *repmat(repelem((0:N_a2-1)',vfoptions.level1n,1),N_a3,1) ...
                     + N_a1*N_a2*repelem((0:N_a3-1)',vfoptions.level1n*N_a2,1);
            dind   =rem(maxindex2-1,N_d)+1;
            a1pind =rem(floor((maxindex2-1)/N_d),N_a1)+1;
            a2pind =floor((maxindex2-1)/(N_d*N_a1))+1;
            Valt(curraindex,:,e_c,N_j)       =shiftdim(Vtempii,1);
            Policyalt(1,curraindex,:,e_c,N_j)=dind;
            Policyalt(2,curraindex,:,e_c,N_j)=a1pind;
            Policyalt(3,curraindex,:,e_c,N_j)=a2pind;
            maxgap=squeeze(max(max(max(max(max(max( maxindex1(:,1,:,2:end,:,:,:,:)-maxindex1(:,1,:,1:end-1,:,:,:,:), [],8),[],7),[],6),[],5),[],3),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                         + N_a1   *repmat(repelem((0:N_a2-1)',level1iidiff(ii),1),N_a3,1) ...
                         + N_a1*N_a2*repelem((0:N_a3-1)',level1iidiff(ii)*N_a2,1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,:,ii,:,:,:,:),N_a1-maxgap(ii));
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 2);
                    [Vtempii,maxindex]=max(ReturnMatrix_ii_e,[],1);
                    Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                    dind      =rem(maxindex-1,N_d)+1;
                    a1localind=rem(floor((maxindex-1)/N_d),maxgap(ii)+1)+1;
                    a2pind    =floor((maxindex-1)/(N_d*(maxgap(ii)+1)))+1;
                    a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                    a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                    loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind;
                    a1prime_rec=a1localind+loweredge(loweredge_idx)-1;
                    Policyalt(1,curraindex,:,e_c,N_j)=dind;
                    Policyalt(2,curraindex,:,e_c,N_j)=a1prime_rec;
                    Policyalt(3,curraindex,:,e_c,N_j)=a2pind;
                else
                    loweredge=maxindex1(:,1,:,ii,:,:,:,:);
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 2);
                    [Vtempii,maxindex]=max(ReturnMatrix_ii_e,[],1);
                    Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                    dind   =rem(maxindex-1,N_d)+1;
                    a2pind =floor((maxindex-1)/N_d)+1;
                    a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                    a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                    loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind;
                    Policyalt(1,curraindex,:,e_c,N_j)=dind;
                    Policyalt(2,curraindex,:,e_c,N_j)=loweredge(loweredge_idx);
                    Policyalt(3,curraindex,:,e_c,N_j)=a2pind;
                end
            end
        end
    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 1);
                [~,maxindex1_ze]=max(ReturnMatrix_ii_ze,[],2);
                [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii_ze,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3]),[],1);
                curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                         + N_a1   *repmat(repelem((0:N_a2-1)',vfoptions.level1n,1),N_a3,1) ...
                         + N_a1*N_a2*repelem((0:N_a3-1)',vfoptions.level1n*N_a2,1);
                dind   =rem(maxindex2-1,N_d)+1;
                a1pind =rem(floor((maxindex2-1)/N_d),N_a1)+1;
                a2pind =floor((maxindex2-1)/(N_d*N_a1))+1;
                Valt(curraindex,z_c,e_c,N_j)       =Vtempii;
                Policyalt(1,curraindex,z_c,e_c,N_j)=dind;
                Policyalt(2,curraindex,z_c,e_c,N_j)=a1pind;
                Policyalt(3,curraindex,z_c,e_c,N_j)=a2pind;
                maxgap=squeeze(max(max(max(max( maxindex1_ze(:,1,:,2:end,:,:)-maxindex1_ze(:,1,:,1:end-1,:,:), [],6),[],5),[],3),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                             + N_a1   *repmat(repelem((0:N_a2-1)',level1iidiff(ii),1),N_a3,1) ...
                             + N_a1*N_a2*repelem((0:N_a3-1)',level1iidiff(ii)*N_a2,1);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1_ze(:,1,:,ii,:,:),N_a1-maxgap(ii));
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 2);
                        [Vtempii,maxindex]=max(ReturnMatrix_ii_ze,[],1);
                        Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                        dind      =rem(maxindex-1,N_d)+1;
                        a1localind=rem(floor((maxindex-1)/N_d),maxgap(ii)+1)+1;
                        a2pind    =floor((maxindex-1)/(N_d*(maxgap(ii)+1)))+1;
                        a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                        a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                        loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat;
                        a1prime_rec=a1localind+loweredge(loweredge_idx)-1;
                        Policyalt(1,curraindex,z_c,e_c,N_j)=dind;
                        Policyalt(2,curraindex,z_c,e_c,N_j)=a1prime_rec;
                        Policyalt(3,curraindex,z_c,e_c,N_j)=a2pind;
                    else
                        loweredge=maxindex1_ze(:,1,:,ii,:,:);
                        ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 2);
                        [Vtempii,maxindex]=max(ReturnMatrix_ii_ze,[],1);
                        Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                        dind   =rem(maxindex-1,N_d)+1;
                        a2pind =floor((maxindex-1)/N_d)+1;
                        a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                        a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                        loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat;
                        Policyalt(1,curraindex,z_c,e_c,N_j)=dind;
                        Policyalt(2,curraindex,z_c,e_c,N_j)=loweredge(loweredge_idx);
                        Policyalt(3,curraindex,z_c,e_c,N_j)=a2pind;
                    end
                end
            end
        end
    end
    Vtilde(:,:,:,N_j)=Valt(:,:,:,N_j);
    Policy(:,:,:,:,N_j)=Policyalt(:,:,:,:,N_j);

else
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    EVpre=squeeze(sum(reshape(vfoptions.V_Jplus1,[N_a,N_z,N_e]).*shiftdim(pi_e_J(:,N_j+1),-2),3));

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,N_j);
    [a3primeIndex,a3primeProbs]=CreateExperienceAssetzeFnMatrix(aprimeFn, n_d2, n_a3, n_z, n_e, d2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), aprimeFnParamsVec,2);

    a1_col =repmat(repelem((1:N_a1)',N_d2,1),N_a2,1);
    a2_col =repelem((0:N_a2-1)',N_d2*N_a1,1);
    a3pIdx_repd=repmat(a3primeIndex,N_a1*N_a2,1,1,1);
    aprimeIndex     =a1_col + N_a1*a2_col + N_a1*N_a2*(a3pIdx_repd-1);
    aprimeplus1Index=a1_col + N_a1*a2_col + N_a1*N_a2*a3pIdx_repd;
    aprimeProbs=repmat(a3primeProbs,N_a1*N_a2,1,1,1,N_z);

    Vlower=reshape(EVpre(aprimeIndex(:),:),    [N_d2*N_a1*N_a2,N_a3,N_z,N_e,N_z]);
    Vupper=reshape(EVpre(aprimeplus1Index(:),:),[N_d2*N_a1*N_a2,N_a3,N_z,N_e,N_z]);
    skipinterp=(Vlower==Vupper);
    aprimeProbs(skipinterp)=0;
    EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper;
    EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
    EV(aprimeProbs==1)=Vlower(aprimeProbs==1);
    EV=EV.*reshape(pi_z_J(:,:,N_j),[1,1,N_z,1,N_z]);
    EV(isnan(EV))=0;
    EV=squeeze(sum(EV,5));

    EVbase=reshape(EV,[N_d2,N_a1,N_a2,1,1,N_a3,N_z,N_e]);
    DiscountedEV_alt=beta*EVbase;
    DiscountedEV    =beta0beta*EVbase;

    if vfoptions.lowmemory==0
        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 1);
        entireRHS_alt=ReturnMatrix_ii+repelem(DiscountedEV_alt,N_d1,1,1,1,1,1,1);
        [~,maxindex1_alt]=max(entireRHS_alt,[],2);
        [Vtempii_alt,maxindex2_alt]=max(reshape(entireRHS_alt,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_z,N_e]),[],1);
        entireRHS=ReturnMatrix_ii+repelem(DiscountedEV,N_d1,1,1,1,1,1,1);
        [~,maxindex1]=max(entireRHS,[],2);
        [Vtempii,maxindex2]=max(reshape(entireRHS,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_z,N_e]),[],1);
        curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                 + N_a1   *repmat(repelem((0:N_a2-1)',vfoptions.level1n,1),N_a3,1) ...
                 + N_a1*N_a2*repelem((0:N_a3-1)',vfoptions.level1n*N_a2,1);
        dind_alt=rem(maxindex2_alt-1,N_d)+1;
        a1pind_alt=rem(floor((maxindex2_alt-1)/N_d),N_a1)+1;
        a2pind_alt=floor((maxindex2_alt-1)/(N_d*N_a1))+1;
        Valt(curraindex,:,:,N_j)         =shiftdim(Vtempii_alt,1);
        Policyalt(1,curraindex,:,:,N_j)  =dind_alt;
        Policyalt(2,curraindex,:,:,N_j)  =a1pind_alt;
        Policyalt(3,curraindex,:,:,N_j)  =a2pind_alt;
        dind=rem(maxindex2-1,N_d)+1;
        a1pind=rem(floor((maxindex2-1)/N_d),N_a1)+1;
        a2pind=floor((maxindex2-1)/(N_d*N_a1))+1;
        Vtilde(curraindex,:,:,N_j)       =shiftdim(Vtempii,1);
        Policy(1,curraindex,:,:,N_j)     =dind;
        Policy(2,curraindex,:,:,N_j)     =a1pind;
        Policy(3,curraindex,:,:,N_j)     =a2pind;
        maxgap_alt=squeeze(max(max(max(max(max(max( maxindex1_alt(:,1,:,2:end,:,:,:,:)-maxindex1_alt(:,1,:,1:end-1,:,:,:,:), [],8),[],7),[],6),[],5),[],3),[],1));
        maxgap    =squeeze(max(max(max(max(max(max( maxindex1    (:,1,:,2:end,:,:,:,:)-maxindex1    (:,1,:,1:end-1,:,:,:,:), [],8),[],7),[],6),[],5),[],3),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                     + N_a1   *repmat(repelem((0:N_a2-1)',level1iidiff(ii),1),N_a3,1) ...
                     + N_a1*N_a2*repelem((0:N_a3-1)',level1iidiff(ii)*N_a2,1);
            % Long-run (alt)
            if maxgap_alt(ii)>0
                loweredge=min(maxindex1_alt(:,1,:,ii,:,:,:,:),N_a1-maxgap_alt(ii));
                a1primeindexes=loweredge+(0:1:maxgap_alt(ii));
                ReturnMatrix_ii_alt=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 3);
                d2aprimez=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5) + N_d2*N_a1*N_a2*N_a3*N_z*shiftdim((0:1:N_e-1),-6);
                entireRHS_alt=reshape(ReturnMatrix_ii_alt+DiscountedEV_alt(d2aprimez),[N_d*(maxgap_alt(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,N_e]);
                [Vtempii_alt,maxindex_alt]=max(entireRHS_alt,[],1);
                Valt(curraindex,:,:,N_j)=shiftdim(Vtempii_alt,1);
                dind_alt=rem(maxindex_alt-1,N_d)+1;
                a1localind_alt=rem(floor((maxindex_alt-1)/N_d),maxgap_alt(ii)+1)+1;
                a2pind_alt=floor((maxindex_alt-1)/(N_d*(maxgap_alt(ii)+1)))+1;
                a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                loweredge_idx=dind_alt + N_d*(a2pind_alt-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind + N_d*N_a2*N_a2*N_a3*N_z*eind;
                a1prime_rec=a1localind_alt+loweredge(loweredge_idx)-1;
                Policyalt(1,curraindex,:,:,N_j)=dind_alt;
                Policyalt(2,curraindex,:,:,N_j)=a1prime_rec;
                Policyalt(3,curraindex,:,:,N_j)=a2pind_alt;
            else
                loweredge=maxindex1_alt(:,1,:,ii,:,:,:,:);
                ReturnMatrix_ii_alt=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 3);
                d2aprimez=d2ind_vec + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5) + N_d2*N_a1*N_a2*N_a3*N_z*shiftdim((0:1:N_e-1),-6);
                entireRHS_alt=reshape(ReturnMatrix_ii_alt+DiscountedEV_alt(d2aprimez),[N_d*1*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,N_e]);
                [Vtempii_alt,maxindex_alt]=max(entireRHS_alt,[],1);
                Valt(curraindex,:,:,N_j)=shiftdim(Vtempii_alt,1);
                dind_alt=rem(maxindex_alt-1,N_d)+1;
                a2pind_alt=floor((maxindex_alt-1)/N_d)+1;
                a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                loweredge_idx=dind_alt + N_d*(a2pind_alt-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind + N_d*N_a2*N_a2*N_a3*N_z*eind;
                Policyalt(1,curraindex,:,:,N_j)=dind_alt;
                Policyalt(2,curraindex,:,:,N_j)=loweredge(loweredge_idx);
                Policyalt(3,curraindex,:,:,N_j)=a2pind_alt;
            end
            % Current-self
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,:,ii,:,:,:,:),N_a1-maxgap(ii));
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 3);
                d2aprimez=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5) + N_d2*N_a1*N_a2*N_a3*N_z*shiftdim((0:1:N_e-1),-6);
                entireRHS=reshape(ReturnMatrix_ii+DiscountedEV(d2aprimez),[N_d*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,N_e]);
                [Vtempii,maxindex]=max(entireRHS,[],1);
                Vtilde(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
                dind=rem(maxindex-1,N_d)+1;
                a1localind=rem(floor((maxindex-1)/N_d),maxgap(ii)+1)+1;
                a2pind=floor((maxindex-1)/(N_d*(maxgap(ii)+1)))+1;
                a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind + N_d*N_a2*N_a2*N_a3*N_z*eind;
                a1prime_rec=a1localind+loweredge(loweredge_idx)-1;
                Policy(1,curraindex,:,:,N_j)=dind;
                Policy(2,curraindex,:,:,N_j)=a1prime_rec;
                Policy(3,curraindex,:,:,N_j)=a2pind;
            else
                loweredge=maxindex1(:,1,:,ii,:,:,:,:);
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 3);
                d2aprimez=d2ind_vec + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5) + N_d2*N_a1*N_a2*N_a3*N_z*shiftdim((0:1:N_e-1),-6);
                entireRHS=reshape(ReturnMatrix_ii+DiscountedEV(d2aprimez),[N_d*1*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,N_e]);
                [Vtempii,maxindex]=max(entireRHS,[],1);
                Vtilde(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
                dind=rem(maxindex-1,N_d)+1;
                a2pind=floor((maxindex-1)/N_d)+1;
                a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind + N_d*N_a2*N_a2*N_a3*N_z*eind;
                Policy(1,curraindex,:,:,N_j)=dind;
                Policy(2,curraindex,:,:,N_j)=loweredge(loweredge_idx);
                Policy(3,curraindex,:,:,N_j)=a2pind;
            end
        end
    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            DiscountedEV_alt_e=DiscountedEV_alt(:,:,:,:,:,:,:,e_c);
            DiscountedEV_e    =DiscountedEV    (:,:,:,:,:,:,:,e_c);
            ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 1);
            entireRHS_alt_e=ReturnMatrix_ii_e+repelem(DiscountedEV_alt_e,N_d1,1,1,1,1,1,1);
            [~,maxindex1_alt_e]=max(entireRHS_alt_e,[],2);
            [Vtempii_alt,maxindex2_alt]=max(reshape(entireRHS_alt_e,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_z,1]),[],1);
            entireRHS_e=ReturnMatrix_ii_e+repelem(DiscountedEV_e,N_d1,1,1,1,1,1,1);
            [~,maxindex1_e]=max(entireRHS_e,[],2);
            [Vtempii,maxindex2]=max(reshape(entireRHS_e,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_z,1]),[],1);
            curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                     + N_a1   *repmat(repelem((0:N_a2-1)',vfoptions.level1n,1),N_a3,1) ...
                     + N_a1*N_a2*repelem((0:N_a3-1)',vfoptions.level1n*N_a2,1);
            dind_alt=rem(maxindex2_alt-1,N_d)+1;
            a1pind_alt=rem(floor((maxindex2_alt-1)/N_d),N_a1)+1;
            a2pind_alt=floor((maxindex2_alt-1)/(N_d*N_a1))+1;
            Valt(curraindex,:,e_c,N_j)         =shiftdim(Vtempii_alt,1);
            Policyalt(1,curraindex,:,e_c,N_j)  =dind_alt;
            Policyalt(2,curraindex,:,e_c,N_j)  =a1pind_alt;
            Policyalt(3,curraindex,:,e_c,N_j)  =a2pind_alt;
            dind=rem(maxindex2-1,N_d)+1;
            a1pind=rem(floor((maxindex2-1)/N_d),N_a1)+1;
            a2pind=floor((maxindex2-1)/(N_d*N_a1))+1;
            Vtilde(curraindex,:,e_c,N_j)       =shiftdim(Vtempii,1);
            Policy(1,curraindex,:,e_c,N_j)     =dind;
            Policy(2,curraindex,:,e_c,N_j)     =a1pind;
            Policy(3,curraindex,:,e_c,N_j)     =a2pind;
            maxgap_alt=squeeze(max(max(max(max(max(max( maxindex1_alt_e(:,1,:,2:end,:,:,:,:)-maxindex1_alt_e(:,1,:,1:end-1,:,:,:,:), [],8),[],7),[],6),[],5),[],3),[],1));
            maxgap    =squeeze(max(max(max(max(max(max( maxindex1_e    (:,1,:,2:end,:,:,:,:)-maxindex1_e    (:,1,:,1:end-1,:,:,:,:), [],8),[],7),[],6),[],5),[],3),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                         + N_a1   *repmat(repelem((0:N_a2-1)',level1iidiff(ii),1),N_a3,1) ...
                         + N_a1*N_a2*repelem((0:N_a3-1)',level1iidiff(ii)*N_a2,1);
                if maxgap_alt(ii)>0
                    loweredge=min(maxindex1_alt_e(:,1,:,ii,:,:,:,:),N_a1-maxgap_alt(ii));
                    a1primeindexes=loweredge+(0:1:maxgap_alt(ii));
                    ReturnMatrix_ii_alt_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 3);
                    d2aprime_e=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5);
                    entireRHS_alt_e=reshape(ReturnMatrix_ii_alt_e+DiscountedEV_alt_e(d2aprime_e),[N_d*(maxgap_alt(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,1]);
                    [Vtempii_alt,maxindex_alt]=max(entireRHS_alt_e,[],1);
                    Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii_alt,1);
                    dind_alt=rem(maxindex_alt-1,N_d)+1;
                    a1localind_alt=rem(floor((maxindex_alt-1)/N_d),maxgap_alt(ii)+1)+1;
                    a2pind_alt=floor((maxindex_alt-1)/(N_d*(maxgap_alt(ii)+1)))+1;
                    a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                    a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                    loweredge_idx=dind_alt + N_d*(a2pind_alt-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind;
                    a1prime_rec=a1localind_alt+loweredge(loweredge_idx)-1;
                    Policyalt(1,curraindex,:,e_c,N_j)=dind_alt;
                    Policyalt(2,curraindex,:,e_c,N_j)=a1prime_rec;
                    Policyalt(3,curraindex,:,e_c,N_j)=a2pind_alt;
                else
                    loweredge=maxindex1_alt_e(:,1,:,ii,:,:,:,:);
                    ReturnMatrix_ii_alt_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 3);
                    d2aprime_e=d2ind_vec + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5);
                    entireRHS_alt_e=reshape(ReturnMatrix_ii_alt_e+DiscountedEV_alt_e(d2aprime_e),[N_d*1*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,1]);
                    [Vtempii_alt,maxindex_alt]=max(entireRHS_alt_e,[],1);
                    Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii_alt,1);
                    dind_alt=rem(maxindex_alt-1,N_d)+1;
                    a2pind_alt=floor((maxindex_alt-1)/N_d)+1;
                    a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                    a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                    loweredge_idx=dind_alt + N_d*(a2pind_alt-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind;
                    Policyalt(1,curraindex,:,e_c,N_j)=dind_alt;
                    Policyalt(2,curraindex,:,e_c,N_j)=loweredge(loweredge_idx);
                    Policyalt(3,curraindex,:,e_c,N_j)=a2pind_alt;
                end
                if maxgap(ii)>0
                    loweredge=min(maxindex1_e(:,1,:,ii,:,:,:,:),N_a1-maxgap(ii));
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 3);
                    d2aprime_e=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5);
                    entireRHS_e=reshape(ReturnMatrix_ii_e+DiscountedEV_e(d2aprime_e),[N_d*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,1]);
                    [Vtempii,maxindex]=max(entireRHS_e,[],1);
                    Vtilde(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                    dind=rem(maxindex-1,N_d)+1;
                    a1localind=rem(floor((maxindex-1)/N_d),maxgap(ii)+1)+1;
                    a2pind=floor((maxindex-1)/(N_d*(maxgap(ii)+1)))+1;
                    a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                    a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                    loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind;
                    a1prime_rec=a1localind+loweredge(loweredge_idx)-1;
                    Policy(1,curraindex,:,e_c,N_j)=dind;
                    Policy(2,curraindex,:,e_c,N_j)=a1prime_rec;
                    Policy(3,curraindex,:,e_c,N_j)=a2pind;
                else
                    loweredge=maxindex1_e(:,1,:,ii,:,:,:,:);
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 3);
                    d2aprime_e=d2ind_vec + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5);
                    entireRHS_e=reshape(ReturnMatrix_ii_e+DiscountedEV_e(d2aprime_e),[N_d*1*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,1]);
                    [Vtempii,maxindex]=max(entireRHS_e,[],1);
                    Vtilde(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                    dind=rem(maxindex-1,N_d)+1;
                    a2pind=floor((maxindex-1)/N_d)+1;
                    a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                    a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                    loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind;
                    Policy(1,curraindex,:,e_c,N_j)=dind;
                    Policy(2,curraindex,:,e_c,N_j)=loweredge(loweredge_idx);
                    Policy(3,curraindex,:,e_c,N_j)=a2pind;
                end
            end
        end
    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                DiscountedEV_alt_ze=DiscountedEV_alt(:,:,:,:,:,:,z_c,e_c);
                DiscountedEV_ze    =DiscountedEV    (:,:,:,:,:,:,z_c,e_c);
                ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 1);
                entireRHS_alt_ze=ReturnMatrix_ii_ze+repelem(DiscountedEV_alt_ze,N_d1,1,1,1,1,1);
                [~,maxindex1_alt_ze]=max(entireRHS_alt_ze,[],2);
                [Vtempii_alt,maxindex2_alt]=max(reshape(entireRHS_alt_ze,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3]),[],1);
                entireRHS_ze=ReturnMatrix_ii_ze+repelem(DiscountedEV_ze,N_d1,1,1,1,1,1);
                [~,maxindex1_ze]=max(entireRHS_ze,[],2);
                [Vtempii,maxindex2]=max(reshape(entireRHS_ze,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3]),[],1);
                curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                         + N_a1   *repmat(repelem((0:N_a2-1)',vfoptions.level1n,1),N_a3,1) ...
                         + N_a1*N_a2*repelem((0:N_a3-1)',vfoptions.level1n*N_a2,1);
                dind_alt=rem(maxindex2_alt-1,N_d)+1;
                a1pind_alt=rem(floor((maxindex2_alt-1)/N_d),N_a1)+1;
                a2pind_alt=floor((maxindex2_alt-1)/(N_d*N_a1))+1;
                Valt(curraindex,z_c,e_c,N_j)         =Vtempii_alt;
                Policyalt(1,curraindex,z_c,e_c,N_j)  =dind_alt;
                Policyalt(2,curraindex,z_c,e_c,N_j)  =a1pind_alt;
                Policyalt(3,curraindex,z_c,e_c,N_j)  =a2pind_alt;
                dind=rem(maxindex2-1,N_d)+1;
                a1pind=rem(floor((maxindex2-1)/N_d),N_a1)+1;
                a2pind=floor((maxindex2-1)/(N_d*N_a1))+1;
                Vtilde(curraindex,z_c,e_c,N_j)       =Vtempii;
                Policy(1,curraindex,z_c,e_c,N_j)     =dind;
                Policy(2,curraindex,z_c,e_c,N_j)     =a1pind;
                Policy(3,curraindex,z_c,e_c,N_j)     =a2pind;
                maxgap_alt=squeeze(max(max(max(max( maxindex1_alt_ze(:,1,:,2:end,:,:)-maxindex1_alt_ze(:,1,:,1:end-1,:,:), [],6),[],5),[],3),[],1));
                maxgap    =squeeze(max(max(max(max( maxindex1_ze    (:,1,:,2:end,:,:)-maxindex1_ze    (:,1,:,1:end-1,:,:), [],6),[],5),[],3),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                             + N_a1   *repmat(repelem((0:N_a2-1)',level1iidiff(ii),1),N_a3,1) ...
                             + N_a1*N_a2*repelem((0:N_a3-1)',level1iidiff(ii)*N_a2,1);
                    if maxgap_alt(ii)>0
                        loweredge=min(maxindex1_alt_ze(:,1,:,ii,:,:),N_a1-maxgap_alt(ii));
                        a1primeindexes=loweredge+(0:1:maxgap_alt(ii));
                        ReturnMatrix_ii_alt_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 3);
                        d2aprime_ze=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4);
                        entireRHS_alt_ze=reshape(ReturnMatrix_ii_alt_ze+DiscountedEV_alt_ze(d2aprime_ze),[N_d*(maxgap_alt(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3]);
                        [Vtempii_alt,maxindex_alt]=max(entireRHS_alt_ze,[],1);
                        Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii_alt,1);
                        dind_alt=rem(maxindex_alt-1,N_d)+1;
                        a1localind_alt=rem(floor((maxindex_alt-1)/N_d),maxgap_alt(ii)+1)+1;
                        a2pind_alt=floor((maxindex_alt-1)/(N_d*(maxgap_alt(ii)+1)))+1;
                        a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                        a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                        loweredge_idx=dind_alt + N_d*(a2pind_alt-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat;
                        a1prime_rec=a1localind_alt+loweredge(loweredge_idx)-1;
                        Policyalt(1,curraindex,z_c,e_c,N_j)=dind_alt;
                        Policyalt(2,curraindex,z_c,e_c,N_j)=a1prime_rec;
                        Policyalt(3,curraindex,z_c,e_c,N_j)=a2pind_alt;
                    else
                        loweredge=maxindex1_alt_ze(:,1,:,ii,:,:);
                        ReturnMatrix_ii_alt_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 3);
                        d2aprime_ze=d2ind_vec + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4);
                        entireRHS_alt_ze=reshape(ReturnMatrix_ii_alt_ze+DiscountedEV_alt_ze(d2aprime_ze),[N_d*1*N_a2,level1iidiff(ii)*N_a2*N_a3]);
                        [Vtempii_alt,maxindex_alt]=max(entireRHS_alt_ze,[],1);
                        Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii_alt,1);
                        dind_alt=rem(maxindex_alt-1,N_d)+1;
                        a2pind_alt=floor((maxindex_alt-1)/N_d)+1;
                        a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                        a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                        loweredge_idx=dind_alt + N_d*(a2pind_alt-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat;
                        Policyalt(1,curraindex,z_c,e_c,N_j)=dind_alt;
                        Policyalt(2,curraindex,z_c,e_c,N_j)=loweredge(loweredge_idx);
                        Policyalt(3,curraindex,z_c,e_c,N_j)=a2pind_alt;
                    end
                    if maxgap(ii)>0
                        loweredge=min(maxindex1_ze(:,1,:,ii,:,:),N_a1-maxgap(ii));
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 3);
                        d2aprime_ze=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4);
                        entireRHS_ze=reshape(ReturnMatrix_ii_ze+DiscountedEV_ze(d2aprime_ze),[N_d*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3]);
                        [Vtempii,maxindex]=max(entireRHS_ze,[],1);
                        Vtilde(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                        dind=rem(maxindex-1,N_d)+1;
                        a1localind=rem(floor((maxindex-1)/N_d),maxgap(ii)+1)+1;
                        a2pind=floor((maxindex-1)/(N_d*(maxgap(ii)+1)))+1;
                        a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                        a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                        loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat;
                        a1prime_rec=a1localind+loweredge(loweredge_idx)-1;
                        Policy(1,curraindex,z_c,e_c,N_j)=dind;
                        Policy(2,curraindex,z_c,e_c,N_j)=a1prime_rec;
                        Policy(3,curraindex,z_c,e_c,N_j)=a2pind;
                    else
                        loweredge=maxindex1_ze(:,1,:,ii,:,:);
                        ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 3);
                        d2aprime_ze=d2ind_vec + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4);
                        entireRHS_ze=reshape(ReturnMatrix_ii_ze+DiscountedEV_ze(d2aprime_ze),[N_d*1*N_a2,level1iidiff(ii)*N_a2*N_a3]);
                        [Vtempii,maxindex]=max(entireRHS_ze,[],1);
                        Vtilde(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                        dind=rem(maxindex-1,N_d)+1;
                        a2pind=floor((maxindex-1)/N_d)+1;
                        a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                        a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                        loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat;
                        Policy(1,curraindex,z_c,e_c,N_j)=dind;
                        Policy(2,curraindex,z_c,e_c,N_j)=loweredge(loweredge_idx);
                        Policy(3,curraindex,z_c,e_c,N_j)=a2pind;
                    end
                end
            end
        end
    end
end


%% Backward iteration
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;
    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    EVpre=squeeze(sum(Valt(:,:,:,jj+1).*shiftdim(pi_e_J(:,jj+1),-2),3));

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [a3primeIndex,a3primeProbs]=CreateExperienceAssetzeFnMatrix(aprimeFn, n_d2, n_a3, n_z, n_e, d2_gridvals, a3_grid, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), aprimeFnParamsVec,2);

    a1_col =repmat(repelem((1:N_a1)',N_d2,1),N_a2,1);
    a2_col =repelem((0:N_a2-1)',N_d2*N_a1,1);
    a3pIdx_repd=repmat(a3primeIndex,N_a1*N_a2,1,1,1);
    aprimeIndex     =a1_col + N_a1*a2_col + N_a1*N_a2*(a3pIdx_repd-1);
    aprimeplus1Index=a1_col + N_a1*a2_col + N_a1*N_a2*a3pIdx_repd;
    aprimeProbs=repmat(a3primeProbs,N_a1*N_a2,1,1,1,N_z);

    Vlower=reshape(EVpre(aprimeIndex(:),:),    [N_d2*N_a1*N_a2,N_a3,N_z,N_e,N_z]);
    Vupper=reshape(EVpre(aprimeplus1Index(:),:),[N_d2*N_a1*N_a2,N_a3,N_z,N_e,N_z]);
    skipinterp=(Vlower==Vupper);
    aprimeProbs(skipinterp)=0;
    EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper;
    EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
    EV(aprimeProbs==1)=Vlower(aprimeProbs==1);
    EV=EV.*reshape(pi_z_J(:,:,jj),[1,1,N_z,1,N_z]);
    EV(isnan(EV))=0;
    EV=squeeze(sum(EV,5));

    EVbase=reshape(EV,[N_d2,N_a1,N_a2,1,1,N_a3,N_z,N_e]);
    DiscountedEV_alt=beta*EVbase;
    DiscountedEV    =beta0beta*EVbase;

    if vfoptions.lowmemory==0
        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 1);
        entireRHS_alt=ReturnMatrix_ii+repelem(DiscountedEV_alt,N_d1,1,1,1,1,1,1);
        [~,maxindex1_alt]=max(entireRHS_alt,[],2);
        [Vtempii_alt,maxindex2_alt]=max(reshape(entireRHS_alt,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_z,N_e]),[],1);
        entireRHS=ReturnMatrix_ii+repelem(DiscountedEV,N_d1,1,1,1,1,1,1);
        [~,maxindex1]=max(entireRHS,[],2);
        [Vtempii,maxindex2]=max(reshape(entireRHS,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_z,N_e]),[],1);
        curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                 + N_a1   *repmat(repelem((0:N_a2-1)',vfoptions.level1n,1),N_a3,1) ...
                 + N_a1*N_a2*repelem((0:N_a3-1)',vfoptions.level1n*N_a2,1);
        dind_alt=rem(maxindex2_alt-1,N_d)+1;
        a1pind_alt=rem(floor((maxindex2_alt-1)/N_d),N_a1)+1;
        a2pind_alt=floor((maxindex2_alt-1)/(N_d*N_a1))+1;
        Valt(curraindex,:,:,jj)         =shiftdim(Vtempii_alt,1);
        Policyalt(1,curraindex,:,:,jj)  =dind_alt;
        Policyalt(2,curraindex,:,:,jj)  =a1pind_alt;
        Policyalt(3,curraindex,:,:,jj)  =a2pind_alt;
        dind=rem(maxindex2-1,N_d)+1;
        a1pind=rem(floor((maxindex2-1)/N_d),N_a1)+1;
        a2pind=floor((maxindex2-1)/(N_d*N_a1))+1;
        Vtilde(curraindex,:,:,jj)       =shiftdim(Vtempii,1);
        Policy(1,curraindex,:,:,jj)     =dind;
        Policy(2,curraindex,:,:,jj)     =a1pind;
        Policy(3,curraindex,:,:,jj)     =a2pind;
        maxgap_alt=squeeze(max(max(max(max(max(max( maxindex1_alt(:,1,:,2:end,:,:,:,:)-maxindex1_alt(:,1,:,1:end-1,:,:,:,:), [],8),[],7),[],6),[],5),[],3),[],1));
        maxgap    =squeeze(max(max(max(max(max(max( maxindex1    (:,1,:,2:end,:,:,:,:)-maxindex1    (:,1,:,1:end-1,:,:,:,:), [],8),[],7),[],6),[],5),[],3),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                     + N_a1   *repmat(repelem((0:N_a2-1)',level1iidiff(ii),1),N_a3,1) ...
                     + N_a1*N_a2*repelem((0:N_a3-1)',level1iidiff(ii)*N_a2,1);
            if maxgap_alt(ii)>0
                loweredge=min(maxindex1_alt(:,1,:,ii,:,:,:,:),N_a1-maxgap_alt(ii));
                a1primeindexes=loweredge+(0:1:maxgap_alt(ii));
                ReturnMatrix_ii_alt=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 3);
                d2aprimez=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5) + N_d2*N_a1*N_a2*N_a3*N_z*shiftdim((0:1:N_e-1),-6);
                entireRHS_alt=reshape(ReturnMatrix_ii_alt+DiscountedEV_alt(d2aprimez),[N_d*(maxgap_alt(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,N_e]);
                [Vtempii_alt,maxindex_alt]=max(entireRHS_alt,[],1);
                Valt(curraindex,:,:,jj)=shiftdim(Vtempii_alt,1);
                dind_alt=rem(maxindex_alt-1,N_d)+1;
                a1localind_alt=rem(floor((maxindex_alt-1)/N_d),maxgap_alt(ii)+1)+1;
                a2pind_alt=floor((maxindex_alt-1)/(N_d*(maxgap_alt(ii)+1)))+1;
                a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                loweredge_idx=dind_alt + N_d*(a2pind_alt-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind + N_d*N_a2*N_a2*N_a3*N_z*eind;
                a1prime_rec=a1localind_alt+loweredge(loweredge_idx)-1;
                Policyalt(1,curraindex,:,:,jj)=dind_alt;
                Policyalt(2,curraindex,:,:,jj)=a1prime_rec;
                Policyalt(3,curraindex,:,:,jj)=a2pind_alt;
            else
                loweredge=maxindex1_alt(:,1,:,ii,:,:,:,:);
                ReturnMatrix_ii_alt=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 3);
                d2aprimez=d2ind_vec + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5) + N_d2*N_a1*N_a2*N_a3*N_z*shiftdim((0:1:N_e-1),-6);
                entireRHS_alt=reshape(ReturnMatrix_ii_alt+DiscountedEV_alt(d2aprimez),[N_d*1*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,N_e]);
                [Vtempii_alt,maxindex_alt]=max(entireRHS_alt,[],1);
                Valt(curraindex,:,:,jj)=shiftdim(Vtempii_alt,1);
                dind_alt=rem(maxindex_alt-1,N_d)+1;
                a2pind_alt=floor((maxindex_alt-1)/N_d)+1;
                a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                loweredge_idx=dind_alt + N_d*(a2pind_alt-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind + N_d*N_a2*N_a2*N_a3*N_z*eind;
                Policyalt(1,curraindex,:,:,jj)=dind_alt;
                Policyalt(2,curraindex,:,:,jj)=loweredge(loweredge_idx);
                Policyalt(3,curraindex,:,:,jj)=a2pind_alt;
            end
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,:,ii,:,:,:,:),N_a1-maxgap(ii));
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 3);
                d2aprimez=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5) + N_d2*N_a1*N_a2*N_a3*N_z*shiftdim((0:1:N_e-1),-6);
                entireRHS=reshape(ReturnMatrix_ii+DiscountedEV(d2aprimez),[N_d*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,N_e]);
                [Vtempii,maxindex]=max(entireRHS,[],1);
                Vtilde(curraindex,:,:,jj)=shiftdim(Vtempii,1);
                dind=rem(maxindex-1,N_d)+1;
                a1localind=rem(floor((maxindex-1)/N_d),maxgap(ii)+1)+1;
                a2pind=floor((maxindex-1)/(N_d*(maxgap(ii)+1)))+1;
                a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind + N_d*N_a2*N_a2*N_a3*N_z*eind;
                a1prime_rec=a1localind+loweredge(loweredge_idx)-1;
                Policy(1,curraindex,:,:,jj)=dind;
                Policy(2,curraindex,:,:,jj)=a1prime_rec;
                Policy(3,curraindex,:,:,jj)=a2pind;
            else
                loweredge=maxindex1(:,1,:,ii,:,:,:,:);
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 3);
                d2aprimez=d2ind_vec + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5) + N_d2*N_a1*N_a2*N_a3*N_z*shiftdim((0:1:N_e-1),-6);
                entireRHS=reshape(ReturnMatrix_ii+DiscountedEV(d2aprimez),[N_d*1*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,N_e]);
                [Vtempii,maxindex]=max(entireRHS,[],1);
                Vtilde(curraindex,:,:,jj)=shiftdim(Vtempii,1);
                dind=rem(maxindex-1,N_d)+1;
                a2pind=floor((maxindex-1)/N_d)+1;
                a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind + N_d*N_a2*N_a2*N_a3*N_z*eind;
                Policy(1,curraindex,:,:,jj)=dind;
                Policy(2,curraindex,:,:,jj)=loweredge(loweredge_idx);
                Policy(3,curraindex,:,:,jj)=a2pind;
            end
        end
    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);
            DiscountedEV_alt_e=DiscountedEV_alt(:,:,:,:,:,:,:,e_c);
            DiscountedEV_e    =DiscountedEV    (:,:,:,:,:,:,:,e_c);
            ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 1);
            entireRHS_alt_e=ReturnMatrix_ii_e+repelem(DiscountedEV_alt_e,N_d1,1,1,1,1,1,1);
            [~,maxindex1_alt_e]=max(entireRHS_alt_e,[],2);
            [Vtempii_alt,maxindex2_alt]=max(reshape(entireRHS_alt_e,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_z,1]),[],1);
            entireRHS_e=ReturnMatrix_ii_e+repelem(DiscountedEV_e,N_d1,1,1,1,1,1,1);
            [~,maxindex1_e]=max(entireRHS_e,[],2);
            [Vtempii,maxindex2]=max(reshape(entireRHS_e,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_z,1]),[],1);
            curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                     + N_a1   *repmat(repelem((0:N_a2-1)',vfoptions.level1n,1),N_a3,1) ...
                     + N_a1*N_a2*repelem((0:N_a3-1)',vfoptions.level1n*N_a2,1);
            dind_alt=rem(maxindex2_alt-1,N_d)+1;
            a1pind_alt=rem(floor((maxindex2_alt-1)/N_d),N_a1)+1;
            a2pind_alt=floor((maxindex2_alt-1)/(N_d*N_a1))+1;
            Valt(curraindex,:,e_c,jj)         =shiftdim(Vtempii_alt,1);
            Policyalt(1,curraindex,:,e_c,jj)  =dind_alt;
            Policyalt(2,curraindex,:,e_c,jj)  =a1pind_alt;
            Policyalt(3,curraindex,:,e_c,jj)  =a2pind_alt;
            dind=rem(maxindex2-1,N_d)+1;
            a1pind=rem(floor((maxindex2-1)/N_d),N_a1)+1;
            a2pind=floor((maxindex2-1)/(N_d*N_a1))+1;
            Vtilde(curraindex,:,e_c,jj)       =shiftdim(Vtempii,1);
            Policy(1,curraindex,:,e_c,jj)     =dind;
            Policy(2,curraindex,:,e_c,jj)     =a1pind;
            Policy(3,curraindex,:,e_c,jj)     =a2pind;
            maxgap_alt=squeeze(max(max(max(max(max(max( maxindex1_alt_e(:,1,:,2:end,:,:,:,:)-maxindex1_alt_e(:,1,:,1:end-1,:,:,:,:), [],8),[],7),[],6),[],5),[],3),[],1));
            maxgap    =squeeze(max(max(max(max(max(max( maxindex1_e    (:,1,:,2:end,:,:,:,:)-maxindex1_e    (:,1,:,1:end-1,:,:,:,:), [],8),[],7),[],6),[],5),[],3),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                         + N_a1   *repmat(repelem((0:N_a2-1)',level1iidiff(ii),1),N_a3,1) ...
                         + N_a1*N_a2*repelem((0:N_a3-1)',level1iidiff(ii)*N_a2,1);
                if maxgap_alt(ii)>0
                    loweredge=min(maxindex1_alt_e(:,1,:,ii,:,:,:,:),N_a1-maxgap_alt(ii));
                    a1primeindexes=loweredge+(0:1:maxgap_alt(ii));
                    ReturnMatrix_ii_alt_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 3);
                    d2aprime_e=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5);
                    entireRHS_alt_e=reshape(ReturnMatrix_ii_alt_e+DiscountedEV_alt_e(d2aprime_e),[N_d*(maxgap_alt(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,1]);
                    [Vtempii_alt,maxindex_alt]=max(entireRHS_alt_e,[],1);
                    Valt(curraindex,:,e_c,jj)=shiftdim(Vtempii_alt,1);
                    dind_alt=rem(maxindex_alt-1,N_d)+1;
                    a1localind_alt=rem(floor((maxindex_alt-1)/N_d),maxgap_alt(ii)+1)+1;
                    a2pind_alt=floor((maxindex_alt-1)/(N_d*(maxgap_alt(ii)+1)))+1;
                    a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                    a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                    loweredge_idx=dind_alt + N_d*(a2pind_alt-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind;
                    a1prime_rec=a1localind_alt+loweredge(loweredge_idx)-1;
                    Policyalt(1,curraindex,:,e_c,jj)=dind_alt;
                    Policyalt(2,curraindex,:,e_c,jj)=a1prime_rec;
                    Policyalt(3,curraindex,:,e_c,jj)=a2pind_alt;
                else
                    loweredge=maxindex1_alt_e(:,1,:,ii,:,:,:,:);
                    ReturnMatrix_ii_alt_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 3);
                    d2aprime_e=d2ind_vec + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5);
                    entireRHS_alt_e=reshape(ReturnMatrix_ii_alt_e+DiscountedEV_alt_e(d2aprime_e),[N_d*1*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,1]);
                    [Vtempii_alt,maxindex_alt]=max(entireRHS_alt_e,[],1);
                    Valt(curraindex,:,e_c,jj)=shiftdim(Vtempii_alt,1);
                    dind_alt=rem(maxindex_alt-1,N_d)+1;
                    a2pind_alt=floor((maxindex_alt-1)/N_d)+1;
                    a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                    a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                    loweredge_idx=dind_alt + N_d*(a2pind_alt-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind;
                    Policyalt(1,curraindex,:,e_c,jj)=dind_alt;
                    Policyalt(2,curraindex,:,e_c,jj)=loweredge(loweredge_idx);
                    Policyalt(3,curraindex,:,e_c,jj)=a2pind_alt;
                end
                if maxgap(ii)>0
                    loweredge=min(maxindex1_e(:,1,:,ii,:,:,:,:),N_a1-maxgap(ii));
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 3);
                    d2aprime_e=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5);
                    entireRHS_e=reshape(ReturnMatrix_ii_e+DiscountedEV_e(d2aprime_e),[N_d*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,1]);
                    [Vtempii,maxindex]=max(entireRHS_e,[],1);
                    Vtilde(curraindex,:,e_c,jj)=shiftdim(Vtempii,1);
                    dind=rem(maxindex-1,N_d)+1;
                    a1localind=rem(floor((maxindex-1)/N_d),maxgap(ii)+1)+1;
                    a2pind=floor((maxindex-1)/(N_d*(maxgap(ii)+1)))+1;
                    a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                    a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                    loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind;
                    a1prime_rec=a1localind+loweredge(loweredge_idx)-1;
                    Policy(1,curraindex,:,e_c,jj)=dind;
                    Policy(2,curraindex,:,e_c,jj)=a1prime_rec;
                    Policy(3,curraindex,:,e_c,jj)=a2pind;
                else
                    loweredge=maxindex1_e(:,1,:,ii,:,:,:,:);
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, n_z, special_n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 3);
                    d2aprime_e=d2ind_vec + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4) + N_d2*N_a1*N_a2*N_a3*shiftdim((0:1:N_z-1),-5);
                    entireRHS_e=reshape(ReturnMatrix_ii_e+DiscountedEV_e(d2aprime_e),[N_d*1*N_a2,level1iidiff(ii)*N_a2*N_a3,N_z,1]);
                    [Vtempii,maxindex]=max(entireRHS_e,[],1);
                    Vtilde(curraindex,:,e_c,jj)=shiftdim(Vtempii,1);
                    dind=rem(maxindex-1,N_d)+1;
                    a2pind=floor((maxindex-1)/N_d)+1;
                    a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                    a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                    loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat + N_d*N_a2*N_a2*N_a3*zind;
                    Policy(1,curraindex,:,e_c,jj)=dind;
                    Policy(2,curraindex,:,e_c,jj)=loweredge(loweredge_idx);
                    Policy(3,curraindex,:,e_c,jj)=a2pind;
                end
            end
        end
    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,jj);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                DiscountedEV_alt_ze=DiscountedEV_alt(:,:,:,:,:,:,z_c,e_c);
                DiscountedEV_ze    =DiscountedEV    (:,:,:,:,:,:,z_c,e_c);
                ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 1);
                entireRHS_alt_ze=ReturnMatrix_ii_ze+repelem(DiscountedEV_alt_ze,N_d1,1,1,1,1,1);
                [~,maxindex1_alt_ze]=max(entireRHS_alt_ze,[],2);
                [Vtempii_alt,maxindex2_alt]=max(reshape(entireRHS_alt_ze,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3]),[],1);
                entireRHS_ze=ReturnMatrix_ii_ze+repelem(DiscountedEV_ze,N_d1,1,1,1,1,1);
                [~,maxindex1_ze]=max(entireRHS_ze,[],2);
                [Vtempii,maxindex2]=max(reshape(entireRHS_ze,[N_d*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3]),[],1);
                curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                         + N_a1   *repmat(repelem((0:N_a2-1)',vfoptions.level1n,1),N_a3,1) ...
                         + N_a1*N_a2*repelem((0:N_a3-1)',vfoptions.level1n*N_a2,1);
                dind_alt=rem(maxindex2_alt-1,N_d)+1;
                a1pind_alt=rem(floor((maxindex2_alt-1)/N_d),N_a1)+1;
                a2pind_alt=floor((maxindex2_alt-1)/(N_d*N_a1))+1;
                Valt(curraindex,z_c,e_c,jj)         =Vtempii_alt;
                Policyalt(1,curraindex,z_c,e_c,jj)  =dind_alt;
                Policyalt(2,curraindex,z_c,e_c,jj)  =a1pind_alt;
                Policyalt(3,curraindex,z_c,e_c,jj)  =a2pind_alt;
                dind=rem(maxindex2-1,N_d)+1;
                a1pind=rem(floor((maxindex2-1)/N_d),N_a1)+1;
                a2pind=floor((maxindex2-1)/(N_d*N_a1))+1;
                Vtilde(curraindex,z_c,e_c,jj)       =Vtempii;
                Policy(1,curraindex,z_c,e_c,jj)     =dind;
                Policy(2,curraindex,z_c,e_c,jj)     =a1pind;
                Policy(3,curraindex,z_c,e_c,jj)     =a2pind;
                maxgap_alt=squeeze(max(max(max(max( maxindex1_alt_ze(:,1,:,2:end,:,:)-maxindex1_alt_ze(:,1,:,1:end-1,:,:), [],6),[],5),[],3),[],1));
                maxgap    =squeeze(max(max(max(max( maxindex1_ze    (:,1,:,2:end,:,:)-maxindex1_ze    (:,1,:,1:end-1,:,:), [],6),[],5),[],3),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                             + N_a1   *repmat(repelem((0:N_a2-1)',level1iidiff(ii),1),N_a3,1) ...
                             + N_a1*N_a2*repelem((0:N_a3-1)',level1iidiff(ii)*N_a2,1);
                    if maxgap_alt(ii)>0
                        loweredge=min(maxindex1_alt_ze(:,1,:,ii,:,:),N_a1-maxgap_alt(ii));
                        a1primeindexes=loweredge+(0:1:maxgap_alt(ii));
                        ReturnMatrix_ii_alt_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 3);
                        d2aprime_ze=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4);
                        entireRHS_alt_ze=reshape(ReturnMatrix_ii_alt_ze+DiscountedEV_alt_ze(d2aprime_ze),[N_d*(maxgap_alt(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3]);
                        [Vtempii_alt,maxindex_alt]=max(entireRHS_alt_ze,[],1);
                        Valt(curraindex,z_c,e_c,jj)=shiftdim(Vtempii_alt,1);
                        dind_alt=rem(maxindex_alt-1,N_d)+1;
                        a1localind_alt=rem(floor((maxindex_alt-1)/N_d),maxgap_alt(ii)+1)+1;
                        a2pind_alt=floor((maxindex_alt-1)/(N_d*(maxgap_alt(ii)+1)))+1;
                        a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                        a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                        loweredge_idx=dind_alt + N_d*(a2pind_alt-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat;
                        a1prime_rec=a1localind_alt+loweredge(loweredge_idx)-1;
                        Policyalt(1,curraindex,z_c,e_c,jj)=dind_alt;
                        Policyalt(2,curraindex,z_c,e_c,jj)=a1prime_rec;
                        Policyalt(3,curraindex,z_c,e_c,jj)=a2pind_alt;
                    else
                        loweredge=maxindex1_alt_ze(:,1,:,ii,:,:);
                        ReturnMatrix_ii_alt_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 3);
                        d2aprime_ze=d2ind_vec + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4);
                        entireRHS_alt_ze=reshape(ReturnMatrix_ii_alt_ze+DiscountedEV_alt_ze(d2aprime_ze),[N_d*1*N_a2,level1iidiff(ii)*N_a2*N_a3]);
                        [Vtempii_alt,maxindex_alt]=max(entireRHS_alt_ze,[],1);
                        Valt(curraindex,z_c,e_c,jj)=shiftdim(Vtempii_alt,1);
                        dind_alt=rem(maxindex_alt-1,N_d)+1;
                        a2pind_alt=floor((maxindex_alt-1)/N_d)+1;
                        a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                        a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                        loweredge_idx=dind_alt + N_d*(a2pind_alt-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat;
                        Policyalt(1,curraindex,z_c,e_c,jj)=dind_alt;
                        Policyalt(2,curraindex,z_c,e_c,jj)=loweredge(loweredge_idx);
                        Policyalt(3,curraindex,z_c,e_c,jj)=a2pind_alt;
                    end
                    if maxgap(ii)>0
                        loweredge=min(maxindex1_ze(:,1,:,ii,:,:),N_a1-maxgap(ii));
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 3);
                        d2aprime_ze=d2ind_vec + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4);
                        entireRHS_ze=reshape(ReturnMatrix_ii_ze+DiscountedEV_ze(d2aprime_ze),[N_d*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3]);
                        [Vtempii,maxindex]=max(entireRHS_ze,[],1);
                        Vtilde(curraindex,z_c,e_c,jj)=shiftdim(Vtempii,1);
                        dind=rem(maxindex-1,N_d)+1;
                        a1localind=rem(floor((maxindex-1)/N_d),maxgap(ii)+1)+1;
                        a2pind=floor((maxindex-1)/(N_d*(maxgap(ii)+1)))+1;
                        a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                        a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                        loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat;
                        a1prime_rec=a1localind+loweredge(loweredge_idx)-1;
                        Policy(1,curraindex,z_c,e_c,jj)=dind;
                        Policy(2,curraindex,z_c,e_c,jj)=a1prime_rec;
                        Policy(3,curraindex,z_c,e_c,jj)=a2pind;
                    else
                        loweredge=maxindex1_ze(:,1,:,ii,:,:);
                        ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1, n_d2, n_a2, n_a3, special_n_z, special_n_e, d_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell, 3);
                        d2aprime_ze=d2ind_vec + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4);
                        entireRHS_ze=reshape(ReturnMatrix_ii_ze+DiscountedEV_ze(d2aprime_ze),[N_d*1*N_a2,level1iidiff(ii)*N_a2*N_a3]);
                        [Vtempii,maxindex]=max(entireRHS_ze,[],1);
                        Vtilde(curraindex,z_c,e_c,jj)=shiftdim(Vtempii,1);
                        dind=rem(maxindex-1,N_d)+1;
                        a2pind=floor((maxindex-1)/N_d)+1;
                        a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
                        a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
                        loweredge_idx=dind + N_d*(a2pind-1) + N_d*N_a2*a2ind_flat + N_d*N_a2*N_a2*a3ind_flat;
                        Policy(1,curraindex,z_c,e_c,jj)=dind;
                        Policy(2,curraindex,z_c,e_c,jj)=loweredge(loweredge_idx);
                        Policy(3,curraindex,z_c,e_c,jj)=a2pind;
                    end
                end
            end
        end
    end
end


end
