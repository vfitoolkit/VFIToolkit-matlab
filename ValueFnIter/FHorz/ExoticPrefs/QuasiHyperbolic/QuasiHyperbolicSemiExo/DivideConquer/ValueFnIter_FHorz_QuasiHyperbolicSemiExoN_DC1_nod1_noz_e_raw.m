function [Vtilde,Policy,Valt,Policyalt]=ValueFnIter_FHorz_QuasiHyperbolicSemiExoN_DC1_nod1_noz_e_raw(n_d2,n_a,n_semiz,n_e, N_j, d2_gridvals, a_grid, semiz_gridvals_J, e_gridvals_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions, beta0)
% Naive QH + SemiExo + DC, no d1, no z, with e. Dual-Valt; cross-d2 max on Vtilde.

N_d2=prod(n_d2);
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_e=prod(n_e);

Valt=zeros(N_a,N_semiz,N_e,N_j,'gpuArray');
Vtilde=zeros(N_a,N_semiz,N_e,N_j,'gpuArray');
Policy=zeros(2,N_a,N_semiz,N_e,N_j,'gpuArray');
Policyalt=zeros(2,N_a,N_semiz,N_e,N_j,'gpuArray'); % exponential discounter optimal (d2, aprime)

%%
special_n_d2=ones(1,length(n_d2));

loweredgesize=[1,1,N_semiz,N_e];

semizind=shiftdim(gpuArray(0:1:N_semiz-1),-1);
eind=shiftdim(gpuArray(0:1:N_e-1),-2); %#ok<NASGU>

V_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
Vtilde_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
Policy_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
Policy_V_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');

pi_e_J=shiftdim(pi_e_J,-2);

level1ii=round(linspace(1,n_a,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

if vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory==2 % outer loop semiz, inner loop e
    special_n_semiz=ones(1,length(n_semiz));
    special_n_e=ones(1,length(n_e));
end

%% j=N_j
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, a_grid, a_grid(level1ii), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,4);

            [Vtempii,maxindex1]=max(ReturnMatrix_d2ii,[],1);

            V_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii,1);
            Vtilde_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii,1);
            Policy_ford2_jj(level1ii,:,:,d2_c)=shiftdim(maxindex1,1);

            maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii));
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                    V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Vtilde_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=shiftdim(maxindex+(loweredge-1));
                else
                    loweredge=maxindex1(1,ii,:,:);
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(ReturnMatrix_ii,1);
                    Vtilde_ford2_jj(curraindex,:,:,d2_c)=shiftdim(ReturnMatrix_ii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                end
            end
        end
    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, a_grid, a_grid(level1ii), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,4);

                [Vtempii,maxindex1]=max(ReturnMatrix_d2ii,[],1);

                V_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii,1);
                Vtilde_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii,1);
                Policy_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(maxindex1,1);

                maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                        V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Vtilde_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                    else
                        loweredge=maxindex1(1,ii,:);
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,N_semiz]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(ReturnMatrix_ii,1);
                        Vtilde_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(ReturnMatrix_ii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                    end
                end
            end
        end
    elseif vfoptions.lowmemory==2 % outer loop semiz, inner loop e
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            for semiz_c=1:N_semiz
                semiz_val=semiz_gridvals_J(semiz_c,:,N_j);
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, a_grid, a_grid(level1ii), semiz_val, e_val, ReturnFnParamsCell,4);

                    [Vtempii,maxindex1]=max(ReturnMatrix_d2ii,[],1);

                    V_ford2_jj(level1ii,semiz_c,e_c,d2_c)=shiftdim(Vtempii,1);
                    Vtilde_ford2_jj(level1ii,semiz_c,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,semiz_c,e_c,d2_c)=shiftdim(maxindex1,1);

                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,5);
                            [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                            V_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Vtilde_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                        else
                            loweredge=maxindex1(1,ii,:);
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,5);
                            V_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(ReturnMatrix_ii,1);
                            Vtilde_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(ReturnMatrix_ii,1);
                            Policy_ford2_jj(curraindex,semiz_c,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end
            end
        end
    end
    [V1_jj,maxindex]=max(Vtilde_ford2_jj,[],4);
    Vtilde(:,:,:,N_j)=V1_jj;
    Policy(1,:,:,:,N_j)=shiftdim(maxindex,-1);
    NN=N_a*N_semiz*N_e;
    maxindex_lin=reshape(maxindex,[NN,1]);
    Valt(:,:,:,N_j)=reshape(V_ford2_jj((1:1:NN)'+NN*(maxindex_lin-1)),[N_a,N_semiz,N_e]);
    aprime_ind=reshape(Policy_ford2_jj((1:1:NN)'+NN*(maxindex_lin-1)),[1,N_a,N_semiz,N_e]);
    Policy(2,:,:,:,N_j)=shiftdim(aprime_ind,-1);
    % terminal: QH and exponential discounter coincide
    Policyalt(:,:,:,:,N_j)=Policy(:,:,:,:,N_j);

else
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    EV=sum(reshape(vfoptions.V_Jplus1,[N_a,N_semiz,N_e]).*pi_e_J(1,1,:,N_j+1),3);

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_semiz=pi_semiz_J(:,:,d2_c,N_j);

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_semiz';
            EV_d2(EVinf*(pi_semiz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_semiz]);

            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, a_grid, a_grid(level1ii), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,4);

            %% Valt (beta)
            entireRHS_V=ReturnMatrix_d2ii+beta*EV_d2;
            [Vtempii_V,maxindex1_V]=max(entireRHS_V,[],1);
            V_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii_V,1);
            Policy_V_ford2_jj(level1ii,:,:,d2_c)=shiftdim(maxindex1_V,1);
            maxgap_V=squeeze(max(max(maxindex1_V(1,2:end,:,:)-maxindex1_V(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap_V(ii)>0
                    loweredge=min(maxindex1_V(1,ii,:,:),n_a-maxgap_V(ii));
                    aprimeindexes=loweredge+(0:1:maxgap_V(ii))';
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    aprimez=aprimeindexes+N_a*semizind;
                    entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2(aprimez),[(maxgap_V(ii)+1),1,N_semiz,N_e]);
                    [Vtempii,maxindex2alt]=max(entireRHS_ii,[],1);
                    V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Policy_V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(maxindex2alt+(loweredge-1));
                else
                    loweredge=maxindex1_V(1,ii,:,:);
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    aprimez=loweredge+N_a*semizind;
                    entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2(aprimez),[1,1,N_semiz,N_e]);
                    V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(entireRHS_ii,1);
                    Policy_V_ford2_jj(curraindex,:,:,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                end
            end

            %% Vtilde (beta0*beta)
            entireRHS_Vt=ReturnMatrix_d2ii+beta0beta*EV_d2;
            [Vtempii,maxindex1]=max(entireRHS_Vt,[],1);
            Vtilde_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii,1);
            Policy_ford2_jj(level1ii,:,:,d2_c)=shiftdim(maxindex1,1);
            maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii));
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    aprimez=aprimeindexes+N_a*semizind;
                    entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_semiz,N_e]);
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    Vtilde_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=shiftdim(maxindex+(loweredge-1));
                else
                    loweredge=maxindex1(1,ii,:,:);
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    aprimez=loweredge+N_a*semizind;
                    entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[1,1,N_semiz,N_e]);
                    Vtilde_ford2_jj(curraindex,:,:,d2_c)=shiftdim(entireRHS_ii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                end
            end
        end
    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_semiz=pi_semiz_J(:,:,d2_c,N_j);

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_semiz';
            EV_d2(EVinf*(pi_semiz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_semiz]);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, a_grid, a_grid(level1ii), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,4);

                %% Valt (beta)
                entireRHS_V=ReturnMatrix_d2ii+beta*EV_d2;
                [Vtempii_V,maxindex1_V]=max(entireRHS_V,[],1);
                V_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii_V,1);
                Policy_V_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(maxindex1_V,1);
                maxgap_V=squeeze(max(maxindex1_V(1,2:end,:)-maxindex1_V(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap_V(ii)>0
                        loweredge=min(maxindex1_V(1,ii,:),n_a-maxgap_V(ii));
                        aprimeindexes=loweredge+(0:1:maxgap_V(ii))';
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        aprimez=aprimeindexes+N_a*semizind;
                        entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2(aprimez),[(maxgap_V(ii)+1),1,N_semiz]);
                        [Vtempii,maxindex2alt]=max(entireRHS_ii,[],1);
                        V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Policy_V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(maxindex2alt+(loweredge-1));
                    else
                        loweredge=maxindex1_V(1,ii,:);
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,N_semiz]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        aprimez=loweredge+N_a*semizind;
                        entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2(aprimez),[1,1,N_semiz]);
                        V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                        Policy_V_ford2_jj(curraindex,:,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                    end
                end

                %% Vtilde (beta0*beta)
                entireRHS_Vt=ReturnMatrix_d2ii+beta0beta*EV_d2;
                [Vtempii,maxindex1]=max(entireRHS_Vt,[],1);
                Vtilde_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii,1);
                Policy_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(maxindex1,1);
                maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        aprimez=aprimeindexes+N_a*semizind;
                        entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_semiz]);
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        Vtilde_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                    else
                        loweredge=maxindex1(1,ii,:);
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,N_semiz]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        aprimez=loweredge+N_a*semizind;
                        entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[1,1,N_semiz]);
                        Vtilde_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                    end
                end
            end
        end
    elseif vfoptions.lowmemory==2 % outer loop semiz, inner loop e
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_semiz=pi_semiz_J(:,:,d2_c,N_j);

            for semiz_c=1:N_semiz
                semiz_val=semiz_gridvals_J(semiz_c,:,N_j);
                EV_d2semiz=EV.*pi_semiz(semiz_c,:);
                EV_d2semiz(isnan(EV_d2semiz))=0;
                EV_d2semiz=sum(EV_d2semiz,2); % sum over semiz', leaving [N_a,1]

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, a_grid, a_grid(level1ii), semiz_val, e_val, ReturnFnParamsCell,4);

                    %% Valt (beta)
                    entireRHS_V=ReturnMatrix_d2ii+beta*EV_d2semiz;
                    [Vtempii_V,maxindex1_V]=max(entireRHS_V,[],1);
                    V_ford2_jj(level1ii,semiz_c,e_c,d2_c)=shiftdim(Vtempii_V,1);
                    Policy_V_ford2_jj(level1ii,semiz_c,e_c,d2_c)=shiftdim(maxindex1_V,1);
                    maxgap_V=squeeze(max(maxindex1_V(1,2:end,:)-maxindex1_V(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap_V(ii)>0
                            loweredge=min(maxindex1_V(1,ii,:),n_a-maxgap_V(ii));
                            aprimeindexes=loweredge+(0:1:maxgap_V(ii))';
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,5);
                            aprimez=aprimeindexes;
                            entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2semiz(aprimez),[(maxgap_V(ii)+1),1]);
                            [Vtempii,maxindex2alt]=max(entireRHS_ii,[],1);
                            V_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_V_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(maxindex2alt+(loweredge-1));
                        else
                            loweredge=maxindex1_V(1,ii,:);
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,5);
                            aprimez=loweredge;
                            entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2semiz(aprimez),[1,1]);
                            V_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_V_ford2_jj(curraindex,semiz_c,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end

                    %% Vtilde (beta0*beta)
                    entireRHS_Vt=ReturnMatrix_d2ii+beta0beta*EV_d2semiz;
                    [Vtempii,maxindex1]=max(entireRHS_Vt,[],1);
                    Vtilde_ford2_jj(level1ii,semiz_c,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,semiz_c,e_c,d2_c)=shiftdim(maxindex1,1);
                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,5);
                            aprimez=aprimeindexes;
                            entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2semiz(aprimez),[(maxgap(ii)+1),1]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            Vtilde_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                        else
                            loweredge=maxindex1(1,ii,:);
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,5);
                            aprimez=loweredge;
                            entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2semiz(aprimez),[1,1]);
                            Vtilde_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_ford2_jj(curraindex,semiz_c,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end
            end
        end
    end
    [V1_jj,maxindex]=max(Vtilde_ford2_jj,[],4);
    Vtilde(:,:,:,N_j)=V1_jj;
    Policy(1,:,:,:,N_j)=shiftdim(maxindex,-1);
    NN=N_a*N_semiz*N_e;
    maxindex_lin=reshape(maxindex,[NN,1]);
    aprime_ind=reshape(Policy_ford2_jj((1:1:NN)'+NN*(maxindex_lin-1)),[1,N_a,N_semiz,N_e]);
    Policy(2,:,:,:,N_j)=shiftdim(aprime_ind,-1);
    % Valt at exponential discounter optimum (full max over d2 and aprime)
    [V_jj,maxindexalt_d2]=max(V_ford2_jj,[],4);
    Valt(:,:,:,N_j)=V_jj;
    Policyalt(1,:,:,:,N_j)=shiftdim(maxindexalt_d2,-1);
    maxindexalt_lin=reshape(maxindexalt_d2,[NN,1]);
    aprime_ind_alt=reshape(Policy_V_ford2_jj((1:1:NN)'+NN*(maxindexalt_lin-1)),[1,N_a,N_semiz,N_e]);
    Policyalt(2,:,:,:,N_j)=shiftdim(aprime_ind_alt,-1);
end

%% Iterate backwards
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    EV=sum(Valt(:,:,:,jj+1).*pi_e_J(1,1,:,jj+1),3);

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_semiz=pi_semiz_J(:,:,d2_c,jj);

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_semiz';
            EV_d2(EVinf*(pi_semiz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_semiz]);

            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, a_grid, a_grid(level1ii), semiz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,4);

            entireRHS_V=ReturnMatrix_d2ii+beta*EV_d2;
            [Vtempii_V,maxindex1_V]=max(entireRHS_V,[],1);
            V_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii_V,1);
            Policy_V_ford2_jj(level1ii,:,:,d2_c)=shiftdim(maxindex1_V,1);
            maxgap_V=squeeze(max(max(maxindex1_V(1,2:end,:,:)-maxindex1_V(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap_V(ii)>0
                    loweredge=min(maxindex1_V(1,ii,:,:),n_a-maxgap_V(ii));
                    aprimeindexes=loweredge+(0:1:maxgap_V(ii))';
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,5);
                    aprimez=aprimeindexes+N_a*semizind;
                    entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2(aprimez),[(maxgap_V(ii)+1),1,N_semiz,N_e]);
                    [Vtempii,maxindex2alt]=max(entireRHS_ii,[],1);
                    V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Policy_V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(maxindex2alt+(loweredge-1));
                else
                    loweredge=maxindex1_V(1,ii,:,:);
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,5);
                    aprimez=loweredge+N_a*semizind;
                    entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2(aprimez),[1,1,N_semiz,N_e]);
                    V_ford2_jj(curraindex,:,:,d2_c)=shiftdim(entireRHS_ii,1);
                    Policy_V_ford2_jj(curraindex,:,:,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                end
            end

            entireRHS_Vt=ReturnMatrix_d2ii+beta0beta*EV_d2;
            [Vtempii,maxindex1]=max(entireRHS_Vt,[],1);
            Vtilde_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii,1);
            Policy_ford2_jj(level1ii,:,:,d2_c)=shiftdim(maxindex1,1);
            maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii));
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,5);
                    aprimez=aprimeindexes+N_a*semizind;
                    entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_semiz,N_e]);
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    Vtilde_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=shiftdim(maxindex+(loweredge-1));
                else
                    loweredge=maxindex1(1,ii,:,:);
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,5);
                    aprimez=loweredge+N_a*semizind;
                    entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[1,1,N_semiz,N_e]);
                    Vtilde_ford2_jj(curraindex,:,:,d2_c)=shiftdim(entireRHS_ii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                end
            end
        end
    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_semiz=pi_semiz_J(:,:,d2_c,jj);

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_semiz';
            EV_d2(EVinf*(pi_semiz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_semiz]);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, a_grid, a_grid(level1ii), semiz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,4);

                entireRHS_V=ReturnMatrix_d2ii+beta*EV_d2;
                [Vtempii_V,maxindex1_V]=max(entireRHS_V,[],1);
                V_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii_V,1);
                Policy_V_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(maxindex1_V,1);
                maxgap_V=squeeze(max(maxindex1_V(1,2:end,:)-maxindex1_V(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap_V(ii)>0
                        loweredge=min(maxindex1_V(1,ii,:),n_a-maxgap_V(ii));
                        aprimeindexes=loweredge+(0:1:maxgap_V(ii))';
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,5);
                        aprimez=aprimeindexes+N_a*semizind;
                        entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2(aprimez),[(maxgap_V(ii)+1),1,N_semiz]);
                        [Vtempii,maxindex2alt]=max(entireRHS_ii,[],1);
                        V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Policy_V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(maxindex2alt+(loweredge-1));
                    else
                        loweredge=maxindex1_V(1,ii,:);
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,N_semiz]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,5);
                        aprimez=loweredge+N_a*semizind;
                        entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2(aprimez),[1,1,N_semiz]);
                        V_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                        Policy_V_ford2_jj(curraindex,:,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                    end
                end

                entireRHS_Vt=ReturnMatrix_d2ii+beta0beta*EV_d2;
                [Vtempii,maxindex1]=max(entireRHS_Vt,[],1);
                Vtilde_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii,1);
                Policy_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(maxindex1,1);
                maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,5);
                        aprimez=aprimeindexes+N_a*semizind;
                        entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_semiz]);
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        Vtilde_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                    else
                        loweredge=maxindex1(1,ii,:);
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_semiz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,N_semiz]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,5);
                        aprimez=loweredge+N_a*semizind;
                        entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[1,1,N_semiz]);
                        Vtilde_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                    end
                end
            end
        end
    elseif vfoptions.lowmemory==2 % outer loop semiz, inner loop e
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_semiz=pi_semiz_J(:,:,d2_c,jj);

            for semiz_c=1:N_semiz
                semiz_val=semiz_gridvals_J(semiz_c,:,jj);
                EV_d2semiz=EV.*pi_semiz(semiz_c,:);
                EV_d2semiz(isnan(EV_d2semiz))=0;
                EV_d2semiz=sum(EV_d2semiz,2); % sum over semiz', leaving [N_a,1]

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);
                    ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, a_grid, a_grid(level1ii), semiz_val, e_val, ReturnFnParamsCell,4);

                    %% Valt (beta)
                    entireRHS_V=ReturnMatrix_d2ii+beta*EV_d2semiz;
                    [Vtempii_V,maxindex1_V]=max(entireRHS_V,[],1);
                    V_ford2_jj(level1ii,semiz_c,e_c,d2_c)=shiftdim(Vtempii_V,1);
                    Policy_V_ford2_jj(level1ii,semiz_c,e_c,d2_c)=shiftdim(maxindex1_V,1);
                    maxgap_V=squeeze(max(maxindex1_V(1,2:end,:)-maxindex1_V(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap_V(ii)>0
                            loweredge=min(maxindex1_V(1,ii,:),n_a-maxgap_V(ii));
                            aprimeindexes=loweredge+(0:1:maxgap_V(ii))';
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,5);
                            aprimez=aprimeindexes;
                            entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2semiz(aprimez),[(maxgap_V(ii)+1),1]);
                            [Vtempii,maxindex2alt]=max(entireRHS_ii,[],1);
                            V_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_V_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(maxindex2alt+(loweredge-1));
                        else
                            loweredge=maxindex1_V(1,ii,:);
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,5);
                            aprimez=loweredge;
                            entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2semiz(aprimez),[1,1]);
                            V_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_V_ford2_jj(curraindex,semiz_c,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end

                    %% Vtilde (beta0*beta)
                    entireRHS_Vt=ReturnMatrix_d2ii+beta0beta*EV_d2semiz;
                    [Vtempii,maxindex1]=max(entireRHS_Vt,[],1);
                    Vtilde_ford2_jj(level1ii,semiz_c,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,semiz_c,e_c,d2_c)=shiftdim(maxindex1,1);
                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,5);
                            aprimez=aprimeindexes;
                            entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2semiz(aprimez),[(maxgap(ii)+1),1]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            Vtilde_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                        else
                            loweredge=maxindex1(1,ii,:);
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_semiz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,5);
                            aprimez=loweredge;
                            entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2semiz(aprimez),[1,1]);
                            Vtilde_ford2_jj(curraindex,semiz_c,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_ford2_jj(curraindex,semiz_c,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end
            end
        end
    end
    [V1_jj,maxindex]=max(Vtilde_ford2_jj,[],4);
    Vtilde(:,:,:,jj)=V1_jj;
    Policy(1,:,:,:,jj)=shiftdim(maxindex,-1);
    NN=N_a*N_semiz*N_e;
    maxindex_lin=reshape(maxindex,[NN,1]);
    aprime_ind=reshape(Policy_ford2_jj((1:1:NN)'+NN*(maxindex_lin-1)),[1,N_a,N_semiz,N_e]);
    Policy(2,:,:,:,jj)=shiftdim(aprime_ind,-1);
    % Valt at exponential discounter optimum (full max over d2 and aprime)
    [V_jj,maxindexalt_d2]=max(V_ford2_jj,[],4);
    Valt(:,:,:,jj)=V_jj;
    Policyalt(1,:,:,:,jj)=shiftdim(maxindexalt_d2,-1);
    maxindexalt_lin=reshape(maxindexalt_d2,[NN,1]);
    aprime_ind_alt=reshape(Policy_V_ford2_jj((1:1:NN)'+NN*(maxindexalt_lin-1)),[1,N_a,N_semiz,N_e]);
    Policyalt(2,:,:,:,jj)=shiftdim(aprime_ind_alt,-1);

end


end
