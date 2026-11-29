function [Vtilde, Policy, Valt, Policyalt]=ValueFnIter_FHorz_QuasiHyperbolicSemiExoN_DC1_GI1_noz_e_raw(n_d1,n_d2,n_a,n_semiz, n_e,N_j, d1_gridvals, d2_gridvals, a_grid, semiz_gridvals_J, e_gridvals_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions, beta0)
% Naive QH + SemiExo + DC + GI raw, with d1, no z, with e. Output: (Vtilde=Vtilde, Policy, Valt=Valt).

n_d=[n_d1,n_d2];

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=N_d1*N_d2;
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_e=prod(n_e);

Valt=zeros(N_a,N_semiz,N_e,N_j,'gpuArray');
Vtilde=zeros(N_a,N_semiz,N_e,N_j,'gpuArray');
Policy=zeros(5,N_a,N_semiz,N_e,N_j,'gpuArray');
Policy(5,:,:,:,:)=2;
Policyalt=zeros(5,N_a,N_semiz,N_e,N_j,'gpuArray'); % exponential discounter optimal [d1; d2; midpoint; aprimeL2ind]
Policyalt(5,:,:,:,:)=2;

%%
special_n_d=[n_d1,ones(1,length(n_d2))];
d_gridvals=[repmat(d1_gridvals,N_d2,1),repelem(d2_gridvals,N_d1,1)];
d12_gridvals=permute(reshape(d_gridvals,[N_d1,N_d2,length(n_d1)+length(n_d2)]),[1,3,2]);

aind=gpuArray(0:1:N_a-1);
semizind=shiftdim(gpuArray(0:1:N_semiz-1),-1);
semizind2=shiftdim(gpuArray(0:1:N_semiz-1),-2);
eind=shiftdim(gpuArray(0:1:N_e-1),-2);

Valt_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
V_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
Policy_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
midpoint_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
PolicyL2flag_ford2_jj=2*ones(N_a,N_semiz,N_e,N_d2,'gpuArray');
Policy_V_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
midpointV_ford2_jj=zeros(N_a,N_semiz,N_e,N_d2,'gpuArray');
PolicyL2flagV_ford2_jj=2*ones(N_a,N_semiz,N_e,N_d2,'gpuArray');
midpoints_jj=zeros(N_d1,1,N_a,N_semiz,N_e,'gpuArray');

pi_e_J=shiftdim(pi_e_J,-2);

level1ii=round(linspace(1,n_a,vfoptions.level1n));

n2short=vfoptions.ngridinterp;
n2long=vfoptions.ngridinterp*2+3;
aprime_grid=interp1(1:1:N_a,a_grid,linspace(1,N_a,N_a+(N_a-1)*n2short));
n2aprime=length(aprime_grid);

if vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory==2
    special_n_semiz=ones(1,length(n_semiz));
    special_n_e=ones(1,length(n_e));
end

%% j=N_j
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        midpoints_Nj=zeros(N_d,1,N_a,N_semiz,N_e,'gpuArray');

        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d, n_semiz, n_e, d_gridvals, a_grid, a_grid(level1ii), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1);
        [~,maxindex1]=max(ReturnMatrix_ii,[],2);
        midpoints_Nj(:,1,level1ii,:,:)=maxindex1;
        maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,ii,:,:),n_a-maxgap(ii));
                aprimeindexes=loweredge+(0:1:maxgap(ii));
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d, n_semiz, n_e, d_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,3);
                [~,maxindex]=max(ReturnMatrix_ii,[],2);
                midpoints_Nj(:,1,curraindex,:,:)=maxindex+(loweredge-1);
            else
                loweredge=maxindex1(:,1,ii,:,:);
                midpoints_Nj(:,1,curraindex,:,:)=repelem(loweredge,1,1,length(curraindex),1,1);
            end
        end
        midpoints_Nj=max(min(midpoints_Nj,n_a-1),2);
        aprimeindexes=(midpoints_Nj+(midpoints_Nj-1)*n2short)+(-n2short-1:1:1+n2short);
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d, n_semiz, n_e, d_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
        [Vtempii,maxindexL2]=max(ReturnMatrix_ii,[],1);
        Valt(:,:,:,N_j)=shiftdim(Vtempii,1);
        d_ind=rem(maxindexL2-1,N_d)+1;
        allind=d_ind+N_d*aind+N_d*N_a*semizind+N_d*N_a*N_semiz*eind;
        Policy(1,:,:,:,N_j)=shiftdim(rem(d_ind-1,N_d1)+1,-1);
        Policy(2,:,:,:,N_j)=shiftdim(ceil(d_ind/N_d1),-1);
        Policy(3,:,:,:,N_j)=shiftdim(squeeze(midpoints_Nj(allind)),-1);
        Policy(4,:,:,:,N_j)=shiftdim(ceil(maxindexL2/N_d),-1);

        L2offset = ceil(maxindexL2/N_d);
        linidx_lower = d_ind                  + N_d*n2long*aind + N_d*n2long*N_a*semizind + N_d*n2long*N_a*N_semiz*eind;
        linidx_upper = d_ind + N_d*(n2long-1) + N_d*n2long*aind + N_d*n2long*N_a*semizind + N_d*n2long*N_a*N_semiz*eind;
        isInfLower = (ReturnMatrix_ii(linidx_lower) == -Inf);
        isInfUpper = (ReturnMatrix_ii(linidx_upper) == -Inf);
        inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
        inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
        Policy(5,:,:,:,N_j) = shiftdim(squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper)),-1);
    elseif vfoptions.lowmemory==1
        midpoints_Nj=zeros(N_d,1,N_a,N_semiz,'gpuArray');
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d, n_semiz, special_n_e, d_gridvals, a_grid, a_grid(level1ii), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,1);
            [~,maxindex1]=max(ReturnMatrix_ii,[],2);
            midpoints_Nj(:,1,level1ii,:)=maxindex1;
            maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:),n_a-maxgap(ii));
                    aprimeindexes=loweredge+(0:1:maxgap(ii));
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d, n_semiz, special_n_e, d_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,3);
                    [~,maxindex]=max(ReturnMatrix_ii,[],2);
                    midpoints_Nj(:,1,curraindex,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(:,1,ii,:);
                    midpoints_Nj(:,1,curraindex,:)=repelem(loweredge,1,1,length(curraindex),1);
                end
            end
            midpoints_Nj=max(min(midpoints_Nj,n_a-1),2);
            aprimeindexes=(midpoints_Nj+(midpoints_Nj-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d, n_semiz, special_n_e, d_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,2);
            [Vtempii,maxindexL2]=max(ReturnMatrix_ii,[],1);
            Valt(:,:,e_c,N_j)=shiftdim(Vtempii,1);
            d_ind=rem(maxindexL2-1,N_d)+1;
            allind=d_ind+N_d*aind+N_d*N_a*semizind;
            Policy(1,:,:,e_c,N_j)=shiftdim(rem(d_ind-1,N_d1)+1,-1);
            Policy(2,:,:,e_c,N_j)=shiftdim(ceil(d_ind/N_d1),-1);
            Policy(3,:,:,e_c,N_j)=shiftdim(squeeze(midpoints_Nj(allind)),-1);
            Policy(4,:,:,e_c,N_j)=shiftdim(ceil(maxindexL2/N_d),-1);

            L2offset = ceil(maxindexL2/N_d);
            linidx_lower = d_ind                  + N_d*n2long*aind + N_d*n2long*N_a*semizind;
            linidx_upper = d_ind + N_d*(n2long-1) + N_d*n2long*aind + N_d*n2long*N_a*semizind;
            isInfLower = (ReturnMatrix_ii(linidx_lower) == -Inf);
            isInfUpper = (ReturnMatrix_ii(linidx_upper) == -Inf);
            inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
            inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
            Policy(5,:,:,e_c,N_j) = shiftdim(squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper)),-1);
        end
    elseif vfoptions.lowmemory==2
        for semiz_c=1:N_semiz
            semiz_val=semiz_gridvals_J(semiz_c,:,N_j);

            midpoints_Nj=zeros(N_d,1,N_a,'gpuArray');

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d, special_n_semiz, special_n_e, d_gridvals, a_grid, a_grid(level1ii), semiz_val, e_val, ReturnFnParamsCell,1);
                [~,maxindex1]=max(ReturnMatrix_ii,[],2);
                midpoints_Nj(:,1,level1ii,:)=maxindex1;
                maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:),n_a-maxgap(ii));
                        aprimeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d, special_n_semiz, special_n_e, d_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,3);
                        [~,maxindex]=max(ReturnMatrix_ii,[],2);
                        midpoints_Nj(:,1,curraindex,:)=shiftdim(maxindex+(loweredge-1),1);
                    else
                        loweredge=maxindex1(:,1,ii,:);
                        midpoints_Nj(:,1,curraindex,:)=repelem(loweredge,1,1,length(curraindex),1,1);
                    end
                end
                midpoints_Nj=max(min(midpoints_Nj,n_a-1),2);
                aprimeindexes=(midpoints_Nj+(midpoints_Nj-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, n_d, special_n_semiz, special_n_e, d_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_val, e_val, ReturnFnParamsCell,2);
                [Vtempii,maxindexL2]=max(ReturnMatrix_ii,[],1);
                Valt(:,semiz_c,e_c,N_j)=shiftdim(Vtempii,1);
                d_ind=rem(maxindexL2-1,N_d)+1;
                allind=d_ind+N_d*aind;
                Policy(1,:,semiz_c,e_c,N_j)=shiftdim(rem(d_ind-1,N_d1)+1,-1);
                Policy(2,:,semiz_c,e_c,N_j)=shiftdim(ceil(d_ind/N_d1),-1);
                Policy(3,:,semiz_c,e_c,N_j)=shiftdim(squeeze(midpoints_Nj(allind)),-1);
                Policy(4,:,semiz_c,e_c,N_j)=shiftdim(ceil(maxindexL2/N_d),-1);

                L2offset = ceil(maxindexL2/N_d);
                linidx_lower = d_ind                  + N_d*n2long*aind;
                linidx_upper = d_ind + N_d*(n2long-1) + N_d*n2long*aind;
                isInfLower = (ReturnMatrix_ii(linidx_lower) == -Inf);
                isInfUpper = (ReturnMatrix_ii(linidx_upper) == -Inf);
                inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
                inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
                Policy(5,:,semiz_c,e_c,N_j) = shiftdim(squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper)),-1);
            end
        end
    end

    Vtilde(:,:,:,N_j)=Valt(:,:,:,N_j);
    % terminal: QH and exponential discounter coincide
    Policyalt(:,:,:,:,N_j)=Policy(:,:,:,:,N_j);
    Policyalt(5,:,:,:,N_j)=Policy(5,:,:,:,N_j);

else
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    EV=sum(reshape(vfoptions.V_Jplus1,[N_a,N_semiz,N_e]).*pi_e_J(1,1,:,N_j+1),3);

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d12c_gridvals=d12_gridvals(:,:,d2_c);
            pi_bothz=pi_semiz_J(:,:,d2_c,N_j);

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_semiz]);

            EVinterp_d2=interp1(a_grid,EV_d2,aprime_grid);

            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, n_e, d12c_gridvals, a_grid, a_grid(level1ii), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1);

            %% Valt (beta)
            entireRHS_ii=ReturnMatrix_d2ii+beta*shiftdim(EV_d2,-1);
            [~,maxindex1]=max(entireRHS_ii,[],2);
            midpoints_jj(:,1,level1ii,:,:)=maxindex1;
            maxgap_V=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap_V(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:),n_a-maxgap_V(ii));
                    aprimeindexes=loweredge+(0:1:maxgap_V(ii));
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, n_e, d12c_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,6);
                    aprimez=aprimeindexes+N_a*semizind2;
                    entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2(aprimez),[N_d1,(maxgap_V(ii)+1),1,N_semiz,N_e]);
                    [~,maxindex]=max(entireRHS_ii,[],2);
                    midpoints_jj(:,1,curraindex,:,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(:,1,ii,:,:);
                    midpoints_jj(:,1,curraindex,:,:)=repelem(loweredge,1,1,length(curraindex),1,1);
                end
            end
            midpoints_jj=max(min(midpoints_jj,n_a-1),2);
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, n_e, d12c_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
            aprimez=aprimeindexes+n2aprime*semizind2;
            entireRHS_L2=ReturnMatrix_L2+beta*reshape(EVinterp_d2(aprimez),[N_d1*n2long,N_a,N_semiz,N_e]);
            [Vtemp,maxindexL2alt]=max(entireRHS_L2,[],1);
            Valt_ford2_jj(:,:,:,d2_c)=shiftdim(Vtemp,1);
            Policy_V_ford2_jj(:,:,:,d2_c)=shiftdim(maxindexL2alt,1);
            d1_indalt=rem(maxindexL2alt-1,N_d1)+1;
            allindalt=d1_indalt+N_d1*aind+N_d1*N_a*semizind+N_d1*N_a*N_semiz*eind;
            midpointV_ford2_jj(:,:,:,d2_c)=squeeze(midpoints_jj(allindalt));
            L2offsetalt = ceil(maxindexL2alt/N_d1);
            linidx_loweralt = d1_indalt                  + N_d1*n2long*aind + N_d1*n2long*N_a*semizind + N_d1*n2long*N_a*N_semiz*eind;
            linidx_upperalt = d1_indalt + N_d1*(n2long-1) + N_d1*n2long*aind + N_d1*n2long*N_a*semizind + N_d1*n2long*N_a*N_semiz*eind;
            isInfLoweralt    = (ReturnMatrix_L2(linidx_loweralt) == -Inf);
            isInfUpperalt    = (ReturnMatrix_L2(linidx_upperalt) == -Inf);
            inLowerStrictalt = (L2offsetalt >= 2)         & (L2offsetalt <= n2short+1);
            inUpperStrictalt = (L2offsetalt >= n2short+3) & (L2offsetalt <= n2long-1);
            PolicyL2flagV_ford2_jj(:,:,:,d2_c) = squeeze(2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt));

            %% Vtilde (beta0*beta)
            entireRHS_ii=ReturnMatrix_d2ii+beta0beta*shiftdim(EV_d2,-1);
            [~,maxindex1]=max(entireRHS_ii,[],2);
            midpoints_jj(:,1,level1ii,:,:)=maxindex1;
            maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:),n_a-maxgap(ii));
                    aprimeindexes=loweredge+(0:1:maxgap(ii));
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, n_e, d12c_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,6);
                    aprimez=aprimeindexes+N_a*semizind2;
                    entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[N_d1,(maxgap(ii)+1),1,N_semiz,N_e]);
                    [~,maxindex]=max(entireRHS_ii,[],2);
                    midpoints_jj(:,1,curraindex,:,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(:,1,ii,:,:);
                    midpoints_jj(:,1,curraindex,:,:)=repelem(loweredge,1,1,length(curraindex),1,1);
                end
            end
            midpoints_jj=max(min(midpoints_jj,n_a-1),2);
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, n_e, d12c_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
            aprimez=aprimeindexes+n2aprime*semizind2;
            entireRHS_L2=ReturnMatrix_L2+beta0beta*reshape(EVinterp_d2(aprimez),[N_d1*n2long,N_a,N_semiz,N_e]);
            [Vtemp,maxindex]=max(entireRHS_L2,[],1);

            V_ford2_jj(:,:,:,d2_c)=shiftdim(Vtemp,1);
            Policy_ford2_jj(:,:,:,d2_c)=shiftdim(maxindex,1);

            d1_ind=rem(maxindex-1,N_d1)+1;
            allind=d1_ind+N_d1*aind+N_d1*N_a*semizind+N_d1*N_a*N_semiz*eind;
            midpoint_ford2_jj(:,:,:,d2_c)=squeeze(midpoints_jj(allind));

            L2offset_d2 = ceil(maxindex/N_d1);
            linidx_lower = d1_ind                  + N_d1*n2long*aind + N_d1*n2long*N_a*semizind + N_d1*n2long*N_a*N_semiz*eind;
            linidx_upper = d1_ind + N_d1*(n2long-1) + N_d1*n2long*aind + N_d1*n2long*N_a*semizind + N_d1*n2long*N_a*N_semiz*eind;
            isInfLower = (ReturnMatrix_L2(linidx_lower) == -Inf);
            isInfUpper = (ReturnMatrix_L2(linidx_upper) == -Inf);
            inLowerStrict = (L2offset_d2 >= 2)         & (L2offset_d2 <= n2short+1);
            inUpperStrict = (L2offset_d2 >= n2short+3) & (L2offset_d2 <= n2long-1);
            PolicyL2flag_ford2_jj(:,:,:,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));
        end
    elseif vfoptions.lowmemory==1
        midpoints_jj_e=zeros(N_d1,1,N_a,N_semiz,'gpuArray');
        for d2_c=1:N_d2
            d12c_gridvals=d12_gridvals(:,:,d2_c);
            pi_bothz=pi_semiz_J(:,:,d2_c,N_j);

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_semiz]);

            EVinterp_d2=interp1(a_grid,EV_d2,aprime_grid);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, special_n_e, d12c_gridvals, a_grid, a_grid(level1ii), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,1);

                %% Valt (beta)
                entireRHS_ii=ReturnMatrix_d2ii+beta*shiftdim(EV_d2,-1);
                [~,maxindex1]=max(entireRHS_ii,[],2);
                midpoints_jj_e(:,1,level1ii,:)=maxindex1;
                maxgap_V=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap_V(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:),n_a-maxgap_V(ii));
                        aprimeindexes=loweredge+(0:1:maxgap_V(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, special_n_e, d12c_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,6);
                        aprimez=aprimeindexes+N_a*semizind2;
                        entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2(aprimez),[N_d1,(maxgap_V(ii)+1),1,N_semiz]);
                        [~,maxindex]=max(entireRHS_ii,[],2);
                        midpoints_jj_e(:,1,curraindex,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(:,1,ii,:);
                        midpoints_jj_e(:,1,curraindex,:)=repelem(loweredge,1,1,length(curraindex),1);
                    end
                end
                midpoints_jj_e=max(min(midpoints_jj_e,n_a-1),2);
                aprimeindexes=(midpoints_jj_e+(midpoints_jj_e-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, special_n_e, d12c_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,2);
                aprimez=aprimeindexes+n2aprime*semizind2;
                entireRHS_L2=ReturnMatrix_L2+beta*reshape(EVinterp_d2(aprimez),[N_d1*n2long,N_a,N_semiz]);
                [Vtemp,maxindexL2alt]=max(entireRHS_L2,[],1);
                Valt_ford2_jj(:,:,e_c,d2_c)=shiftdim(Vtemp,1);
                Policy_V_ford2_jj(:,:,e_c,d2_c)=shiftdim(maxindexL2alt,1);
                d1_indalt=rem(maxindexL2alt-1,N_d1)+1;
                allindalt=d1_indalt+N_d1*aind+N_d1*N_a*semizind;
                midpointV_ford2_jj(:,:,e_c,d2_c)=squeeze(midpoints_jj_e(allindalt));
                L2offsetalt = ceil(maxindexL2alt/N_d1);
                linidx_loweralt = d1_indalt                  + N_d1*n2long*aind + N_d1*n2long*N_a*semizind;
                linidx_upperalt = d1_indalt + N_d1*(n2long-1) + N_d1*n2long*aind + N_d1*n2long*N_a*semizind;
                isInfLoweralt    = (ReturnMatrix_L2(linidx_loweralt) == -Inf);
                isInfUpperalt    = (ReturnMatrix_L2(linidx_upperalt) == -Inf);
                inLowerStrictalt = (L2offsetalt >= 2)         & (L2offsetalt <= n2short+1);
                inUpperStrictalt = (L2offsetalt >= n2short+3) & (L2offsetalt <= n2long-1);
                PolicyL2flagV_ford2_jj(:,:,e_c,d2_c) = squeeze(2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt));

                %% Vtilde (beta0*beta)
                entireRHS_ii=ReturnMatrix_d2ii+beta0beta*shiftdim(EV_d2,-1);
                [~,maxindex1]=max(entireRHS_ii,[],2);
                midpoints_jj_e(:,1,level1ii,:)=maxindex1;
                maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:),n_a-maxgap(ii));
                        aprimeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, special_n_e, d12c_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,6);
                        aprimez=aprimeindexes+N_a*semizind2;
                        entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[N_d1,(maxgap(ii)+1),1,N_semiz]);
                        [~,maxindex]=max(entireRHS_ii,[],2);
                        midpoints_jj_e(:,1,curraindex,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(:,1,ii,:);
                        midpoints_jj_e(:,1,curraindex,:)=repelem(loweredge,1,1,length(curraindex),1);
                    end
                end
                midpoints_jj_e=max(min(midpoints_jj_e,n_a-1),2);
                aprimeindexes=(midpoints_jj_e+(midpoints_jj_e-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, special_n_e, d12c_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,2);
                aprimez=aprimeindexes+n2aprime*semizind2;
                entireRHS_L2=ReturnMatrix_L2+beta0beta*reshape(EVinterp_d2(aprimez),[N_d1*n2long,N_a,N_semiz]);
                [Vtemp,maxindex]=max(entireRHS_L2,[],1);

                V_ford2_jj(:,:,e_c,d2_c)=shiftdim(Vtemp,1);
                Policy_ford2_jj(:,:,e_c,d2_c)=shiftdim(maxindex,1);

                d1_ind=rem(maxindex-1,N_d1)+1;
                allind=d1_ind+N_d1*aind+N_d1*N_a*semizind;
                midpoint_ford2_jj(:,:,e_c,d2_c)=squeeze(midpoints_jj_e(allind));

                L2offset_d2 = ceil(maxindex/N_d1);
                linidx_lower = d1_ind                  + N_d1*n2long*aind + N_d1*n2long*N_a*semizind;
                linidx_upper = d1_ind + N_d1*(n2long-1) + N_d1*n2long*aind + N_d1*n2long*N_a*semizind;
                isInfLower = (ReturnMatrix_L2(linidx_lower) == -Inf);
                isInfUpper = (ReturnMatrix_L2(linidx_upper) == -Inf);
                inLowerStrict = (L2offset_d2 >= 2)         & (L2offset_d2 <= n2short+1);
                inUpperStrict = (L2offset_d2 >= n2short+3) & (L2offset_d2 <= n2long-1);
                PolicyL2flag_ford2_jj(:,:,e_c,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));
            end
        end
    elseif vfoptions.lowmemory==2
        midpoints_jj_se=zeros(N_d1,1,N_a,'gpuArray');
        for d2_c=1:N_d2
            d12c_gridvals=d12_gridvals(:,:,d2_c);
            pi_bothz=pi_semiz_J(:,:,d2_c,N_j);

            for semiz_c=1:N_semiz
                semiz_val=semiz_gridvals_J(semiz_c,:,N_j);
                EV_d2semiz=EV.*pi_bothz(semiz_c,:);
                EV_d2semiz(isnan(EV_d2semiz))=0;
                EV_d2semiz=sum(EV_d2semiz,2);

                EVinterp_d2semiz=interp1(a_grid,EV_d2semiz,aprime_grid);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, special_n_semiz, special_n_e, d12c_gridvals, a_grid, a_grid(level1ii), semiz_val, e_val, ReturnFnParamsCell,1);

                    %% Valt (beta)
                    entireRHS_ii=ReturnMatrix_d2ii+beta*shiftdim(EV_d2semiz,-1);
                    [~,maxindex1]=max(entireRHS_ii,[],2);
                    midpoints_jj_se(:,1,level1ii)=maxindex1;
                    maxgap_V=squeeze(max(maxindex1(:,1,2:end)-maxindex1(:,1,1:end-1),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap_V(ii)>0
                            loweredge=min(maxindex1(:,1,ii),n_a-maxgap_V(ii));
                            aprimeindexes=loweredge+(0:1:maxgap_V(ii));
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, special_n_semiz, special_n_e, d12c_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,6);
                            aprimez=aprimeindexes;
                            entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2semiz(aprimez),[N_d1,(maxgap_V(ii)+1),1,1]);
                            [~,maxindex]=max(entireRHS_ii,[],2);
                            midpoints_jj_se(:,1,curraindex)=maxindex+(loweredge-1);
                        else
                            loweredge=maxindex1(:,1,ii);
                            midpoints_jj_se(:,1,curraindex)=repelem(loweredge,1,1,length(curraindex));
                        end
                    end
                    midpoints_jj_se=max(min(midpoints_jj_se,n_a-1),2);
                    aprimeindexes=(midpoints_jj_se+(midpoints_jj_se-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, special_n_semiz, special_n_e, d12c_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_val, e_val, ReturnFnParamsCell,2);
                    aprimez=aprimeindexes;
                    entireRHS_L2=ReturnMatrix_L2+beta*reshape(EVinterp_d2semiz(aprimez),[N_d1*n2long,N_a,1]);
                    [Vtemp,maxindexL2alt]=max(entireRHS_L2,[],1);
                    Valt_ford2_jj(:,semiz_c,e_c,d2_c)=shiftdim(Vtemp,1);
                    Policy_V_ford2_jj(:,semiz_c,e_c,d2_c)=shiftdim(maxindexL2alt,1);
                    d1_indalt=rem(maxindexL2alt-1,N_d1)+1;
                    allindalt=d1_indalt+N_d1*aind;
                    midpointV_ford2_jj(:,semiz_c,e_c,d2_c)=squeeze(midpoints_jj_se(allindalt));
                    L2offsetalt = ceil(maxindexL2alt/N_d1);
                    linidx_loweralt = d1_indalt                  + N_d1*n2long*aind;
                    linidx_upperalt = d1_indalt + N_d1*(n2long-1) + N_d1*n2long*aind;
                    isInfLoweralt    = (ReturnMatrix_L2(linidx_loweralt) == -Inf);
                    isInfUpperalt    = (ReturnMatrix_L2(linidx_upperalt) == -Inf);
                    inLowerStrictalt = (L2offsetalt >= 2)         & (L2offsetalt <= n2short+1);
                    inUpperStrictalt = (L2offsetalt >= n2short+3) & (L2offsetalt <= n2long-1);
                    PolicyL2flagV_ford2_jj(:,semiz_c,e_c,d2_c) = squeeze(2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt));

                    %% Vtilde (beta0*beta)
                    entireRHS_ii=ReturnMatrix_d2ii+beta0beta*shiftdim(EV_d2semiz,-1);
                    [~,maxindex1]=max(entireRHS_ii,[],2);
                    midpoints_jj_se(:,1,level1ii)=maxindex1;
                    maxgap=squeeze(max(maxindex1(:,1,2:end)-maxindex1(:,1,1:end-1),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(:,1,ii),n_a-maxgap(ii));
                            aprimeindexes=loweredge+(0:1:maxgap(ii));
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, special_n_semiz, special_n_e, d12c_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,6);
                            aprimez=aprimeindexes;
                            entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2semiz(aprimez),[N_d1,(maxgap(ii)+1),1,1]);
                            [~,maxindex]=max(entireRHS_ii,[],2);
                            midpoints_jj_se(:,1,curraindex)=maxindex+(loweredge-1);
                        else
                            loweredge=maxindex1(:,1,ii);
                            midpoints_jj_se(:,1,curraindex)=repelem(loweredge,1,1,length(curraindex));
                        end
                    end
                    midpoints_jj_se=max(min(midpoints_jj_se,n_a-1),2);
                    aprimeindexes=(midpoints_jj_se+(midpoints_jj_se-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, special_n_semiz, special_n_e, d12c_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_val, e_val, ReturnFnParamsCell,2);
                    aprimez=aprimeindexes;
                    entireRHS_L2=ReturnMatrix_L2+beta0beta*reshape(EVinterp_d2semiz(aprimez),[N_d1*n2long,N_a,1]);
                    [Vtemp,maxindex]=max(entireRHS_L2,[],1);

                    V_ford2_jj(:,semiz_c,e_c,d2_c)=shiftdim(Vtemp,1);
                    Policy_ford2_jj(:,semiz_c,e_c,d2_c)=shiftdim(maxindex,1);

                    d1_ind=rem(maxindex-1,N_d1)+1;
                    allind=d1_ind+N_d1*aind;
                    midpoint_ford2_jj(:,semiz_c,e_c,d2_c)=squeeze(midpoints_jj_se(allind));

                    L2offset_d2 = ceil(maxindex/N_d1);
                    linidx_lower = d1_ind                  + N_d1*n2long*aind;
                    linidx_upper = d1_ind + N_d1*(n2long-1) + N_d1*n2long*aind;
                    isInfLower = (ReturnMatrix_L2(linidx_lower) == -Inf);
                    isInfUpper = (ReturnMatrix_L2(linidx_upper) == -Inf);
                    inLowerStrict = (L2offset_d2 >= 2)         & (L2offset_d2 <= n2short+1);
                    inUpperStrict = (L2offset_d2 >= n2short+3) & (L2offset_d2 <= n2long-1);
                    PolicyL2flag_ford2_jj(:,semiz_c,e_c,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));
                end
            end
        end
    end

    [V_jj,maxindex]=max(V_ford2_jj,[],4);
    Vtilde(:,:,:,N_j)=V_jj;
    Policy(2,:,:,:,N_j)=shiftdim(maxindex,-1);
    maxindex=reshape(maxindex,[N_a*N_semiz*N_e,1]);
    % Valt at exponential discounter optimum (full max over d2, d1, aprime)
    [V_jjalt,maxindexalt_d2]=max(Valt_ford2_jj,[],4);
    Valt(:,:,:,N_j)=V_jjalt;
    d1aprimeL2_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_e]);
    Policy(1,:,:,:,N_j)=reshape(rem(d1aprimeL2_ind-1,N_d1)+1,[N_a,N_semiz,N_e]);
    Policy(4,:,:,:,N_j)=reshape(ceil(d1aprimeL2_ind/N_d1),[N_a,N_semiz,N_e]);
    Policy(3,:,:,:,N_j)=reshape(midpoint_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindex-1)),[1,N_a,N_semiz,N_e]);
    Policy(5,:,:,:,N_j)=reshape(PolicyL2flag_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindex-1)),[1,N_a,N_semiz,N_e]);
    Policyalt(2,:,:,:,N_j)=shiftdim(maxindexalt_d2,-1);
    maxindexalt_lin=reshape(maxindexalt_d2,[N_a*N_semiz*N_e,1]);
    d1aprimeL2_ind_alt=reshape(Policy_V_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindexalt_lin-1)),[1,N_a,N_semiz*N_e]);
    Policyalt(1,:,:,:,N_j)=reshape(rem(d1aprimeL2_ind_alt-1,N_d1)+1,[N_a,N_semiz,N_e]);
    Policyalt(4,:,:,:,N_j)=reshape(ceil(d1aprimeL2_ind_alt/N_d1),[N_a,N_semiz,N_e]);
    Policyalt(3,:,:,:,N_j)=reshape(midpointV_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindexalt_lin-1)),[1,N_a,N_semiz,N_e]);
    Policyalt(5,:,:,:,N_j)=reshape(PolicyL2flagV_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindexalt_lin-1)),[1,N_a,N_semiz,N_e]);
end

%% Iterate backwards through j.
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
            d12c_gridvals=d12_gridvals(:,:,d2_c);
            pi_bothz=pi_semiz_J(:,:,d2_c,jj);

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_semiz]);

            EVinterp_d2=interp1(a_grid,EV_d2,aprime_grid);

            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, n_e, d12c_gridvals, a_grid, a_grid(level1ii), semiz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,1);

            %% Valt (beta)
            entireRHS_ii=ReturnMatrix_d2ii+beta*shiftdim(EV_d2,-1);
            [~,maxindex1]=max(entireRHS_ii,[],2);
            midpoints_jj(:,1,level1ii,:,:)=maxindex1;
            maxgap_V=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap_V(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:),n_a-maxgap_V(ii));
                    aprimeindexes=loweredge+(0:1:maxgap_V(ii));
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, n_e, d12c_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,6);
                    aprimez=aprimeindexes+N_a*semizind2;
                    entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2(aprimez),[N_d1,(maxgap_V(ii)+1),1,N_semiz,N_e]);
                    [~,maxindex]=max(entireRHS_ii,[],2);
                    midpoints_jj(:,1,curraindex,:,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(:,1,ii,:,:);
                    midpoints_jj(:,1,curraindex,:,:)=repelem(loweredge,1,1,length(curraindex),1,1);
                end
            end
            midpoints_jj=max(min(midpoints_jj,n_a-1),2);
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, n_e, d12c_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,2);
            aprimez=aprimeindexes+n2aprime*semizind2;
            entireRHS_L2=ReturnMatrix_L2+beta*reshape(EVinterp_d2(aprimez),[N_d1*n2long,N_a,N_semiz,N_e]);
            [Vtemp,maxindexL2alt]=max(entireRHS_L2,[],1);
            Valt_ford2_jj(:,:,:,d2_c)=shiftdim(Vtemp,1);
            Policy_V_ford2_jj(:,:,:,d2_c)=shiftdim(maxindexL2alt,1);
            d1_indalt=rem(maxindexL2alt-1,N_d1)+1;
            allindalt=d1_indalt+N_d1*aind+N_d1*N_a*semizind+N_d1*N_a*N_semiz*eind;
            midpointV_ford2_jj(:,:,:,d2_c)=squeeze(midpoints_jj(allindalt));
            L2offsetalt = ceil(maxindexL2alt/N_d1);
            linidx_loweralt = d1_indalt                  + N_d1*n2long*aind + N_d1*n2long*N_a*semizind + N_d1*n2long*N_a*N_semiz*eind;
            linidx_upperalt = d1_indalt + N_d1*(n2long-1) + N_d1*n2long*aind + N_d1*n2long*N_a*semizind + N_d1*n2long*N_a*N_semiz*eind;
            isInfLoweralt    = (ReturnMatrix_L2(linidx_loweralt) == -Inf);
            isInfUpperalt    = (ReturnMatrix_L2(linidx_upperalt) == -Inf);
            inLowerStrictalt = (L2offsetalt >= 2)         & (L2offsetalt <= n2short+1);
            inUpperStrictalt = (L2offsetalt >= n2short+3) & (L2offsetalt <= n2long-1);
            PolicyL2flagV_ford2_jj(:,:,:,d2_c) = squeeze(2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt));

            %% Vtilde (beta0*beta)
            entireRHS_ii=ReturnMatrix_d2ii+beta0beta*shiftdim(EV_d2,-1);
            [~,maxindex1]=max(entireRHS_ii,[],2);
            midpoints_jj(:,1,level1ii,:,:)=maxindex1;
            maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:),n_a-maxgap(ii));
                    aprimeindexes=loweredge+(0:1:maxgap(ii));
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, n_e, d12c_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,6);
                    aprimez=aprimeindexes+N_a*semizind2;
                    entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[N_d1,(maxgap(ii)+1),1,N_semiz,N_e]);
                    [~,maxindex]=max(entireRHS_ii,[],2);
                    midpoints_jj(:,1,curraindex,:,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(:,1,ii,:,:);
                    midpoints_jj(:,1,curraindex,:,:)=repelem(loweredge,1,1,length(curraindex),1,1);
                end
            end
            midpoints_jj=max(min(midpoints_jj,n_a-1),2);
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, n_e, d12c_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,2);
            aprimez=aprimeindexes+n2aprime*semizind2;
            entireRHS_L2=ReturnMatrix_L2+beta0beta*reshape(EVinterp_d2(aprimez),[N_d1*n2long,N_a,N_semiz,N_e]);
            [Vtemp,maxindex]=max(entireRHS_L2,[],1);

            V_ford2_jj(:,:,:,d2_c)=shiftdim(Vtemp,1);
            Policy_ford2_jj(:,:,:,d2_c)=shiftdim(maxindex,1);

            d1_ind=rem(maxindex-1,N_d1)+1;
            allind=d1_ind+N_d1*aind+N_d1*N_a*semizind+N_d1*N_a*N_semiz*eind;
            midpoint_ford2_jj(:,:,:,d2_c)=squeeze(midpoints_jj(allind));

            L2offset_d2 = ceil(maxindex/N_d1);
            linidx_lower = d1_ind                  + N_d1*n2long*aind + N_d1*n2long*N_a*semizind + N_d1*n2long*N_a*N_semiz*eind;
            linidx_upper = d1_ind + N_d1*(n2long-1) + N_d1*n2long*aind + N_d1*n2long*N_a*semizind + N_d1*n2long*N_a*N_semiz*eind;
            isInfLower = (ReturnMatrix_L2(linidx_lower) == -Inf);
            isInfUpper = (ReturnMatrix_L2(linidx_upper) == -Inf);
            inLowerStrict = (L2offset_d2 >= 2)         & (L2offset_d2 <= n2short+1);
            inUpperStrict = (L2offset_d2 >= n2short+3) & (L2offset_d2 <= n2long-1);
            PolicyL2flag_ford2_jj(:,:,:,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));
        end
    elseif vfoptions.lowmemory==1
        midpoints_jj_e=zeros(N_d1,1,N_a,N_semiz,'gpuArray');
        for d2_c=1:N_d2
            d12c_gridvals=d12_gridvals(:,:,d2_c);
            pi_bothz=pi_semiz_J(:,:,d2_c,jj);

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_semiz]);

            EVinterp_d2=interp1(a_grid,EV_d2,aprime_grid);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, special_n_e, d12c_gridvals, a_grid, a_grid(level1ii), semiz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,1);

                %% Valt (beta)
                entireRHS_ii=ReturnMatrix_d2ii+beta*shiftdim(EV_d2,-1);
                [~,maxindex1]=max(entireRHS_ii,[],2);
                midpoints_jj_e(:,1,level1ii,:)=maxindex1;
                maxgap_V=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap_V(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:),n_a-maxgap_V(ii));
                        aprimeindexes=loweredge+(0:1:maxgap_V(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, special_n_e, d12c_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,6);
                        aprimez=aprimeindexes+N_a*semizind2;
                        entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2(aprimez),[N_d1,(maxgap_V(ii)+1),1,N_semiz]);
                        [~,maxindex]=max(entireRHS_ii,[],2);
                        midpoints_jj_e(:,1,curraindex,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(:,1,ii,:);
                        midpoints_jj_e(:,1,curraindex,:)=repelem(loweredge,1,1,length(curraindex),1);
                    end
                end
                midpoints_jj_e=max(min(midpoints_jj_e,n_a-1),2);
                aprimeindexes=(midpoints_jj_e+(midpoints_jj_e-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, special_n_e, d12c_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,2);
                aprimez=aprimeindexes+n2aprime*semizind2;
                entireRHS_L2=ReturnMatrix_L2+beta*reshape(EVinterp_d2(aprimez),[N_d1*n2long,N_a,N_semiz]);
                [Vtemp,maxindexL2alt]=max(entireRHS_L2,[],1);
                Valt_ford2_jj(:,:,e_c,d2_c)=shiftdim(Vtemp,1);
                Policy_V_ford2_jj(:,:,e_c,d2_c)=shiftdim(maxindexL2alt,1);
                d1_indalt=rem(maxindexL2alt-1,N_d1)+1;
                allindalt=d1_indalt+N_d1*aind+N_d1*N_a*semizind;
                midpointV_ford2_jj(:,:,e_c,d2_c)=squeeze(midpoints_jj_e(allindalt));
                L2offsetalt = ceil(maxindexL2alt/N_d1);
                linidx_loweralt = d1_indalt                  + N_d1*n2long*aind + N_d1*n2long*N_a*semizind;
                linidx_upperalt = d1_indalt + N_d1*(n2long-1) + N_d1*n2long*aind + N_d1*n2long*N_a*semizind;
                isInfLoweralt    = (ReturnMatrix_L2(linidx_loweralt) == -Inf);
                isInfUpperalt    = (ReturnMatrix_L2(linidx_upperalt) == -Inf);
                inLowerStrictalt = (L2offsetalt >= 2)         & (L2offsetalt <= n2short+1);
                inUpperStrictalt = (L2offsetalt >= n2short+3) & (L2offsetalt <= n2long-1);
                PolicyL2flagV_ford2_jj(:,:,e_c,d2_c) = squeeze(2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt));

                %% Vtilde (beta0*beta)
                entireRHS_ii=ReturnMatrix_d2ii+beta0beta*shiftdim(EV_d2,-1);
                [~,maxindex1]=max(entireRHS_ii,[],2);
                midpoints_jj_e(:,1,level1ii,:)=maxindex1;
                maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:),n_a-maxgap(ii));
                        aprimeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, special_n_e, d12c_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,6);
                        aprimez=aprimeindexes+N_a*semizind2;
                        entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[N_d1,(maxgap(ii)+1),1,N_semiz]);
                        [~,maxindex]=max(entireRHS_ii,[],2);
                        midpoints_jj_e(:,1,curraindex,:)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(:,1,ii,:);
                        midpoints_jj_e(:,1,curraindex,:)=repelem(loweredge,1,1,length(curraindex),1);
                    end
                end
                midpoints_jj_e=max(min(midpoints_jj_e,n_a-1),2);
                aprimeindexes=(midpoints_jj_e+(midpoints_jj_e-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, n_semiz, special_n_e, d12c_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,2);
                aprimez=aprimeindexes+n2aprime*semizind2;
                entireRHS_L2=ReturnMatrix_L2+beta0beta*reshape(EVinterp_d2(aprimez),[N_d1*n2long,N_a,N_semiz]);
                [Vtemp,maxindex]=max(entireRHS_L2,[],1);

                V_ford2_jj(:,:,e_c,d2_c)=shiftdim(Vtemp,1);
                Policy_ford2_jj(:,:,e_c,d2_c)=shiftdim(maxindex,1);

                d1_ind=rem(maxindex-1,N_d1)+1;
                allind=d1_ind+N_d1*aind+N_d1*N_a*semizind;
                midpoint_ford2_jj(:,:,e_c,d2_c)=squeeze(midpoints_jj_e(allind));

                L2offset_d2 = ceil(maxindex/N_d1);
                linidx_lower = d1_ind                  + N_d1*n2long*aind + N_d1*n2long*N_a*semizind;
                linidx_upper = d1_ind + N_d1*(n2long-1) + N_d1*n2long*aind + N_d1*n2long*N_a*semizind;
                isInfLower = (ReturnMatrix_L2(linidx_lower) == -Inf);
                isInfUpper = (ReturnMatrix_L2(linidx_upper) == -Inf);
                inLowerStrict = (L2offset_d2 >= 2)         & (L2offset_d2 <= n2short+1);
                inUpperStrict = (L2offset_d2 >= n2short+3) & (L2offset_d2 <= n2long-1);
                PolicyL2flag_ford2_jj(:,:,e_c,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));
            end
        end
    elseif vfoptions.lowmemory==2
        midpoints_jj_se=zeros(N_d1,1,N_a,'gpuArray');
        for d2_c=1:N_d2
            d12c_gridvals=d12_gridvals(:,:,d2_c);
            pi_bothz=pi_semiz_J(:,:,d2_c,jj);

            for semiz_c=1:N_semiz
                semiz_val=semiz_gridvals_J(semiz_c,:,jj);
                EV_d2semiz=EV.*pi_bothz(semiz_c,:);
                EV_d2semiz(isnan(EV_d2semiz))=0;
                EV_d2semiz=sum(EV_d2semiz,2);

                EVinterp_d2semiz=interp1(a_grid,EV_d2semiz,aprime_grid);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);
                    ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, special_n_semiz, special_n_e, d12c_gridvals, a_grid, a_grid(level1ii), semiz_val, e_val, ReturnFnParamsCell,1);

                    %% Valt (beta)
                    entireRHS_ii=ReturnMatrix_d2ii+beta*shiftdim(EV_d2semiz,-1);
                    [~,maxindex1]=max(entireRHS_ii,[],2);
                    midpoints_jj_se(:,1,level1ii)=maxindex1;
                    maxgap_V=squeeze(max(maxindex1(:,1,2:end)-maxindex1(:,1,1:end-1),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap_V(ii)>0
                            loweredge=min(maxindex1(:,1,ii),n_a-maxgap_V(ii));
                            aprimeindexes=loweredge+(0:1:maxgap_V(ii));
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, special_n_semiz, special_n_e, d12c_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,6);
                            aprimez=aprimeindexes;
                            entireRHS_ii=ReturnMatrix_ii+beta*reshape(EV_d2semiz(aprimez),[N_d1,(maxgap_V(ii)+1),1,1]);
                            [~,maxindex]=max(entireRHS_ii,[],2);
                            midpoints_jj_se(:,1,curraindex)=maxindex+(loweredge-1);
                        else
                            loweredge=maxindex1(:,1,ii);
                            midpoints_jj_se(:,1,curraindex)=repelem(loweredge,1,1,length(curraindex));
                        end
                    end
                    midpoints_jj_se=max(min(midpoints_jj_se,n_a-1),2);
                    aprimeindexes=(midpoints_jj_se+(midpoints_jj_se-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, special_n_semiz, special_n_e, d12c_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_val, e_val, ReturnFnParamsCell,2);
                    aprimez=aprimeindexes;
                    entireRHS_L2=ReturnMatrix_L2+beta*reshape(EVinterp_d2semiz(aprimez),[N_d1*n2long,N_a,1]);
                    [Vtemp,maxindexL2alt]=max(entireRHS_L2,[],1);
                    Valt_ford2_jj(:,semiz_c,e_c,d2_c)=shiftdim(Vtemp,1);
                    Policy_V_ford2_jj(:,semiz_c,e_c,d2_c)=shiftdim(maxindexL2alt,1);
                    d1_indalt=rem(maxindexL2alt-1,N_d1)+1;
                    allindalt=d1_indalt+N_d1*aind;
                    midpointV_ford2_jj(:,semiz_c,e_c,d2_c)=squeeze(midpoints_jj_se(allindalt));
                    L2offsetalt = ceil(maxindexL2alt/N_d1);
                    linidx_loweralt = d1_indalt                  + N_d1*n2long*aind;
                    linidx_upperalt = d1_indalt + N_d1*(n2long-1) + N_d1*n2long*aind;
                    isInfLoweralt    = (ReturnMatrix_L2(linidx_loweralt) == -Inf);
                    isInfUpperalt    = (ReturnMatrix_L2(linidx_upperalt) == -Inf);
                    inLowerStrictalt = (L2offsetalt >= 2)         & (L2offsetalt <= n2short+1);
                    inUpperStrictalt = (L2offsetalt >= n2short+3) & (L2offsetalt <= n2long-1);
                    PolicyL2flagV_ford2_jj(:,semiz_c,e_c,d2_c) = squeeze(2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt));

                    %% Vtilde (beta0*beta)
                    entireRHS_ii=ReturnMatrix_d2ii+beta0beta*shiftdim(EV_d2semiz,-1);
                    [~,maxindex1]=max(entireRHS_ii,[],2);
                    midpoints_jj_se(:,1,level1ii)=maxindex1;
                    maxgap=squeeze(max(maxindex1(:,1,2:end)-maxindex1(:,1,1:end-1),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(:,1,ii),n_a-maxgap(ii));
                            aprimeindexes=loweredge+(0:1:maxgap(ii));
                            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, special_n_semiz, special_n_e, d12c_gridvals, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), semiz_val, e_val, ReturnFnParamsCell,6);
                            aprimez=aprimeindexes;
                            entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2semiz(aprimez),[N_d1,(maxgap(ii)+1),1,1]);
                            [~,maxindex]=max(entireRHS_ii,[],2);
                            midpoints_jj_se(:,1,curraindex)=maxindex+(loweredge-1);
                        else
                            loweredge=maxindex1(:,1,ii);
                            midpoints_jj_se(:,1,curraindex)=repelem(loweredge,1,1,length(curraindex));
                        end
                    end
                    midpoints_jj_se=max(min(midpoints_jj_se,n_a-1),2);
                    aprimeindexes=(midpoints_jj_se+(midpoints_jj_se-1)*n2short)+(-n2short-1:1:1+n2short);
                    ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d, special_n_semiz, special_n_e, d12c_gridvals, aprime_grid(aprimeindexes), a_grid, semiz_val, e_val, ReturnFnParamsCell,2);
                    aprimez=aprimeindexes;
                    entireRHS_L2=ReturnMatrix_L2+beta0beta*reshape(EVinterp_d2semiz(aprimez),[N_d1*n2long,N_a,1]);
                    [Vtemp,maxindex]=max(entireRHS_L2,[],1);

                    V_ford2_jj(:,semiz_c,e_c,d2_c)=shiftdim(Vtemp,1);
                    Policy_ford2_jj(:,semiz_c,e_c,d2_c)=shiftdim(maxindex,1);

                    d1_ind=rem(maxindex-1,N_d1)+1;
                    allind=d1_ind+N_d1*aind;
                    midpoint_ford2_jj(:,semiz_c,e_c,d2_c)=squeeze(midpoints_jj_se(allind));

                    L2offset_d2 = ceil(maxindex/N_d1);
                    linidx_lower = d1_ind                  + N_d1*n2long*aind;
                    linidx_upper = d1_ind + N_d1*(n2long-1) + N_d1*n2long*aind;
                    isInfLower = (ReturnMatrix_L2(linidx_lower) == -Inf);
                    isInfUpper = (ReturnMatrix_L2(linidx_upper) == -Inf);
                    inLowerStrict = (L2offset_d2 >= 2)         & (L2offset_d2 <= n2short+1);
                    inUpperStrict = (L2offset_d2 >= n2short+3) & (L2offset_d2 <= n2long-1);
                    PolicyL2flag_ford2_jj(:,semiz_c,e_c,d2_c) = squeeze(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper));
                end
            end
        end
    end

    [V_jj,maxindex]=max(V_ford2_jj,[],4);
    Vtilde(:,:,:,jj)=V_jj;
    Policy(2,:,:,:,jj)=shiftdim(maxindex,-1);
    maxindex=reshape(maxindex,[N_a*N_semiz*N_e,1]);
    % Valt at exponential discounter optimum (full max over d2, d1, aprime)
    [V_jjalt,maxindexalt_d2]=max(Valt_ford2_jj,[],4);
    Valt(:,:,:,jj)=V_jjalt;
    d1aprimeL2_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_e]);
    Policy(1,:,:,:,jj)=reshape(rem(d1aprimeL2_ind-1,N_d1)+1,[N_a,N_semiz,N_e]);
    Policy(4,:,:,:,jj)=reshape(ceil(d1aprimeL2_ind/N_d1),[N_a,N_semiz,N_e]);
    Policy(3,:,:,:,jj)=reshape(midpoint_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindex-1)),[1,N_a,N_semiz,N_e]);
    Policy(5,:,:,:,jj)=reshape(PolicyL2flag_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindex-1)),[1,N_a,N_semiz,N_e]);
    Policyalt(2,:,:,:,jj)=shiftdim(maxindexalt_d2,-1);
    maxindexalt_lin=reshape(maxindexalt_d2,[N_a*N_semiz*N_e,1]);
    d1aprimeL2_ind_alt=reshape(Policy_V_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindexalt_lin-1)),[1,N_a,N_semiz*N_e]);
    Policyalt(1,:,:,:,jj)=reshape(rem(d1aprimeL2_ind_alt-1,N_d1)+1,[N_a,N_semiz,N_e]);
    Policyalt(4,:,:,:,jj)=reshape(ceil(d1aprimeL2_ind_alt/N_d1),[N_a,N_semiz,N_e]);
    Policyalt(3,:,:,:,jj)=reshape(midpointV_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindexalt_lin-1)),[1,N_a,N_semiz,N_e]);
    Policyalt(5,:,:,:,jj)=reshape(PolicyL2flagV_ford2_jj((1:1:N_a*N_semiz*N_e)'+(N_a*N_semiz*N_e)*(maxindexalt_lin-1)),[1,N_a,N_semiz,N_e]);
end

%% Post-process Policy
adjust=(Policy(4,:,:,:,:)<1+n2short+1);
Policy(3,:,:,:,:)=Policy(3,:,:,:,:)-adjust;
Policy(4,:,:,:,:)=Policy(4,:,:,:,:)-(n2short+1)*(~adjust);

adjustalt=(Policyalt(4,:,:,:,:)<1+n2short+1);
Policyalt(3,:,:,:,:)=Policyalt(3,:,:,:,:)-adjustalt;
Policyalt(4,:,:,:,:)=Policyalt(4,:,:,:,:)-(n2short+1)*(~adjustalt);


end
