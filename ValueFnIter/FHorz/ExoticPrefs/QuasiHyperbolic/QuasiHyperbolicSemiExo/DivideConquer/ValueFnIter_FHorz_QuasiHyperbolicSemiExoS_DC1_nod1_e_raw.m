function [Vhat,Policy,Vunderbar]=ValueFnIter_FHorz_QuasiHyperbolicSemiExoS_DC1_nod1_e_raw(n_d2,n_a,n_z,n_semiz, n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions, beta0)
% Sophisticated QH + SemiExo + DC, no d1, with z, with e.

n_bothz=[n_semiz,n_z];

N_d2=prod(n_d2);
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);
N_e=prod(n_e);

Vhat=zeros(N_a,N_semiz*N_z,N_e,N_j,'gpuArray');
Vunderbar=zeros(N_a,N_semiz*N_z,N_e,N_j,'gpuArray');
Policy=zeros(2,N_a,N_semiz*N_z,N_e,N_j,'gpuArray');

%%
special_n_d2=ones(1,length(n_d2));

loweredgesize=[1,1,N_semiz*N_z,N_e];

bothzind=shiftdim(gpuArray(0:1:N_bothz-1),-1);
semizind=shiftdim(gpuArray(0:1:N_semiz-1),-1);
eind=shiftdim(gpuArray(0:1:N_e-1),-2); %#ok<NASGU>

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

Vhat_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
Vunderbar_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');
Policy_ford2_jj=zeros(N_a,N_semiz*N_z,N_e,N_d2,'gpuArray');

pi_e_J=shiftdim(pi_e_J,-2);

level1ii=round(linspace(1,n_a,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

if vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory==2 % outer z / inner e, vectorize semiz
    special_n_z=ones(1,length(n_z));
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory==3 % joint bothz, inner e
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
    special_n_e=ones(1,length(n_e));
end

%% j=N_j
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,4);

            [Vtempii,maxindex1]=max(ReturnMatrix_d2ii,[],1);

            Vhat_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii,1);
            Vunderbar_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii,1);
            Policy_ford2_jj(level1ii,:,:,d2_c)=shiftdim(maxindex1,1);

            maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii));
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                    Vhat_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Vunderbar_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=shiftdim(maxindex+(loweredge-1));
                else
                    loweredge=maxindex1(1,ii,:,:);
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    Vhat_ford2_jj(curraindex,:,:,d2_c)=shiftdim(ReturnMatrix_ii,1);
                    Vunderbar_ford2_jj(curraindex,:,:,d2_c)=shiftdim(ReturnMatrix_ii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                end
            end
        end
    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,4);

                [Vtempii,maxindex1]=max(ReturnMatrix_d2ii,[],1);

                Vhat_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii,1);
                Vunderbar_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii,1);
                Policy_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(maxindex1,1);

                maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                        Vhat_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Vunderbar_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                    else
                        loweredge=maxindex1(1,ii,:);
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,N_semiz*N_z]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        Vhat_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(ReturnMatrix_ii,1);
                        Vunderbar_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(ReturnMatrix_ii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                    end
                end
            end
        end
    elseif vfoptions.lowmemory==2 % outer z / inner e, vectorize semiz
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,N_j);
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, ReturnFnParamsCell,4);

                    [Vtempii,maxindex1]=max(ReturnMatrix_d2iize,[],1);

                    Vhat_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                    Vunderbar_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(maxindex1,1);

                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            [Vtempii,maxindex]=max(ReturnMatrix_iize,[],1);
                            Vhat_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                            Vunderbar_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                        else
                            loweredge=maxindex1(1,ii,:);
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,N_semiz]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            Vhat_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(ReturnMatrix_iize,1);
                            Vunderbar_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(ReturnMatrix_iize,1);
                            Policy_ford2_jj(curraindex,semizblock,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end
            end
        end
    elseif vfoptions.lowmemory==3 % joint bothz, inner e
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,4);

                    [Vtempii,maxindex1]=max(ReturnMatrix_d2iize,[],1);

                    Vhat_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                    Vunderbar_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(maxindex1,1);

                    maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii));
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            [Vtempii,maxindex]=max(ReturnMatrix_iize,[],1);
                            Vhat_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Vunderbar_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                        else
                            loweredge=maxindex1(1,ii,:,:);
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,1]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            Vhat_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(ReturnMatrix_iize,1);
                            Vunderbar_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(ReturnMatrix_iize,1);
                            Policy_ford2_jj(curraindex,z_c,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end
            end
        end
    end
    [V1_jj,maxindex]=max(Vhat_ford2_jj,[],4);
    Vhat(:,:,:,N_j)=V1_jj;
    Policy(1,:,:,:,N_j)=shiftdim(maxindex,-1);
    NN=N_a*N_semiz*N_z*N_e;
    maxindex_lin=reshape(maxindex,[NN,1]);
    Vunderbar(:,:,:,N_j)=reshape(Vunderbar_ford2_jj((1:1:NN)'+NN*(maxindex_lin-1)),[N_a,N_semiz*N_z,N_e]);
    aprime_ind=reshape(Policy_ford2_jj((1:1:NN)'+NN*(maxindex_lin-1)),[1,N_a,N_semiz*N_z,N_e]);
    Policy(2,:,:,:,N_j)=shiftdim(aprime_ind,-1);

else
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    EV=reshape(vfoptions.V_Jplus1,[N_a,N_semiz*N_z,N_e]);
    EV=sum(EV.*pi_e_J(1,1,:,N_j+1),3);

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,N_j), pi_semiz_J(:,:,d2_c,N_j));

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]);

            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,4);

            entireRHS_Vh=ReturnMatrix_d2ii+beta0beta*EV_d2;
            [Vtempii,maxindex1]=max(entireRHS_Vh,[],1);
            Vhat_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii,1);
            Policy_ford2_jj(level1ii,:,:,d2_c)=shiftdim(maxindex1,1);
            maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii));
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    aprimez=aprimeindexes+N_a*bothzind;
                    entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz,N_e]);
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    Vhat_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=shiftdim(maxindex+(loweredge-1));
                else
                    loweredge=maxindex1(1,ii,:,:);
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,5);
                    aprimez=loweredge+N_a*bothzind;
                    entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[1,1,N_bothz,N_e]);
                    Vhat_ford2_jj(curraindex,:,:,d2_c)=shiftdim(entireRHS_ii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                end
            end

            aprime_ind_d2=Policy_ford2_jj(:,:,:,d2_c);
            EVd2_2d=reshape(EV_d2,[N_a,N_bothz]);
            EV_at_policy_d2=reshape(EVd2_2d(aprime_ind_d2+N_a*reshape(0:1:N_bothz-1,1,N_bothz)),[N_a,N_bothz,N_e]);
            Vunderbar_ford2_jj(:,:,:,d2_c)=Vhat_ford2_jj(:,:,:,d2_c)+(beta-beta0beta)*EV_at_policy_d2;
        end
    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,N_j), pi_semiz_J(:,:,d2_c,N_j));

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,4);

                entireRHS_Vh=ReturnMatrix_d2ii+beta0beta*EV_d2;
                [Vtempii,maxindex1]=max(entireRHS_Vh,[],1);
                Vhat_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii,1);
                Policy_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(maxindex1,1);
                maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        aprimez=aprimeindexes+N_a*bothzind;
                        entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz]);
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        Vhat_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                    else
                        loweredge=maxindex1(1,ii,:);
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,N_semiz*N_z]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,5);
                        aprimez=loweredge+N_a*bothzind;
                        entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[1,1,N_bothz]);
                        Vhat_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                    end
                end
            end

            aprime_ind_d2=Policy_ford2_jj(:,:,:,d2_c);
            EVd2_2d=reshape(EV_d2,[N_a,N_bothz]);
            EV_at_policy_d2=reshape(EVd2_2d(aprime_ind_d2+N_a*reshape(0:1:N_bothz-1,1,N_bothz)),[N_a,N_bothz,N_e]);
            Vunderbar_ford2_jj(:,:,:,d2_c)=Vhat_ford2_jj(:,:,:,d2_c)+(beta-beta0beta)*EV_at_policy_d2;
        end
    elseif vfoptions.lowmemory==2 % outer z / inner e, vectorize semiz
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,N_j), pi_semiz_J(:,:,d2_c,N_j));

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,N_j);
                EVinf=(EV==-Inf);
                EV_d2z=EV;
                EV_d2z(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                EV_d2z=EV_d2z*pi_bothz(semizblock,:)';
                EV_d2z(EVinf*(pi_bothz(semizblock,:)'>0)>0)=-Inf; % exact -Inf restoration
                EV_d2z=reshape(EV_d2z,[N_a,1,N_semiz]);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, ReturnFnParamsCell,4);

                    entireRHS_Vh=ReturnMatrix_d2iize+beta0beta*EV_d2z;
                    [Vtempii,maxindex1]=max(entireRHS_Vh,[],1);
                    Vhat_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(maxindex1,1);
                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            aprimez=aprimeindexes+N_a*semizind;
                            entireRHS_ii=ReturnMatrix_iize+beta0beta*reshape(EV_d2z(aprimez),[(maxgap(ii)+1),1,N_semiz]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            Vhat_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                        else
                            loweredge=maxindex1(1,ii,:);
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,N_semiz]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            aprimez=loweredge+N_a*semizind;
                            entireRHS_ii=ReturnMatrix_iize+beta0beta*reshape(EV_d2z(aprimez),[1,1,N_semiz]);
                            Vhat_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_ford2_jj(curraindex,semizblock,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end

                aprime_ind_d2=Policy_ford2_jj(:,semizblock,:,d2_c);
                EVd2z_2d=reshape(EV_d2z,[N_a,N_semiz]);
                EV_at_policy_d2=reshape(EVd2z_2d(aprime_ind_d2+N_a*reshape(0:1:N_semiz-1,1,N_semiz)),[N_a,N_semiz,N_e]);
                Vunderbar_ford2_jj(:,semizblock,:,d2_c)=Vhat_ford2_jj(:,semizblock,:,d2_c)+(beta-beta0beta)*EV_at_policy_d2;
            end
        end
    elseif vfoptions.lowmemory==3 % joint bothz, inner e
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,N_j), pi_semiz_J(:,:,d2_c,N_j));

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                EV_d2z=EV.*shiftdim(pi_bothz(z_c,:)',-1);
                EV_d2z(isnan(EV_d2z))=0;
                EV_d2z=sum(EV_d2z,2);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,4);

                    entireRHS_Vh=ReturnMatrix_d2iize+beta0beta*EV_d2z;
                    [Vtempii,maxindex1]=max(entireRHS_Vh,[],1);
                    Vhat_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(maxindex1,1);
                    maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii));
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            aprimez=aprimeindexes;
                            entireRHS_ii=ReturnMatrix_iize+beta0beta*reshape(EV_d2z(aprimez),[(maxgap(ii)+1),1]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            Vhat_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                        else
                            loweredge=maxindex1(1,ii,:,:);
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,1]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            aprimez=loweredge;
                            entireRHS_ii=ReturnMatrix_iize+beta0beta*reshape(EV_d2z(aprimez),[1,1]);
                            Vhat_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_ford2_jj(curraindex,z_c,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end

                aprime_ind_d2=Policy_ford2_jj(:,z_c,:,d2_c);
                EV_at_policy_d2=reshape(EV_d2z(aprime_ind_d2),[N_a,1,N_e]);
                Vunderbar_ford2_jj(:,z_c,:,d2_c)=Vhat_ford2_jj(:,z_c,:,d2_c)+(beta-beta0beta)*EV_at_policy_d2;
            end
        end
    end
    [V1_jj,maxindex]=max(Vhat_ford2_jj,[],4);
    Vhat(:,:,:,N_j)=V1_jj;
    Policy(1,:,:,:,N_j)=shiftdim(maxindex,-1);
    NN=N_a*N_semiz*N_z*N_e;
    maxindex_lin=reshape(maxindex,[NN,1]);
    Vunderbar(:,:,:,N_j)=reshape(Vunderbar_ford2_jj((1:1:NN)'+NN*(maxindex_lin-1)),[N_a,N_semiz*N_z,N_e]);
    aprime_ind=reshape(Policy_ford2_jj((1:1:NN)'+NN*(maxindex_lin-1)),[1,N_a,N_semiz*N_z,N_e]);
    Policy(2,:,:,:,N_j)=shiftdim(aprime_ind,-1);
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

    EV=sum(Vunderbar(:,:,:,jj+1).*pi_e_J(1,1,:,jj+1),3);

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz_J(:,:,d2_c,jj));

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]);

            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz,n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,4);

            entireRHS_Vh=ReturnMatrix_d2ii+beta0beta*EV_d2;
            [Vtempii,maxindex1]=max(entireRHS_Vh,[],1);
            Vhat_ford2_jj(level1ii,:,:,d2_c)=shiftdim(Vtempii,1);
            Policy_ford2_jj(level1ii,:,:,d2_c)=shiftdim(maxindex1,1);
            maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii));
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,5);
                    aprimez=aprimeindexes+N_a*bothzind;
                    entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz,N_e]);
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    Vhat_ford2_jj(curraindex,:,:,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=shiftdim(maxindex+(loweredge-1));
                else
                    loweredge=maxindex1(1,ii,:,:);
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, n_e, d2_val, reshape(a_grid(loweredge),loweredgesize), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,5);
                    aprimez=loweredge+N_a*bothzind;
                    entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[1,1,N_bothz,N_e]);
                    Vhat_ford2_jj(curraindex,:,:,d2_c)=shiftdim(entireRHS_ii,1);
                    Policy_ford2_jj(curraindex,:,:,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                end
            end

            aprime_ind_d2=Policy_ford2_jj(:,:,:,d2_c);
            EVd2_2d=reshape(EV_d2,[N_a,N_bothz]);
            EV_at_policy_d2=reshape(EVd2_2d(aprime_ind_d2+N_a*reshape(0:1:N_bothz-1,1,N_bothz)),[N_a,N_bothz,N_e]);
            Vunderbar_ford2_jj(:,:,:,d2_c)=Vhat_ford2_jj(:,:,:,d2_c)+(beta-beta0beta)*EV_at_policy_d2;
        end
    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz_J(:,:,d2_c,jj));

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,4);

                entireRHS_Vh=ReturnMatrix_d2ii+beta0beta*EV_d2;
                [Vtempii,maxindex1]=max(entireRHS_Vh,[],1);
                Vhat_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(Vtempii,1);
                Policy_ford2_jj(level1ii,:,e_c,d2_c)=shiftdim(maxindex1,1);
                maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,5);
                        aprimez=aprimeindexes+N_a*bothzind;
                        entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[(maxgap(ii)+1),1,N_bothz]);
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        Vhat_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(Vtempii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                    else
                        loweredge=maxindex1(1,ii,:);
                        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,N_semiz*N_z]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,5);
                        aprimez=loweredge+N_a*bothzind;
                        entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EV_d2(aprimez),[1,1,N_bothz]);
                        Vhat_ford2_jj(curraindex,:,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                        Policy_ford2_jj(curraindex,:,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1,1);
                    end
                end
            end

            aprime_ind_d2=Policy_ford2_jj(:,:,:,d2_c);
            EVd2_2d=reshape(EV_d2,[N_a,N_bothz]);
            EV_at_policy_d2=reshape(EVd2_2d(aprime_ind_d2+N_a*reshape(0:1:N_bothz-1,1,N_bothz)),[N_a,N_bothz,N_e]);
            Vunderbar_ford2_jj(:,:,:,d2_c)=Vhat_ford2_jj(:,:,:,d2_c)+(beta-beta0beta)*EV_at_policy_d2;
        end
    elseif vfoptions.lowmemory==2 % outer z / inner e, vectorize semiz
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz_J(:,:,d2_c,jj));

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,jj);
                EVinf=(EV==-Inf);
                EV_d2z=EV;
                EV_d2z(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                EV_d2z=EV_d2z*pi_bothz(semizblock,:)';
                EV_d2z(EVinf*(pi_bothz(semizblock,:)'>0)>0)=-Inf; % exact -Inf restoration
                EV_d2z=reshape(EV_d2z,[N_a,1,N_semiz]);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);
                    ReturnMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid, a_grid(level1ii), z_valblock, e_val, ReturnFnParamsCell,4);

                    entireRHS_Vh=ReturnMatrix_d2iize+beta0beta*EV_d2z;
                    [Vtempii,maxindex1]=max(entireRHS_Vh,[],1);
                    Vhat_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,semizblock,e_c,d2_c)=shiftdim(maxindex1,1);
                    maxgap=squeeze(max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            aprimez=aprimeindexes+N_a*semizind;
                            entireRHS_ii=ReturnMatrix_iize+beta0beta*reshape(EV_d2z(aprimez),[(maxgap(ii)+1),1,N_semiz]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            Vhat_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                        else
                            loweredge=maxindex1(1,ii,:);
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, [n_semiz,special_n_z], special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,N_semiz]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_valblock, e_val, ReturnFnParamsCell,5);
                            aprimez=loweredge+N_a*semizind;
                            entireRHS_ii=ReturnMatrix_iize+beta0beta*reshape(EV_d2z(aprimez),[1,1,N_semiz]);
                            Vhat_ford2_jj(curraindex,semizblock,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_ford2_jj(curraindex,semizblock,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end

                aprime_ind_d2=Policy_ford2_jj(:,semizblock,:,d2_c);
                EVd2z_2d=reshape(EV_d2z,[N_a,N_semiz]);
                EV_at_policy_d2=reshape(EVd2z_2d(aprime_ind_d2+N_a*reshape(0:1:N_semiz-1,1,N_semiz)),[N_a,N_semiz,N_e]);
                Vunderbar_ford2_jj(:,semizblock,:,d2_c)=Vhat_ford2_jj(:,semizblock,:,d2_c)+(beta-beta0beta)*EV_at_policy_d2;
            end
        end
    elseif vfoptions.lowmemory==3 % joint bothz, inner e
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);
            pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz_J(:,:,d2_c,jj));

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,jj);
                EV_d2z=EV.*shiftdim(pi_bothz(z_c,:)',-1);
                EV_d2z(isnan(EV_d2z))=0;
                EV_d2z=sum(EV_d2z,2);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);
                    ReturnMatrix_d2iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,4);

                    entireRHS_Vh=ReturnMatrix_d2iize+beta0beta*EV_d2z;
                    [Vtempii,maxindex1]=max(entireRHS_Vh,[],1);
                    Vhat_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                    Policy_ford2_jj(level1ii,z_c,e_c,d2_c)=shiftdim(maxindex1,1);
                    maxgap=squeeze(max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii));
                            aprimeindexes=loweredge+(0:1:maxgap(ii))';
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            aprimez=aprimeindexes;
                            entireRHS_ii=ReturnMatrix_iize+beta0beta*reshape(EV_d2z(aprimez),[(maxgap(ii)+1),1]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            Vhat_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                            Policy_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(maxindex+(loweredge-1));
                        else
                            loweredge=maxindex1(1,ii,:,:);
                            ReturnMatrix_iize=CreateReturnFnMatrix_Disc_DC1_e(ReturnFn, special_n_d2, special_n_bothz, special_n_e, d2_val, reshape(a_grid(loweredge),[1,1,1]), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,5);
                            aprimez=loweredge;
                            entireRHS_ii=ReturnMatrix_iize+beta0beta*reshape(EV_d2z(aprimez),[1,1]);
                            Vhat_ford2_jj(curraindex,z_c,e_c,d2_c)=shiftdim(entireRHS_ii,1);
                            Policy_ford2_jj(curraindex,z_c,e_c,d2_c)=repelem(shiftdim(loweredge,1),level1iidiff(ii),1);
                        end
                    end
                end

                aprime_ind_d2=Policy_ford2_jj(:,z_c,:,d2_c);
                EV_at_policy_d2=reshape(EV_d2z(aprime_ind_d2),[N_a,1,N_e]);
                Vunderbar_ford2_jj(:,z_c,:,d2_c)=Vhat_ford2_jj(:,z_c,:,d2_c)+(beta-beta0beta)*EV_at_policy_d2;
            end
        end
    end
    [V1_jj,maxindex]=max(Vhat_ford2_jj,[],4);
    Vhat(:,:,:,jj)=V1_jj;
    Policy(1,:,:,:,jj)=shiftdim(maxindex,-1);
    NN=N_a*N_semiz*N_z*N_e;
    maxindex_lin=reshape(maxindex,[NN,1]);
    Vunderbar(:,:,:,jj)=reshape(Vunderbar_ford2_jj((1:1:NN)'+NN*(maxindex_lin-1)),[N_a,N_semiz*N_z,N_e]);
    aprime_ind=reshape(Policy_ford2_jj((1:1:NN)'+NN*(maxindex_lin-1)),[1,N_a,N_semiz*N_z,N_e]);
    Policy(2,:,:,:,jj)=shiftdim(aprime_ind,-1);

end


end
