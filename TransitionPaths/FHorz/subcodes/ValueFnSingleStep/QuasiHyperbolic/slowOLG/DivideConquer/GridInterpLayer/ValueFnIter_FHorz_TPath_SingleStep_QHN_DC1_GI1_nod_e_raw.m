function [V,Policy,Policyalt,Vtilde]=ValueFnIter_FHorz_TPath_SingleStep_QHN_DC1_GI1_nod_e_raw(V,n_a,n_z,n_e,N_j, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% The V input is next period value fn (across all ages), the V output is this period.
% Naive QH: V carries Valt; Policy = QH choice, Policyalt = exp-discounter choice.
% Vtilde is the agent's-perspective value (beta0*beta-discounted).

N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(n_e);

Policy=zeros(3,N_a,N_z,N_e,N_j,'gpuArray'); % [midpoint; aprimeL2ind; L2flag]
Policyalt=zeros(3,N_a,N_z,N_e,N_j,'gpuArray');
Vtilde=zeros(N_a,N_z,N_e,N_j,'gpuArray');

% e is start-of-period: precompute the expectation of V over e for use as continuation
Vnext=sum(V.*shiftdim(pi_e_J,-2),3); % Take expectations over e: Vnext(...,jj+1) is read for current age jj, so weight V at age jj+1 by pi_e_J(:,jj+1), the distribution of the e realized in period jj+1; first column is never read

%%
if vfoptions.lowmemory>0
    special_n_e=ones(1,length(n_e));
end
if vfoptions.lowmemory>1
    special_n_z=ones(1,length(n_z));
end
if vfoptions.lowmemory>=3
    error('vfoptions.lowmemory=K not supported for ValueFnIter_FHorz_TPath_SingleStep_QHN_DC1_GI1_nod_e_raw')
end

if vfoptions.lowmemory==0
    midpoints_jj=zeros(1,N_a,N_z,N_e,'gpuArray');
elseif vfoptions.lowmemory==1
    midpoints_jj=zeros(1,N_a,N_z,'gpuArray');
elseif vfoptions.lowmemory==2
    midpoints_jj=zeros(1,N_a,'gpuArray');
end

zind=shiftdim((0:1:N_z-1),-1);

level1ii=round(linspace(1,n_a,vfoptions.level1n));

n2short=vfoptions.ngridinterp;
n2long=vfoptions.ngridinterp*2+3;
aprime_grid=interp1(1:1:N_a,a_grid,linspace(1,N_a,N_a+(N_a-1)*n2short));
n2aprime=length(aprime_grid);


%% j=N_j: terminal age has no continuation in TPath
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, N_j);

if vfoptions.lowmemory==0
    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1);

    [~,maxindex1]=max(ReturnMatrix_ii,[],1);
    midpoints_jj(1,level1ii,:,:)=maxindex1;

    maxgap=max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3);
    for ii=1:(vfoptions.level1n-1)
        curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
        if maxgap(ii)>0
            loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii));
            aprimeindexes=loweredge+(0:1:maxgap(ii))';
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
            [~,maxindex]=max(ReturnMatrix_ii,[],1);
            midpoints_jj(1,curraindex,:,:)=maxindex+loweredge-1;
        else
            loweredge=maxindex1(1,ii,:,:);
            midpoints_jj(1,curraindex,:,:)=repelem(loweredge,1,length(curraindex),1,1);
        end
    end

    midpoints_jj=max(min(midpoints_jj,n_a-1),2);
    aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,N_j),e_gridvals_J(:,:,N_j),ReturnFnParamsCell,2);
    [Vtempii,maxindexL2]=max(ReturnMatrix_ii,[],1);
    V(:,:,:,N_j)=shiftdim(Vtempii,1);
    Policy(1,:,:,:,N_j)=shiftdim(squeeze(midpoints_jj),-1);
    Policy(2,:,:,:,N_j)=shiftdim(maxindexL2,-1);
    isInfLower    = (ReturnMatrix_ii(1,     :,:,:) == -Inf);
    isInfUpper    = (ReturnMatrix_ii(n2long,:,:,:) == -Inf);
    inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
    inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
    Policy(3,:,:,:,N_j) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper),-1);

elseif vfoptions.lowmemory==1
    for e_c=1:N_e
        e_val=e_gridvals_J(e_c,:,N_j);
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, special_n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,1);

        [~,maxindex1]=max(ReturnMatrix_ii,[],1);
        midpoints_jj(1,level1ii,:)=maxindex1;

        maxgap=max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3);
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            if maxgap(ii)>0
                loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                aprimeindexes=loweredge+(0:1:maxgap(ii))';
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,2);
                [~,maxindex]=max(ReturnMatrix_ii,[],1);
                midpoints_jj(1,curraindex,:)=maxindex+loweredge-1;
            else
                loweredge=maxindex1(1,ii,:);
                midpoints_jj(1,curraindex,:)=repelem(loweredge,1,length(curraindex),1);
            end
        end

        midpoints_jj=max(min(midpoints_jj,n_a-1),2);
        aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,N_j),e_val,ReturnFnParamsCell,2);
        [Vtempii,maxindexL2]=max(ReturnMatrix_ii,[],1);
        V(:,:,e_c,N_j)=shiftdim(Vtempii,1);
        Policy(1,:,:,e_c,N_j)=shiftdim(squeeze(midpoints_jj),-1);
        Policy(2,:,:,e_c,N_j)=shiftdim(maxindexL2,-1);
        isInfLower    = (ReturnMatrix_ii(1,     :,:) == -Inf);
        isInfUpper    = (ReturnMatrix_ii(n2long,:,:) == -Inf);
        inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
        inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
        Policy(3,:,:,e_c,N_j) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper),-1);
    end

elseif vfoptions.lowmemory==2
    for z_c=1:N_z
        z_val=z_gridvals_J(z_c,:,N_j);
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, special_n_z, special_n_e, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,1);

            [~,maxindex1]=max(ReturnMatrix_ii,[],1);
            midpoints_jj(1,level1ii)=maxindex1;

            maxgap=maxindex1(1,2:end)-maxindex1(1,1:end-1);
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii),n_a-maxgap(ii));
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, special_n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,2);
                    [~,maxindex]=max(ReturnMatrix_ii,[],1);
                    midpoints_jj(1,curraindex)=maxindex+loweredge-1;
                else
                    loweredge=maxindex1(1,ii);
                    midpoints_jj(1,curraindex)=repelem(loweredge,1,length(curraindex));
                end
            end

            midpoints_jj=max(min(midpoints_jj,n_a-1),2);
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,special_n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_val,e_val,ReturnFnParamsCell,2);
            [Vtempii,maxindexL2]=max(ReturnMatrix_ii,[],1);
            V(:,z_c,e_c,N_j)=shiftdim(Vtempii,1);
            Policy(1,:,z_c,e_c,N_j)=shiftdim(squeeze(midpoints_jj),-1);
            Policy(2,:,z_c,e_c,N_j)=shiftdim(maxindexL2,-1);
            isInfLower    = (ReturnMatrix_ii(1,     :) == -Inf);
            isInfUpper    = (ReturnMatrix_ii(n2long,:) == -Inf);
            inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
            inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
            Policy(3,:,z_c,e_c,N_j) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper),-1);
        end
    end
end
% terminal: QH and exponential discounter coincide
Policyalt(:,:,:,:,N_j)=Policy(:,:,:,:,N_j);
Vtilde(:,:,:,N_j)=V(:,:,:,N_j); % terminal: Vtilde coincides with Valt


%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    beta=prod(DiscountFactorParamsVec);
    beta0=vfoptions.beta0;
    beta0beta=beta0*beta;

    VKronNext_j=Vnext(:,:,1,jj+1);

    EVinf=(VKronNext_j==-Inf);
    EV=VKronNext_j;
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=EV*pi_z_J(:,:,jj)';
    EV(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
    EV=reshape(EV,[N_a,1,N_z]);


    if vfoptions.lowmemory==0
        EVinterp=interp1(a_grid,EV,aprime_grid);
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,1);

        %% Valt (beta)
        entireRHS_ii=ReturnMatrix_ii+beta*EV;
        [~,maxindex1]=max(entireRHS_ii,[],1);
        midpoints_jj(1,level1ii,:,:)=maxindex1;
        maxgap_V=max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3);
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            if maxgap_V(ii)>0
                loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap_V(ii));
                aprimeindexes=loweredge+(0:1:maxgap_V(ii))';
                ReturnMatrix_ii_dc=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,2);
                aprimez=aprimeindexes+N_a*zind;
                entireRHS_ii=ReturnMatrix_ii_dc+beta*reshape(EV(aprimez(:)),[maxgap_V(ii)+1,1,N_z,N_e]);
                [~,maxindex]=max(entireRHS_ii,[],1);
                midpoints_jj(1,curraindex,:,:)=maxindex+loweredge-1;
            else
                loweredge=maxindex1(1,ii,:,:);
                midpoints_jj(1,curraindex,:,:)=repelem(loweredge,1,length(curraindex),1,1);
            end
        end
        midpoints_jj=max(min(midpoints_jj,n_a-1),2);
        aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
        ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,jj),e_gridvals_J(:,:,jj),ReturnFnParamsCell,2);
        aprimez=aprimeindexes+n2aprime*zind;
        entireRHS_L2=ReturnMatrix_L2+beta*reshape(EVinterp(aprimez(:)),[n2long,N_a,N_z,N_e]);
        [Vtempii,maxindexL2alt]=max(entireRHS_L2,[],1);
        V(:,:,:,jj)=shiftdim(Vtempii,1);
        Policyalt(1,:,:,:,jj)=shiftdim(squeeze(midpoints_jj),-1);
        Policyalt(2,:,:,:,jj)=shiftdim(maxindexL2alt,-1);
        isInfLoweralt    = (ReturnMatrix_L2(1,     :,:,:) == -Inf);
        isInfUpperalt    = (ReturnMatrix_L2(n2long,:,:,:) == -Inf);
        inLowerStrictalt = (maxindexL2alt >= 2)         & (maxindexL2alt <= n2short+1);
        inUpperStrictalt = (maxindexL2alt >= n2short+3) & (maxindexL2alt <= n2long-1);
        Policyalt(3,:,:,:,jj) = shiftdim(2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt),-1);
        %% Policy (beta0*beta) — QH choice
        entireRHS_ii=ReturnMatrix_ii+beta0beta*EV;
        [~,maxindex1]=max(entireRHS_ii,[],1);
        midpoints_jj(1,level1ii,:,:)=maxindex1;
        maxgap=max(max(maxindex1(1,2:end,:,:)-maxindex1(1,1:end-1,:,:),[],4),[],3);
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            if maxgap(ii)>0
                loweredge=min(maxindex1(1,ii,:,:),n_a-maxgap(ii));
                aprimeindexes=loweredge+(0:1:maxgap(ii))';
                ReturnMatrix_ii_dc=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,2);
                aprimez=aprimeindexes+N_a*zind;
                entireRHS_ii=ReturnMatrix_ii_dc+beta0beta*reshape(EV(aprimez(:)),[maxgap(ii)+1,1,N_z,N_e]);
                [~,maxindex]=max(entireRHS_ii,[],1);
                midpoints_jj(1,curraindex,:,:)=maxindex+loweredge-1;
            else
                loweredge=maxindex1(1,ii,:,:);
                midpoints_jj(1,curraindex,:,:)=repelem(loweredge,1,length(curraindex),1,1);
            end
        end
        midpoints_jj=max(min(midpoints_jj,n_a-1),2);
        aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
        ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,jj),e_gridvals_J(:,:,jj),ReturnFnParamsCell,2);
        aprimez=aprimeindexes+n2aprime*zind;
        entireRHS_L2=ReturnMatrix_L2+beta0beta*reshape(EVinterp(aprimez(:)),[n2long,N_a,N_z,N_e]);
        [Vtildeii,maxindexL2]=max(entireRHS_L2,[],1);
        Vtilde(:,:,:,jj)=shiftdim(Vtildeii,1);
        Policy(1,:,:,:,jj)=shiftdim(squeeze(midpoints_jj),-1);
        Policy(2,:,:,:,jj)=shiftdim(maxindexL2,-1);
        isInfLower    = (ReturnMatrix_L2(1,     :,:,:) == -Inf);
        isInfUpper    = (ReturnMatrix_L2(n2long,:,:,:) == -Inf);
        inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
        inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
        Policy(3,:,:,:,jj) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper),-1);

    elseif vfoptions.lowmemory==1
        EVinterp=interp1(a_grid,EV,aprime_grid);
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, special_n_e, a_grid, a_grid(level1ii), z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,1);

            %% Valt (beta)
            entireRHS_ii=ReturnMatrix_ii+beta*EV;
            [~,maxindex1]=max(entireRHS_ii,[],1);
            midpoints_jj(1,level1ii,:)=maxindex1;
            maxgap_V=max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3);
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap_V(ii)>0
                    loweredge=min(maxindex1(1,ii,:),n_a-maxgap_V(ii));
                    aprimeindexes=loweredge+(0:1:maxgap_V(ii))';
                    ReturnMatrix_ii_dc=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,2);
                    aprimez=aprimeindexes+N_a*zind;
                    entireRHS_ii=ReturnMatrix_ii_dc+beta*reshape(EV(aprimez(:)),[maxgap_V(ii)+1,1,N_z]);
                    [~,maxindex]=max(entireRHS_ii,[],1);
                    midpoints_jj(1,curraindex,:)=maxindex+loweredge-1;
                else
                    loweredge=maxindex1(1,ii,:);
                    midpoints_jj(1,curraindex,:)=repelem(loweredge,1,length(curraindex),1);
                end
            end
            midpoints_jj=max(min(midpoints_jj,n_a-1),2);
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
            ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,jj),e_val,ReturnFnParamsCell,2);
            aprimez=aprimeindexes+n2aprime*zind;
            entireRHS_L2=ReturnMatrix_L2+beta*reshape(EVinterp(aprimez(:)),[n2long,N_a,N_z]);
            [Vtempii,maxindexL2alt]=max(entireRHS_L2,[],1);
            V(:,:,e_c,jj)=shiftdim(Vtempii,1);
            Policyalt(1,:,:,e_c,jj)=shiftdim(squeeze(midpoints_jj),-1);
            Policyalt(2,:,:,e_c,jj)=shiftdim(maxindexL2alt,-1);
            isInfLoweralt    = (ReturnMatrix_L2(1,     :,:) == -Inf);
            isInfUpperalt    = (ReturnMatrix_L2(n2long,:,:) == -Inf);
            inLowerStrictalt = (maxindexL2alt >= 2)         & (maxindexL2alt <= n2short+1);
            inUpperStrictalt = (maxindexL2alt >= n2short+3) & (maxindexL2alt <= n2long-1);
            Policyalt(3,:,:,e_c,jj) = shiftdim(2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt),-1);
            %% Policy (beta0*beta) — QH choice
            entireRHS_ii=ReturnMatrix_ii+beta0beta*EV;
            [~,maxindex1]=max(entireRHS_ii,[],1);
            midpoints_jj(1,level1ii,:)=maxindex1;
            maxgap=max(maxindex1(1,2:end,:)-maxindex1(1,1:end-1,:),[],3);
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(1,ii,:),n_a-maxgap(ii));
                    aprimeindexes=loweredge+(0:1:maxgap(ii))';
                    ReturnMatrix_ii_dc=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,2);
                    aprimez=aprimeindexes+N_a*zind;
                    entireRHS_ii=ReturnMatrix_ii_dc+beta0beta*reshape(EV(aprimez(:)),[maxgap(ii)+1,1,N_z]);
                    [~,maxindex]=max(entireRHS_ii,[],1);
                    midpoints_jj(1,curraindex,:)=maxindex+loweredge-1;
                else
                    loweredge=maxindex1(1,ii,:);
                    midpoints_jj(1,curraindex,:)=repelem(loweredge,1,length(curraindex),1);
                end
            end
            midpoints_jj=max(min(midpoints_jj,n_a-1),2);
            aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
            ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_gridvals_J(:,:,jj),e_val,ReturnFnParamsCell,2);
            aprimez=aprimeindexes+n2aprime*zind;
            entireRHS_L2=ReturnMatrix_L2+beta0beta*reshape(EVinterp(aprimez(:)),[n2long,N_a,N_z]);
            [Vtildeii,maxindexL2]=max(entireRHS_L2,[],1);
            Vtilde(:,:,e_c,jj)=shiftdim(Vtildeii,1);
            Policy(1,:,:,e_c,jj)=shiftdim(squeeze(midpoints_jj),-1);
            Policy(2,:,:,e_c,jj)=shiftdim(maxindexL2,-1);
            isInfLower    = (ReturnMatrix_L2(1,     :,:) == -Inf);
            isInfUpper    = (ReturnMatrix_L2(n2long,:,:) == -Inf);
            inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
            inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
            Policy(3,:,:,e_c,jj) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper),-1);
        end
    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            z_val=z_gridvals_J(z_c,:,jj);
            EV_z=EV(:,:,z_c);
            EVinterp_z=interp1(a_grid,EV(:,:,z_c),aprime_grid(:)); % interpolate this shock only (lowmemory never holds every shock at once)
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, special_n_z, special_n_e, a_grid, a_grid(level1ii), z_val, e_val, ReturnFnParamsCell,1);

                %% Valt (beta)
                entireRHS_ii=ReturnMatrix_ii+beta*EV_z;
                [~,maxindex1]=max(entireRHS_ii,[],1);
                midpoints_jj(1,level1ii)=maxindex1;
                maxgap_V=maxindex1(1,2:end)-maxindex1(1,1:end-1);
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap_V(ii)>0
                        loweredge=min(maxindex1(1,ii),n_a-maxgap_V(ii));
                        aprimeindexes=loweredge+(0:1:maxgap_V(ii))';
                        ReturnMatrix_ii_dc=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, special_n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,2);
                        entireRHS_ii=ReturnMatrix_ii_dc+beta*EV_z(aprimeindexes(:));
                        [~,maxindex]=max(entireRHS_ii,[],1);
                        midpoints_jj(1,curraindex)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(1,ii);
                        midpoints_jj(1,curraindex)=repelem(loweredge,1,length(curraindex));
                    end
                end
                midpoints_jj=max(min(midpoints_jj,n_a-1),2);
                aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
                ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,special_n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_val,e_val,ReturnFnParamsCell,2);
                entireRHS_L2=ReturnMatrix_L2+beta*reshape(EVinterp_z(aprimeindexes(:)),[n2long,N_a]);
                [Vtempii,maxindexL2alt]=max(entireRHS_L2,[],1);
                V(:,z_c,e_c,jj)=shiftdim(Vtempii,1);
                Policyalt(1,:,z_c,e_c,jj)=shiftdim(squeeze(midpoints_jj),-1);
                Policyalt(2,:,z_c,e_c,jj)=shiftdim(maxindexL2alt,-1);
                isInfLoweralt    = (ReturnMatrix_L2(1,     :) == -Inf);
                isInfUpperalt    = (ReturnMatrix_L2(n2long,:) == -Inf);
                inLowerStrictalt = (maxindexL2alt >= 2)         & (maxindexL2alt <= n2short+1);
                inUpperStrictalt = (maxindexL2alt >= n2short+3) & (maxindexL2alt <= n2long-1);
                Policyalt(3,:,z_c,e_c,jj) = shiftdim(2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt),-1);
                %% Policy (beta0*beta) — QH choice
                entireRHS_ii=ReturnMatrix_ii+beta0beta*EV_z;
                [~,maxindex1]=max(entireRHS_ii,[],1);
                midpoints_jj(1,level1ii)=maxindex1;
                maxgap=maxindex1(1,2:end)-maxindex1(1,1:end-1);
                for ii=1:(vfoptions.level1n-1)
                    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(1,ii),n_a-maxgap(ii));
                        aprimeindexes=loweredge+(0:1:maxgap(ii))';
                        ReturnMatrix_ii_dc=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn, special_n_z, special_n_e, a_grid(aprimeindexes), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, e_val, ReturnFnParamsCell,2);
                        entireRHS_ii=ReturnMatrix_ii_dc+beta0beta*EV_z(aprimeindexes(:));
                        [~,maxindex]=max(entireRHS_ii,[],1);
                        midpoints_jj(1,curraindex)=maxindex+(loweredge-1);
                    else
                        loweredge=maxindex1(1,ii);
                        midpoints_jj(1,curraindex)=repelem(loweredge,1,length(curraindex));
                    end
                end
                midpoints_jj=max(min(midpoints_jj,n_a-1),2);
                aprimeindexes=(midpoints_jj+(midpoints_jj-1)*n2short)+(-n2short-1:1:1+n2short)';
                ReturnMatrix_L2=CreateReturnFnMatrix_Disc_DC1_nod_e(ReturnFn,special_n_z,special_n_e,aprime_grid(aprimeindexes),a_grid,z_val,e_val,ReturnFnParamsCell,2);
                entireRHS_L2=ReturnMatrix_L2+beta0beta*reshape(EVinterp_z(aprimeindexes(:)),[n2long,N_a]);
                [Vtildeii,maxindexL2]=max(entireRHS_L2,[],1);
                Vtilde(:,z_c,e_c,jj)=shiftdim(Vtildeii,1);
                Policy(1,:,z_c,e_c,jj)=shiftdim(squeeze(midpoints_jj),-1);
                Policy(2,:,z_c,e_c,jj)=shiftdim(maxindexL2,-1);
                isInfLower    = (ReturnMatrix_L2(1,     :) == -Inf);
                isInfUpper    = (ReturnMatrix_L2(n2long,:) == -Inf);
                inLowerStrict = (maxindexL2 >= 2)         & (maxindexL2 <= n2short+1);
                inUpperStrict = (maxindexL2 >= n2short+3) & (maxindexL2 <= n2long-1);
                Policy(3,:,z_c,e_c,jj) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper),-1);
            end
        end
    end
end

%% Currently Policy(1,:) is the midpoint, and Policy(2,:) the second layer
% (which ranges -n2short-1:1:1+n2short). It is much easier to use later if
% we switch Policy(1,:) to 'lower grid point' and then have Policy(2,:)
% counting 0:nshort+1 up from this.
adjust=(Policy(2,:,:,:,:)<1+n2short+1);
Policy(1,:,:,:,:)=Policy(1,:,:,:,:)-adjust;
Policy(2,:,:,:,:)=adjust.*Policy(2,:,:,:,:)+(1-adjust).*(Policy(2,:,:,:,:)-n2short-1);

adjustalt=(Policyalt(2,:,:,:,:)<1+n2short+1);
Policyalt(1,:,:,:,:)=Policyalt(1,:,:,:,:)-adjustalt;
Policyalt(2,:,:,:,:)=adjustalt.*Policyalt(2,:,:,:,:)+(1-adjustalt).*(Policyalt(2,:,:,:,:)-n2short-1);

end
