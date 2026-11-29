function [V,Policy]=ValueFnIter_FHorz_RiskyAssetSemiExo_DC2A_e_raw(n_d1,n_d2,n_d3,n_d4,n_a1,n_a2,n_a3,n_semiz,n_z,n_e,n_u,N_j, d1_grid, d2_grid, d3_grid, d4_grid, a1_grid, a2_grid, a3_grid, semiz_gridvals_J, z_gridvals_J, e_gridvals_J, u_grid, pi_semiz_J, pi_z_J, pi_e_J, pi_u, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions)
% Two standard endogenous assets version of ValueFnIter_FHorz_RiskyAssetSemiExo_DC1_e_raw.
% d1: ReturnFn but not aprimeFn
% d2: aprimeFn but not ReturnFn
% d3: both ReturnFn and aprimeFn
% d4: ReturnFn but not aprimeFn, and determines semiz transitions
% e is iid
%
% a1: standard endogenous state, this is the one divide-and-conquer is applied to
% a2: standard endogenous state, this one is folded (kept whole inside the return matrix)
% a3: the riskyasset, a3prime=aprimeFn(d2,d3,u)
%
% Policy output has the choices on the first dimension: (d1,d2,d3,d4,a1prime,a2prime).

n_bothz=[n_semiz,n_z];

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d3=prod(n_d3);
N_d4=prod(n_d4);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a3=prod(n_a3);
N_a=N_a1*N_a2*N_a3;
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);
N_e=prod(n_e);
N_u=prod(n_u);

N_a12=N_a1*N_a2; % the two standard assets, carried forward directly

N_d13=N_d1*N_d3;
N_d1d2d3=N_d1*N_d2*N_d3;

special_n_d4=ones(1,length(n_d4));
d4_gridvals=CreateGridvals(n_d4,d4_grid,1);

n_d23=[n_d2,n_d3];
N_d23=N_d2*N_d3;
d23_grid=[d2_grid; d3_grid];

V=zeros(N_a,N_bothz,N_e,N_j,'gpuArray');
Policy=zeros(6,N_a,N_bothz,N_e,N_j,'gpuArray'); % d1, d2, d3, d4, a1prime, a2prime

%%
u_grid=gpuArray(u_grid);
a3_grid=gpuArray(a3_grid);
a2_grid=gpuArray(a2_grid);
a1_grid=gpuArray(a1_grid);
d23_grid=gpuArray(d23_grid);
a2_gridvals=CreateGridvals(n_a2,a2_grid,1);
d13_gridvals=gpuArray(CreateGridvals([n_d1,n_d3],[d1_grid;d3_grid],1));
d1d3d4a1a2_gridvals=gpuArray(CreateGridvals([n_d1,n_d3,n_d4,n_a1,n_a2],[d1_grid;d3_grid;d4_grid;a1_grid;a2_grid],1));
a1a2a3_gridvals=gpuArray(CreateGridvals([n_a1,n_a2,n_a3],[a1_grid;a2_grid;a3_grid],1));

pi_u_col=pi_u(:);

if vfoptions.lowmemory>0
    special_n_e=ones(1,length(n_e));
end
if vfoptions.lowmemory>1
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
end

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

level1ii=round(linspace(1,n_a1,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

a2Bind=gpuArray(0:1:N_a2-1);
a3Bind=gpuArray(0:1:N_a3-1);
zBind=shiftdim(gpuArray(0:1:N_bothz-1),-1);
eBind=shiftdim(gpuArray(0:1:N_e-1),-2);
d3ind=repelem((1:1:N_d3)',N_d1,1); % [N_d13,1]
a2ind=gpuArray(0:1:N_a2-1)';
a3ind=gpuArray(0:1:N_a3-1)';
a2pcol=reshape(0:1:N_a2-1,[1,1,N_a2]); % [1,1,N_a2prime]

% Accumulators for the choice of d4 (max is taken across d4 at the end of each period)
V_ford4_jj=zeros(N_a,N_bothz,N_e,N_d4,'gpuArray');
d1_ford4_jj=zeros(N_a,N_bothz,N_e,N_d4,'gpuArray');
d2_ford4_jj=zeros(N_a,N_bothz,N_e,N_d4,'gpuArray');
d3_ford4_jj=zeros(N_a,N_bothz,N_e,N_d4,'gpuArray');
a1a2prime_ford4_jj=zeros(N_a,N_bothz,N_e,N_d4,'gpuArray');


%% j=N_j

ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0
        ReturnMatrix=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, [n_d1,n_d3,n_d4,n_a1,n_a2], [n_a1,n_a2,n_a3], n_bothz, n_e, d1d3d4a1a2_gridvals, a1a2a3_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell);
        [Vtemp,maxindex]=max(ReturnMatrix,[],1);
        V(:,:,:,N_j)=shiftdim(Vtemp,1);
        dindex=rem(maxindex-1,N_d1*N_d3*N_d4)+1;
        d1d3_ind=rem(dindex-1,N_d13)+1;
        Policy(1,:,:,:,N_j)=rem(d1d3_ind-1,N_d1)+1; % d1
        Policy(2,:,:,:,N_j)=1; % d2 is meaningless in the terminal period
        Policy(3,:,:,:,N_j)=ceil(d1d3_ind/N_d1); % d3
        Policy(4,:,:,:,N_j)=ceil(dindex/N_d13); % d4
        a1a2primepart=ceil(maxindex/(N_d1*N_d3*N_d4));
        Policy(5,:,:,:,N_j)=rem(a1a2primepart-1,N_a1)+1; % a1prime
        Policy(6,:,:,:,N_j)=floor((a1a2primepart-1)/N_a1)+1; % a2prime
    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            ReturnMatrix_e=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, [n_d1,n_d3,n_d4,n_a1,n_a2], [n_a1,n_a2,n_a3], n_bothz, special_n_e, d1d3d4a1a2_gridvals, a1a2a3_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell);
            [Vtemp,maxindex]=max(ReturnMatrix_e,[],1);
            V(:,:,e_c,N_j)=shiftdim(Vtemp,1);
            dindex=rem(maxindex-1,N_d1*N_d3*N_d4)+1;
            d1d3_ind=rem(dindex-1,N_d13)+1;
            Policy(1,:,:,e_c,N_j)=rem(d1d3_ind-1,N_d1)+1; % d1
            Policy(2,:,:,e_c,N_j)=1; % d2 is meaningless in the terminal period
            Policy(3,:,:,e_c,N_j)=ceil(d1d3_ind/N_d1); % d3
            Policy(4,:,:,e_c,N_j)=ceil(dindex/N_d13); % d4
            a1a2primepart=ceil(maxindex/(N_d1*N_d3*N_d4));
            Policy(5,:,:,e_c,N_j)=rem(a1a2primepart-1,N_a1)+1; % a1prime
            Policy(6,:,:,e_c,N_j)=floor((a1a2primepart-1)/N_a1)+1; % a2prime
        end
    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
            z_valblock=bothz_gridvals_J(semizblock,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_e=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, [n_d1,n_d3,n_d4,n_a1,n_a2], [n_a1,n_a2,n_a3], [n_semiz,ones(1,length(n_z))], special_n_e, d1d3d4a1a2_gridvals, a1a2a3_gridvals, z_valblock, e_val, ReturnFnParamsCell);
                [Vtemp,maxindex]=max(ReturnMatrix_e,[],1);
                V(:,semizblock,e_c,N_j)=shiftdim(Vtemp,1);
                dindex=rem(maxindex-1,N_d1*N_d3*N_d4)+1;
                d1d3_ind=rem(dindex-1,N_d13)+1;
                Policy(1,:,semizblock,e_c,N_j)=rem(d1d3_ind-1,N_d1)+1; % d1
                Policy(2,:,semizblock,e_c,N_j)=1; % d2 is meaningless in the terminal period
                Policy(3,:,semizblock,e_c,N_j)=ceil(d1d3_ind/N_d1); % d3
                Policy(4,:,semizblock,e_c,N_j)=ceil(dindex/N_d13); % d4
                a1a2primepart=ceil(maxindex/(N_d1*N_d3*N_d4));
                Policy(5,:,semizblock,e_c,N_j)=rem(a1a2primepart-1,N_a1)+1; % a1prime
                Policy(6,:,semizblock,e_c,N_j)=floor((a1a2primepart-1)/N_a1)+1; % a2prime
            end
        end
    elseif vfoptions.lowmemory==3
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);
            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                ReturnMatrix_ze=CreateReturnFnMatrix_Case2_Disc_e(ReturnFn, [n_d1,n_d3,n_d4,n_a1,n_a2], [n_a1,n_a2,n_a3], special_n_bothz, special_n_e, d1d3d4a1a2_gridvals, a1a2a3_gridvals, z_val, e_val, ReturnFnParamsCell);
                [Vtemp,maxindex]=max(ReturnMatrix_ze,[],1);
                V(:,z_c,e_c,N_j)=shiftdim(Vtemp,1);
                dindex=rem(maxindex-1,N_d1*N_d3*N_d4)+1;
                d1d3_ind=rem(dindex-1,N_d13)+1;
                Policy(1,:,z_c,e_c,N_j)=rem(d1d3_ind-1,N_d1)+1; % d1
                Policy(2,:,z_c,e_c,N_j)=1; % d2 is meaningless in the terminal period
                Policy(3,:,z_c,e_c,N_j)=ceil(d1d3_ind/N_d1); % d3
                Policy(4,:,z_c,e_c,N_j)=ceil(dindex/N_d13); % d4
                a1a2primepart=ceil(maxindex/(N_d1*N_d3*N_d4));
                Policy(5,:,z_c,e_c,N_j)=rem(a1a2primepart-1,N_a1)+1; % a1prime
                Policy(6,:,z_c,e_c,N_j)=floor((a1a2primepart-1)/N_a1)+1; % a2prime
            end
        end
    end
else
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);
    V_Jplus1=reshape(vfoptions.V_Jplus1,[N_a,N_bothz,N_e]);
    EVnext=sum(V_Jplus1.*shiftdim(pi_e_J(:,N_j+1),-2),3); % [N_a,N_bothz]
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,N_j);
    [a3primeIndex,a3primeProbs]=CreateRiskyAssetFnMatrix(aprimeFn, n_d23, n_a3, n_u, d23_grid, a3_grid, u_grid, aprimeFnParamsVec,2);

    if isstruct(pi_semiz_J)
        pi_semiz=gpuArray(reshape(full(pi_semiz_J.(['j',num2str(N_j)])),[N_semiz,N_semiz,N_d4]));
    else
        pi_semiz=pi_semiz_J(:,:,:,N_j);
    end

    aprimeIndex=repelem((1:1:N_a12)',N_d23,N_u)+N_a12*repmat(a3primeIndex-1,N_a12,1);
    aprimeplus1Index=repelem((1:1:N_a12)',N_d23,N_u)+N_a12*repmat(a3primeIndex,N_a12,1);

    if vfoptions.lowmemory==0
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,N_j), pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            EVinf=(EVnext==-Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a3primeProbs,N_a12,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a12,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a12,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a12,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u_col',2)+sum(EV2.*pi_u_col',2);
            EV=reshape(EV,[N_d23*N_a12,N_bothz]);

            EVres=reshape(EV,[N_d2,N_d3*N_a12,N_bothz]);
            [EV_onlyd3,d2index]=max(EVres,[],1);
            EV_onlyd3=reshape(EV_onlyd3,[N_d3*N_a12,N_bothz]);
            d2index_resh=reshape(d2index,[N_d3,N_a1,N_a2,N_bothz]);

            DiscountedEV=DiscountFactorParamsVec*reshape(EV_onlyd3,[N_d3,N_a1,N_a2,1,1,1,N_bothz]);

            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,n_bothz,n_e, d13_with_d4, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1);
            RM=reshape(ReturnMatrix_ii,[N_d1,N_d3,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3,N_bothz,N_e]);
            DEV=reshape(DiscountedEV,[1,N_d3,N_a1,N_a2,1,1,1,N_bothz,1]);
            entireRHS_ii=RM+DEV;
            entireRHS_ii=reshape(entireRHS_ii,[N_d13,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3,N_bothz,N_e]);

            [~,maxindex1]=max(entireRHS_ii,[],2);
            [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d13*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_bothz,N_e]),[],1);
            curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                     +N_a1*repmat(repelem(a2ind,vfoptions.level1n,1),N_a3,1) +N_a1*N_a2*repelem(a3ind,vfoptions.level1n*N_a2,1);
            V_ford4_jj(curraindex,:,:,d4_c)=shiftdim(Vtempii,1);
            pol_d13_a1a2=shiftdim(maxindex2,1);
            d1part     =rem(pol_d13_a1a2-1,N_d1)+1;
            d3part     =rem(floor((pol_d13_a1a2-1)/N_d1),N_d3)+1;
            a1primepart=rem(floor((pol_d13_a1a2-1)/N_d13),N_a1)+1;
            a2primepart=floor((pol_d13_a1a2-1)/(N_d13*N_a1))+1;
            [npts,nz,ne]=size(pol_d13_a1a2);
            zidx=repmat(gpuArray(reshape(1:nz,[1,nz,1])),npts,1,ne);
            lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
            d1_ford4_jj(curraindex,:,:,d4_c)=d1part;
            d3_ford4_jj(curraindex,:,:,d4_c)=d3part;
            a1a2prime_ford4_jj(curraindex,:,:,d4_c)=a1primepart+N_a1*(a2primepart-1);
            d2_ford4_jj(curraindex,:,:,d4_c)=d2index_resh(lin);

            maxgap=squeeze(max(max(max(max(max(max( maxindex1(:,1,:,2:end,:,:,:,:)-maxindex1(:,1,:,1:end-1,:,:,:,:), [],8),[],7),[],6),[],5),[],3),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                         +N_a1*repmat(repelem(a2ind,level1iidiff(ii),1),N_a3,1) +N_a1*N_a2*repelem(a3ind,level1iidiff(ii)*N_a2,1);
                a2Bind_flat=repmat(repelem(a2Bind,1,level1iidiff(ii)),1,N_a3);
                a3Bind_flat=repelem(a3Bind,1,level1iidiff(ii)*N_a2);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,:,ii,:,:,:,:),N_a1-maxgap(ii)); % [N_d3,1,N_a2prime,1,N_a2,N_a3,N_bothz,N_e]
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,n_bothz,n_e, d13_with_d4, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,3);
                    d3aprimez=d3ind+N_d3*(a1primeindexes-1)+N_d3*N_a1*a2pcol+N_d3*N_a1*N_a2*shiftdim(zBind,-4);
                    entireRHS_ii=reshape(ReturnMatrix_ii+DiscountedEV(d3aprimez),[N_d13*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_bothz,N_e]);
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford4_jj(curraindex,:,:,d4_c)=shiftdim(Vtempii,1);
                    dind       =rem(maxindex-1,N_d13)+1;
                    d1part     =rem(maxindex-1,N_d1)+1;
                    d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                    a1localind =rem(floor((maxindex-1)/N_d13),maxgap(ii)+1)+1;
                    a2primepart=floor((maxindex-1)/(N_d13*(maxgap(ii)+1)))+1;
                    allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat+N_d13*N_a2*N_a2*N_a3*zBind+N_d13*N_a2*N_a2*N_a3*N_bothz*eBind;
                    a1primepart=a1localind+loweredge(allind)-1;
                    d1part=shiftdim(d1part,1);
                    d3part=shiftdim(d3part,1);
                    a1primepart=shiftdim(a1primepart,1);
                    a2primepart=shiftdim(a2primepart,1);
                    [npts,nz,ne]=size(d3part);
                    zidx=repmat(gpuArray(reshape(1:nz,[1,nz,1])),npts,1,ne);
                    lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                    d1_ford4_jj(curraindex,:,:,d4_c)=d1part;
                    d3_ford4_jj(curraindex,:,:,d4_c)=d3part;
                    a1a2prime_ford4_jj(curraindex,:,:,d4_c)=a1primepart+N_a1*(a2primepart-1);
                    d2_ford4_jj(curraindex,:,:,d4_c)=d2index_resh(lin);
                else
                    loweredge=maxindex1(:,1,:,ii,:,:,:,:);
                    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,n_bothz,n_e, d13_with_d4, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,3);
                    d3aprimez=d3ind+N_d3*(loweredge-1)+N_d3*N_a1*a2pcol+N_d3*N_a1*N_a2*shiftdim(zBind,-4);
                    entireRHS_ii=reshape(ReturnMatrix_ii+DiscountedEV(d3aprimez),[N_d13*N_a2,level1iidiff(ii)*N_a2*N_a3,N_bothz,N_e]);
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford4_jj(curraindex,:,:,d4_c)=shiftdim(Vtempii,1);
                    dind       =rem(maxindex-1,N_d13)+1;
                    d1part     =rem(maxindex-1,N_d1)+1;
                    d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                    a2primepart=floor((maxindex-1)/N_d13)+1;
                    allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat+N_d13*N_a2*N_a2*N_a3*zBind+N_d13*N_a2*N_a2*N_a3*N_bothz*eBind;
                    a1primepart=loweredge(allind);
                    d1part=shiftdim(d1part,1);
                    d3part=shiftdim(d3part,1);
                    a1primepart=shiftdim(a1primepart,1);
                    a2primepart=shiftdim(a2primepart,1);
                    [npts,nz,ne]=size(d3part);
                    zidx=repmat(gpuArray(reshape(1:nz,[1,nz,1])),npts,1,ne);
                    lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                    d1_ford4_jj(curraindex,:,:,d4_c)=d1part;
                    d3_ford4_jj(curraindex,:,:,d4_c)=d3part;
                    a1a2prime_ford4_jj(curraindex,:,:,d4_c)=a1primepart+N_a1*(a2primepart-1);
                    d2_ford4_jj(curraindex,:,:,d4_c)=d2index_resh(lin);
                end
            end
        end
    elseif vfoptions.lowmemory==1
        % Loop over e inside d4
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,N_j), pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            EVinf=(EVnext==-Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a3primeProbs,N_a12,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a12,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a12,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a12,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u_col',2)+sum(EV2.*pi_u_col',2);
            EV=reshape(EV,[N_d23*N_a12,N_bothz]);

            EVres=reshape(EV,[N_d2,N_d3*N_a12,N_bothz]);
            [EV_onlyd3,d2index]=max(EVres,[],1);
            EV_onlyd3=reshape(EV_onlyd3,[N_d3*N_a12,N_bothz]);
            d2index_resh=reshape(d2index,[N_d3,N_a1,N_a2,N_bothz]);

            DiscountedEV=DiscountFactorParamsVec*reshape(EV_onlyd3,[N_d3,N_a1,N_a2,1,1,1,N_bothz]);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);
                ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,n_bothz,ones(1,length(n_e)), d13_with_d4, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,1);
                RM=reshape(ReturnMatrix_ii_e,[N_d1,N_d3,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3,N_bothz]);
                DEV=reshape(DiscountedEV,[1,N_d3,N_a1,N_a2,1,1,1,N_bothz]);
                entireRHS_ii_e=RM+DEV;
                entireRHS_ii_e=reshape(entireRHS_ii_e,[N_d13,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3,N_bothz]);

                [~,maxindex1]=max(entireRHS_ii_e,[],2);
                [Vtempii,maxindex2]=max(reshape(entireRHS_ii_e,[N_d13*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_bothz]),[],1);
                curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                         +N_a1*repmat(repelem(a2ind,vfoptions.level1n,1),N_a3,1) +N_a1*N_a2*repelem(a3ind,vfoptions.level1n*N_a2,1);
                V_ford4_jj(curraindex,:,e_c,d4_c)=shiftdim(Vtempii,1);
                pol_d13_a1a2=shiftdim(maxindex2,1);
                d1part     =rem(pol_d13_a1a2-1,N_d1)+1;
                d3part     =rem(floor((pol_d13_a1a2-1)/N_d1),N_d3)+1;
                a1primepart=rem(floor((pol_d13_a1a2-1)/N_d13),N_a1)+1;
                a2primepart=floor((pol_d13_a1a2-1)/(N_d13*N_a1))+1;
                zidx=repmat(gpuArray(1:N_bothz),size(pol_d13_a1a2,1),1);
                lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                d1_ford4_jj(curraindex,:,e_c,d4_c)=d1part;
                d3_ford4_jj(curraindex,:,e_c,d4_c)=d3part;
                a1a2prime_ford4_jj(curraindex,:,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                d2_ford4_jj(curraindex,:,e_c,d4_c)=d2index_resh(lin);

                maxgap=squeeze(max(max(max(max(max( maxindex1(:,1,:,2:end,:,:,:)-maxindex1(:,1,:,1:end-1,:,:,:), [],7),[],6),[],5),[],3),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                             +N_a1*repmat(repelem(a2ind,level1iidiff(ii),1),N_a3,1) +N_a1*N_a2*repelem(a3ind,level1iidiff(ii)*N_a2,1);
                    a2Bind_flat=repmat(repelem(a2Bind,1,level1iidiff(ii)),1,N_a3);
                    a3Bind_flat=repelem(a3Bind,1,level1iidiff(ii)*N_a2);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,:,ii,:,:,:),N_a1-maxgap(ii));
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,n_bothz,ones(1,length(n_e)), d13_with_d4, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,3);
                        d3aprimez=d3ind+N_d3*(a1primeindexes-1)+N_d3*N_a1*a2pcol+N_d3*N_a1*N_a2*shiftdim(zBind,-4);
                        entireRHS_ii_e=reshape(ReturnMatrix_ii+DiscountedEV(d3aprimez),[N_d13*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_bothz]);
                        [Vtempii,maxindex]=max(entireRHS_ii_e,[],1);
                        V_ford4_jj(curraindex,:,e_c,d4_c)=shiftdim(Vtempii,1);
                        dind       =rem(maxindex-1,N_d13)+1;
                        d1part     =rem(maxindex-1,N_d1)+1;
                        d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                        a1localind =rem(floor((maxindex-1)/N_d13),maxgap(ii)+1)+1;
                        a2primepart=floor((maxindex-1)/(N_d13*(maxgap(ii)+1)))+1;
                        allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat+N_d13*N_a2*N_a2*N_a3*zBind;
                        a1primepart=a1localind+loweredge(allind)-1;
                        d1part=shiftdim(d1part,1);
                        d3part=shiftdim(d3part,1);
                        a1primepart=shiftdim(a1primepart,1);
                        a2primepart=shiftdim(a2primepart,1);
                        zidx=repmat(gpuArray(1:N_bothz),size(d3part,1),1);
                        lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                        d1_ford4_jj(curraindex,:,e_c,d4_c)=d1part;
                        d3_ford4_jj(curraindex,:,e_c,d4_c)=d3part;
                        a1a2prime_ford4_jj(curraindex,:,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                        d2_ford4_jj(curraindex,:,e_c,d4_c)=d2index_resh(lin);
                    else
                        loweredge=maxindex1(:,1,:,ii,:,:,:);
                        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,n_bothz,ones(1,length(n_e)), d13_with_d4, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,3);
                        d3aprimez=d3ind+N_d3*(loweredge-1)+N_d3*N_a1*a2pcol+N_d3*N_a1*N_a2*shiftdim(zBind,-4);
                        entireRHS_ii_e=reshape(ReturnMatrix_ii+DiscountedEV(d3aprimez),[N_d13*N_a2,level1iidiff(ii)*N_a2*N_a3,N_bothz]);
                        [Vtempii,maxindex]=max(entireRHS_ii_e,[],1);
                        V_ford4_jj(curraindex,:,e_c,d4_c)=shiftdim(Vtempii,1);
                        dind       =rem(maxindex-1,N_d13)+1;
                        d1part     =rem(maxindex-1,N_d1)+1;
                        d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                        a2primepart=floor((maxindex-1)/N_d13)+1;
                        allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat+N_d13*N_a2*N_a2*N_a3*zBind;
                        a1primepart=loweredge(allind);
                        d1part=shiftdim(d1part,1);
                        d3part=shiftdim(d3part,1);
                        a1primepart=shiftdim(a1primepart,1);
                        a2primepart=shiftdim(a2primepart,1);
                        zidx=repmat(gpuArray(1:N_bothz),size(d3part,1),1);
                        lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                        d1_ford4_jj(curraindex,:,e_c,d4_c)=d1part;
                        d3_ford4_jj(curraindex,:,e_c,d4_c)=d3part;
                        a1a2prime_ford4_jj(curraindex,:,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                        d2_ford4_jj(curraindex,:,e_c,d4_c)=d2index_resh(lin);
                    end
                end
            end
        end
    elseif vfoptions.lowmemory==2
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,N_j), pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            EVinf=(EVnext==-Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a3primeProbs,N_a12,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a12,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a12,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a12,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u_col',2)+sum(EV2.*pi_u_col',2);
            EV=reshape(EV,[N_d23*N_a12,N_bothz]);

            EVres=reshape(EV,[N_d2,N_d3*N_a12,N_bothz]);
            [EV_onlyd3,d2index]=max(EVres,[],1);
            EV_onlyd3=reshape(EV_onlyd3,[N_d3*N_a12,N_bothz]);
            d2index_resh=reshape(d2index,[N_d3,N_a1,N_a2,N_bothz]);

            DiscountedEV=DiscountFactorParamsVec*reshape(EV_onlyd3,[N_d3,N_a1,N_a2,1,1,1,N_bothz]);

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,N_j);
                zBindblock=shiftdim(gpuArray(0:1:N_semiz-1),-1);
                DiscountedEVblock=DiscountedEV(:,:,:,:,:,:,semizblock);
                d2index_reshblock=d2index_resh(:,:,:,semizblock);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,[n_semiz,ones(1,length(n_z))],ones(1,length(n_e)), d13_with_d4, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell,1);
                    RM=reshape(ReturnMatrix_ii_e,[N_d1,N_d3,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3,N_semiz]);
                    DEV=reshape(DiscountedEVblock,[1,N_d3,N_a1,N_a2,1,1,1,N_semiz]);
                    entireRHS_ii_e=RM+DEV;
                    entireRHS_ii_e=reshape(entireRHS_ii_e,[N_d13,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3,N_semiz]);

                    [~,maxindex1]=max(entireRHS_ii_e,[],2);
                    [Vtempii,maxindex2]=max(reshape(entireRHS_ii_e,[N_d13*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_semiz]),[],1);
                    curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                             +N_a1*repmat(repelem(a2ind,vfoptions.level1n,1),N_a3,1) +N_a1*N_a2*repelem(a3ind,vfoptions.level1n*N_a2,1);
                    V_ford4_jj(curraindex,semizblock,e_c,d4_c)=shiftdim(Vtempii,1);
                    pol_d13_a1a2=shiftdim(maxindex2,1);
                    d1part     =rem(pol_d13_a1a2-1,N_d1)+1;
                    d3part     =rem(floor((pol_d13_a1a2-1)/N_d1),N_d3)+1;
                    a1primepart=rem(floor((pol_d13_a1a2-1)/N_d13),N_a1)+1;
                    a2primepart=floor((pol_d13_a1a2-1)/(N_d13*N_a1))+1;
                    zidx=repmat(gpuArray(1:N_semiz),size(pol_d13_a1a2,1),1);
                    lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                    d1_ford4_jj(curraindex,semizblock,e_c,d4_c)=d1part;
                    d3_ford4_jj(curraindex,semizblock,e_c,d4_c)=d3part;
                    a1a2prime_ford4_jj(curraindex,semizblock,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                    d2_ford4_jj(curraindex,semizblock,e_c,d4_c)=d2index_reshblock(lin);

                    maxgap=squeeze(max(max(max(max(max( maxindex1(:,1,:,2:end,:,:,:)-maxindex1(:,1,:,1:end-1,:,:,:), [],7),[],6),[],5),[],3),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                                 +N_a1*repmat(repelem(a2ind,level1iidiff(ii),1),N_a3,1) +N_a1*N_a2*repelem(a3ind,level1iidiff(ii)*N_a2,1);
                        a2Bind_flat=repmat(repelem(a2Bind,1,level1iidiff(ii)),1,N_a3);
                        a3Bind_flat=repelem(a3Bind,1,level1iidiff(ii)*N_a2);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(:,1,:,ii,:,:,:),N_a1-maxgap(ii));
                            a1primeindexes=loweredge+(0:1:maxgap(ii));
                            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,[n_semiz,ones(1,length(n_z))],ones(1,length(n_e)), d13_with_d4, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell,3);
                            d3aprimez=d3ind+N_d3*(a1primeindexes-1)+N_d3*N_a1*a2pcol+N_d3*N_a1*N_a2*shiftdim(zBindblock,-4);
                            entireRHS_ii_e=reshape(ReturnMatrix_ii+DiscountedEVblock(d3aprimez),[N_d13*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_semiz]);
                            [Vtempii,maxindex]=max(entireRHS_ii_e,[],1);
                            V_ford4_jj(curraindex,semizblock,e_c,d4_c)=shiftdim(Vtempii,1);
                            dind       =rem(maxindex-1,N_d13)+1;
                            d1part     =rem(maxindex-1,N_d1)+1;
                            d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                            a1localind =rem(floor((maxindex-1)/N_d13),maxgap(ii)+1)+1;
                            a2primepart=floor((maxindex-1)/(N_d13*(maxgap(ii)+1)))+1;
                            allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat+N_d13*N_a2*N_a2*N_a3*zBindblock;
                            a1primepart=a1localind+loweredge(allind)-1;
                            d1part=shiftdim(d1part,1);
                            d3part=shiftdim(d3part,1);
                            a1primepart=shiftdim(a1primepart,1);
                            a2primepart=shiftdim(a2primepart,1);
                            zidx=repmat(gpuArray(1:N_semiz),size(d3part,1),1);
                            lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                            d1_ford4_jj(curraindex,semizblock,e_c,d4_c)=d1part;
                            d3_ford4_jj(curraindex,semizblock,e_c,d4_c)=d3part;
                            a1a2prime_ford4_jj(curraindex,semizblock,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                            d2_ford4_jj(curraindex,semizblock,e_c,d4_c)=d2index_reshblock(lin);
                        else
                            loweredge=maxindex1(:,1,:,ii,:,:,:);
                            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,[n_semiz,ones(1,length(n_z))],ones(1,length(n_e)), d13_with_d4, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell,3);
                            d3aprimez=d3ind+N_d3*(loweredge-1)+N_d3*N_a1*a2pcol+N_d3*N_a1*N_a2*shiftdim(zBindblock,-4);
                            entireRHS_ii_e=reshape(ReturnMatrix_ii+DiscountedEVblock(d3aprimez),[N_d13*N_a2,level1iidiff(ii)*N_a2*N_a3,N_semiz]);
                            [Vtempii,maxindex]=max(entireRHS_ii_e,[],1);
                            V_ford4_jj(curraindex,semizblock,e_c,d4_c)=shiftdim(Vtempii,1);
                            dind       =rem(maxindex-1,N_d13)+1;
                            d1part     =rem(maxindex-1,N_d1)+1;
                            d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                            a2primepart=floor((maxindex-1)/N_d13)+1;
                            allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat+N_d13*N_a2*N_a2*N_a3*zBindblock;
                            a1primepart=loweredge(allind);
                            d1part=shiftdim(d1part,1);
                            d3part=shiftdim(d3part,1);
                            a1primepart=shiftdim(a1primepart,1);
                            a2primepart=shiftdim(a2primepart,1);
                            zidx=repmat(gpuArray(1:N_semiz),size(d3part,1),1);
                            lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                            d1_ford4_jj(curraindex,semizblock,e_c,d4_c)=d1part;
                            d3_ford4_jj(curraindex,semizblock,e_c,d4_c)=d3part;
                            a1a2prime_ford4_jj(curraindex,semizblock,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                            d2_ford4_jj(curraindex,semizblock,e_c,d4_c)=d2index_reshblock(lin);
                        end
                    end
                end
            end
        end
    elseif vfoptions.lowmemory==3
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,N_j), pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);

                EV_z=EVnext.*pi_bothz(z_c,:);
                EV_z(isnan(EV_z))=0;
                EV_z=sum(EV_z,2);
                EV_z=reshape(EV_z,[N_a,1]);

                skipinterp=logical(EV_z(aprimeIndex(:))==EV_z(aprimeplus1Index(:)));
                aprimeProbs=repmat(a3primeProbs,N_a12,1);
                aprimeProbs(skipinterp)=0;
                aprimeProbs=reshape(aprimeProbs,[N_d23*N_a12,N_u]);

                EV1=reshape(EV_z(aprimeIndex(:)),[N_d23*N_a12,N_u]).*aprimeProbs;
                EV2=reshape(EV_z(aprimeplus1Index(:)),[N_d23*N_a12,N_u]).*(1-aprimeProbs);
                EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
                EV2(isnan(EV2))=0;
                EV_z=sum(EV1.*pi_u_col',2)+sum(EV2.*pi_u_col',2);

                EVres=reshape(EV_z,[N_d2,N_d3*N_a12]);
                [EV_onlyd3,d2index]=max(EVres,[],1);
                EV_onlyd3=reshape(EV_onlyd3,[N_d3*N_a12,1]);
                d2index_z=reshape(d2index,[N_d3,N_a1,N_a2]);

                DiscountedEV_z=DiscountFactorParamsVec*reshape(EV_onlyd3,[N_d3,N_a1,N_a2,1,1,1]);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);
                    ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,special_n_bothz,ones(1,length(n_e)), d13_with_d4, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell,1);
                    RM=reshape(ReturnMatrix_ii_ze,[N_d1,N_d3,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3]);
                    DEV=reshape(DiscountedEV_z,[1,N_d3,N_a1,N_a2,1,1,1]);
                    entireRHS_ii_ze=RM+DEV;
                    entireRHS_ii_ze=reshape(entireRHS_ii_ze,[N_d13,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3]);

                    [~,maxindex1]=max(entireRHS_ii_ze,[],2);
                    [Vtempii,maxindex2]=max(reshape(entireRHS_ii_ze,[N_d13*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3]),[],1);
                    curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                             +N_a1*repmat(repelem(a2ind,vfoptions.level1n,1),N_a3,1) +N_a1*N_a2*repelem(a3ind,vfoptions.level1n*N_a2,1);
                    V_ford4_jj(curraindex,z_c,e_c,d4_c)=shiftdim(Vtempii,1);
                    pol_d13_a1a2=shiftdim(maxindex2,1);
                    d1part     =rem(pol_d13_a1a2-1,N_d1)+1;
                    d3part     =rem(floor((pol_d13_a1a2-1)/N_d1),N_d3)+1;
                    a1primepart=rem(floor((pol_d13_a1a2-1)/N_d13),N_a1)+1;
                    a2primepart=floor((pol_d13_a1a2-1)/(N_d13*N_a1))+1;
                    lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1);
                    d1_ford4_jj(curraindex,z_c,e_c,d4_c)=d1part;
                    d3_ford4_jj(curraindex,z_c,e_c,d4_c)=d3part;
                    a1a2prime_ford4_jj(curraindex,z_c,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                    d2_ford4_jj(curraindex,z_c,e_c,d4_c)=d2index_z(lin);

                    maxgap=squeeze(max(max(max(max( maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:), [],6),[],5),[],3),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                                 +N_a1*repmat(repelem(a2ind,level1iidiff(ii),1),N_a3,1) +N_a1*N_a2*repelem(a3ind,level1iidiff(ii)*N_a2,1);
                        a2Bind_flat=repmat(repelem(a2Bind,1,level1iidiff(ii)),1,N_a3);
                        a3Bind_flat=repelem(a3Bind,1,level1iidiff(ii)*N_a2);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii));
                            a1primeindexes=loweredge+(0:1:maxgap(ii));
                            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,special_n_bothz,ones(1,length(n_e)), d13_with_d4, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell,3);
                            d3aprime=d3ind+N_d3*(a1primeindexes-1)+N_d3*N_a1*a2pcol;
                            entireRHS_ii_ze=reshape(ReturnMatrix_ii+DiscountedEV_z(d3aprime),[N_d13*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3]);
                            [Vtempii,maxindex]=max(entireRHS_ii_ze,[],1);
                            V_ford4_jj(curraindex,z_c,e_c,d4_c)=shiftdim(Vtempii,1);
                            dind       =rem(maxindex-1,N_d13)+1;
                            d1part     =rem(maxindex-1,N_d1)+1;
                            d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                            a1localind =rem(floor((maxindex-1)/N_d13),maxgap(ii)+1)+1;
                            a2primepart=floor((maxindex-1)/(N_d13*(maxgap(ii)+1)))+1;
                            allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat;
                            a1primepart=a1localind+loweredge(allind)-1;
                            d1part=shiftdim(d1part,1);
                            d3part=shiftdim(d3part,1);
                            a1primepart=shiftdim(a1primepart,1);
                            a2primepart=shiftdim(a2primepart,1);
                            lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1);
                            d1_ford4_jj(curraindex,z_c,e_c,d4_c)=d1part;
                            d3_ford4_jj(curraindex,z_c,e_c,d4_c)=d3part;
                            a1a2prime_ford4_jj(curraindex,z_c,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                            d2_ford4_jj(curraindex,z_c,e_c,d4_c)=d2index_z(lin);
                        else
                            loweredge=maxindex1(:,1,:,ii,:,:);
                            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,special_n_bothz,ones(1,length(n_e)), d13_with_d4, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell,3);
                            d3aprime=d3ind+N_d3*(loweredge-1)+N_d3*N_a1*a2pcol;
                            entireRHS_ii_ze=reshape(ReturnMatrix_ii+DiscountedEV_z(d3aprime),[N_d13*N_a2,level1iidiff(ii)*N_a2*N_a3]);
                            [Vtempii,maxindex]=max(entireRHS_ii_ze,[],1);
                            V_ford4_jj(curraindex,z_c,e_c,d4_c)=shiftdim(Vtempii,1);
                            dind       =rem(maxindex-1,N_d13)+1;
                            d1part     =rem(maxindex-1,N_d1)+1;
                            d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                            a2primepart=floor((maxindex-1)/N_d13)+1;
                            allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat;
                            a1primepart=loweredge(allind);
                            d1part=shiftdim(d1part,1);
                            d3part=shiftdim(d3part,1);
                            a1primepart=shiftdim(a1primepart,1);
                            a2primepart=shiftdim(a2primepart,1);
                            lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1);
                            d1_ford4_jj(curraindex,z_c,e_c,d4_c)=d1part;
                            d3_ford4_jj(curraindex,z_c,e_c,d4_c)=d3part;
                            a1a2prime_ford4_jj(curraindex,z_c,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                            d2_ford4_jj(curraindex,z_c,e_c,d4_c)=d2index_z(lin);
                        end
                    end
                end
            end
        end
    end

    % Cross-d4 max (max over dim 4 since shape is [N_a,N_bothz,N_e,N_d4])
    [Vbest,d4winner]=max(V_ford4_jj,[],4);
    V(:,:,:,N_j)=Vbest;
    N=N_a*N_bothz*N_e;
    linidx_d4=(1:1:N)'+N*(reshape(d4winner,[N,1])-1);
    Policy(1,:,:,:,N_j)=reshape(d1_ford4_jj(linidx_d4),[1,N_a,N_bothz,N_e]);
    Policy(2,:,:,:,N_j)=reshape(d2_ford4_jj(linidx_d4),[1,N_a,N_bothz,N_e]);
    Policy(3,:,:,:,N_j)=reshape(d3_ford4_jj(linidx_d4),[1,N_a,N_bothz,N_e]);
    Policy(4,:,:,:,N_j)=reshape(d4winner,[1,N_a,N_bothz,N_e]);
    a1a2primepart=reshape(a1a2prime_ford4_jj(linidx_d4),[1,N_a,N_bothz,N_e]);
    Policy(5,:,:,:,N_j)=rem(a1a2primepart-1,N_a1)+1; % a1prime
    Policy(6,:,:,:,N_j)=floor((a1a2primepart-1)/N_a1)+1; % a2prime
end


%% Iterate backwards
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;
    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [a3primeIndex,a3primeProbs]=CreateRiskyAssetFnMatrix(aprimeFn, n_d23, n_a3, n_u, d23_grid, a3_grid, u_grid, aprimeFnParamsVec,2);

    EVnext=sum(V(:,:,:,jj+1).*shiftdim(pi_e_J(:,jj+1),-2),3); % [N_a,N_bothz]

    if isstruct(pi_semiz_J)
        pi_semiz=gpuArray(reshape(full(pi_semiz_J.(['j',num2str(jj)])),[N_semiz,N_semiz,N_d4]));
    else
        pi_semiz=pi_semiz_J(:,:,:,jj);
    end

    aprimeIndex=repelem((1:1:N_a12)',N_d23,N_u)+N_a12*repmat(a3primeIndex-1,N_a12,1);
    aprimeplus1Index=repelem((1:1:N_a12)',N_d23,N_u)+N_a12*repmat(a3primeIndex,N_a12,1);

    if vfoptions.lowmemory==0
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            EVinf=(EVnext==-Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a3primeProbs,N_a12,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a12,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a12,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a12,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u_col',2)+sum(EV2.*pi_u_col',2);
            EV=reshape(EV,[N_d23*N_a12,N_bothz]);

            EVres=reshape(EV,[N_d2,N_d3*N_a12,N_bothz]);
            [EV_onlyd3,d2index]=max(EVres,[],1);
            EV_onlyd3=reshape(EV_onlyd3,[N_d3*N_a12,N_bothz]);
            d2index_resh=reshape(d2index,[N_d3,N_a1,N_a2,N_bothz]);

            DiscountedEV=DiscountFactorParamsVec*reshape(EV_onlyd3,[N_d3,N_a1,N_a2,1,1,1,N_bothz]);

            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,n_bothz,n_e, d13_with_d4, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,1);
            RM=reshape(ReturnMatrix_ii,[N_d1,N_d3,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3,N_bothz,N_e]);
            DEV=reshape(DiscountedEV,[1,N_d3,N_a1,N_a2,1,1,1,N_bothz,1]);
            entireRHS_ii=RM+DEV;
            entireRHS_ii=reshape(entireRHS_ii,[N_d13,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3,N_bothz,N_e]);

            [~,maxindex1]=max(entireRHS_ii,[],2);
            [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d13*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_bothz,N_e]),[],1);
            curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                     +N_a1*repmat(repelem(a2ind,vfoptions.level1n,1),N_a3,1) +N_a1*N_a2*repelem(a3ind,vfoptions.level1n*N_a2,1);
            V_ford4_jj(curraindex,:,:,d4_c)=shiftdim(Vtempii,1);
            pol_d13_a1a2=shiftdim(maxindex2,1);
            d1part     =rem(pol_d13_a1a2-1,N_d1)+1;
            d3part     =rem(floor((pol_d13_a1a2-1)/N_d1),N_d3)+1;
            a1primepart=rem(floor((pol_d13_a1a2-1)/N_d13),N_a1)+1;
            a2primepart=floor((pol_d13_a1a2-1)/(N_d13*N_a1))+1;
            [npts,nz,ne]=size(pol_d13_a1a2);
            zidx=repmat(gpuArray(reshape(1:nz,[1,nz,1])),npts,1,ne);
            lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
            d1_ford4_jj(curraindex,:,:,d4_c)=d1part;
            d3_ford4_jj(curraindex,:,:,d4_c)=d3part;
            a1a2prime_ford4_jj(curraindex,:,:,d4_c)=a1primepart+N_a1*(a2primepart-1);
            d2_ford4_jj(curraindex,:,:,d4_c)=d2index_resh(lin);

            maxgap=squeeze(max(max(max(max(max(max( maxindex1(:,1,:,2:end,:,:,:,:)-maxindex1(:,1,:,1:end-1,:,:,:,:), [],8),[],7),[],6),[],5),[],3),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                         +N_a1*repmat(repelem(a2ind,level1iidiff(ii),1),N_a3,1) +N_a1*N_a2*repelem(a3ind,level1iidiff(ii)*N_a2,1);
                a2Bind_flat=repmat(repelem(a2Bind,1,level1iidiff(ii)),1,N_a3);
                a3Bind_flat=repelem(a3Bind,1,level1iidiff(ii)*N_a2);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,:,ii,:,:,:,:),N_a1-maxgap(ii));
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,n_bothz,n_e, d13_with_d4, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3);
                    d3aprimez=d3ind+N_d3*(a1primeindexes-1)+N_d3*N_a1*a2pcol+N_d3*N_a1*N_a2*shiftdim(zBind,-4);
                    entireRHS_ii=reshape(ReturnMatrix_ii+DiscountedEV(d3aprimez),[N_d13*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_bothz,N_e]);
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford4_jj(curraindex,:,:,d4_c)=shiftdim(Vtempii,1);
                    dind       =rem(maxindex-1,N_d13)+1;
                    d1part     =rem(maxindex-1,N_d1)+1;
                    d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                    a1localind =rem(floor((maxindex-1)/N_d13),maxgap(ii)+1)+1;
                    a2primepart=floor((maxindex-1)/(N_d13*(maxgap(ii)+1)))+1;
                    allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat+N_d13*N_a2*N_a2*N_a3*zBind+N_d13*N_a2*N_a2*N_a3*N_bothz*eBind;
                    a1primepart=a1localind+loweredge(allind)-1;
                    d1part=shiftdim(d1part,1);
                    d3part=shiftdim(d3part,1);
                    a1primepart=shiftdim(a1primepart,1);
                    a2primepart=shiftdim(a2primepart,1);
                    [npts,nz,ne]=size(d3part);
                    zidx=repmat(gpuArray(reshape(1:nz,[1,nz,1])),npts,1,ne);
                    lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                    d1_ford4_jj(curraindex,:,:,d4_c)=d1part;
                    d3_ford4_jj(curraindex,:,:,d4_c)=d3part;
                    a1a2prime_ford4_jj(curraindex,:,:,d4_c)=a1primepart+N_a1*(a2primepart-1);
                    d2_ford4_jj(curraindex,:,:,d4_c)=d2index_resh(lin);
                else
                    loweredge=maxindex1(:,1,:,ii,:,:,:,:);
                    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,n_bothz,n_e, d13_with_d4, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3);
                    d3aprimez=d3ind+N_d3*(loweredge-1)+N_d3*N_a1*a2pcol+N_d3*N_a1*N_a2*shiftdim(zBind,-4);
                    entireRHS_ii=reshape(ReturnMatrix_ii+DiscountedEV(d3aprimez),[N_d13*N_a2,level1iidiff(ii)*N_a2*N_a3,N_bothz,N_e]);
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford4_jj(curraindex,:,:,d4_c)=shiftdim(Vtempii,1);
                    dind       =rem(maxindex-1,N_d13)+1;
                    d1part     =rem(maxindex-1,N_d1)+1;
                    d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                    a2primepart=floor((maxindex-1)/N_d13)+1;
                    allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat+N_d13*N_a2*N_a2*N_a3*zBind+N_d13*N_a2*N_a2*N_a3*N_bothz*eBind;
                    a1primepart=loweredge(allind);
                    d1part=shiftdim(d1part,1);
                    d3part=shiftdim(d3part,1);
                    a1primepart=shiftdim(a1primepart,1);
                    a2primepart=shiftdim(a2primepart,1);
                    [npts,nz,ne]=size(d3part);
                    zidx=repmat(gpuArray(reshape(1:nz,[1,nz,1])),npts,1,ne);
                    lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                    d1_ford4_jj(curraindex,:,:,d4_c)=d1part;
                    d3_ford4_jj(curraindex,:,:,d4_c)=d3part;
                    a1a2prime_ford4_jj(curraindex,:,:,d4_c)=a1primepart+N_a1*(a2primepart-1);
                    d2_ford4_jj(curraindex,:,:,d4_c)=d2index_resh(lin);
                end
            end
        end
    elseif vfoptions.lowmemory==1
        % Loop over e inside d4
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            EVinf=(EVnext==-Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a3primeProbs,N_a12,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a12,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a12,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a12,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u_col',2)+sum(EV2.*pi_u_col',2);
            EV=reshape(EV,[N_d23*N_a12,N_bothz]);

            EVres=reshape(EV,[N_d2,N_d3*N_a12,N_bothz]);
            [EV_onlyd3,d2index]=max(EVres,[],1);
            EV_onlyd3=reshape(EV_onlyd3,[N_d3*N_a12,N_bothz]);
            d2index_resh=reshape(d2index,[N_d3,N_a1,N_a2,N_bothz]);

            DiscountedEV=DiscountFactorParamsVec*reshape(EV_onlyd3,[N_d3,N_a1,N_a2,1,1,1,N_bothz]);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,n_bothz,ones(1,length(n_e)), d13_with_d4, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,1);
                RM=reshape(ReturnMatrix_ii_e,[N_d1,N_d3,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3,N_bothz]);
                DEV=reshape(DiscountedEV,[1,N_d3,N_a1,N_a2,1,1,1,N_bothz]);
                entireRHS_ii_e=RM+DEV;
                entireRHS_ii_e=reshape(entireRHS_ii_e,[N_d13,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3,N_bothz]);

                [~,maxindex1]=max(entireRHS_ii_e,[],2);
                [Vtempii,maxindex2]=max(reshape(entireRHS_ii_e,[N_d13*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_bothz]),[],1);
                curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                         +N_a1*repmat(repelem(a2ind,vfoptions.level1n,1),N_a3,1) +N_a1*N_a2*repelem(a3ind,vfoptions.level1n*N_a2,1);
                V_ford4_jj(curraindex,:,e_c,d4_c)=shiftdim(Vtempii,1);
                pol_d13_a1a2=shiftdim(maxindex2,1);
                d1part     =rem(pol_d13_a1a2-1,N_d1)+1;
                d3part     =rem(floor((pol_d13_a1a2-1)/N_d1),N_d3)+1;
                a1primepart=rem(floor((pol_d13_a1a2-1)/N_d13),N_a1)+1;
                a2primepart=floor((pol_d13_a1a2-1)/(N_d13*N_a1))+1;
                zidx=repmat(gpuArray(1:N_bothz),size(pol_d13_a1a2,1),1);
                lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                d1_ford4_jj(curraindex,:,e_c,d4_c)=d1part;
                d3_ford4_jj(curraindex,:,e_c,d4_c)=d3part;
                a1a2prime_ford4_jj(curraindex,:,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                d2_ford4_jj(curraindex,:,e_c,d4_c)=d2index_resh(lin);

                maxgap=squeeze(max(max(max(max(max( maxindex1(:,1,:,2:end,:,:,:)-maxindex1(:,1,:,1:end-1,:,:,:), [],7),[],6),[],5),[],3),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                             +N_a1*repmat(repelem(a2ind,level1iidiff(ii),1),N_a3,1) +N_a1*N_a2*repelem(a3ind,level1iidiff(ii)*N_a2,1);
                    a2Bind_flat=repmat(repelem(a2Bind,1,level1iidiff(ii)),1,N_a3);
                    a3Bind_flat=repelem(a3Bind,1,level1iidiff(ii)*N_a2);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,:,ii,:,:,:),N_a1-maxgap(ii));
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,n_bothz,ones(1,length(n_e)), d13_with_d4, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,3);
                        d3aprimez=d3ind+N_d3*(a1primeindexes-1)+N_d3*N_a1*a2pcol+N_d3*N_a1*N_a2*shiftdim(zBind,-4);
                        entireRHS_ii_e=reshape(ReturnMatrix_ii+DiscountedEV(d3aprimez),[N_d13*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_bothz]);
                        [Vtempii,maxindex]=max(entireRHS_ii_e,[],1);
                        V_ford4_jj(curraindex,:,e_c,d4_c)=shiftdim(Vtempii,1);
                        dind       =rem(maxindex-1,N_d13)+1;
                        d1part     =rem(maxindex-1,N_d1)+1;
                        d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                        a1localind =rem(floor((maxindex-1)/N_d13),maxgap(ii)+1)+1;
                        a2primepart=floor((maxindex-1)/(N_d13*(maxgap(ii)+1)))+1;
                        allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat+N_d13*N_a2*N_a2*N_a3*zBind;
                        a1primepart=a1localind+loweredge(allind)-1;
                        d1part=shiftdim(d1part,1);
                        d3part=shiftdim(d3part,1);
                        a1primepart=shiftdim(a1primepart,1);
                        a2primepart=shiftdim(a2primepart,1);
                        zidx=repmat(gpuArray(1:N_bothz),size(d3part,1),1);
                        lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                        d1_ford4_jj(curraindex,:,e_c,d4_c)=d1part;
                        d3_ford4_jj(curraindex,:,e_c,d4_c)=d3part;
                        a1a2prime_ford4_jj(curraindex,:,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                        d2_ford4_jj(curraindex,:,e_c,d4_c)=d2index_resh(lin);
                    else
                        loweredge=maxindex1(:,1,:,ii,:,:,:);
                        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,n_bothz,ones(1,length(n_e)), d13_with_d4, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,3);
                        d3aprimez=d3ind+N_d3*(loweredge-1)+N_d3*N_a1*a2pcol+N_d3*N_a1*N_a2*shiftdim(zBind,-4);
                        entireRHS_ii_e=reshape(ReturnMatrix_ii+DiscountedEV(d3aprimez),[N_d13*N_a2,level1iidiff(ii)*N_a2*N_a3,N_bothz]);
                        [Vtempii,maxindex]=max(entireRHS_ii_e,[],1);
                        V_ford4_jj(curraindex,:,e_c,d4_c)=shiftdim(Vtempii,1);
                        dind       =rem(maxindex-1,N_d13)+1;
                        d1part     =rem(maxindex-1,N_d1)+1;
                        d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                        a2primepart=floor((maxindex-1)/N_d13)+1;
                        allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat+N_d13*N_a2*N_a2*N_a3*zBind;
                        a1primepart=loweredge(allind);
                        d1part=shiftdim(d1part,1);
                        d3part=shiftdim(d3part,1);
                        a1primepart=shiftdim(a1primepart,1);
                        a2primepart=shiftdim(a2primepart,1);
                        zidx=repmat(gpuArray(1:N_bothz),size(d3part,1),1);
                        lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                        d1_ford4_jj(curraindex,:,e_c,d4_c)=d1part;
                        d3_ford4_jj(curraindex,:,e_c,d4_c)=d3part;
                        a1a2prime_ford4_jj(curraindex,:,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                        d2_ford4_jj(curraindex,:,e_c,d4_c)=d2index_resh(lin);
                    end
                end
            end
        end
    elseif vfoptions.lowmemory==2
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            EVinf=(EVnext==-Inf);
            EV=EVnext;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);
            EV=reshape(EV,[N_a,N_bothz]);

            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a3primeProbs,N_a12,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a12,N_u,N_bothz]);

            EV1=reshape(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a12,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)),[N_d23*N_a12,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;
            EV=sum(EV1.*pi_u_col',2)+sum(EV2.*pi_u_col',2);
            EV=reshape(EV,[N_d23*N_a12,N_bothz]);

            EVres=reshape(EV,[N_d2,N_d3*N_a12,N_bothz]);
            [EV_onlyd3,d2index]=max(EVres,[],1);
            EV_onlyd3=reshape(EV_onlyd3,[N_d3*N_a12,N_bothz]);
            d2index_resh=reshape(d2index,[N_d3,N_a1,N_a2,N_bothz]);

            DiscountedEV=DiscountFactorParamsVec*reshape(EV_onlyd3,[N_d3,N_a1,N_a2,1,1,1,N_bothz]);

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,jj);
                zBindblock=shiftdim(gpuArray(0:1:N_semiz-1),-1);
                DiscountedEVblock=DiscountedEV(:,:,:,:,:,:,semizblock);
                d2index_reshblock=d2index_resh(:,:,:,semizblock);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);
                    ReturnMatrix_ii_e=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,[n_semiz,ones(1,length(n_z))],ones(1,length(n_e)), d13_with_d4, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell,1);
                    RM=reshape(ReturnMatrix_ii_e,[N_d1,N_d3,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3,N_semiz]);
                    DEV=reshape(DiscountedEVblock,[1,N_d3,N_a1,N_a2,1,1,1,N_semiz]);
                    entireRHS_ii_e=RM+DEV;
                    entireRHS_ii_e=reshape(entireRHS_ii_e,[N_d13,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3,N_semiz]);

                    [~,maxindex1]=max(entireRHS_ii_e,[],2);
                    [Vtempii,maxindex2]=max(reshape(entireRHS_ii_e,[N_d13*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3,N_semiz]),[],1);
                    curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                             +N_a1*repmat(repelem(a2ind,vfoptions.level1n,1),N_a3,1) +N_a1*N_a2*repelem(a3ind,vfoptions.level1n*N_a2,1);
                    V_ford4_jj(curraindex,semizblock,e_c,d4_c)=shiftdim(Vtempii,1);
                    pol_d13_a1a2=shiftdim(maxindex2,1);
                    d1part     =rem(pol_d13_a1a2-1,N_d1)+1;
                    d3part     =rem(floor((pol_d13_a1a2-1)/N_d1),N_d3)+1;
                    a1primepart=rem(floor((pol_d13_a1a2-1)/N_d13),N_a1)+1;
                    a2primepart=floor((pol_d13_a1a2-1)/(N_d13*N_a1))+1;
                    zidx=repmat(gpuArray(1:N_semiz),size(pol_d13_a1a2,1),1);
                    lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                    d1_ford4_jj(curraindex,semizblock,e_c,d4_c)=d1part;
                    d3_ford4_jj(curraindex,semizblock,e_c,d4_c)=d3part;
                    a1a2prime_ford4_jj(curraindex,semizblock,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                    d2_ford4_jj(curraindex,semizblock,e_c,d4_c)=d2index_reshblock(lin);

                    maxgap=squeeze(max(max(max(max(max( maxindex1(:,1,:,2:end,:,:,:)-maxindex1(:,1,:,1:end-1,:,:,:), [],7),[],6),[],5),[],3),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                                 +N_a1*repmat(repelem(a2ind,level1iidiff(ii),1),N_a3,1) +N_a1*N_a2*repelem(a3ind,level1iidiff(ii)*N_a2,1);
                        a2Bind_flat=repmat(repelem(a2Bind,1,level1iidiff(ii)),1,N_a3);
                        a3Bind_flat=repelem(a3Bind,1,level1iidiff(ii)*N_a2);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(:,1,:,ii,:,:,:),N_a1-maxgap(ii));
                            a1primeindexes=loweredge+(0:1:maxgap(ii));
                            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,[n_semiz,ones(1,length(n_z))],ones(1,length(n_e)), d13_with_d4, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell,3);
                            d3aprimez=d3ind+N_d3*(a1primeindexes-1)+N_d3*N_a1*a2pcol+N_d3*N_a1*N_a2*shiftdim(zBindblock,-4);
                            entireRHS_ii_e=reshape(ReturnMatrix_ii+DiscountedEVblock(d3aprimez),[N_d13*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3,N_semiz]);
                            [Vtempii,maxindex]=max(entireRHS_ii_e,[],1);
                            V_ford4_jj(curraindex,semizblock,e_c,d4_c)=shiftdim(Vtempii,1);
                            dind       =rem(maxindex-1,N_d13)+1;
                            d1part     =rem(maxindex-1,N_d1)+1;
                            d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                            a1localind =rem(floor((maxindex-1)/N_d13),maxgap(ii)+1)+1;
                            a2primepart=floor((maxindex-1)/(N_d13*(maxgap(ii)+1)))+1;
                            allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat+N_d13*N_a2*N_a2*N_a3*zBindblock;
                            a1primepart=a1localind+loweredge(allind)-1;
                            d1part=shiftdim(d1part,1);
                            d3part=shiftdim(d3part,1);
                            a1primepart=shiftdim(a1primepart,1);
                            a2primepart=shiftdim(a2primepart,1);
                            zidx=repmat(gpuArray(1:N_semiz),size(d3part,1),1);
                            lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                            d1_ford4_jj(curraindex,semizblock,e_c,d4_c)=d1part;
                            d3_ford4_jj(curraindex,semizblock,e_c,d4_c)=d3part;
                            a1a2prime_ford4_jj(curraindex,semizblock,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                            d2_ford4_jj(curraindex,semizblock,e_c,d4_c)=d2index_reshblock(lin);
                        else
                            loweredge=maxindex1(:,1,:,ii,:,:,:);
                            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,[n_semiz,ones(1,length(n_z))],ones(1,length(n_e)), d13_with_d4, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_valblock, e_val, ReturnFnParamsCell,3);
                            d3aprimez=d3ind+N_d3*(loweredge-1)+N_d3*N_a1*a2pcol+N_d3*N_a1*N_a2*shiftdim(zBindblock,-4);
                            entireRHS_ii_e=reshape(ReturnMatrix_ii+DiscountedEVblock(d3aprimez),[N_d13*N_a2,level1iidiff(ii)*N_a2*N_a3,N_semiz]);
                            [Vtempii,maxindex]=max(entireRHS_ii_e,[],1);
                            V_ford4_jj(curraindex,semizblock,e_c,d4_c)=shiftdim(Vtempii,1);
                            dind       =rem(maxindex-1,N_d13)+1;
                            d1part     =rem(maxindex-1,N_d1)+1;
                            d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                            a2primepart=floor((maxindex-1)/N_d13)+1;
                            allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat+N_d13*N_a2*N_a2*N_a3*zBindblock;
                            a1primepart=loweredge(allind);
                            d1part=shiftdim(d1part,1);
                            d3part=shiftdim(d3part,1);
                            a1primepart=shiftdim(a1primepart,1);
                            a2primepart=shiftdim(a2primepart,1);
                            zidx=repmat(gpuArray(1:N_semiz),size(d3part,1),1);
                            lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1)+N_d3*N_a1*N_a2*(zidx-1);
                            d1_ford4_jj(curraindex,semizblock,e_c,d4_c)=d1part;
                            d3_ford4_jj(curraindex,semizblock,e_c,d4_c)=d3part;
                            a1a2prime_ford4_jj(curraindex,semizblock,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                            d2_ford4_jj(curraindex,semizblock,e_c,d4_c)=d2index_reshblock(lin);
                        end
                    end
                end
            end
        end
    elseif vfoptions.lowmemory==3
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz(:,:,d4_c));
            d13_with_d4=[d13_gridvals,repmat(d4_gridvals(d4_c,:),N_d13,1)];

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,jj);

                EV_z=EVnext.*pi_bothz(z_c,:);
                EV_z(isnan(EV_z))=0;
                EV_z=sum(EV_z,2);
                EV_z=reshape(EV_z,[N_a,1]);

                skipinterp=logical(EV_z(aprimeIndex(:))==EV_z(aprimeplus1Index(:)));
                aprimeProbs=repmat(a3primeProbs,N_a12,1);
                aprimeProbs(skipinterp)=0;
                aprimeProbs=reshape(aprimeProbs,[N_d23*N_a12,N_u]);

                EV1=reshape(EV_z(aprimeIndex(:)),[N_d23*N_a12,N_u]).*aprimeProbs;
                EV2=reshape(EV_z(aprimeplus1Index(:)),[N_d23*N_a12,N_u]).*(1-aprimeProbs);
                EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
                EV2(isnan(EV2))=0;
                EV_z=sum(EV1.*pi_u_col',2)+sum(EV2.*pi_u_col',2);

                EVres=reshape(EV_z,[N_d2,N_d3*N_a12]);
                [EV_onlyd3,d2index]=max(EVres,[],1);
                EV_onlyd3=reshape(EV_onlyd3,[N_d3*N_a12,1]);
                d2index_z=reshape(d2index,[N_d3,N_a1,N_a2]);

                DiscountedEV_z=DiscountFactorParamsVec*reshape(EV_onlyd3,[N_d3,N_a1,N_a2,1,1,1]);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);
                    ReturnMatrix_ii_ze=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,special_n_bothz,ones(1,length(n_e)), d13_with_d4, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell,1);
                    RM=reshape(ReturnMatrix_ii_ze,[N_d1,N_d3,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3]);
                    DEV=reshape(DiscountedEV_z,[1,N_d3,N_a1,N_a2,1,1,1]);
                    entireRHS_ii_ze=RM+DEV;
                    entireRHS_ii_ze=reshape(entireRHS_ii_ze,[N_d13,N_a1,N_a2,vfoptions.level1n,N_a2,N_a3]);

                    [~,maxindex1]=max(entireRHS_ii_ze,[],2);
                    [Vtempii,maxindex2]=max(reshape(entireRHS_ii_ze,[N_d13*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3]),[],1);
                    curraindex=repmat(level1ii',N_a2*N_a3,1) ...
                             +N_a1*repmat(repelem(a2ind,vfoptions.level1n,1),N_a3,1) +N_a1*N_a2*repelem(a3ind,vfoptions.level1n*N_a2,1);
                    V_ford4_jj(curraindex,z_c,e_c,d4_c)=shiftdim(Vtempii,1);
                    pol_d13_a1a2=shiftdim(maxindex2,1);
                    d1part     =rem(pol_d13_a1a2-1,N_d1)+1;
                    d3part     =rem(floor((pol_d13_a1a2-1)/N_d1),N_d3)+1;
                    a1primepart=rem(floor((pol_d13_a1a2-1)/N_d13),N_a1)+1;
                    a2primepart=floor((pol_d13_a1a2-1)/(N_d13*N_a1))+1;
                    lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1);
                    d1_ford4_jj(curraindex,z_c,e_c,d4_c)=d1part;
                    d3_ford4_jj(curraindex,z_c,e_c,d4_c)=d3part;
                    a1a2prime_ford4_jj(curraindex,z_c,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                    d2_ford4_jj(curraindex,z_c,e_c,d4_c)=d2index_z(lin);

                    maxgap=squeeze(max(max(max(max( maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:), [],6),[],5),[],3),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) ...
                                 +N_a1*repmat(repelem(a2ind,level1iidiff(ii),1),N_a3,1) +N_a1*N_a2*repelem(a3ind,level1iidiff(ii)*N_a2,1);
                        a2Bind_flat=repmat(repelem(a2Bind,1,level1iidiff(ii)),1,N_a3);
                        a3Bind_flat=repelem(a3Bind,1,level1iidiff(ii)*N_a2);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii));
                            a1primeindexes=loweredge+(0:1:maxgap(ii));
                            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,special_n_bothz,ones(1,length(n_e)), d13_with_d4, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell,3);
                            d3aprime=d3ind+N_d3*(a1primeindexes-1)+N_d3*N_a1*a2pcol;
                            entireRHS_ii_ze=reshape(ReturnMatrix_ii+DiscountedEV_z(d3aprime),[N_d13*(maxgap(ii)+1)*N_a2,level1iidiff(ii)*N_a2*N_a3]);
                            [Vtempii,maxindex]=max(entireRHS_ii_ze,[],1);
                            V_ford4_jj(curraindex,z_c,e_c,d4_c)=shiftdim(Vtempii,1);
                            dind       =rem(maxindex-1,N_d13)+1;
                            d1part     =rem(maxindex-1,N_d1)+1;
                            d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                            a1localind =rem(floor((maxindex-1)/N_d13),maxgap(ii)+1)+1;
                            a2primepart=floor((maxindex-1)/(N_d13*(maxgap(ii)+1)))+1;
                            allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat;
                            a1primepart=a1localind+loweredge(allind)-1;
                            d1part=shiftdim(d1part,1);
                            d3part=shiftdim(d3part,1);
                            a1primepart=shiftdim(a1primepart,1);
                            a2primepart=shiftdim(a2primepart,1);
                            lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1);
                            d1_ford4_jj(curraindex,z_c,e_c,d4_c)=d1part;
                            d3_ford4_jj(curraindex,z_c,e_c,d4_c)=d3part;
                            a1a2prime_ford4_jj(curraindex,z_c,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                            d2_ford4_jj(curraindex,z_c,e_c,d4_c)=d2index_z(lin);
                        else
                            loweredge=maxindex1(:,1,:,ii,:,:);
                            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_e(ReturnFn, n_d1,[n_d3,special_n_d4],n_a2,n_a3,special_n_bothz,ones(1,length(n_e)), d13_with_d4, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, z_val, e_val, ReturnFnParamsCell,3);
                            d3aprime=d3ind+N_d3*(loweredge-1)+N_d3*N_a1*a2pcol;
                            entireRHS_ii_ze=reshape(ReturnMatrix_ii+DiscountedEV_z(d3aprime),[N_d13*N_a2,level1iidiff(ii)*N_a2*N_a3]);
                            [Vtempii,maxindex]=max(entireRHS_ii_ze,[],1);
                            V_ford4_jj(curraindex,z_c,e_c,d4_c)=shiftdim(Vtempii,1);
                            dind       =rem(maxindex-1,N_d13)+1;
                            d1part     =rem(maxindex-1,N_d1)+1;
                            d3part     =rem(floor((maxindex-1)/N_d1),N_d3)+1;
                            a2primepart=floor((maxindex-1)/N_d13)+1;
                            allind=dind+N_d13*(a2primepart-1)+N_d13*N_a2*a2Bind_flat+N_d13*N_a2*N_a2*a3Bind_flat;
                            a1primepart=loweredge(allind);
                            d1part=shiftdim(d1part,1);
                            d3part=shiftdim(d3part,1);
                            a1primepart=shiftdim(a1primepart,1);
                            a2primepart=shiftdim(a2primepart,1);
                            lin=d3part+N_d3*(a1primepart-1)+N_d3*N_a1*(a2primepart-1);
                            d1_ford4_jj(curraindex,z_c,e_c,d4_c)=d1part;
                            d3_ford4_jj(curraindex,z_c,e_c,d4_c)=d3part;
                            a1a2prime_ford4_jj(curraindex,z_c,e_c,d4_c)=a1primepart+N_a1*(a2primepart-1);
                            d2_ford4_jj(curraindex,z_c,e_c,d4_c)=d2index_z(lin);
                        end
                    end
                end
            end
        end
    end

    % Cross-d4 max (max over dim 4 since shape is [N_a,N_bothz,N_e,N_d4])
    [Vbest,d4winner]=max(V_ford4_jj,[],4);
    V(:,:,:,jj)=Vbest;
    N=N_a*N_bothz*N_e;
    linidx_d4=(1:1:N)'+N*(reshape(d4winner,[N,1])-1);
    Policy(1,:,:,:,jj)=reshape(d1_ford4_jj(linidx_d4),[1,N_a,N_bothz,N_e]);
    Policy(2,:,:,:,jj)=reshape(d2_ford4_jj(linidx_d4),[1,N_a,N_bothz,N_e]);
    Policy(3,:,:,:,jj)=reshape(d3_ford4_jj(linidx_d4),[1,N_a,N_bothz,N_e]);
    Policy(4,:,:,:,jj)=reshape(d4winner,[1,N_a,N_bothz,N_e]);
    a1a2primepart=reshape(a1a2prime_ford4_jj(linidx_d4),[1,N_a,N_bothz,N_e]);
    Policy(5,:,:,:,jj)=rem(a1a2primepart-1,N_a1)+1; % a1prime
    Policy(6,:,:,:,jj)=floor((a1a2primepart-1)/N_a1)+1; % a2prime
end


end
