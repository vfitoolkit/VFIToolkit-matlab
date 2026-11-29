function [Vhat,Policy,Vunderbar]=ValueFnIter_FHorz_QuasiHyperbolicExpAssetuS_DC2A_nod1_noz_raw(n_d2, n_a1, n_a2, n_a3, n_u, N_j, d2_gridvals, a1_grid, a2_gridvals, a3_grid, u_gridvals, pi_u, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions, beta0)
% Sophisticated quasi-hyperbolic discounting + ExperienceAssetu, Divide-and-Conquer over a1prime
% with a second (folded) standard endogenous state (DC2A).
% Internal naming: a1 is the DC'd standard state, a2 the folded standard state(s), a3 the
% experience asset.  Policy keeps a1prime and a2prime as separate channels.
% Sophisticated: a single max under beta0*beta,
%   Vhat/Policy come from the  F + beta0*beta*EV  argmax (QH-perceived).
%   Vunderbar is the  F + beta*EV  RHS GATHERED at that same DC argmax (NOT re-maximised).
% The a3 lottery is resolved inside EV before the max (EV is indexed by the choice (d2,a1prime,a2prime)),
% so the gather returns R(policy)+beta*E[V(policy)] exactly.
% beta0 is received as a trailing input.
% The backward continuation value is Vunderbar.
% _noz analog of ValueFnIter_FHorz_ExpAsset_DC2A_nod1_raw (no exogenous z state).

N_d2=prod(n_d2);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a3=prod(n_a3);
N_u=prod(n_u);
N_a=N_a1*N_a2*N_a3;

Vhat=zeros(N_a,N_j,'gpuArray');
Vunderbar=zeros(N_a,N_j,'gpuArray');
Policy=zeros(3,N_a,N_j,'gpuArray'); % channels: 1=d2, 2=a1prime, 3=a2prime

% n-Monotonicity over a1 (the DC dim)
level1ii=round(linspace(1,n_a1,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

a2ind=gpuArray(0:N_a2-1)';
a3ind=gpuArray(0:N_a3-1)';

pi_u=shiftdim(pi_u,-2); % put u into third dimension

%% j=N_j
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_noz(ReturnFn, 0, n_d2, n_a2, n_a3, d2_gridvals, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, ReturnFnParamsCell, 1);
    % [N_d2, N_a1, N_a2, level1n, N_a2, N_a3]
    [~,maxindex1]=max(ReturnMatrix_ii,[],2);
    [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii,[N_d2*N_a1*N_a2,vfoptions.level1n*N_a2*N_a3]),[],1);

    curraindex=repmat(level1ii',N_a2*N_a3,1) +N_a1*repmat(repelem(a2ind,vfoptions.level1n,1),N_a3,1) +N_a1*N_a2*repelem(a3ind,vfoptions.level1n*N_a2,1);
    d2ind  =rem(maxindex2-1,N_d2)+1;
    a1pind =rem(floor((maxindex2-1)/N_d2),N_a1)+1;
    a2pind =floor((maxindex2-1)/(N_d2*N_a1))+1;
    Vhat(curraindex,N_j)       =shiftdim(Vtempii,1);
    Policy(1,curraindex,N_j)=d2ind;
    Policy(2,curraindex,N_j)=a1pind;
    Policy(3,curraindex,N_j)=a2pind;

    maxgap=squeeze(max(max(max(max( maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:), [],6),[],5),[],3),[],1));
    for ii=1:(vfoptions.level1n-1)
        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) +N_a1*repmat(repelem(a2ind,level1iidiff(ii),1),N_a3,1) +N_a1*N_a2*repelem(a3ind,level1iidiff(ii)*N_a2,1);
        if maxgap(ii)>0
            loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii)); % [N_d2,1,N_a2,1,N_a2,N_a3]
            a1primeindexes=loweredge+(0:1:maxgap(ii));
            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_noz(ReturnFn, 0, n_d2, n_a2, n_a3, d2_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, ReturnFnParamsCell, 2);
            [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
            Vhat(curraindex,N_j)=shiftdim(Vtempii,1);
            d2ind  =rem(maxindex-1,N_d2)+1;
            a1localind=rem(floor((maxindex-1)/N_d2),maxgap(ii)+1)+1;
            a2pind =floor((maxindex-1)/(N_d2*(maxgap(ii)+1)))+1;
            a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
            a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
            loweredge_idx=d2ind + N_d2*(a2pind-1) + N_d2*N_a2*a2ind_flat + N_d2*N_a2*N_a2*a3ind_flat;
            a1prime_rec=a1localind+loweredge(loweredge_idx)-1;
            Policy(1,curraindex,N_j)=d2ind;
            Policy(2,curraindex,N_j)=a1prime_rec;
            Policy(3,curraindex,N_j)=a2pind;
        else
            loweredge=maxindex1(:,1,:,ii,:,:);
            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_noz(ReturnFn, 0, n_d2, n_a2, n_a3, d2_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, ReturnFnParamsCell, 2);
            [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
            Vhat(curraindex,N_j)=shiftdim(Vtempii,1);
            d2ind  =rem(maxindex-1,N_d2)+1;
            a2pind =floor((maxindex-1)/N_d2)+1;
            a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
            a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
            loweredge_idx=d2ind + N_d2*(a2pind-1) + N_d2*N_a2*a2ind_flat + N_d2*N_a2*N_a2*a3ind_flat;
            Policy(1,curraindex,N_j)=d2ind;
            Policy(2,curraindex,N_j)=loweredge(loweredge_idx);
            Policy(3,curraindex,N_j)=a2pind;
        end
    end

    % Terminal period: no continuation, so Vunderbar equals Vhat
    Vunderbar(:,N_j)=Vhat(:,N_j);
else
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    EVpre=reshape(vfoptions.V_Jplus1,[N_a,1]);

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,N_j);
    [a3primeIndex,a3primeProbs]=CreateExperienceAssetuFnMatrix(aprimeFn, n_d2, n_a3, n_u, d2_gridvals, a3_grid, u_gridvals, aprimeFnParamsVec,2);

    a1_col =repmat(repelem((1:N_a1)',N_d2,1),N_a2,1);
    a2_col =repelem(a2ind,N_d2*N_a1,1);
    a3pIdx_repd=repmat(a3primeIndex,N_a1*N_a2,1);
    aprimeIndex     =a1_col + N_a1*a2_col + N_a1*N_a2*(a3pIdx_repd-1);
    aprimeplus1Index=a1_col + N_a1*a2_col + N_a1*N_a2*a3pIdx_repd;
    aprimeProbs=repmat(a3primeProbs,N_a1*N_a2,1);

    Vlower=reshape(EVpre(aprimeIndex(:)),    [N_d2*N_a1*N_a2,N_a3,N_u]);
    Vupper=reshape(EVpre(aprimeplus1Index(:)),[N_d2*N_a1*N_a2,N_a3,N_u]);
    skipinterp=(Vlower==Vupper);
    aprimeProbs(skipinterp)=0;

    EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper; % (d2*a1prime*a2prime, a3)
    EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
    EV(aprimeProbs==1)=Vlower(aprimeProbs==1);

    EV=sum(EV.*pi_u,3); % integrate out u
    DiscountedEV_hat=beta0beta*reshape(EV,[N_d2,N_a1,N_a2,1,1,N_a3]);   % QH-perceived (the single max uses this)
    DiscountedEV_under=beta*reshape(EV,[N_d2,N_a1,N_a2,1,1,N_a3]);   % exponential (gathered at that same argmax)

    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_noz(ReturnFn, 0, n_d2, n_a2, n_a3, d2_gridvals, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, ReturnFnParamsCell, 1);
    entireRHS_hat=ReturnMatrix_ii+DiscountedEV_hat;
    [~,maxindex1]=max(entireRHS_hat,[],2);
    M=vfoptions.level1n*N_a2*N_a3;
    entireRHS_hat_flat=reshape(entireRHS_hat,[N_d2*N_a1*N_a2,M]);
    [Vtempii_hat,maxindex2]=max(entireRHS_hat_flat,[],1);
    entireRHS_under=ReturnMatrix_ii+DiscountedEV_under;
    entireRHS_under_flat=reshape(entireRHS_under,[N_d2*N_a1*N_a2,M]);
    maxindexfull=maxindex2 + (N_d2*N_a1*N_a2)*(0:M-1);
    Vtempii_under=entireRHS_under_flat(maxindexfull);
    curraindex=repmat(level1ii',N_a2*N_a3,1) +N_a1*repmat(repelem(a2ind,vfoptions.level1n,1),N_a3,1) +N_a1*N_a2*repelem(a3ind,vfoptions.level1n*N_a2,1);
    d2ind  =rem(maxindex2-1,N_d2)+1;
    a1pind =rem(floor((maxindex2-1)/N_d2),N_a1)+1;
    a2pind =floor((maxindex2-1)/(N_d2*N_a1))+1;
    Vhat(curraindex,N_j)       =shiftdim(Vtempii_hat,1);
    Vunderbar(curraindex,N_j)       =shiftdim(Vtempii_under,1);
    Policy(1,curraindex,N_j)=d2ind;
    Policy(2,curraindex,N_j)=a1pind;
    Policy(3,curraindex,N_j)=a2pind;

    maxgap=squeeze(max(max(max(max( maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:), [],6),[],5),[],3),[],1));
    for ii=1:(vfoptions.level1n-1)
        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) +N_a1*repmat(repelem(a2ind,level1iidiff(ii),1),N_a3,1) +N_a1*N_a2*repelem(a3ind,level1iidiff(ii)*N_a2,1);
        if maxgap(ii)>0
            loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii));
            a1primeindexes=loweredge+(0:1:maxgap(ii));
            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_noz(ReturnFn, 0, n_d2, n_a2, n_a3, d2_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, ReturnFnParamsCell, 3);
            d2aprime=(1:1:N_d2)' + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4);
            firstdim=N_d2*(maxgap(ii)+1)*N_a2;
            Mblock=level1iidiff(ii)*N_a2*N_a3;
            entireRHS_hat=reshape(ReturnMatrix_ii+DiscountedEV_hat(d2aprime),[firstdim,Mblock]);
            entireRHS_under=reshape(ReturnMatrix_ii+DiscountedEV_under(d2aprime),[firstdim,Mblock]);
            [Vtempii_hat,maxindex]=max(entireRHS_hat,[],1);
            maxindexfull=maxindex + firstdim*(0:Mblock-1);
            Vtempii_under=entireRHS_under(maxindexfull);
            Vhat(curraindex,N_j)=shiftdim(Vtempii_hat,1);
            Vunderbar(curraindex,N_j)=shiftdim(Vtempii_under,1);
            d2ind  =rem(maxindex-1,N_d2)+1;
            a1localind=rem(floor((maxindex-1)/N_d2),maxgap(ii)+1)+1;
            a2pind =floor((maxindex-1)/(N_d2*(maxgap(ii)+1)))+1;
            a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
            a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
            loweredge_idx=d2ind + N_d2*(a2pind-1) + N_d2*N_a2*a2ind_flat + N_d2*N_a2*N_a2*a3ind_flat;
            a1prime_rec=a1localind+loweredge(loweredge_idx)-1;
            Policy(1,curraindex,N_j)=d2ind;
            Policy(2,curraindex,N_j)=a1prime_rec;
            Policy(3,curraindex,N_j)=a2pind;
        else
            loweredge=maxindex1(:,1,:,ii,:,:);
            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_noz(ReturnFn, 0, n_d2, n_a2, n_a3, d2_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, ReturnFnParamsCell, 3);
            d2aprime=(1:1:N_d2)' + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4);
            firstdim=N_d2*1*N_a2;
            Mblock=level1iidiff(ii)*N_a2*N_a3;
            entireRHS_hat=reshape(ReturnMatrix_ii+DiscountedEV_hat(d2aprime),[firstdim,Mblock]);
            entireRHS_under=reshape(ReturnMatrix_ii+DiscountedEV_under(d2aprime),[firstdim,Mblock]);
            [Vtempii_hat,maxindex]=max(entireRHS_hat,[],1);
            maxindexfull=maxindex + firstdim*(0:Mblock-1);
            Vtempii_under=entireRHS_under(maxindexfull);
            Vhat(curraindex,N_j)=shiftdim(Vtempii_hat,1);
            Vunderbar(curraindex,N_j)=shiftdim(Vtempii_under,1);
            d2ind  =rem(maxindex-1,N_d2)+1;
            a2pind =floor((maxindex-1)/N_d2)+1;
            a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
            a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
            loweredge_idx=d2ind + N_d2*(a2pind-1) + N_d2*N_a2*a2ind_flat + N_d2*N_a2*N_a2*a3ind_flat;
            Policy(1,curraindex,N_j)=d2ind;
            Policy(2,curraindex,N_j)=loweredge(loweredge_idx);
            Policy(3,curraindex,N_j)=a2pind;
        end
    end
end


%% Iterate backwards through j
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [a3primeIndex,a3primeProbs]=CreateExperienceAssetuFnMatrix(aprimeFn, n_d2, n_a3, n_u, d2_gridvals, a3_grid, u_gridvals, aprimeFnParamsVec,2);

    a1_col =repmat(repelem((1:N_a1)',N_d2,1),N_a2,1);
    a2_col =repelem(a2ind,N_d2*N_a1,1);
    a3pIdx_repd=repmat(a3primeIndex,N_a1*N_a2,1);
    aprimeIndex     =a1_col + N_a1*a2_col + N_a1*N_a2*(a3pIdx_repd-1);
    aprimeplus1Index=a1_col + N_a1*a2_col + N_a1*N_a2*a3pIdx_repd;
    aprimeProbs=repmat(a3primeProbs,N_a1*N_a2,1);

    Vlower=reshape(Vunderbar(aprimeIndex(:),jj+1),    [N_d2*N_a1*N_a2,N_a3,N_u]);
    Vupper=reshape(Vunderbar(aprimeplus1Index(:),jj+1),[N_d2*N_a1*N_a2,N_a3,N_u]);
    skipinterp=(Vlower==Vupper);
    aprimeProbs(skipinterp)=0;

    EV=aprimeProbs.*Vlower+(1-aprimeProbs).*Vupper;
    EV(aprimeProbs==0)=Vupper(aprimeProbs==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
    EV(aprimeProbs==1)=Vlower(aprimeProbs==1);

    EV=sum(EV.*pi_u,3); % integrate out u
    DiscountedEV_hat=beta0beta*reshape(EV,[N_d2,N_a1,N_a2,1,1,N_a3]);   % QH-perceived (the single max uses this)
    DiscountedEV_under=beta*reshape(EV,[N_d2,N_a1,N_a2,1,1,N_a3]);   % exponential (gathered at that same argmax)

    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_noz(ReturnFn, 0, n_d2, n_a2, n_a3, d2_gridvals, a1_grid, a2_gridvals, a1_grid(level1ii), a2_gridvals, a3_grid, ReturnFnParamsCell, 1);
    entireRHS_hat=ReturnMatrix_ii+DiscountedEV_hat;
    [~,maxindex1]=max(entireRHS_hat,[],2);
    M=vfoptions.level1n*N_a2*N_a3;
    entireRHS_hat_flat=reshape(entireRHS_hat,[N_d2*N_a1*N_a2,M]);
    [Vtempii_hat,maxindex2]=max(entireRHS_hat_flat,[],1);
    entireRHS_under=ReturnMatrix_ii+DiscountedEV_under;
    entireRHS_under_flat=reshape(entireRHS_under,[N_d2*N_a1*N_a2,M]);
    maxindexfull=maxindex2 + (N_d2*N_a1*N_a2)*(0:M-1);
    Vtempii_under=entireRHS_under_flat(maxindexfull);
    curraindex=repmat(level1ii',N_a2*N_a3,1) +N_a1*repmat(repelem(a2ind,vfoptions.level1n,1),N_a3,1) +N_a1*N_a2*repelem(a3ind,vfoptions.level1n*N_a2,1);
    d2ind  =rem(maxindex2-1,N_d2)+1;
    a1pind =rem(floor((maxindex2-1)/N_d2),N_a1)+1;
    a2pind =floor((maxindex2-1)/(N_d2*N_a1))+1;
    Vhat(curraindex,jj)       =shiftdim(Vtempii_hat,1);
    Vunderbar(curraindex,jj)       =shiftdim(Vtempii_under,1);
    Policy(1,curraindex,jj)=d2ind;
    Policy(2,curraindex,jj)=a1pind;
    Policy(3,curraindex,jj)=a2pind;

    maxgap=squeeze(max(max(max(max( maxindex1(:,1,:,2:end,:,:)-maxindex1(:,1,:,1:end-1,:,:), [],6),[],5),[],3),[],1));
    for ii=1:(vfoptions.level1n-1)
        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2*N_a3,1) +N_a1*repmat(repelem(a2ind,level1iidiff(ii),1),N_a3,1) +N_a1*N_a2*repelem(a3ind,level1iidiff(ii)*N_a2,1);
        if maxgap(ii)>0
            loweredge=min(maxindex1(:,1,:,ii,:,:),N_a1-maxgap(ii));
            a1primeindexes=loweredge+(0:1:maxgap(ii));
            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_noz(ReturnFn, 0, n_d2, n_a2, n_a3, d2_gridvals, a1_grid(a1primeindexes), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, ReturnFnParamsCell, 3);
            d2aprime=(1:1:N_d2)' + N_d2*(a1primeindexes-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4);
            firstdim=N_d2*(maxgap(ii)+1)*N_a2;
            Mblock=level1iidiff(ii)*N_a2*N_a3;
            entireRHS_hat=reshape(ReturnMatrix_ii+DiscountedEV_hat(d2aprime),[firstdim,Mblock]);
            entireRHS_under=reshape(ReturnMatrix_ii+DiscountedEV_under(d2aprime),[firstdim,Mblock]);
            [Vtempii_hat,maxindex]=max(entireRHS_hat,[],1);
            maxindexfull=maxindex + firstdim*(0:Mblock-1);
            Vtempii_under=entireRHS_under(maxindexfull);
            Vhat(curraindex,jj)=shiftdim(Vtempii_hat,1);
            Vunderbar(curraindex,jj)=shiftdim(Vtempii_under,1);
            d2ind  =rem(maxindex-1,N_d2)+1;
            a1localind=rem(floor((maxindex-1)/N_d2),maxgap(ii)+1)+1;
            a2pind =floor((maxindex-1)/(N_d2*(maxgap(ii)+1)))+1;
            a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
            a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
            loweredge_idx=d2ind + N_d2*(a2pind-1) + N_d2*N_a2*a2ind_flat + N_d2*N_a2*N_a2*a3ind_flat;
            a1prime_rec=a1localind+loweredge(loweredge_idx)-1;
            Policy(1,curraindex,jj)=d2ind;
            Policy(2,curraindex,jj)=a1prime_rec;
            Policy(3,curraindex,jj)=a2pind;
        else
            loweredge=maxindex1(:,1,:,ii,:,:);
            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_DC2A_noz(ReturnFn, 0, n_d2, n_a2, n_a3, d2_gridvals, a1_grid(loweredge), a2_gridvals, a1_grid(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, a3_grid, ReturnFnParamsCell, 3);
            d2aprime=(1:1:N_d2)' + N_d2*(loweredge-1) + N_d2*N_a1*shiftdim((0:1:N_a2-1),-1) + N_d2*N_a1*N_a2*shiftdim((0:1:N_a3-1),-4);
            firstdim=N_d2*1*N_a2;
            Mblock=level1iidiff(ii)*N_a2*N_a3;
            entireRHS_hat=reshape(ReturnMatrix_ii+DiscountedEV_hat(d2aprime),[firstdim,Mblock]);
            entireRHS_under=reshape(ReturnMatrix_ii+DiscountedEV_under(d2aprime),[firstdim,Mblock]);
            [Vtempii_hat,maxindex]=max(entireRHS_hat,[],1);
            maxindexfull=maxindex + firstdim*(0:Mblock-1);
            Vtempii_under=entireRHS_under(maxindexfull);
            Vhat(curraindex,jj)=shiftdim(Vtempii_hat,1);
            Vunderbar(curraindex,jj)=shiftdim(Vtempii_under,1);
            d2ind  =rem(maxindex-1,N_d2)+1;
            a2pind =floor((maxindex-1)/N_d2)+1;
            a2ind_flat=repmat(repelem((0:N_a2-1),1,level1iidiff(ii)),1,N_a3);
            a3ind_flat=repelem((0:N_a3-1),1,level1iidiff(ii)*N_a2);
            loweredge_idx=d2ind + N_d2*(a2pind-1) + N_d2*N_a2*a2ind_flat + N_d2*N_a2*N_a2*a3ind_flat;
            Policy(1,curraindex,jj)=d2ind;
            Policy(2,curraindex,jj)=loweredge(loweredge_idx);
            Policy(3,curraindex,jj)=a2pind;
        end
    end

end


end
