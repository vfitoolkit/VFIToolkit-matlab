function [V,Policy]=ValueFnIter_FHorz_ResidAsset_RankDepEU_DC1_raw(n_d,n_a,n_r,n_z,n_e,N_j, d_gridvals, a_grid, r_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions)
% Rank-dependent expected utility (vfoptions.exoticpreferences='RankDependentEUtility') with a residual asset.
% Divide-and-conquer on a (the standard endogenous state), for each value of (r,S). a is the standard endogenous state, r is the residual asset.
% Exogenous states: z and/or e (at least one), as one joint state S=(z,e), z varying fastest.
% The lottery the agent faces depends on its choice and on this period's S, through rprime=rprimeFn(d,aprime,a,S):
% next period V is interpolated onto rprime for each Sprime, and THEN the Sprime outcomes are ranked and weighted
% (the probability weighting is not linear, so this order matters; ranking at the r grid points and then
% interpolating would be an approximation). So there is one sort per (d,aprime,a,S), over Sprime.
% lowmemory=1 loops over e (over each S when there is no e); lowmemory=2 loops over each S. Every element is
% computed in exactly the same way whatever the blocks, so the answer does not depend on lowmemory.

N_a=prod(n_a);
N_r=prod(n_r);
N_z=prod(n_z);
N_e=prod(n_e);
N_dk=prod(n_d);
n_dk=n_d;
dk_gridvals=d_gridvals;
dk_gridvals_rprime=d_gridvals;

% The joint exogenous state S=(z,e)
N_zz=max(N_z,1);
N_ee=max(N_e,1);
if N_z==0
    n_S=n_e;
elseif N_e==0
    n_S=n_z;
else
    n_S=[n_z,n_e];
end
N_S=N_zz*N_ee;
S_gridvals_J=zeros(N_S,length(n_S),N_j,'gpuArray');
for jj=1:N_j
    if N_z==0
        S_gridvals_J(:,:,jj)=e_gridvals_J(:,:,jj);
    elseif N_e==0
        S_gridvals_J(:,:,jj)=z_gridvals_J(:,:,jj);
    else
        S_gridvals_J(:,:,jj)=[repmat(z_gridvals_J(:,:,jj),N_e,1),repelem(e_gridvals_J(:,:,jj),N_z,1)];
    end
end

V=zeros(N_a*N_r*N_S,N_j,'gpuArray');
Policy_c=zeros(1,N_a*N_r*N_S,N_j,'gpuArray'); % kron(dk,aprime); rest of dimensions a,r,S

%%
r_grid=gpuArray(r_grid);
a_gridvals=CreateGridvals(n_a,a_grid,1);

% n-Monotonicity
level1ii=round(linspace(1,n_a,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

aprimeIndexes=repelem(repmat((1:1:N_a)',N_a,1),N_dk,1); % aprime over (dk,aprime,a)

% lowmemory: blocks of S
if vfoptions.lowmemory==0
    Sblocks={1:1:N_S};
elseif vfoptions.lowmemory==1 && N_e>0
    Sblocks=cell(1,N_e);
    for e_c=1:N_e
        Sblocks{e_c}=(1:1:N_zz)+N_zz*(e_c-1);
    end
elseif vfoptions.lowmemory<=2
    Sblocks=num2cell(1:1:N_S);
else
    error('vfoptions.lowmemory can only be 0, 1 or 2 for RankDependentEUtility with residual assets')
end

%% Iterate backwards through j.
for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
    ProbWeightingFnParamsCell=CreateCellFromParams(Parameters,vfoptions.probweightingFnParamNames,jj);

    nocontinuation=(jj==N_j && ~isfield(vfoptions,'V_Jplus1'));
    DiscountedEV=zeros(N_dk,N_a,N_a,1,N_S,'gpuArray'); % (dk,aprime,a,1,S); stays zero when there is no continuation value
    if ~nocontinuation
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);
        if jj==N_j
            Vnext=reshape(vfoptions.V_Jplus1,[N_a*N_r,N_S]);    % First, switch V_Jplus1 into Kron form
        else
            Vnext=reshape(V(:,jj+1),[N_a*N_r,N_S]);
        end
        % The objective probabilities of Sprime given S
        if N_z==0
            pi_S=repmat(pi_e_J(:,jj+1)',N_S,1);
        elseif N_e==0
            pi_S=pi_z_J(:,:,jj);
        else
            pi_S=repmat(kron(pi_e_J(:,jj+1)',pi_z_J(:,:,jj)),N_e,1); % rows are (z,e), columns are (zprime,eprime); does not depend on e
        end
        % rprime on the coarse grid, over (dk,aprime,a,S)
        [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_Case1(rprimeFn, n_dk, n_a, n_r, n_S, dk_gridvals_rprime, a_grid, r_grid, S_gridvals_J(:,:,jj), rprimeFnParamsCell);  % Note, is actually rprime_grid (but r_grid is anyway same for all ages)
        % Note: rprimeIndex is [N_dk*N_a*N_a*N_S,1], and rprimeProbs is [N_dk*N_a*N_a*N_S,1]
    end

    for Sb=1:length(Sblocks)
        Sinds=Sblocks{Sb};
        Sinds=Sinds(:)';
        N_Sb=length(Sinds);
        S_vals=S_gridvals_J(Sinds,:,jj);
        rSidx=reshape((0:1:N_r-1)'+N_r*(Sinds-1),[N_r*N_Sb,1]); % (r,S) of this block, already includes -1
        Sindglobal=shiftdim(Sinds(:),-4); % [1,1,1,1,N_Sb]

        % The rank-dependent continuation value on the coarse grid, for the S of this block: interpolate next period V
        % onto rprime for every Sprime, then rank and weight
        if ~nocontinuation
            Mb=N_dk*N_a*N_a*N_Sb;
            rows=reshape((1:1:N_dk*N_a*N_a)'+N_dk*N_a*N_a*(Sinds-1),[Mb,1]); % rows of the (dk,aprime,a,S) arrays in this block
            Srow=repelem(Sinds(:),N_dk*N_a*N_a,1); % the S of each row
            rlow=rprimeIndexes(rows);
            plow=rprimeProbs(rows);
            baseindex=repmat(aprimeIndexes,N_Sb,1)+N_a*(rlow-1)+N_a*N_r*(0:1:N_S-1); % [Mb,N_S], into Vnext [N_a*N_r,N_S]
            Vindex1=Vnext(baseindex).*plow;
            Vindex1(repmat(plow==0,1,N_S))=0; % zero weight on lower point: stop -Inf*0 -> NaN
            Vindex2=Vnext(baseindex+N_a).*(1-plow);
            Vindex2(repmat(plow==1,1,N_S))=0; % zero weight on upper point: stop -Inf*0 -> NaN
            U=Vindex1+Vindex2; % [Mb,N_S], the outcome in each Sprime
            % Rank-dependent expected utility: rank the outcomes of each row from best to worst, and weight them by the
            % differences of the probability weighting function at the decumulative probabilities (pi given this row's S)
            Uinf=(U==-Inf);
            Ufin=U;
            Ufin(Uinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            [Usort,rankindex]=sort(Ufin,2,'descend'); % best to worst
            piRows=pi_S(Srow,:); % [rows,N_S], the objective probabilities of Sprime given this row's S
            pi_sort=piRows((1:1:Mb)'+Mb*(rankindex-1));
            pi_decum=cumsum(pi_sort,2); % probability of an outcome at least this good
            pi_decum(pi_decum>1)=1; % round-off in the cumulative sum
            pi_decum(cumsum(pi_sort,2,'reverse')==pi_sort)=1; % nothing of positive probability is worse than this outcome, so exactly one (w has infinite slope at one for some weighting fns)
            W_decum=vfoptions.probweightingFn(pi_decum,ProbWeightingFnParamsCell{:});
            decisionweights=diff([zeros(Mb,1,'gpuArray'),W_decum],1,2);
            decisionweights(pi_sort==0)=0; % zero probability outcomes get exactly zero weight
            EVb=sum(decisionweights.*Usort,2);
            EVb(any(Uinf & piRows>0,2))=-Inf; % exact -Inf restoration (by objective probability)
            DiscountedEV(:,:,:,1,Sinds)=DiscountFactorParamsVec*reshape(EVb,[N_dk,N_a,N_a,1,N_Sb]);
        end

        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_dk, n_a, vfoptions.level1n, n_r, N_Sb, dk_gridvals, a_gridvals, a_gridvals(level1ii), r_grid, S_vals, ReturnFnParamsCell,1); % [N_dk,N_aprime,level1n,N_r,N_Sb]; Level=1
        entireRHS_ii=ReturnMatrix_ii+DiscountedEV(:,:,level1ii,1,Sinds); % autofill 4th dim to N_r
        [~,maxindex1]=max(entireRHS_ii,[],2);
        [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_dk*N_a,vfoptions.level1n*N_r*N_Sb]),[],1);
        curraindex=repmat(level1ii',N_r*N_Sb,1)+N_a*repelem(rSidx,vfoptions.level1n,1);
        V(curraindex,jj)=shiftdim(Vtempii,1);
        Policy_c(1,curraindex,jj)=maxindex2;
        maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_r*N_Sb,1)+N_a*repelem(rSidx,level1iidiff(ii),1);
            asegind=shiftdim((level1ii(ii)+1:1:level1ii(ii+1)-1)',-2); % [1,1,level1iidiff(ii)]
            rSind=repelem((0:1:N_r*N_Sb-1),1,level1iidiff(ii)); % (r,S) within this block, already includes -1
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,ii,:,:),N_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                aprimeindexes=loweredge+(0:1:maxgap(ii)); % [N_dk,maxgap+1,1,N_r,N_Sb]
                ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_dk, maxgap(ii)+1, level1iidiff(ii), n_r, N_Sb, dk_gridvals, reshape(a_gridvals(aprimeindexes),size(aprimeindexes)), a_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), r_grid, S_vals, ReturnFnParamsCell,3); % Level=3
                daprimea=(1:1:N_dk)'+N_dk*(aprimeindexes-1)+N_dk*N_a*(asegind-1)+N_dk*N_a*N_a*(Sindglobal-1); % linear index into DiscountedEV [N_dk,N_a,N_a,1,N_S]
                entireRHS_ii=reshape(ReturnMatrix_ii+DiscountedEV(daprimea),[N_dk*(maxgap(ii)+1),level1iidiff(ii)*N_r*N_Sb]);
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,jj)=shiftdim(Vtempii,1);
                dind=(rem(maxindex-1,N_dk)+1);
                allind=dind+N_dk*rSind; % loweredge is N_dk-by-1-by-1-by-n_r-by-N_Sb
                Policy_c(1,curraindex,jj)=maxindex+N_dk*(reshape(loweredge(allind),size(allind))-1); % reshape: when loweredge has one non-singleton dimension MATLAB treats it as a vector
            else
                loweredge=maxindex1(:,1,ii,:,:);
                ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_dk, 1, level1iidiff(ii), n_r, N_Sb, dk_gridvals, reshape(a_gridvals(loweredge),size(loweredge)), a_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), r_grid, S_vals, ReturnFnParamsCell,3); % Level=3
                daprimea=(1:1:N_dk)'+N_dk*(loweredge-1)+N_dk*N_a*(asegind-1)+N_dk*N_a*N_a*(Sindglobal-1); % linear index into DiscountedEV [N_dk,N_a,N_a,1,N_S]
                entireRHS_ii=reshape(ReturnMatrix_ii+DiscountedEV(daprimea),[N_dk,level1iidiff(ii)*N_r*N_Sb]);
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,jj)=shiftdim(Vtempii,1);
                dind=(rem(maxindex-1,N_dk)+1);
                allind=dind+N_dk*rSind; % loweredge is N_dk-by-1-by-1-by-n_r-by-N_Sb
                Policy_c(1,curraindex,jj)=maxindex+N_dk*(reshape(loweredge(allind),size(allind))-1); % reshape: when loweredge has one non-singleton dimension MATLAB treats it as a vector
            end
        end
    end
end

Policy=zeros(2,N_a*N_r*N_S,N_j,'gpuArray'); %NOTE: this is not actually in Kron form
Policy(1,:,:)=rem(Policy_c-1,N_dk)+1;
Policy(2,:,:)=ceil(Policy_c/N_dk);

end
