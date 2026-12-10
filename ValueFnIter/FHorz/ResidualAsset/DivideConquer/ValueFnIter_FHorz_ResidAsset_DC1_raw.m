function [V,Policy2]=ValueFnIter_FHorz_ResidAsset_DC1_raw(n_d,n_a,n_r,n_z,N_j, d_grid, a_grid, r_grid, z_gridvals_J, pi_z_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions)
% Divide-and-conquer on a (the standard endogenous state), for each value of (r,z) (r is the residual asset).
% With z (no e, no semiz).
% The continuation value depends on (d,aprime,a,z), as rprime=rprimeFn(d,aprime,a,z), so it is computed in
% full, exactly as in ValueFnIter_FHorz_ResidAsset_raw (expectation over zprime first, then interpolate onto
% rprime evaluated at this period's z); divide-and-conquer only reduces the number of ReturnFn evaluations.
% lowmemory=1 loops over z (the ReturnFn evaluations are done one z at a time).

N_d=prod(n_d);
N_a=prod(n_a);
N_r=prod(n_r);
N_z=prod(n_z);
d_gridvals=CreateGridvals(n_d,d_grid,1);

V=zeros(N_a*N_r*N_z,N_j,'gpuArray');
Policy=zeros(N_a*N_r*N_z,N_j,'gpuArray'); % indexes the optimal choice for (d,aprime), rest of dimensions a,r,z

%%
r_grid=gpuArray(r_grid);
a_gridvals=CreateGridvals(n_a,a_grid,1);

% n-Monotonicity
level1ii=round(linspace(1,n_a,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

aprimeIndexes=repelem(repmat((1:1:N_a)',N_a*N_z,1),N_d,1); % aprime over (d,aprime,a,z)
zIndexes=repelem((1:1:N_z)',N_d*N_a*N_a,1); % z (this period) over (d,aprime,a,z)

% lowmemory: blocks of z for the ReturnFn evaluations
if vfoptions.lowmemory==0
    zblocks={1:1:N_z};
elseif vfoptions.lowmemory==1
    zblocks=num2cell(1:1:N_z);
else
    error('vfoptions.lowmemory can only be 0 or 1 for residual assets')
end

%% Iterate backwards through j.
for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);

    if jj==N_j && ~isfield(vfoptions,'V_Jplus1')
        DiscountedEV=zeros(N_d,N_a,N_a,1,N_z,'gpuArray'); % no continuation value
    else
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        if jj==N_j
            EVpre=reshape(vfoptions.V_Jplus1,[N_a*N_r,N_z]);    % First, switch V_Jplus1 into Kron form
        else
            EVpre=reshape(V(:,jj+1),[N_a*N_r,N_z]);
        end
        % Expectation over zprime: EVpre is over (aprime,r,z)
        EVinf=(EVpre==-Inf);
        EVpre(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EVpre=EVpre*pi_z_J(:,:,jj)';
        EVpre(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration

        % Residual asset:
        % EVpre is over (aprime,r,z)
        % Need to convert to be over (d,aprime,a,z)
        rprimeFnParamsCell=CreateCellFromParams(Parameters, rprimeFnParamNames,jj);
        [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_Case1(rprimeFn, n_d, n_a, n_r, n_z, d_gridvals, a_grid, r_grid, z_gridvals_J(:,:,jj), rprimeFnParamsCell);  % Note, is actually rprime_grid (but r_grid is anyway same for all ages)
        % Note: rprimeIndex is [N_d*N_a*N_a*N_z,1], and rprimeProbs is [N_d*N_a*N_a*N_z,1]

        % lower r index (size is N_d*N_a*N_a*N_z)
        fullindex=aprimeIndexes+N_a*(rprimeIndexes-1)+N_a*N_r*(zIndexes-1); % index for (a',r',z), as function of (d,a',a,z)
        Vindex1=EVpre(fullindex);
        % upper r index
        fullindex=aprimeIndexes+N_a*rprimeIndexes+N_a*N_r*(zIndexes-1); % index for (a',r',z), as function of (d,a',a,z)
        Vindex2=EVpre(fullindex);
        % So now we have expected next period value function, but with state (d,a',a,z)
        Vindex1=Vindex1.*rprimeProbs;
        Vindex1(rprimeProbs==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
        Vindex2=Vindex2.*(1-rprimeProbs);
        Vindex2(rprimeProbs==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
        EV=Vindex1+Vindex2;

        DiscountedEV=DiscountFactorParamsVec*reshape(EV,[N_d,N_a,N_a,1,N_z]); % (d,aprime,a,1,z)
    end

    for zb=1:length(zblocks)
        zinds=zblocks{zb};
        N_zb=length(zinds);
        z_vals=z_gridvals_J(zinds,:,jj);
        rzidx=reshape((0:1:N_r-1)'+N_r*(zinds-1),[N_r*N_zb,1]); % (r,z) of this block, already includes -1
        zindglobal=shiftdim(zinds(:),-4); % [1,1,1,1,N_zb]

        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_d, n_a, vfoptions.level1n, n_r, N_zb, d_gridvals, a_gridvals, a_gridvals(level1ii), r_grid, z_vals, ReturnFnParamsCell,1); % [N_d,N_aprime,level1n,N_r,N_zb]; Level=1

        entireRHS_ii=ReturnMatrix_ii+DiscountedEV(:,:,level1ii,1,zinds); % autofill 4th dim to N_r

        % First, we want aprime conditional on (d,1,a,r,z)
        [~,maxindex1]=max(entireRHS_ii,[],2);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d*N_a,vfoptions.level1n*N_r*N_zb]),[],1);

        % Store
        curraindex=repmat(level1ii',N_r*N_zb,1)+N_a*repelem(rzidx,vfoptions.level1n,1);
        V(curraindex,jj)=shiftdim(Vtempii,1);
        Policy(curraindex,jj)=shiftdim(maxindex2,1);

        % Attempt for improved version
        maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_r*N_zb,1)+N_a*repelem(rzidx,level1iidiff(ii),1);
            aind=shiftdim((level1ii(ii)+1:1:level1ii(ii+1)-1)',-2); % [1,1,level1iidiff(ii)]
            rzind=repelem((0:1:N_r*N_zb-1),1,level1iidiff(ii)); % (r,z) within this block, already includes -1
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,ii,:,:),N_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is n_d-by-1-by-1-by-n_r-by-N_zb
                aprimeindexes=loweredge+(0:1:maxgap(ii));
                % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_r-by-N_zb
                ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_d, maxgap(ii)+1, level1iidiff(ii), n_r, N_zb, d_gridvals, reshape(a_gridvals(aprimeindexes),size(aprimeindexes)), a_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), r_grid, z_vals, ReturnFnParamsCell,3); % [N_d,maxgap+1,level1iidiff,N_r,N_zb]; Level=3
                daprimea=(1:1:N_d)'+N_d*(aprimeindexes-1)+N_d*N_a*(aind-1)+N_d*N_a*N_a*(zindglobal-1); % [N_d,maxgap+1,level1iidiff,N_r,N_zb]; linear index into DiscountedEV [N_d,N_a,N_a,1,N_z]
                entireRHS_ii=reshape(ReturnMatrix_ii+DiscountedEV(daprimea),[N_d*(maxgap(ii)+1),level1iidiff(ii)*N_r*N_zb]);
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,jj)=shiftdim(Vtempii,1);
                % the aprime is relative to loweredge(allind), need to 'add' the loweredge
                dind=(rem(maxindex-1,N_d)+1);
                allind=dind+N_d*rzind; % loweredge is n_d-by-1-by-1-by-n_r-by-N_zb
                Policy(curraindex,jj)=shiftdim(maxindex+N_d*(reshape(loweredge(allind),size(allind))-1),1); % reshape: when loweredge has one non-singleton dimension MATLAB treats it as a vector, so loweredge(allind) would take its shape
            else
                loweredge=maxindex1(:,1,ii,:,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_d, 1, level1iidiff(ii), n_r, N_zb, d_gridvals, reshape(a_gridvals(loweredge),size(loweredge)), a_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), r_grid, z_vals, ReturnFnParamsCell,3); % [N_d,1,level1iidiff,N_r,N_zb]; Level=3
                daprimea=(1:1:N_d)'+N_d*(loweredge-1)+N_d*N_a*(aind-1)+N_d*N_a*N_a*(zindglobal-1); % [N_d,1,level1iidiff,N_r,N_zb]; linear index into DiscountedEV [N_d,N_a,N_a,1,N_z]
                entireRHS_ii=reshape(ReturnMatrix_ii+DiscountedEV(daprimea),[N_d,level1iidiff(ii)*N_r*N_zb]);
                [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                V(curraindex,jj)=shiftdim(Vtempii,1);
                % the aprime is relative to loweredge(allind), need to 'add' the loweredge
                dind=(rem(maxindex-1,N_d)+1);
                allind=dind+N_d*rzind; % loweredge is n_d-by-1-by-1-by-n_r-by-N_zb
                Policy(curraindex,jj)=shiftdim(maxindex+N_d*(reshape(loweredge(allind),size(allind))-1),1); % reshape: when loweredge has one non-singleton dimension MATLAB treats it as a vector, so loweredge(allind) would take its shape
            end
        end
    end
end

%%
Policy2=zeros(2,N_a*N_r*N_z,N_j,'gpuArray'); %NOTE: this is not actually in Kron form
Policy2(1,:,:)=shiftdim(rem(Policy-1,N_d)+1,-1);
Policy2(2,:,:)=shiftdim(ceil(Policy/N_d),-1);

end
