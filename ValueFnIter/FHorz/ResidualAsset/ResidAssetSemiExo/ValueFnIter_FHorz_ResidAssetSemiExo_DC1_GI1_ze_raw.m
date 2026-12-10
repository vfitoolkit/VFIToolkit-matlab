function [V,Policy]=ValueFnIter_FHorz_ResidAssetSemiExo_DC1_GI1_ze_raw(n_d1,n_dsemiz,n_a,n_r,n_z,n_semiz,n_e,N_j, d1_grid, dsemiz_grid, a_grid, r_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, rprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, rprimeFnParamNames, vfoptions)
% Divide-and-conquer and then a grid interpolation layer, on aprime (the standard endogenous state). a is the standard endogenous state, r is the residual asset.
% Exogenous states: semiz (semi-exogenous, its transition depends on dsemiz), and optionally z and e.
% dsemiz is the last decision variable (vfoptions.l_dsemiz of them), and d1 is any other decision.
% The problem is solved for each value of dsemiz in turn (as the transitions of semiz depend on it), and then maximised over dsemiz.
% Internally the exogenous states are one joint state S=(bz,e), where bz is the markov part (semiz,z) or semiz,
% with bz varying fastest. The expectation of next period V is taken over eprime and then over bzprime, giving EVpre over
% (aprime,r,bz) with bz this period's; then EVpre is interpolated onto rprime=rprimeFn(d,aprime,a,S), which is evaluated
% at this period's S.
% Grid interpolation layer: at a fine aprime, rprime is evaluated at that fine aprime, and EVpre is interpolated
% linearly in aprime (onto the fine grid) and then linearly in r (onto rprime).
% lowmemory=1 loops over e (over each S when there is no e); lowmemory=2 and 3 loop over each S. Every element is
% computed in exactly the same way whatever the blocks, so the answer does not depend on lowmemory.

N_a=prod(n_a);
N_r=prod(n_r);
N_z=prod(n_z);
N_e=prod(n_e);
N_semiz=prod(n_semiz);
N_dsemiz=prod(n_dsemiz);
dsemiz_gridvals=CreateGridvals(n_dsemiz,dsemiz_grid,1);
N_d1=prod(n_d1);
d1_gridvals=CreateGridvals(n_d1,d1_grid,1);
N_dk=N_d1; % the decisions maximised over for a given dsemiz
n_dk=[n_d1,ones(1,length(n_dsemiz))]; % the d input to the ReturnFn and rprimeFn is (d1,dsemiz), with dsemiz fixed

% The markov part of the exogenous state, bz, and the joint exogenous state S=(bz,e)
if N_z==0
    N_bz=N_semiz;
    n_bz=n_semiz;
else
    N_bz=N_semiz*N_z;
    n_bz=[n_semiz,n_z];
end
if N_e==0
    N_ee=1;
    n_S=n_bz;
else
    N_ee=N_e;
    n_S=[n_bz,n_e];
end
N_S=N_bz*N_ee;
S_gridvals_J=zeros(N_S,length(n_S),N_j,'gpuArray');
for jj=1:N_j
    if N_z==0
        bz_gridvals=semiz_gridvals_J(:,:,jj);
    else
        bz_gridvals=[repmat(semiz_gridvals_J(:,:,jj),N_z,1),repelem(z_gridvals_J(:,:,jj),N_semiz,1)];
    end
    if N_e==0
        S_gridvals_J(:,:,jj)=bz_gridvals;
    else
        S_gridvals_J(:,:,jj)=[repmat(bz_gridvals,N_e,1),repelem(e_gridvals_J(:,:,jj),N_bz,1)];
    end
end

V=zeros(N_a*N_r*N_S,N_j,'gpuArray');
Policy=zeros(5,N_a*N_r*N_S,N_j,'gpuArray'); % d1, dsemiz, aprime midpoint, aprimeL2ind, L2flag; rest of dimensions a,r,S
V_c=zeros(N_a*N_r*N_S,N_dsemiz,'gpuArray'); % V for each dsemiz
Policy_c=zeros(4,N_a*N_r*N_S,N_dsemiz,'gpuArray'); % Policy for each dsemiz
Policy_c(4,:,:)=2; % L2 flag: 1=all weight to lower coarse aprime, 2=usual linear weights, 3=all weight to upper coarse aprime

%%
r_grid=gpuArray(r_grid);
a_gridvals=CreateGridvals(n_a,a_grid,1);

% n-Monotonicity
level1ii=round(linspace(1,n_a,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

% Grid interpolation
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=vfoptions.ngridinterp*2+3; % total number of aprime points we end up looking at in second layer
aprime_grid=interp1(1:1:n_a(1),a_gridvals,linspace(1,n_a(1),n_a(1)+(n_a(1)-1)*n2short));
N_aprime=length(aprime_grid);

aprimeIndexes=repelem(repmat((1:1:N_a)',N_a*N_S,1),N_dk,1); % aprime over (dk,aprime,a,S)
bzIndexes=repelem(mod((0:1:N_S-1)',N_bz)+1,N_dk*N_a*N_a,1); % bz (this period) over (dk,aprime,a,S)

% lowmemory: blocks of S for the ReturnFn evaluations
if vfoptions.lowmemory==0
    Sblocks={1:1:N_S};
elseif vfoptions.lowmemory==1 && N_e>0
    Sblocks=cell(1,N_e);
    for e_c=1:N_e
        Sblocks{e_c}=(1:1:N_bz)+N_bz*(e_c-1);
    end
elseif vfoptions.lowmemory<=3
    Sblocks=num2cell(1:1:N_S);
else
    error('vfoptions.lowmemory can only be 0, 1, 2 or 3 for residual assets')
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

    nocontinuation=(jj==N_j && ~isfield(vfoptions,'V_Jplus1'));
    if ~nocontinuation
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        if jj==N_j
            Vnext=reshape(vfoptions.V_Jplus1,[N_a*N_r*N_bz,N_ee]);    % First, switch V_Jplus1 into Kron form
        else
            Vnext=reshape(V(:,jj+1),[N_a*N_r*N_bz,N_ee]);
        end
        % Expectation over eprime (iid): Vbar is over (aprime,r,bzprime)
        if N_e>0
            EVinf=(Vnext==-Inf);
            Vnext(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            Vbar=Vnext*pi_e_J(:,jj+1);
            Vbar(EVinf*(pi_e_J(:,jj+1)>0)>0)=-Inf; % exact -Inf restoration
        else
            Vbar=Vnext;
        end
        Vbar=reshape(Vbar,[N_a*N_r,N_bz]);
        VbarInf=(Vbar==-Inf);
        Vbar(VbarInf)=-1e250; % stop -Inf*0 -> NaN inside the product
    end

    for dsemiz_c=1:N_dsemiz
        dk_gridvals=[d1_gridvals,repmat(dsemiz_gridvals(dsemiz_c,:),N_d1,1)];
        dk_gridvals_rprime=dk_gridvals;
        if nocontinuation
            DiscountedEV=zeros(N_dk,N_a,N_a,1,N_S,'gpuArray'); % no continuation value
        else
            % Expectation over bzprime, given bz: EVpre is over (aprime,r,bz)
            if N_z==0
                pi_bz=pi_semiz_J(:,:,dsemiz_c,jj);
            else
                pi_bz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,dsemiz_c,jj));
            end
            EVpre=Vbar*pi_bz';
            EVpre(VbarInf*(pi_bz'>0)>0)=-Inf; % exact -Inf restoration

            % Residual asset, on the coarse grid: need EVpre over (dk,aprime,a,S)
            [rprimeIndexes,rprimeProbs]=CreateResidualAssetFnMatrix_Case1(rprimeFn, n_dk, n_a, n_r, n_S, dk_gridvals_rprime, a_grid, r_grid, S_gridvals_J(:,:,jj), rprimeFnParamsCell);  % Note, is actually rprime_grid (but r_grid is anyway same for all ages)
            % Note: rprimeIndex is [N_dk*N_a*N_a*N_S,1], and rprimeProbs is [N_dk*N_a*N_a*N_S,1]
            % lower and upper r index (size is N_dk*N_a*N_a*N_S)
            Vindex1=EVpre(aprimeIndexes+N_a*(rprimeIndexes-1)+N_a*N_r*(bzIndexes-1)); % index for (a',r',bz), as function of (dk,a',a,S)
            Vindex2=EVpre(aprimeIndexes+N_a*rprimeIndexes+N_a*N_r*(bzIndexes-1));
            Vindex1=Vindex1.*rprimeProbs;
            Vindex1(rprimeProbs==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
            Vindex2=Vindex2.*(1-rprimeProbs);
            Vindex2(rprimeProbs==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
            EV=Vindex1+Vindex2;
            DiscountedEV=DiscountFactorParamsVec*reshape(EV,[N_dk,N_a,N_a,1,N_S]); % (dk,aprime,a,1,S)
            % Interpolate EVpre over aprime_grid, so it is over (aprimefine,r,bz)
            EVpreinterp=interp1(a_gridvals,reshape(EVpre,[N_a,N_r*N_bz]),aprime_grid); % [N_aprime,N_r*N_bz]
        end

        for Sb=1:length(Sblocks)
            Sinds=Sblocks{Sb};
            Sinds=Sinds(:)';
            N_Sb=length(Sinds);
            S_vals=S_gridvals_J(Sinds,:,jj);
            rSidx=reshape((0:1:N_r-1)'+N_r*(Sinds-1),[N_r*N_Sb,1]); % (r,S) of this block, already includes -1
            stateidx=reshape((1:1:N_a)'+N_a*rSidx',[N_a*N_r*N_Sb,1]); % the (a,r,S) of this block
            Sindglobal=shiftdim(Sinds(:),-4); % [1,1,1,1,N_Sb]
            bzindglobal=shiftdim(mod(Sinds(:)-1,N_bz)+1,-4); % [1,1,1,1,N_Sb], the markov part of S
            aind=gpuArray(0:1:N_a*N_r*N_Sb-1); % already includes -1; over (a,r,S) of this block

            % First layer: coarse grid, by divide-and-conquer
            midpoint=zeros(N_dk,1,N_a,N_r,N_Sb,'gpuArray');
            ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_dk, n_a, vfoptions.level1n, n_r, N_Sb, dk_gridvals, a_gridvals, a_gridvals(level1ii), r_grid, S_vals, ReturnFnParamsCell,1); % [N_dk,N_aprime,level1n,N_r,N_Sb]; Level=1
            entireRHS_ii=ReturnMatrix_ii+DiscountedEV(:,:,level1ii,1,Sinds); % autofill 4th dim to N_r
            [~,maxindex1]=max(entireRHS_ii,[],2);
            midpoint(:,1,level1ii,:,:)=maxindex1;
            maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=(level1ii(ii)+1:1:level1ii(ii+1)-1)'; % just a
                asegind=shiftdim(curraindex,-2); % [1,1,level1iidiff(ii)]
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:),N_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    aprimeindexes=loweredge+(0:1:maxgap(ii)); % [N_dk,maxgap+1,1,N_r,N_Sb]
                    ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_dk, maxgap(ii)+1, level1iidiff(ii), n_r, N_Sb, dk_gridvals, reshape(a_gridvals(aprimeindexes),size(aprimeindexes)), a_gridvals(curraindex), r_grid, S_vals, ReturnFnParamsCell,3); % [N_dk,maxgap+1,level1iidiff,N_r,N_Sb]; Level=3
                    daprimea=(1:1:N_dk)'+N_dk*(aprimeindexes-1)+N_dk*N_a*(asegind-1)+N_dk*N_a*N_a*(Sindglobal-1); % linear index into DiscountedEV [N_dk,N_a,N_a,1,N_S]
                    entireRHS_ii=ReturnMatrix_ii+DiscountedEV(daprimea);
                    [~,maxindex]=max(entireRHS_ii,[],2); % just aprime
                    midpoint(:,1,curraindex,:,:)=maxindex+(loweredge-1);
                else
                    loweredge=maxindex1(:,1,ii,:,:);
                    midpoint(:,1,curraindex,:,:)=repelem(loweredge,1,1,level1iidiff(ii),1,1);
                end
            end
            midpoint=max(min(midpoint,n_a(1)-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
            aprimeindexesfine=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short); % aprime points either side of midpoint, fine index; [N_dk,n2long,N_a,N_r,N_Sb]
            % Second layer: fine grid
            ReturnMatrix_ii=CreateReturnFnMatrix_ResidAsset_Disc_DCGI(ReturnFn, n_dk, n2long, n_a, n_r, N_Sb, dk_gridvals, aprime_grid(aprimeindexesfine), a_gridvals, r_grid, S_vals, ReturnFnParamsCell,2); % [N_dk*n2long,N_a*N_r*N_Sb]; Level=2
            if nocontinuation
                entireRHS_ii=ReturnMatrix_ii;
            else
                % rprime at the fine aprime
                [rprimeIndexesfine,rprimeProbsfine]=CreateResidualAssetFnMatrix_GI(rprimeFn, n_dk, dk_gridvals, aprime_grid(aprimeindexesfine), a_gridvals, S_vals, r_grid, rprimeFnParamsCell); % [N_dk,n2long,N_a,N_r,N_Sb]
                Vindex1=EVpreinterp(aprimeindexesfine+N_aprime*(rprimeIndexesfine-1)+N_aprime*N_r*(bzindglobal-1));
                Vindex2=EVpreinterp(aprimeindexesfine+N_aprime*rprimeIndexesfine+N_aprime*N_r*(bzindglobal-1));
                Vindex1=Vindex1.*rprimeProbsfine;
                Vindex1(rprimeProbsfine==0)=0; % zero weight on lower point: stop -Inf*0 -> NaN
                Vindex2=Vindex2.*(1-rprimeProbsfine);
                Vindex2(rprimeProbsfine==1)=0; % zero weight on upper point: stop -Inf*0 -> NaN
                EVfine=Vindex1+Vindex2; % [N_dk,n2long,N_a,N_r,N_Sb]
                entireRHS_ii=ReturnMatrix_ii+DiscountFactorParamsVec*reshape(EVfine,[N_dk*n2long,N_a*N_r*N_Sb]);
            end
            [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
            V_c(stateidx,dsemiz_c)=shiftdim(Vtempii,1);
            d_ind=rem(maxindexL2-1,N_dk)+1;
            allind=d_ind+N_dk*aind; % midpoint is N_dk-by-1-by-n_a-by-n_r-by-N_Sb
            Policy_c(1,stateidx,dsemiz_c)=d_ind; % dk
            Policy_c(2,stateidx,dsemiz_c)=reshape(midpoint(allind),[1,N_a*N_r*N_Sb]); % aprime midpoint
            Policy_c(3,stateidx,dsemiz_c)=ceil(maxindexL2/N_dk); % aprimeL2ind
            % L2 flag: detect -Inf on the coarse aprime neighbour we'd put weight on (at chosen dk)
            L2offset      = ceil(maxindexL2/N_dk);
            linidx_lower  = d_ind                   + N_dk*n2long*aind;
            linidx_upper  = d_ind + N_dk*(n2long-1) + N_dk*n2long*aind;
            isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
            isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
            inLowerStrict = (L2offset >= 2)         & (L2offset <= n2short+1);
            inUpperStrict = (L2offset >= n2short+3) & (L2offset <= n2long-1);
            Policy_c(4,stateidx,dsemiz_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);
        end
    end

    % Now we just max over dsemiz, and keep the policy that corresponded to that
    [V_jj,maxindexdsemiz]=max(V_c,[],2); % max over dsemiz
    V(:,jj)=V_jj;
    pickc=(1:1:N_a*N_r*N_S)'+N_a*N_r*N_S*(maxindexdsemiz-1); % [N_a*N_r*N_S,1]
    Policy(1,:,jj)=reshape(Policy_c(1+4*(pickc-1)),[1,N_a*N_r*N_S]); % d1
    Policy(2,:,jj)=maxindexdsemiz'; % dsemiz
    Policy(3,:,jj)=reshape(Policy_c(2+4*(pickc-1)),[1,N_a*N_r*N_S]); % aprime midpoint
    Policy(4,:,jj)=reshape(Policy_c(3+4*(pickc-1)),[1,N_a*N_r*N_S]); % aprimeL2ind
    Policy(5,:,jj)=reshape(Policy_c(4+4*(pickc-1)),[1,N_a*N_r*N_S]); % L2flag
end

% Currently Policy(3,:) is the midpoint, and Policy(4,:) the second layer index from 1 to n2long
% we switch the midpoint to 'lower grid point' and then have the second layer index counting 0:nshort+1 up from this.
adjust=(Policy(4,:,:)<1+n2short+1); % if second layer is choosing below midpoint
Policy(3,:,:)=Policy(3,:,:)-adjust; % lower grid point
Policy(4,:,:)=Policy(4,:,:)-(n2short+1)*(~adjust); % from 1 (lower grid point) to 1+n2short+1 (upper grid point)

end
