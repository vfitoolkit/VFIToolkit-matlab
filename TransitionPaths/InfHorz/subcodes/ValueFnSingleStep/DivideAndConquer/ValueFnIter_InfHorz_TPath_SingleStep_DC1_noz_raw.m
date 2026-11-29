function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_InfHorz_TPath_SingleStep_DC1_noz_raw(Vnext,n_d,n_a, d_gridvals, a_grid, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% Single Bellman step, divide-and-conquer (one endogenous state), with d, no z, no e.
% Vnext is [N_a,1]. No exogenous state to loop over, so vfoptions.lowmemory is ignored (everything at once).

N_d=prod(n_d);
N_a=prod(n_a);

V=zeros(N_a,1,'gpuArray');
Policy=zeros(N_a,1,'gpuArray'); %first dim indexes the optimal choice for d and aprime
% The THIRD OUTPUT, for vfoptions.localsearch, built only when asked for (a seed sweep): one aprime index per (d,a), the
% aprime argmax PER d, which the folded max over (d,aprime) below does not give. It is an extra max per d alongside the
% folded one, so the standard sweep (two outputs) is unchanged. See ValueFnIter_InfHorz_TPath_SingleStep_DC1_raw.
getref=(nargout>2);
if getref
    aprimeReferencePolicyNew=zeros(N_d,N_a,'gpuArray');
end

%%
% n-Monotonicity
level1ii=round(linspace(1,n_a,vfoptions.level1n));


%%
% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames);
DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames);
DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

% No shocks, so the expectation is just next period value fn
EV=Vnext; % [N_a,1], aprime-by-1
DiscountedEV=DiscountFactorParamsVec*shiftdim(EV,-1); % [1,N_a], 1-by-aprime — pre-discounted; broadcasts over d (and level1n)

% n-Monotonicity
ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_noz(ReturnFn, n_d, d_gridvals, a_grid, a_grid(level1ii), ReturnFnParamsCell,1); % [N_d,N_a,level1n], d-by-aprime-by-a

entireRHS_ii=ReturnMatrix_ii+DiscountedEV;

% First, we want aprime conditional on (d,1,a)
[~,maxindex1]=max(entireRHS_ii,[],2); % [N_d,1,level1n]

% Now, get and store the full (d,aprime)
[Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d*N_a,vfoptions.level1n]),[],1); % [1,level1n]

% Store
V(level1ii)=Vtempii';
Policy(level1ii)=maxindex2'; % d,aprime
if getref
    aprimeReferencePolicyNew(:,level1ii)=reshape(maxindex1,[N_d,vfoptions.level1n]); % maxindex1 is already the aprime argmax per d
end

% Attempt for improved version
maxgap=squeeze(max(maxindex1(:,1,2:end)-maxindex1(:,1,1:end-1),[],1)); % max over d
for ii=1:(vfoptions.level1n-1)
    curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
    if maxgap(ii)>0
        loweredge=min(maxindex1(:,1,ii),n_a-maxgap(ii)); % maxindex1(:,ii), but avoid going off top of grid when we add maxgap(ii) points
        % loweredge is n_d-by-1
        aprimeindexes=loweredge+(0:1:maxgap(ii));
        % aprime possibilities are n_d-by-maxgap(ii)+1
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_noz(ReturnFn, n_d, d_gridvals, reshape(a_grid(aprimeindexes),[N_d,maxgap(ii)+1]), a_grid(curraindex), ReturnFnParamsCell,2); % [N_d*(maxgap(ii)+1),npts]
        entireRHS_ii=ReturnMatrix_ii+reshape(DiscountedEV(aprimeindexes),[N_d*(maxgap(ii)+1),1]); % autoexpand level1iidiff(ii) in 2nd-dim
        [Vtempii,maxindex]=max(entireRHS_ii,[],1); % maxindex=d+N_d*(aprime-loweredge(d))
        V(curraindex)=Vtempii';
        dind=rem(maxindex(:)-1,N_d)+1; % column
        Policy(curraindex)=maxindex(:)+N_d*(loweredge(dind)-1); % loweredge(given the d)
        if getref
            [~,maxindex_d]=max(reshape(entireRHS_ii,[N_d,maxgap(ii)+1,length(curraindex)]),[],2); % over aprime, per d
            aprimeReferencePolicyNew(:,curraindex)=loweredge+reshape(maxindex_d,[N_d,length(curraindex)])-1;
        end
    else
        loweredge=maxindex1(:,1,ii);
        % Just use aprime(ii) for everything
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1_noz(ReturnFn, n_d, d_gridvals, a_grid(loweredge), a_grid(curraindex), ReturnFnParamsCell,2); % [N_d,npts]
        entireRHS_ii=ReturnMatrix_ii+reshape(DiscountedEV(loweredge),[N_d,1]); % autoexpand level1iidiff(ii) in 2nd-dim
        [Vtempii,maxindex]=max(entireRHS_ii,[],1); % maxindex=d
        V(curraindex)=Vtempii';
        dind=rem(maxindex(:)-1,N_d)+1; % column
        Policy(curraindex)=maxindex(:)+N_d*(loweredge(dind)-1); % loweredge(given the d)
        if getref
            % maxgap(ii)==0: a single aprime per d, so the reference is loweredge itself for every a in this interval
            aprimeReferencePolicyNew(:,curraindex)=repmat(loweredge,[1,length(curraindex)]);
        end
    end
end


%% Policy in transition paths
Policy=reshape(ind2sub_vec_homemade([n_d,n_a],Policy(:))',[length(n_d)+length(n_a),N_a]);


end
