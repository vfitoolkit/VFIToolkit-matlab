function [V,Policy3,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_DC1_raw(V,n_d1,n_d2,n_a,n_z,n_semiz,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)

n_d=[n_d1,n_d2];
n_bothz=[n_semiz,n_z]; % These are the return function arguments

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=prod(n_d); % Needed for N_j when converting to form of Policy3
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);

% For semiz it turns out to be easier to go straight to constructing policy that stores d,d2,aprime seperately
Policy3=zeros(3,N_a,N_semiz*N_z,N_j,'gpuArray');
% THE THIRD OUTPUT is for vfoptions.localsearch, on a SEED sweep (vfoptions.localsearchseed, set by
% Step1): the aprime argmax FOR EACH (d1,d2), [N_d,N_a,N_bothz,N_j] with d1 fastest then d2 (the order
% of d_gridvals), as LocalSearch/..._LSseed_raw returns it. At the level-1 points that is maxindex1.
% Between them it is an EXTRA per-d1 max over the level-2 RHS (fold is d1 fastest, so reshape to
% [N_d1,maxgap+1,...]); when maxgap==0 it is loweredge. The max that sets V/Policy3 is NOT changed.
% Only built when asked for.
if nargout>2
    aprimeReferencePolicyNew=zeros(N_d,N_a,N_semiz*N_z,N_j,'gpuArray');
end

%%
special_n_d=[n_d1,ones(1,length(n_d2))];
d_gridvals=[repmat(d1_gridvals,N_d2,1),repelem(d2_gridvals,N_d1,1)];

d12_gridvals=permute(reshape(d_gridvals,[N_d1,N_d2,length(n_d1)+length(n_d2)]),[1,3,2]); % version to use when looping over d2

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

bothzind=shiftdim(gpuArray(0:1:N_bothz-1),-1);
bothzBind=shiftdim(gpuArray(0:1:N_bothz-1),-2);

% Preallocate
V_ford2_jj=zeros(N_a,N_semiz*N_z,N_d2,'gpuArray');
Policy_ford2_jj=zeros(N_a,N_semiz*N_z,N_d2,'gpuArray');
Policytemp=zeros(N_a,N_semiz*N_z,'gpuArray');

% n-Monotonicity
level1ii=round(linspace(1,n_a,vfoptions.level1n));
% level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;


% lowmemory=1 loops over bothz, inside the loop over d2, as ValueFnIter_FHorz_TPath_SingleStep_SemiExo_raw does
% (and as the fastOLG DC1 raw does). It is BIT-IDENTICAL to lowmemory=0 (V, Policy3 and the third output):
% only the return matrix is built per bothz; EV is the same matrix product, taken once per d2 and sliced. To
% keep the level-2 search set the same, the level-1 pass runs over every bothz first and keeps maxindex1 for
% all of them, so maxgap is the same max over (d1,bothz) as lowmemory=0 (a per-bothz maxgap, as the fastOLG
% DC1 raw uses, would give a different search set); then the level-2 pass runs per bothz.
if vfoptions.lowmemory>=2
    error('vfoptions.lowmemory=2 not supported with semi-exogenous states')
end
if vfoptions.lowmemory==1
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
end

% Temporarily save the time period of V that is being replaced
Vtemp_j=V(:,:,N_j);

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);



if vfoptions.lowmemory==0
    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);

        % n-Monotonicity
        ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d, n_bothz, d12c_gridvals, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,N_j), ReturnFnParamsCell,1);

        % First, we want aprime conditional on (d,1,a,z)
        [~,maxindex1]=max(ReturnMatrix_d2ii,[],2);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2]=max(reshape(ReturnMatrix_d2ii,[N_d1*N_a,vfoptions.level1n,N_bothz]),[],1);

        % Store
        V_ford2_jj(level1ii,:,d2_c)=shiftdim(Vtempii,1);
        Policy_ford2_jj(level1ii,:,d2_c)=shiftdim(maxindex2,1); % d,aprime
        if nargout>2
            aprimeReferencePolicyNew(N_d1*(d2_c-1)+(1:1:N_d1),level1ii,:,N_j)=reshape(maxindex1,[N_d1,vfoptions.level1n,N_bothz]); % seed reference, see top
        end

        % Second level based on monotonicity
        maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is n_d-by-1-by-n_z
                aprimeindexes=loweredge+(0:1:maxgap(ii));
                % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_z
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d, n_bothz, d12c_gridvals, reshape(a_grid(aprimeindexes),size(aprimeindexes)), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
                [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                V_ford2_jj(curraindex,:,d2_c)=shiftdim(Vtempii,1);
                dind=(rem(maxindex-1,N_d1)+1);
                allind=dind+N_d1*bothzind; % loweredge is n_d-by-1-by-1-by-n_z
                Policy_ford2_jj(curraindex,:,d2_c)=shiftdim(maxindex+N_d1*(reshape(loweredge(allind),size(maxindex))-1)); % loweredge(given the d and z)
                if nargout>2
                    [~,aprimeoffset]=max(reshape(ReturnMatrix_ii,[N_d1,maxgap(ii)+1,numel(curraindex),N_bothz]),[],2); % per-d1 max, see top
                    aprimeReferencePolicyNew(N_d1*(d2_c-1)+(1:1:N_d1),curraindex,:,N_j)=reshape(loweredge+aprimeoffset-1,[N_d1,numel(curraindex),N_bothz]);
                end
            else
                loweredge=maxindex1(:,1,ii,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d, n_bothz, d12c_gridvals, reshape(a_grid(loweredge),size(loweredge)), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,N_j), ReturnFnParamsCell,2);
                [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                V_ford2_jj(curraindex,:,d2_c)=shiftdim(Vtempii,1);
                dind=(rem(maxindex-1,N_d1)+1);
                allind=dind+N_d1*bothzind; % loweredge is n_d-by-1-by-1-by-n_z
                Policy_ford2_jj(curraindex,:,d2_c)=shiftdim(maxindex+N_d1*(reshape(loweredge(allind),size(maxindex))-1)); % loweredge(given the d and z)
                if nargout>2
                    aprimeReferencePolicyNew(N_d1*(d2_c-1)+(1:1:N_d1),curraindex,:,N_j)=repmat(reshape(loweredge,[N_d1,1,N_bothz]),1,numel(curraindex)); % one aprime per d, see top
                end
            end
        end
    end
elseif vfoptions.lowmemory==1
    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);

        % n-Monotonicity, level 1 per bothz; maxindex1 is kept for all bothz, for the joint maxgap
        maxindex1=zeros(N_d1,1,vfoptions.level1n,N_bothz,'gpuArray');
        for z_c=1:N_bothz
            z_val=bothz_gridvals_J(z_c,:,N_j);
            ReturnMatrix_d2iiz=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d, special_n_bothz, d12c_gridvals, a_grid, a_grid(level1ii), z_val, ReturnFnParamsCell,1);

            % First, we want aprime conditional on (d,1,a), for this z
            [~,maxindex1_z]=max(ReturnMatrix_d2iiz,[],2);
            maxindex1(:,1,:,z_c)=maxindex1_z;

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(ReturnMatrix_d2iiz,[N_d1*N_a,vfoptions.level1n]),[],1);

            % Store
            V_ford2_jj(level1ii,z_c,d2_c)=shiftdim(Vtempii,1);
            Policy_ford2_jj(level1ii,z_c,d2_c)=shiftdim(maxindex2,1); % d,aprime
            if nargout>2
                aprimeReferencePolicyNew(N_d1*(d2_c-1)+(1:1:N_d1),level1ii,z_c,N_j)=reshape(maxindex1_z,[N_d1,vfoptions.level1n]); % seed reference, see top
            end
        end

        % Second level based on monotonicity (maxgap over d1 and ALL bothz, as lowmemory=0)
        maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
            if maxgap(ii)>0
                for z_c=1:N_bothz
                    z_val=bothz_gridvals_J(z_c,:,N_j);
                    loweredge=min(maxindex1(:,1,ii,z_c),n_a-maxgap(ii)); % maxindex1(ii,z_c), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d-by-1
                    aprimeindexes=loweredge+(0:1:maxgap(ii));
                    % aprime possibilities are n_d-by-maxgap(ii)+1
                    ReturnMatrix_iiz=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d, special_n_bothz, d12c_gridvals, reshape(a_grid(aprimeindexes),size(aprimeindexes)), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, ReturnFnParamsCell,2);
                    [Vtempii,maxindex]=max(ReturnMatrix_iiz,[],1);
                    V_ford2_jj(curraindex,z_c,d2_c)=shiftdim(Vtempii,1);
                    dind=(rem(maxindex-1,N_d1)+1);
                    Policy_ford2_jj(curraindex,z_c,d2_c)=shiftdim(maxindex+N_d1*(reshape(loweredge(dind),size(maxindex))-1)); % loweredge(given the d)
                    if nargout>2
                        [~,aprimeoffset]=max(reshape(ReturnMatrix_iiz,[N_d1,maxgap(ii)+1,numel(curraindex)]),[],2); % per-d1 max, see top
                        aprimeReferencePolicyNew(N_d1*(d2_c-1)+(1:1:N_d1),curraindex,z_c,N_j)=reshape(loweredge+aprimeoffset-1,[N_d1,numel(curraindex)]);
                    end
                end
            else
                for z_c=1:N_bothz
                    z_val=bothz_gridvals_J(z_c,:,N_j);
                    loweredge=maxindex1(:,1,ii,z_c);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_iiz=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d, special_n_bothz, d12c_gridvals, reshape(a_grid(loweredge),size(loweredge)), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, ReturnFnParamsCell,2);
                    [Vtempii,maxindex]=max(ReturnMatrix_iiz,[],1);
                    V_ford2_jj(curraindex,z_c,d2_c)=shiftdim(Vtempii,1);
                    dind=(rem(maxindex-1,N_d1)+1);
                    Policy_ford2_jj(curraindex,z_c,d2_c)=shiftdim(maxindex+N_d1*(reshape(loweredge(dind),size(maxindex))-1)); % loweredge(given the d)
                    if nargout>2
                        aprimeReferencePolicyNew(N_d1*(d2_c-1)+(1:1:N_d1),curraindex,z_c,N_j)=repmat(reshape(loweredge,[N_d1,1]),1,numel(curraindex)); % one aprime per d, see top
                    end
                end
            end
        end
    end
end
% Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
[V_jj,maxindex]=max(V_ford2_jj,[],3); % max over d2
V(:,:,N_j)=V_jj;
Policy3(2,:,:,N_j)=shiftdim(maxindex,-1); % d2 is just maxindex
maxindex=reshape(maxindex,[N_a*N_semiz*N_z,1]); % This is the value of d that corresponds, make it this shape for addition just below
d1aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z)'+(N_a*N_semiz*N_z)*(maxindex-1)),[1,N_a,N_semiz*N_z]);
Policy3(1,:,:,N_j)=shiftdim(rem(d1aprime_ind-1,N_d1)+1,-1);
Policy3(3,:,:,N_j)=shiftdim(ceil(d1aprime_ind/N_d1),-1);


%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    VKronNext_j=Vtemp_j; % Has been presaved before it was replaced
    Vtemp_j=V(:,:,jj); % Grab this before it is replaced/updated

    EV=VKronNext_j;

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d12c_gridvals=d12_gridvals(:,:,d2_c);
            % Note: By definition V_Jplus1 does not depend on d2 (only aprime)
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj)); % reverse order

            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % sum over z', leaving a singular second dimension

            % n-Monotonicity
            ReturnMatrix_d2ii=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d, n_bothz, d12c_gridvals, a_grid, a_grid(level1ii), bothz_gridvals_J(:,:,jj), ReturnFnParamsCell,1);

            entireRHS_ii=ReturnMatrix_d2ii+DiscountFactorParamsVec*shiftdim(EV_d2,-1);

            % First, we want aprime conditional on (d,1,a,z)
            [~,maxindex1]=max(entireRHS_ii,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(entireRHS_ii,[N_d1*N_a,vfoptions.level1n,N_bothz]),[],1);

            % Store
            V_ford2_jj(level1ii,:,d2_c)=shiftdim(Vtempii,1);
            Policy_ford2_jj(level1ii,:,d2_c)=shiftdim(maxindex2,1); % d,aprime
            if nargout>2
                aprimeReferencePolicyNew(N_d1*(d2_c-1)+(1:1:N_d1),level1ii,:,jj)=reshape(maxindex1,[N_d1,vfoptions.level1n,N_bothz]); % seed reference, see top
            end

            % Second level based on monotonicity
            maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:),n_a-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d-by-1-by-n_z
                    aprimeindexes=loweredge+(0:1:maxgap(ii));
                    % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_z
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d, n_bothz, d12c_gridvals, reshape(a_grid(aprimeindexes),size(aprimeindexes)), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), ReturnFnParamsCell,2);
                    aprimez=aprimeindexes+N_a*bothzBind;
                    entireRHS_ii=ReturnMatrix_ii+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[N_d1*(maxgap(ii)+1),1,N_bothz]); % autoexpand level1iidiff(ii) in 2nd-dim
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford2_jj(curraindex,:,d2_c)=shiftdim(Vtempii,1);
                    dind=(rem(maxindex-1,N_d1)+1);
                    allind=dind+N_d1*bothzind; % loweredge is n_d-by-1-by-1-by-n_z
                    Policy_ford2_jj(curraindex,:,d2_c)=shiftdim(maxindex+N_d1*(reshape(loweredge(allind),size(maxindex))-1)); % loweredge(given the d and z)
                    if nargout>2
                        [~,aprimeoffset]=max(reshape(entireRHS_ii,[N_d1,maxgap(ii)+1,numel(curraindex),N_bothz]),[],2); % per-d1 max, see top
                        aprimeReferencePolicyNew(N_d1*(d2_c-1)+(1:1:N_d1),curraindex,:,jj)=reshape(loweredge+aprimeoffset-1,[N_d1,numel(curraindex),N_bothz]);
                    end
                else
                    loweredge=maxindex1(:,1,ii,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d, n_bothz, d12c_gridvals, reshape(a_grid(loweredge),size(loweredge)), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), bothz_gridvals_J(:,:,jj), ReturnFnParamsCell,2);
                    aprimez=loweredge+N_a*bothzBind;
                    entireRHS_ii=ReturnMatrix_ii+DiscountFactorParamsVec*reshape(EV_d2(aprimez),[N_d1,1,N_bothz]); % autoexpand level1iidiff(ii) in 2nd-dim
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford2_jj(curraindex,:,d2_c)=shiftdim(Vtempii,1);
                    dind=(rem(maxindex-1,N_d1)+1);
                    allind=dind+N_d1*bothzind; % loweredge is n_d-by-1-by-1-by-n_z
                    Policy_ford2_jj(curraindex,:,d2_c)=shiftdim(maxindex+N_d1*(reshape(loweredge(allind),size(maxindex))-1)); % loweredge(given the d and z)
                    if nargout>2
                        aprimeReferencePolicyNew(N_d1*(d2_c-1)+(1:1:N_d1),curraindex,:,jj)=repmat(reshape(loweredge,[N_d1,1,N_bothz]),1,numel(curraindex)); % one aprime per d, see top
                    end
                end
            end
        end
    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d12c_gridvals=d12_gridvals(:,:,d2_c);
            % Note: By definition V_Jplus1 does not depend on d2 (only aprime)
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj)); % reverse order

            % The same EV as lowmemory=0, for all bothz at once; sliced per bothz below
            EVinf=(EV==-Inf);
            EV_d2=EV;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % sum over z', leaving a singular second dimension

            % n-Monotonicity, level 1 per bothz; maxindex1 is kept for all bothz, for the joint maxgap
            maxindex1=zeros(N_d1,1,vfoptions.level1n,N_bothz,'gpuArray');
            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,jj);
                ReturnMatrix_d2iiz=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d, special_n_bothz, d12c_gridvals, a_grid, a_grid(level1ii), z_val, ReturnFnParamsCell,1);

                entireRHS_iiz=ReturnMatrix_d2iiz+DiscountFactorParamsVec*shiftdim(EV_d2(:,1,z_c),-1);

                % First, we want aprime conditional on (d,1,a), for this z
                [~,maxindex1_z]=max(entireRHS_iiz,[],2);
                maxindex1(:,1,:,z_c)=maxindex1_z;

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2]=max(reshape(entireRHS_iiz,[N_d1*N_a,vfoptions.level1n]),[],1);

                % Store
                V_ford2_jj(level1ii,z_c,d2_c)=shiftdim(Vtempii,1);
                Policy_ford2_jj(level1ii,z_c,d2_c)=shiftdim(maxindex2,1); % d,aprime
                if nargout>2
                    aprimeReferencePolicyNew(N_d1*(d2_c-1)+(1:1:N_d1),level1ii,z_c,jj)=reshape(maxindex1_z,[N_d1,vfoptions.level1n]); % seed reference, see top
                end
            end

            % Second level based on monotonicity (maxgap over d1 and ALL bothz, as lowmemory=0)
            maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=level1ii(ii)+1:1:level1ii(ii+1)-1;
                if maxgap(ii)>0
                    for z_c=1:N_bothz
                        z_val=bothz_gridvals_J(z_c,:,jj);
                        loweredge=min(maxindex1(:,1,ii,z_c),n_a-maxgap(ii)); % maxindex1(ii,z_c), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is n_d-by-1
                        aprimeindexes=loweredge+(0:1:maxgap(ii));
                        % aprime possibilities are n_d-by-maxgap(ii)+1
                        ReturnMatrix_iiz=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d, special_n_bothz, d12c_gridvals, reshape(a_grid(aprimeindexes),size(aprimeindexes)), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, ReturnFnParamsCell,2);
                        entireRHS_iiz=ReturnMatrix_iiz+DiscountFactorParamsVec*reshape(EV_d2(aprimeindexes+N_a*(z_c-1)),[N_d1*(maxgap(ii)+1),1]); % autoexpand level1iidiff(ii) in 2nd-dim
                        [Vtempii,maxindex]=max(entireRHS_iiz,[],1);
                        V_ford2_jj(curraindex,z_c,d2_c)=shiftdim(Vtempii,1);
                        dind=(rem(maxindex-1,N_d1)+1);
                        Policy_ford2_jj(curraindex,z_c,d2_c)=shiftdim(maxindex+N_d1*(reshape(loweredge(dind),size(maxindex))-1)); % loweredge(given the d)
                        if nargout>2
                            [~,aprimeoffset]=max(reshape(entireRHS_iiz,[N_d1,maxgap(ii)+1,numel(curraindex)]),[],2); % per-d1 max, see top
                            aprimeReferencePolicyNew(N_d1*(d2_c-1)+(1:1:N_d1),curraindex,z_c,jj)=reshape(loweredge+aprimeoffset-1,[N_d1,numel(curraindex)]);
                        end
                    end
                else
                    for z_c=1:N_bothz
                        z_val=bothz_gridvals_J(z_c,:,jj);
                        loweredge=maxindex1(:,1,ii,z_c);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_iiz=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d, special_n_bothz, d12c_gridvals, reshape(a_grid(loweredge),size(loweredge)), a_grid(level1ii(ii)+1:level1ii(ii+1)-1), z_val, ReturnFnParamsCell,2);
                        entireRHS_iiz=ReturnMatrix_iiz+DiscountFactorParamsVec*reshape(EV_d2(loweredge+N_a*(z_c-1)),[N_d1,1]); % autoexpand level1iidiff(ii) in 2nd-dim
                        [Vtempii,maxindex]=max(entireRHS_iiz,[],1);
                        V_ford2_jj(curraindex,z_c,d2_c)=shiftdim(Vtempii,1);
                        dind=(rem(maxindex-1,N_d1)+1);
                        Policy_ford2_jj(curraindex,z_c,d2_c)=shiftdim(maxindex+N_d1*(reshape(loweredge(dind),size(maxindex))-1)); % loweredge(given the d)
                        if nargout>2
                            aprimeReferencePolicyNew(N_d1*(d2_c-1)+(1:1:N_d1),curraindex,z_c,jj)=repmat(reshape(loweredge,[N_d1,1]),1,numel(curraindex)); % one aprime per d, see top
                        end
                    end
                end
            end
        end
    end
    % Now we just max over d2, and keep the policy that corresponded to that (including modify the policy to include the d2 decision)
    [V_jj,maxindex]=max(V_ford2_jj,[],3); % max over d2
    V(:,:,jj)=V_jj;
    Policy3(2,:,:,jj)=shiftdim(maxindex,-1); % d2 is just maxindex
    maxindex=reshape(maxindex,[N_a*N_semiz*N_z,1]); % This is the value of d that corresponds, make it this shape for addition just below
    d1aprime_ind=reshape(Policy_ford2_jj((1:1:N_a*N_semiz*N_z)'+(N_a*N_semiz*N_z)*(maxindex-1)),[1,N_a,N_semiz*N_z]);
    Policy3(1,:,:,jj)=shiftdim(rem(d1aprime_ind-1,N_d1)+1,-1);
    Policy3(3,:,:,jj)=shiftdim(ceil(d1aprime_ind/N_d1),-1);

end


end
