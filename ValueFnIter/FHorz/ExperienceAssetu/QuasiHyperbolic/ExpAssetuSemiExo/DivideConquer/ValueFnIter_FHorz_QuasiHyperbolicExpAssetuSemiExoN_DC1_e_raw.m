function [Vtilde,Policy4,Valt,Policy4alt]=ValueFnIter_FHorz_QuasiHyperbolicExpAssetuSemiExoN_DC1_e_raw(n_d1,n_d2,n_d3,n_a1,n_a2,n_z,n_semiz,n_e,n_u,N_j, d12_gridvals, d2_gridvals, d3_grid, a1_gridvals, a2_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, u_gridvals, pi_z_J, pi_semiz_J, pi_e_J, pi_u, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions, beta0)
% Naive quasi-hyperbolic discounting + ExperienceAssetu + SemiExo, Divide-and-Conquer (DC1 over a1prime).
% d2 determines the experience asset a2, d3 determines the semi-exogenous state, a1 is the standard endogenous state.
% u is an i.i.d. shock on the experience-asset transition (aprimeFn=aprimeFn(d2,a2,u,...)), so
% a2primeIndex/a2primeProbs carry the u dimension; u is integrated out with pi_u inside EV before
% any discounting, so the dual touches only the discount factors, not the lottery.
% Naive: two fully independent maximisations,
%   Valt/Policy4alt maximise  F + beta*EV        (the exponential value; drives the backward recursion)
%   Vtilde/Policy4  maximise  F + beta0*beta*EV  (the QH-perceived value that is reported)
% Each maximisation is a full divide-and-conquer pass (its own maxindex1/maxgap/narrow band), and
% each has its own per-d3 store, so the max over d3 is also done twice.
% beta0 is received as a trailing input.
% d2 determines experience asset, d3 determines semi-exog state
% a is endogenous state, a2 is experience asset
% z is exogenous state, semiz is semi-exog state

n_bothz=[n_semiz,n_z]; % These are the return function arguments

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d12=N_d1*N_d2;
d2ind=repelem((1:1:N_d2)',N_d1,1); % [N_d12,1]; maps full d12-index to d2-component
N_d3=prod(n_d3);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_a=N_a1*N_a2;
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);
N_e=prod(n_e);
N_u=prod(n_u);

Valt=zeros(N_a,N_semiz*N_z,N_e,N_j,'gpuArray');
Vtilde=zeros(N_a,N_semiz*N_z,N_e,N_j,'gpuArray');
% For semiz it turns out to be easier to go straight to constructing policy that stores d1,d2,d3,a1prime seperately
Policy4alt=zeros(4,N_a,N_semiz*N_z,N_e,N_j,'gpuArray');
Policy4=zeros(4,N_a,N_semiz*N_z,N_e,N_j,'gpuArray');

pi_u=shiftdim(pi_u,-2); % put it into third dimension

%%
a2_gridvals=CreateGridvals(n_a2,a2_grid,1);

% For the return function we just want (I'm just guessing that as I need them N_j times it will be fractionally faster to put them together now)
n_d23=[n_d2,n_d3];
N_d=prod([n_d1,n_d2,n_d3]);
d_gridvals=[repmat(d12_gridvals,N_d3,1),repelem(CreateGridvals(n_d3,d3_grid,1),N_d12,1)];

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

if vfoptions.lowmemory==0
    % precompute
    eBind=shiftdim((0:1:N_e-1),-2); % already includes -1
else
    special_n_e=ones(1,length(n_e));
end

if vfoptions.lowmemory>1
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
    special_n_semiz=[n_semiz,ones(1,length(n_z))];
    semizind=shiftdim((0:1:N_semiz-1),-3); % already includes -1
    semizBind=shiftdim((0:1:N_semiz-1),-1); % already includes -1
else
    % precompute
    bothzind=shiftdim((0:1:N_bothz-1),-3); % already includes -1
    bothzBind=shiftdim((0:1:N_bothz-1),-1); % already includes -1
end

% Preallocate
V_ford3_alt=zeros(N_a,N_semiz*N_z,N_e,N_d3,'gpuArray');
V_ford3_tilde=zeros(N_a,N_semiz*N_z,N_e,N_d3,'gpuArray');
Policy_ford3_alt=zeros(N_a,N_semiz*N_z,N_e,N_d3,'gpuArray');
Policy_ford3_tilde=zeros(N_a,N_semiz*N_z,N_e,N_d3,'gpuArray');

% n-Monotonicity
level1ii=round(linspace(1,n_a1,vfoptions.level1n));
level1iidiff=level1ii(2:end)-level1ii(1:end-1)-1;

a2ind=gpuArray(shiftdim((0:1:N_a2-1),-2));

%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0

        % n-Monotonicity
        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,n_a1,vfoptions.level1n,n_a2,n_bothz,n_e, d_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1,0); % Level=1, Refine=0

        % First, we want a1prime conditional on (d,1,a)
        [~,maxindex1]=max(ReturnMatrix_ii,[],2);

        % Now, get and store the full (d,aprime)
        [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii,[N_d*N_a1,vfoptions.level1n*N_a2,N_bothz,N_e]),[],1);

        % Store
        curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
        Valt(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
        dind=rem(maxindex2-1,N_d)+1; % Do I need this shiftdim(), can probably delete all these
        d12_ind=rem(dind-1,N_d12)+1;
        Policy4alt(1,curraindex,:,:,N_j)=rem(d12_ind-1,N_d1)+1; % d1
        Policy4alt(2,curraindex,:,:,N_j)=ceil(d12_ind/N_d1); % d2
        Policy4alt(3,curraindex,:,:,N_j)=ceil(dind/N_d12); % d3
        Policy4alt(4,curraindex,:,:,N_j)=ceil(maxindex2/N_d); % d4

        % Attempt for improved version
        maxgap=squeeze(max(max(max(max(maxindex1(:,1,2:end,:,:,:)-maxindex1(:,1,1:end-1,:,:,:),[],6),[],5),[],4),[],1));
        for ii=1:(vfoptions.level1n-1)
            curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
            if maxgap(ii)>0
                loweredge=min(maxindex1(:,1,ii,:,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                a1primeindexes=loweredge+(0:1:maxgap(ii));
                % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_z-by-n_e
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,maxgap(ii)+1,level1iidiff(ii),n_a2,n_bothz,n_e, d_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,2,0); % Level=2, Refine=0
                [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                Valt(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
                % maxindex does not need reworking, as with expasset there is no a2prime
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                dind=(rem(maxindex-1,N_d)+1);
                a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                allind=dind+N_d*a2Bind+N_d*N_a2*bothzBind+N_d*N_a2*N_bothz*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_z-by-n_e
                d12_ind=rem(dind-1,N_d12)+1;
                Policy4alt(1,curraindex,:,:,N_j)=rem(d12_ind-1,N_d1)+1; % d1
                Policy4alt(2,curraindex,:,:,N_j)=ceil(d12_ind/N_d1); % d2
                Policy4alt(3,curraindex,:,:,N_j)=ceil(dind/N_d12); % d3
                Policy4alt(4,curraindex,:,:,N_j)=ceil(maxindex/N_d+loweredge(allind)-1); % d4
            else
                loweredge=maxindex1(:,1,ii,:,:,:);
                % Just use aprime(ii) for everything
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,1,level1iidiff(ii),n_a2,n_bothz,n_e, d_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j),ReturnFnParamsCell,2,0); % Level=2, Refine=0
                [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                Valt(curraindex,:,:,N_j)=shiftdim(Vtempii,1);
                % maxindex does not need reworking, as with expasset there is no a2prime
                %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                dind=(rem(maxindex-1,N_d)+1);
                a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                allind=dind+N_d*a2Bind+N_d*N_a2*bothzBind+N_d*N_a2*N_bothz*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                d12_ind=rem(dind-1,N_d12)+1;
                Policy4alt(1,curraindex,:,:,N_j)=rem(d12_ind-1,N_d1)+1; % d1
                Policy4alt(2,curraindex,:,:,N_j)=ceil(d12_ind/N_d1); % d2
                Policy4alt(3,curraindex,:,:,N_j)=ceil(dind/N_d12); % d3
                Policy4alt(4,curraindex,:,:,N_j)=ceil(maxindex/N_d+loweredge(allind)-1); % d4
            end
        end

    elseif vfoptions.lowmemory==1
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);

            % n-Monotonicity
            ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,n_a1,vfoptions.level1n,n_a2,n_bothz,special_n_e, d_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

            % First, we want a1prime conditional on (d,1,a)
            [~,maxindex1]=max(ReturnMatrix_ii,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii,[N_d*N_a1,vfoptions.level1n*N_a2,N_bothz]),[],1);

            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
            Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
            dind=rem(maxindex2-1,N_d)+1; % Do I need this shiftdim(), can probably delete all these
            d12_ind=rem(dind-1,N_d12)+1;
            Policy4alt(1,curraindex,:,e_c,N_j)=rem(d12_ind-1,N_d1)+1; % d1
            Policy4alt(2,curraindex,:,e_c,N_j)=ceil(d12_ind/N_d1); % d2
            Policy4alt(3,curraindex,:,e_c,N_j)=ceil(dind/N_d12); % d3
            Policy4alt(4,curraindex,:,e_c,N_j)=ceil(maxindex2/N_d); % d4

            % Attempt for improved version
            maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_z
                    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,maxgap(ii)+1,level1iidiff(ii),n_a2,n_bothz,special_n_e, d_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,2,0); % Level=2, Refine=0
                    [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                    Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                    % maxindex does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    dind=(rem(maxindex-1,N_d)+1);
                    a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                    allind=dind+N_d*a2Bind+N_d*N_a2*bothzBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_z
                    d12_ind=rem(dind-1,N_d12)+1;
                    Policy4alt(1,curraindex,:,e_c,N_j)=rem(d12_ind-1,N_d1)+1; % d1
                    Policy4alt(2,curraindex,:,e_c,N_j)=ceil(d12_ind/N_d1); % d2
                    Policy4alt(3,curraindex,:,e_c,N_j)=ceil(dind/N_d12); % d3
                    Policy4alt(4,curraindex,:,e_c,N_j)=ceil(maxindex/N_d+loweredge(allind)-1); % d4
                else
                    loweredge=maxindex1(:,1,ii,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,1,level1iidiff(ii),n_a2,n_bothz,special_n_e, d_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,2,0); % Level=2, Refine=0
                    [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                    Valt(curraindex,:,e_c,N_j)=shiftdim(Vtempii,1);
                    % maxindex does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    dind=(rem(maxindex-1,N_d)+1);
                    a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                    allind=dind+N_d*a2Bind+N_d*N_a2*bothzBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                    d12_ind=rem(dind-1,N_d12)+1;
                    Policy4alt(1,curraindex,:,e_c,N_j)=rem(d12_ind-1,N_d1)+1; % d1
                    Policy4alt(2,curraindex,:,e_c,N_j)=ceil(d12_ind/N_d1); % d2
                    Policy4alt(3,curraindex,:,e_c,N_j)=ceil(dind/N_d12); % d3
                    Policy4alt(4,curraindex,:,e_c,N_j)=ceil(maxindex/N_d+loweredge(allind)-1); % d4
                end
            end
        end
    elseif vfoptions.lowmemory==2
        for z_c=1:N_z
            zind=(1:1:N_semiz)+N_semiz*(z_c-1);
            z_val=bothz_gridvals_J(zind,:,N_j);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);

                % n-Monotonicity
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,n_a1,vfoptions.level1n,n_a2,special_n_semiz,special_n_e, d_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_val, e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

                % First, we want a1prime conditional on (d,1,a)
                [~,maxindex1]=max(ReturnMatrix_ii,[],2);

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii,[N_d*N_a1,vfoptions.level1n*N_a2,N_semiz]),[],1);

                % Store
                curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                Valt(curraindex,zind,e_c,N_j)=shiftdim(Vtempii,1);
                dind=rem(maxindex2-1,N_d)+1; % Do I need this shiftdim(), can probably delete all these
                d12_ind=rem(dind-1,N_d12)+1;
                Policy4alt(1,curraindex,zind,e_c,N_j)=rem(d12_ind-1,N_d1)+1; % d1
                Policy4alt(2,curraindex,zind,e_c,N_j)=ceil(d12_ind/N_d1); % d2
                Policy4alt(3,curraindex,zind,e_c,N_j)=ceil(dind/N_d12); % d3
                Policy4alt(4,curraindex,zind,e_c,N_j)=ceil(maxindex2/N_d); % d4

                % Attempt for improved version
                maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_semiz
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_semiz
                        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,maxgap(ii)+1,level1iidiff(ii),n_a2,special_n_semiz,special_n_e, d_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,2,0); % Level=2, Refine=0
                        [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                        Valt(curraindex,zind,e_c,N_j)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d)+1);
                        a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                        allind=dind+N_d*a2Bind+N_d*N_a2*semizBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_semiz
                        d12_ind=rem(dind-1,N_d12)+1;
                        Policy4alt(1,curraindex,zind,e_c,N_j)=rem(d12_ind-1,N_d1)+1; % d1
                        Policy4alt(2,curraindex,zind,e_c,N_j)=ceil(d12_ind/N_d1); % d2
                        Policy4alt(3,curraindex,zind,e_c,N_j)=ceil(dind/N_d12); % d3
                        Policy4alt(4,curraindex,zind,e_c,N_j)=ceil(maxindex/N_d+loweredge(allind)-1); % d4
                    else
                        loweredge=maxindex1(:,1,ii,:,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,1,level1iidiff(ii),n_a2,special_n_semiz,special_n_e, d_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,2,0); % Level=2, Refine=0
                        [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                        Valt(curraindex,zind,e_c,N_j)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d)+1);
                        a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                        allind=dind+N_d*a2Bind+N_d*N_a2*semizBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_semiz
                        d12_ind=rem(dind-1,N_d12)+1;
                        Policy4alt(1,curraindex,zind,e_c,N_j)=rem(d12_ind-1,N_d1)+1; % d1
                        Policy4alt(2,curraindex,zind,e_c,N_j)=ceil(d12_ind/N_d1); % d2
                        Policy4alt(3,curraindex,zind,e_c,N_j)=ceil(dind/N_d12); % d3
                        Policy4alt(4,curraindex,zind,e_c,N_j)=ceil(maxindex/N_d+loweredge(allind)-1); % d4
                    end
                end
            end
        end
    elseif vfoptions.lowmemory==3
        for z_c=1:N_bothz
            z_val=bothz_gridvals_J(z_c,:,N_j);

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);

                % n-Monotonicity
                ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,n_a1,vfoptions.level1n,n_a2,special_n_bothz,special_n_e, d_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_val, e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

                % First, we want a1prime conditional on (d,1,a)
                [~,maxindex1]=max(ReturnMatrix_ii,[],2);

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2]=max(reshape(ReturnMatrix_ii,[N_d*N_a1,vfoptions.level1n*N_a2]),[],1);

                % Store
                curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                dind=rem(maxindex2-1,N_d)+1; % Do I need this shiftdim(), can probably delete all these
                d12_ind=rem(dind-1,N_d12)+1;
                Policy4alt(1,curraindex,z_c,e_c,N_j)=rem(d12_ind-1,N_d1)+1; % d1
                Policy4alt(2,curraindex,z_c,e_c,N_j)=ceil(d12_ind/N_d1); % d2
                Policy4alt(3,curraindex,z_c,e_c,N_j)=ceil(dind/N_d12); % d3
                Policy4alt(4,curraindex,z_c,e_c,N_j)=ceil(maxindex2/N_d); % d4

                % Attempt for improved version
                maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2
                        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,maxgap(ii)+1,level1iidiff(ii),n_a2,special_n_bothz,special_n_e, d_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,2,0); % Level=2, Refine=0
                        [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                        Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d)+1);
                        a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                        allind=dind+N_d*a2Bind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2
                        d12_ind=rem(dind-1,N_d12)+1;
                        Policy4alt(1,curraindex,z_c,e_c,N_j)=rem(d12_ind-1,N_d1)+1; % d1
                        Policy4alt(2,curraindex,z_c,e_c,N_j)=ceil(d12_ind/N_d1); % d2
                        Policy4alt(3,curraindex,z_c,e_c,N_j)=ceil(dind/N_d12); % d3
                        Policy4alt(4,curraindex,z_c,e_c,N_j)=ceil(maxindex/N_d+loweredge(allind)-1); % d4
                    else
                        loweredge=maxindex1(:,1,ii,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_ii=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,n_d23,1,level1iidiff(ii),n_a2,special_n_bothz,special_n_e, d_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,2,0); % Level=2, Refine=0
                        [Vtempii,maxindex]=max(ReturnMatrix_ii,[],1);
                        Valt(curraindex,z_c,e_c,N_j)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d)+1);
                        a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                        allind=dind+N_d*a2Bind; % loweredge is n_d-by-1-by-1-by-n_a2
                        d12_ind=rem(dind-1,N_d12)+1;
                        Policy4alt(1,curraindex,z_c,e_c,N_j)=rem(d12_ind-1,N_d1)+1; % d1
                        Policy4alt(2,curraindex,z_c,e_c,N_j)=ceil(d12_ind/N_d1); % d2
                        Policy4alt(3,curraindex,z_c,e_c,N_j)=ceil(dind/N_d12); % d3
                        Policy4alt(4,curraindex,z_c,e_c,N_j)=ceil(maxindex/N_d+loweredge(allind)-1); % d4
                    end
                end
            end
        end
    end
    % Terminal period: no continuation, so the QH-perceived objects equal the exponential ones
    Vtilde(:,:,:,N_j)=Valt(:,:,:,N_j);
    Policy4(:,:,:,:,N_j)=Policy4alt(:,:,:,:,N_j);
else
    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,N_j);
    [a2primeIndex,a2primeProbs]=CreateExperienceAssetuFnMatrix(aprimeFn, n_d2, n_a2, n_u, d2_gridvals, a2_grid, u_gridvals, aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
    % Note: aprimeIndex is [N_d2,N_a2,N_u], whereas aprimeProbs is [N_d2,N_a2,N_u]

    aprimeIndex=repelem((1:1:N_a1)',N_d2,N_a2)+N_a1*repmat((a2primeIndex-1),N_a1,1); % [N_d2*N_a1,N_a2,N_u]
    aprimeplus1Index=repelem((1:1:N_a1)',N_d2,N_a2)+N_a1*repmat(a2primeIndex,N_a1,1); % [N_d2*N_a1,N_a2,N_u]
    aprimeProbs=repmat(a2primeProbs,N_a1,1,1,N_bothz);  % [N_d2*N_a1,N_a2,N_u,N_bothz]

    % Using V_Jplus1
    EVpre=sum(reshape(vfoptions.V_Jplus1,[N_a,N_bothz,N_e]).*shiftdim(pi_e_J(:,N_j+1),-2),3);    % First, switch V_Jplus1 into Kron form

    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    if vfoptions.lowmemory==0
        for d3_c=1:N_d3
            d123_gridvals=[d12_gridvals,d3_grid(d3_c).*ones(N_d12,1)];
            % Note: By definition V_Jplus1 does not depend on d (only aprime)
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d3_c,N_j));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]); % contract over z', leaving a singular second dimension

            % Switch EV from being in terms of aprime to being in terms of d and a
            EV1=reshape(EV(aprimeIndex,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the lower aprime
            EV2=reshape(EV(aprimeplus1Index,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the upper aprime

            % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
            skipinterp=(EV1==EV2);
            aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
            aprimeProbs_d3(skipinterp)=0; % effectively skips interpolation

            % Apply the aprimeProbs
            EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % probability of lower grid point+ probability of upper grid point
            EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            % Already applied the probabilities from interpolating onto grid
            EV=squeeze(sum((EV.*pi_u),3)); % (d2,a1prime,a2,bothz)

            DiscountedEV_alt=beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]); % (d2,a1prime,1,a2,zprime); d1-dim is implicit singleton, broadcasts at use sites   % exponential
            DiscountedEV_tilde=beta0beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]);   % QH-perceived

            % n-Monotonicity
            ReturnMatrix_ii_d3=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,vfoptions.level1n,n_a2,n_bothz,n_e, d123_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,1,0); % Level=1, Refine=0

            % Valt (beta): the exponential value

            entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_alt,N_d1,1);

            % First, we want a1prime conditional on (d,1,a)
            [~,maxindex1]=max(entireRHS_ii_d3,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2,N_bothz,N_e]),[],1);

            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
            V_ford3_alt(curraindex,:,:,d3_c)=shiftdim(Vtempii,1);
            Policy_ford3_alt(curraindex,:,:,d3_c)=shiftdim(maxindex2alt,1);

            % Attempt for improved version
            maxgap_V=squeeze(max(max(max(max(maxindex1(:,1,2:end,:,:,:)-maxindex1(:,1,1:end-1,:,:,:),[],6),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                if maxgap_V(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                    a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                    % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2-by-n_z-by-n_e
                    ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap_V(ii)+1,level1iidiff(ii),n_a2,n_bothz,n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,maxgap_V+1,1,N_a2,N_bothz,N_e]; linear index into DiscountedEV_alt [N_d2,N_a1,1,N_a2,N_bothz]
                    entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_alt(d2aprimez),[N_d12*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2,N_bothz,N_e]);
                    [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                    V_ford3_alt(curraindex,:,:,d3_c)=shiftdim(Vtempii,1);
                    % maxindexalt does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                    dindalt=(rem(maxindexalt-1,N_d12)+1);
                    a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                    allindalt=dindalt+N_d12*a2Bind+N_d12*N_a2*bothzBind+N_d12*N_a2*N_bothz*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_z-by-n_e
                    Policy_ford3_alt(curraindex,:,:,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                else
                    loweredge=maxindex1(:,1,ii,:,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,n_bothz,n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,1,1,N_a2,N_bothz,N_e]; linear index into DiscountedEV_alt [N_d2,N_a1,1,N_a2,N_bothz]
                    entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_alt(d2aprimez),[N_d12,level1iidiff(ii)*N_a2,N_bothz,N_e]);
                    [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                    V_ford3_alt(curraindex,:,:,d3_c)=shiftdim(Vtempii,1);
                    % maxindexalt does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                    dindalt=(rem(maxindexalt-1,N_d12)+1);
                    a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                    allindalt=dindalt+N_d12*a2Bind+N_d12*N_a2*bothzBind+N_d12*N_a2*N_bothz*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                    Policy_ford3_alt(curraindex,:,:,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                end
            end

            % Vtilde (beta0*beta): the QH-perceived value

            entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_tilde,N_d1,1);

            % First, we want a1prime conditional on (d,1,a)
            [~,maxindex1]=max(entireRHS_ii_d3,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2,N_bothz,N_e]),[],1);

            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
            V_ford3_tilde(curraindex,:,:,d3_c)=shiftdim(Vtempii,1);
            Policy_ford3_tilde(curraindex,:,:,d3_c)=shiftdim(maxindex2,1);

            % Attempt for improved version
            maxgap=squeeze(max(max(max(max(maxindex1(:,1,2:end,:,:,:)-maxindex1(:,1,1:end-1,:,:,:),[],6),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_z-by-n_e
                    ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap(ii)+1,level1iidiff(ii),n_a2,n_bothz,n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,maxgap+1,1,N_a2,N_bothz,N_e]; linear index into DiscountedEV_tilde [N_d2,N_a1,1,N_a2,N_bothz]
                    entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_tilde(d2aprimez),[N_d12*(maxgap(ii)+1),level1iidiff(ii)*N_a2,N_bothz,N_e]);
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford3_tilde(curraindex,:,:,d3_c)=shiftdim(Vtempii,1);
                    % maxindex does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    dind=(rem(maxindex-1,N_d12)+1);
                    a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                    allind=dind+N_d12*a2Bind+N_d12*N_a2*bothzBind+N_d12*N_a2*N_bothz*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_z-by-n_e
                    Policy_ford3_tilde(curraindex,:,:,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                else
                    loweredge=maxindex1(:,1,ii,:,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,n_bothz,n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,1,1,N_a2,N_bothz,N_e]; linear index into DiscountedEV_tilde [N_d2,N_a1,1,N_a2,N_bothz]
                    entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_tilde(d2aprimez),[N_d12,level1iidiff(ii)*N_a2,N_bothz,N_e]);
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford3_tilde(curraindex,:,:,d3_c)=shiftdim(Vtempii,1);
                    % maxindex does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    dind=(rem(maxindex-1,N_d12)+1);
                    a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                    allind=dind+N_d12*a2Bind+N_d12*N_a2*bothzBind+N_d12*N_a2*N_bothz*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                    Policy_ford3_tilde(curraindex,:,:,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                end
            end
        end


    elseif vfoptions.lowmemory==1
        for d3_c=1:N_d3
            d123_gridvals=[d12_gridvals,d3_grid(d3_c).*ones(N_d12,1)];
            % Note: By definition V_Jplus1 does not depend on d (only aprime)
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d3_c,N_j));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]); % contract over z', leaving a singular second dimension

            % Switch EV from being in terms of aprime to being in terms of d and a
            EV1=reshape(EV(aprimeIndex,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the lower aprime
            EV2=reshape(EV(aprimeplus1Index,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the upper aprime

            % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
            skipinterp=(EV1==EV2);
            aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
            aprimeProbs_d3(skipinterp)=0; % effectively skips interpolation

            % Apply the aprimeProbs
            EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % probability of lower grid point+ probability of upper grid point
            EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            % Already applied the probabilities from interpolating onto grid
            EV=squeeze(sum((EV.*pi_u),3)); % (d2,a1prime,a2,bothz)

            DiscountedEV_alt=beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]); % (d2,a1prime,1,a2,zprime); d1-dim is implicit singleton, broadcasts at use sites   % exponential
            DiscountedEV_tilde=beta0beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]);   % QH-perceived

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);

                % n-Monotonicity
                ReturnMatrix_ii_d3=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,vfoptions.level1n,n_a2,n_bothz,special_n_e, d123_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

                % Valt (beta): the exponential value

                entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_alt,N_d1,1);

                % First, we want a1prime conditional on (d,1,a)
                [~,maxindex1]=max(entireRHS_ii_d3,[],2);

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2,N_bothz]),[],1);

                % Store
                curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                V_ford3_alt(curraindex,:,e_c,d3_c)=shiftdim(Vtempii,1);
                Policy_ford3_alt(curraindex,:,e_c,d3_c)=shiftdim(maxindex2alt,1);

                % Attempt for improved version
                maxgap_V=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                    if maxgap_V(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                        % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z
                        a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                        % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2-by-n_z
                        ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap_V(ii)+1,level1iidiff(ii),n_a2,n_bothz,special_n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprimez=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,maxgap_V+1,1,N_a2,N_bothz]; linear index into DiscountedEV_alt [N_d2,N_a1,1,N_a2,N_bothz]
                        entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_alt(d2aprimez),[N_d12*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2,N_bothz]);
                        [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                        V_ford3_alt(curraindex,:,e_c,d3_c)=shiftdim(Vtempii,1);
                        % maxindexalt does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                        dindalt=(rem(maxindexalt-1,N_d12)+1);
                        a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                        allindalt=dindalt+N_d12*a2Bind+N_d12*N_a2*bothzBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_z
                        Policy_ford3_alt(curraindex,:,e_c,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                    else
                        loweredge=maxindex1(:,1,ii,:,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,n_bothz,special_n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprimez=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,1,1,N_a2,N_bothz]; linear index into DiscountedEV_alt [N_d2,N_a1,1,N_a2,N_bothz]
                        entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_alt(d2aprimez),[N_d12,level1iidiff(ii)*N_a2,N_bothz]);
                        [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                        V_ford3_alt(curraindex,:,e_c,d3_c)=shiftdim(Vtempii,1);
                        % maxindexalt does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                        dindalt=(rem(maxindexalt-1,N_d12)+1);
                        a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                        allindalt=dindalt+N_d12*a2Bind+N_d12*N_a2*bothzBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                        Policy_ford3_alt(curraindex,:,e_c,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                    end
                end

                % Vtilde (beta0*beta): the QH-perceived value

                entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_tilde,N_d1,1);

                % First, we want a1prime conditional on (d,1,a)
                [~,maxindex1]=max(entireRHS_ii_d3,[],2);

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2,N_bothz]),[],1);

                % Store
                curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                V_ford3_tilde(curraindex,:,e_c,d3_c)=shiftdim(Vtempii,1);
                Policy_ford3_tilde(curraindex,:,e_c,d3_c)=shiftdim(maxindex2,1);

                % Attempt for improved version
                maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_z
                        ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap(ii)+1,level1iidiff(ii),n_a2,n_bothz,special_n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprimez=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,maxgap+1,1,N_a2,N_bothz]; linear index into DiscountedEV_tilde [N_d2,N_a1,1,N_a2,N_bothz]
                        entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_tilde(d2aprimez),[N_d12*(maxgap(ii)+1),level1iidiff(ii)*N_a2,N_bothz]);
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        V_ford3_tilde(curraindex,:,e_c,d3_c)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d12)+1);
                        a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                        allind=dind+N_d12*a2Bind+N_d12*N_a2*bothzBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_z
                        Policy_ford3_tilde(curraindex,:,e_c,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                    else
                        loweredge=maxindex1(:,1,ii,:,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,n_bothz,special_n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprimez=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,1,1,N_a2,N_bothz]; linear index into DiscountedEV_tilde [N_d2,N_a1,1,N_a2,N_bothz]
                        entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_tilde(d2aprimez),[N_d12,level1iidiff(ii)*N_a2,N_bothz]);
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        V_ford3_tilde(curraindex,:,e_c,d3_c)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d12)+1);
                        a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                        allind=dind+N_d12*a2Bind+N_d12*N_a2*bothzBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                        Policy_ford3_tilde(curraindex,:,e_c,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                    end
                end
            end
        end

    elseif vfoptions.lowmemory==2
        for d3_c=1:N_d3
            d123_gridvals=[d12_gridvals,d3_grid(d3_c).*ones(N_d12,1)];
            % Note: By definition V_Jplus1 does not depend on d (only aprime)
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d3_c,N_j));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]); % contract over z', leaving a singular second dimension

            % Switch EV from being in terms of aprime to being in terms of d and a
            EV1=reshape(EV(aprimeIndex,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the lower aprime
            EV2=reshape(EV(aprimeplus1Index,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the upper aprime

            % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
            skipinterp=(EV1==EV2);
            aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
            aprimeProbs_d3(skipinterp)=0; % effectively skips interpolation

            % Apply the aprimeProbs
            EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % probability of lower grid point+ probability of upper grid point
            EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            % Already applied the probabilities from interpolating onto grid
            EV=squeeze(sum((EV.*pi_u),3)); % (d2,a1prime,a2,bothz)

            DiscountedEV_alt=beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]); % (d2,a1prime,1,a2,zprime); d1-dim is implicit singleton, broadcasts at use sites   % exponential
            DiscountedEV_tilde=beta0beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]);   % QH-perceived

            for z_c=1:N_z
                zind=(1:1:N_semiz)+N_semiz*(z_c-1);
                z_val=bothz_gridvals_J(zind,:,N_j);
                DiscountedEV_z_alt=DiscountedEV_alt(:,:,:,:,zind);
                DiscountedEV_z_tilde=DiscountedEV_tilde(:,:,:,:,zind);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);

                    % n-Monotonicity
                    ReturnMatrix_ii_d3=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,vfoptions.level1n,n_a2,special_n_semiz,special_n_e, d123_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_val, e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

                    % Valt (beta): the exponential value

                    entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_z_alt,N_d1,1);

                    % First, we want a1prime conditional on (d,1,a)
                    [~,maxindex1]=max(entireRHS_ii_d3,[],2);

                    % Now, get and store the full (d,aprime)
                    [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2,N_semiz]),[],1);

                    % Store
                    curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                    V_ford3_alt(curraindex,zind,e_c,d3_c)=shiftdim(Vtempii,1);
                    Policy_ford3_alt(curraindex,zind,e_c,d3_c)=shiftdim(maxindex2alt,1);

                    % Attempt for improved version
                    maxgap_V=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                        if maxgap_V(ii)>0
                            loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                            % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_semiz
                            a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                            % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2-by-n_semiz
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap_V(ii)+1,level1iidiff(ii),n_a2,special_n_semiz,special_n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprimez=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*semizind; % [N_d12,maxgap_V+1,1,N_a2,N_semiz]; linear index into DiscountedEV_z_alt [N_d2,N_a1,1,N_a2,N_semiz]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_alt(d2aprimez),[N_d12*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2,N_semiz]);
                            [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                            V_ford3_alt(curraindex,zind,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindexalt does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                            dindalt=(rem(maxindexalt-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allindalt=dindalt+N_d12*a2Bind+N_d12*N_a2*semizBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_semiz
                            Policy_ford3_alt(curraindex,zind,e_c,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                        else
                            loweredge=maxindex1(:,1,ii,:,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,special_n_semiz,special_n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprimez=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*semizind; % [N_d12,1,1,N_a2,N_semiz]; linear index into DiscountedEV_z_alt [N_d2,N_a1,1,N_a2,N_semiz]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_alt(d2aprimez),[N_d12,level1iidiff(ii)*N_a2,N_semiz]);
                            [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                            V_ford3_alt(curraindex,zind,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindexalt does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                            dindalt=(rem(maxindexalt-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allindalt=dindalt+N_d12*a2Bind+N_d12*N_a2*semizBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_semiz
                            Policy_ford3_alt(curraindex,zind,e_c,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                        end
                    end

                    % Vtilde (beta0*beta): the QH-perceived value

                    entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_z_tilde,N_d1,1);

                    % First, we want a1prime conditional on (d,1,a)
                    [~,maxindex1]=max(entireRHS_ii_d3,[],2);

                    % Now, get and store the full (d,aprime)
                    [Vtempii,maxindex2]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2,N_semiz]),[],1);

                    % Store
                    curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                    V_ford3_tilde(curraindex,zind,e_c,d3_c)=shiftdim(Vtempii,1);
                    Policy_ford3_tilde(curraindex,zind,e_c,d3_c)=shiftdim(maxindex2,1);

                    % Attempt for improved version
                    maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_semiz
                            a1primeindexes=loweredge+(0:1:maxgap(ii));
                            % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_semiz
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap(ii)+1,level1iidiff(ii),n_a2,special_n_semiz,special_n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprimez=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*semizind; % [N_d12,maxgap+1,1,N_a2,N_semiz]; linear index into DiscountedEV_z_tilde [N_d2,N_a1,1,N_a2,N_semiz]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_tilde(d2aprimez),[N_d12*(maxgap(ii)+1),level1iidiff(ii)*N_a2,N_semiz]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford3_tilde(curraindex,zind,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindex does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                            dind=(rem(maxindex-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allind=dind+N_d12*a2Bind+N_d12*N_a2*semizBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_semiz
                            Policy_ford3_tilde(curraindex,zind,e_c,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                        else
                            loweredge=maxindex1(:,1,ii,:,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,special_n_semiz,special_n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprimez=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*semizind; % [N_d12,1,1,N_a2,N_semiz]; linear index into DiscountedEV_z_tilde [N_d2,N_a1,1,N_a2,N_semiz]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_tilde(d2aprimez),[N_d12,level1iidiff(ii)*N_a2,N_semiz]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford3_tilde(curraindex,zind,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindex does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                            dind=(rem(maxindex-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allind=dind+N_d12*a2Bind+N_d12*N_a2*semizBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_semiz
                            Policy_ford3_tilde(curraindex,zind,e_c,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                        end
                    end
                end
            end
        end

    elseif vfoptions.lowmemory==3
        for d3_c=1:N_d3
            d123_gridvals=[d12_gridvals,d3_grid(d3_c).*ones(N_d12,1)];
            % Note: By definition V_Jplus1 does not depend on d2 (only aprime)
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d3_c,N_j));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]); % contract over z', leaving a singular second dimension

            % Switch EV from being in terms of aprime to being in terms of d and a
            EV1=reshape(EV(aprimeIndex,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the lower aprime
            EV2=reshape(EV(aprimeplus1Index,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the upper aprime

            % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
            skipinterp=(EV1==EV2);
            aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
            aprimeProbs_d3(skipinterp)=0; % effectively skips interpolation

            % Apply the aprimeProbs
            EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % probability of lower grid point+ probability of upper grid point
            EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            % Already applied the probabilities from interpolating onto grid
            EV=squeeze(sum((EV.*pi_u),3)); % (d2,a1prime,a2,bothz)

            DiscountedEV_alt=beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]); % (d2,a1prime,1,a2,zprime); d1-dim is implicit singleton, broadcasts at use sites   % exponential
            DiscountedEV_tilde=beta0beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]);   % QH-perceived

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                DiscountedEV_z_alt=DiscountedEV_alt(:,:,:,:,z_c);
                DiscountedEV_z_tilde=DiscountedEV_tilde(:,:,:,:,z_c);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,N_j);

                    % n-Monotonicity
                    ReturnMatrix_ii_d3=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,vfoptions.level1n,n_a2,special_n_bothz,special_n_e, d123_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_val, e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

                    % Valt (beta): the exponential value

                    entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_z_alt,N_d1,1);

                    % First, we want a1prime conditional on (d,1,a)
                    [~,maxindex1]=max(entireRHS_ii_d3,[],2);

                    % Now, get and store the full (d,aprime)
                    [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2]),[],1);

                    % Store
                    curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                    V_ford3_alt(curraindex,z_c,e_c,d3_c)=shiftdim(Vtempii,1);
                    Policy_ford3_alt(curraindex,z_c,e_c,d3_c)=shiftdim(maxindex2alt,1);

                    % Attempt for improved version
                    maxgap_V=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                        if maxgap_V(ii)>0
                            loweredge=min(maxindex1(:,1,ii,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                            % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                            a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                            % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap_V(ii)+1,level1iidiff(ii),n_a2,special_n_bothz,special_n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprime=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind; % [N_d12,maxgap_V+1,1,N_a2]; linear index into DiscountedEV_z_alt [N_d2,N_a1,1,N_a2]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_alt(d2aprime),[N_d12*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2]);
                            [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                            V_ford3_alt(curraindex,z_c,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindexalt does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                            dindalt=(rem(maxindexalt-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allindalt=dindalt+N_d12*a2Bind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2
                            Policy_ford3_alt(curraindex,z_c,e_c,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                        else
                            loweredge=maxindex1(:,1,ii,:,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,special_n_bothz,special_n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprime=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind; % [N_d12,1,1,N_a2]; linear index into DiscountedEV_z_alt [N_d2,N_a1,1,N_a2]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_alt(d2aprime),[N_d12,level1iidiff(ii)*N_a2]);
                            [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                            V_ford3_alt(curraindex,z_c,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindexalt does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                            dindalt=(rem(maxindexalt-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allindalt=dindalt+N_d12*a2Bind; % loweredge is n_d-by-1-by-1-by-n_a2
                            Policy_ford3_alt(curraindex,z_c,e_c,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                        end
                    end

                    % Vtilde (beta0*beta): the QH-perceived value

                    entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_z_tilde,N_d1,1);

                    % First, we want a1prime conditional on (d,1,a)
                    [~,maxindex1]=max(entireRHS_ii_d3,[],2);

                    % Now, get and store the full (d,aprime)
                    [Vtempii,maxindex2]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2]),[],1);

                    % Store
                    curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                    V_ford3_tilde(curraindex,z_c,e_c,d3_c)=shiftdim(Vtempii,1);
                    Policy_ford3_tilde(curraindex,z_c,e_c,d3_c)=shiftdim(maxindex2,1);

                    % Attempt for improved version
                    maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(:,1,ii,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                            a1primeindexes=loweredge+(0:1:maxgap(ii));
                            % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap(ii)+1,level1iidiff(ii),n_a2,special_n_bothz,special_n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprime=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind; % [N_d12,maxgap+1,1,N_a2]; linear index into DiscountedEV_z_tilde [N_d2,N_a1,1,N_a2]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_tilde(d2aprime),[N_d12*(maxgap(ii)+1),level1iidiff(ii)*N_a2]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford3_tilde(curraindex,z_c,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindex does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                            dind=(rem(maxindex-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allind=dind+N_d12*a2Bind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2
                            Policy_ford3_tilde(curraindex,z_c,e_c,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                        else
                            loweredge=maxindex1(:,1,ii,:,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,special_n_bothz,special_n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprime=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind; % [N_d12,1,1,N_a2]; linear index into DiscountedEV_z_tilde [N_d2,N_a1,1,N_a2]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_tilde(d2aprime),[N_d12,level1iidiff(ii)*N_a2]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford3_tilde(curraindex,z_c,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindex does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                            dind=(rem(maxindex-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allind=dind+N_d12*a2Bind; % loweredge is n_d-by-1-by-1-by-n_a2
                            Policy_ford3_tilde(curraindex,z_c,e_c,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                        end
                    end
                end
            end
        end
    end

    % Max over d3 (alt: beta -- the exponential pass)
    [V_jj,maxindex]=max(V_ford3_alt,[],4); % max over d2
    Valt(:,:,:,N_j)=V_jj;
    Policy4alt(3,:,:,:,N_j)=shiftdim(maxindex,-1); % d3 is just maxindex
    maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
    d12a1prime_ind=reshape(Policy_ford3_alt((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
    d12_ind=rem(d12a1prime_ind-1,N_d12)+1;
    Policy4alt(1,:,:,:,N_j)=rem(d12_ind-1,N_d1)+1; % d1
    Policy4alt(2,:,:,:,N_j)=ceil(d12_ind/N_d1); % d2
    Policy4alt(4,:,:,:,N_j)=ceil(d12a1prime_ind/N_d12); % a1prime

    % Max over d3 (tilde: beta0*beta -- the QH-perceived pass)
    [V_jj,maxindex]=max(V_ford3_tilde,[],4); % max over d2
    Vtilde(:,:,:,N_j)=V_jj;
    Policy4(3,:,:,:,N_j)=shiftdim(maxindex,-1); % d3 is just maxindex
    maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
    d12a1prime_ind=reshape(Policy_ford3_tilde((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
    d12_ind=rem(d12a1prime_ind-1,N_d12)+1;
    Policy4(1,:,:,:,N_j)=rem(d12_ind-1,N_d1)+1; % d1
    Policy4(2,:,:,:,N_j)=ceil(d12_ind/N_d1); % d2
    Policy4(4,:,:,:,N_j)=ceil(d12a1prime_ind/N_d12); % a1prime
end

%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end


    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [a2primeIndex,a2primeProbs]=CreateExperienceAssetuFnMatrix(aprimeFn, n_d2, n_a2, n_u, d2_gridvals, a2_grid, u_gridvals, aprimeFnParamsVec,2); % Note, is actually aprime_grid (but a_grid is anyway same for all ages)
    % Note: aprimeIndex is [N_d2,N_a2,N_u], whereas aprimeProbs is [N_d2,N_a2,N_u]

    aprimeIndex=repelem((1:1:N_a1)',N_d2,N_a2)+N_a1*repmat((a2primeIndex-1),N_a1,1); % [N_d2*N_a1,N_a2,N_u]
    aprimeplus1Index=repelem((1:1:N_a1)',N_d2,N_a2)+N_a1*repmat(a2primeIndex,N_a1,1); % [N_d2*N_a1,N_a2,N_u]
    aprimeProbs=repmat(a2primeProbs,N_a1,1,1,N_bothz);  % [N_d2*N_a1,N_a2,N_u,N_bothz]

    EVpre=sum(Valt(:,:,:,jj+1).*shiftdim(pi_e_J(:,jj+1),-2),3);

    if vfoptions.lowmemory==0
        for d3_c=1:N_d3
            d123_gridvals=[d12_gridvals,d3_grid(d3_c).*ones(N_d12,1)];
            % Note: By definition V_Jplus1 does not depend on d (only aprime)
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d3_c,jj));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]); % contract over z', leaving a singular second dimension

            % Switch EV from being in terms of aprime to being in terms of d and a
            EV1=reshape(EV(aprimeIndex,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the lower aprime
            EV2=reshape(EV(aprimeplus1Index,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the upper aprime

            % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
            skipinterp=(EV1==EV2);
            aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
            aprimeProbs_d3(skipinterp)=0; % effectively skips interpolation

            % Apply the aprimeProbs
            EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % probability of lower grid point+ probability of upper grid point
            EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            % Already applied the probabilities from interpolating onto grid
            EV=squeeze(sum((EV.*pi_u),3)); % (d2,a1prime,a2,bothz)

            DiscountedEV_alt=beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]); % (d2,a1prime,1,a2,zprime); d1-dim is implicit singleton, broadcasts at use sites   % exponential
            DiscountedEV_tilde=beta0beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]);   % QH-perceived

            % n-Monotonicity
            ReturnMatrix_ii_d3=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,vfoptions.level1n,n_a2,n_bothz,n_e, d123_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,1,0); % Level=1, Refine=0

            % Valt (beta): the exponential value

            entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_alt,N_d1,1);

            % First, we want a1prime conditional on (d,1,a)
            [~,maxindex1]=max(entireRHS_ii_d3,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2,N_bothz,N_e]),[],1);

            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
            V_ford3_alt(curraindex,:,:,d3_c)=shiftdim(Vtempii,1);
            Policy_ford3_alt(curraindex,:,:,d3_c)=shiftdim(maxindex2alt,1);

            % Attempt for improved version
            maxgap_V=squeeze(max(max(max(max(maxindex1(:,1,2:end,:,:,:)-maxindex1(:,1,1:end-1,:,:,:),[],6),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                if maxgap_V(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                    a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                    % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2-by-n_z-by-n_e
                    ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap_V(ii)+1,level1iidiff(ii),n_a2,n_bothz,n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,maxgap_V+1,1,N_a2,N_bothz,N_e]; linear index into DiscountedEV_alt [N_d2,N_a1,1,N_a2,N_bothz]
                    entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_alt(d2aprimez),[N_d12*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2,N_bothz,N_e]);
                    [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                    V_ford3_alt(curraindex,:,:,d3_c)=shiftdim(Vtempii,1);
                    % maxindexalt does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                    dindalt=(rem(maxindexalt-1,N_d12)+1);
                    a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                    allindalt=dindalt+N_d12*a2Bind+N_d12*N_a2*bothzBind+N_d12*N_a2*N_bothz*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_z-by-n_e
                    Policy_ford3_alt(curraindex,:,:,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                else
                    loweredge=maxindex1(:,1,ii,:,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,n_bothz,n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,1,1,N_a2,N_bothz,N_e]; linear index into DiscountedEV_alt [N_d2,N_a1,1,N_a2,N_bothz]
                    entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_alt(d2aprimez),[N_d12,level1iidiff(ii)*N_a2,N_bothz,N_e]);
                    [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                    V_ford3_alt(curraindex,:,:,d3_c)=shiftdim(Vtempii,1);
                    % maxindexalt does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                    dindalt=(rem(maxindexalt-1,N_d12)+1);
                    a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                    allindalt=dindalt+N_d12*a2Bind+N_d12*N_a2*bothzBind+N_d12*N_a2*N_bothz*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                    Policy_ford3_alt(curraindex,:,:,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                end
            end

            % Vtilde (beta0*beta): the QH-perceived value

            entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_tilde,N_d1,1);

            % First, we want a1prime conditional on (d,1,a)
            [~,maxindex1]=max(entireRHS_ii_d3,[],2);

            % Now, get and store the full (d,aprime)
            [Vtempii,maxindex2]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2,N_bothz,N_e]),[],1);

            % Store
            curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
            V_ford3_tilde(curraindex,:,:,d3_c)=shiftdim(Vtempii,1);
            Policy_ford3_tilde(curraindex,:,:,d3_c)=shiftdim(maxindex2,1);

            % Attempt for improved version
            maxgap=squeeze(max(max(max(max(maxindex1(:,1,2:end,:,:,:)-maxindex1(:,1,1:end-1,:,:,:),[],6),[],5),[],4),[],1));
            for ii=1:(vfoptions.level1n-1)
                curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                if maxgap(ii)>0
                    loweredge=min(maxindex1(:,1,ii,:,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                    % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z-by-n_e
                    a1primeindexes=loweredge+(0:1:maxgap(ii));
                    % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_z-by-n_e
                    ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap(ii)+1,level1iidiff(ii),n_a2,n_bothz,n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,maxgap+1,1,N_a2,N_bothz,N_e]; linear index into DiscountedEV_tilde [N_d2,N_a1,1,N_a2,N_bothz]
                    entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_tilde(d2aprimez),[N_d12*(maxgap(ii)+1),level1iidiff(ii)*N_a2,N_bothz,N_e]);
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford3_tilde(curraindex,:,:,d3_c)=shiftdim(Vtempii,1);
                    % maxindex does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    dind=(rem(maxindex-1,N_d12)+1);
                    a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                    allind=dind+N_d12*a2Bind+N_d12*N_a2*bothzBind+N_d12*N_a2*N_bothz*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_z-by-n_e
                    Policy_ford3_tilde(curraindex,:,:,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                else
                    loweredge=maxindex1(:,1,ii,:,:,:);
                    % Just use aprime(ii) for everything
                    ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,n_bothz,n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,3,0); % Level=2, Refine=0
                    d2aprimez=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,1,1,N_a2,N_bothz,N_e]; linear index into DiscountedEV_tilde [N_d2,N_a1,1,N_a2,N_bothz]
                    entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_tilde(d2aprimez),[N_d12,level1iidiff(ii)*N_a2,N_bothz,N_e]);
                    [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                    V_ford3_tilde(curraindex,:,:,d3_c)=shiftdim(Vtempii,1);
                    % maxindex does not need reworking, as with expasset there is no a2prime
                    %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                    dind=(rem(maxindex-1,N_d12)+1);
                    a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                    allind=dind+N_d12*a2Bind+N_d12*N_a2*bothzBind+N_d12*N_a2*N_bothz*eBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z-by-n_e
                    Policy_ford3_tilde(curraindex,:,:,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                end
            end
        end

    elseif vfoptions.lowmemory==1
        for d3_c=1:N_d3
            d123_gridvals=[d12_gridvals,d3_grid(d3_c).*ones(N_d12,1)];
            % Note: By definition V_Jplus1 does not depend on d (only aprime)
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d3_c,jj));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]); % contract over z', leaving a singular second dimension

            % Switch EV from being in terms of aprime to being in terms of d and a
            EV1=reshape(EV(aprimeIndex,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the lower aprime
            EV2=reshape(EV(aprimeplus1Index,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the upper aprime

            % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
            skipinterp=(EV1==EV2);
            aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
            aprimeProbs_d3(skipinterp)=0; % effectively skips interpolation

            % Apply the aprimeProbs
            EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % probability of lower grid point+ probability of upper grid point
            EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            % Already applied the probabilities from interpolating onto grid
            EV=squeeze(sum((EV.*pi_u),3)); % (d2,a1prime,a2,bothz)

            DiscountedEV_alt=beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]); % (d2,a1prime,1,a2,zprime); d1-dim is implicit singleton, broadcasts at use sites   % exponential
            DiscountedEV_tilde=beta0beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]);   % QH-perceived

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);

                % n-Monotonicity
                ReturnMatrix_ii_d3=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,vfoptions.level1n,n_a2,n_bothz,special_n_e, d123_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

                % Valt (beta): the exponential value

                entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_alt,N_d1,1);

                % First, we want a1prime conditional on (d,1,a)
                [~,maxindex1]=max(entireRHS_ii_d3,[],2);

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2,N_bothz]),[],1);

                % Store
                curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                V_ford3_alt(curraindex,:,e_c,d3_c)=shiftdim(Vtempii,1);
                Policy_ford3_alt(curraindex,:,e_c,d3_c)=shiftdim(maxindex2alt,1);

                % Attempt for improved version
                maxgap_V=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                    if maxgap_V(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                        % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z
                        a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                        % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2-by-n_z
                        ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap_V(ii)+1,level1iidiff(ii),n_a2,n_bothz,special_n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprimez=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,maxgap_V+1,1,N_a2,N_bothz]; linear index into DiscountedEV_alt [N_d2,N_a1,1,N_a2,N_bothz]
                        entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_alt(d2aprimez),[N_d12*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2,N_bothz]);
                        [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                        V_ford3_alt(curraindex,:,e_c,d3_c)=shiftdim(Vtempii,1);
                        % maxindexalt does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                        dindalt=(rem(maxindexalt-1,N_d12)+1);
                        a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                        allindalt=dindalt+N_d12*a2Bind+N_d12*N_a2*bothzBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_z
                        Policy_ford3_alt(curraindex,:,e_c,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                    else
                        loweredge=maxindex1(:,1,ii,:,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,n_bothz,special_n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprimez=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,1,1,N_a2,N_bothz]; linear index into DiscountedEV_alt [N_d2,N_a1,1,N_a2,N_bothz]
                        entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_alt(d2aprimez),[N_d12,level1iidiff(ii)*N_a2,N_bothz]);
                        [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                        V_ford3_alt(curraindex,:,e_c,d3_c)=shiftdim(Vtempii,1);
                        % maxindexalt does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                        dindalt=(rem(maxindexalt-1,N_d12)+1);
                        a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                        allindalt=dindalt+N_d12*a2Bind+N_d12*N_a2*bothzBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                        Policy_ford3_alt(curraindex,:,e_c,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                    end
                end

                % Vtilde (beta0*beta): the QH-perceived value

                entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_tilde,N_d1,1);

                % First, we want a1prime conditional on (d,1,a)
                [~,maxindex1]=max(entireRHS_ii_d3,[],2);

                % Now, get and store the full (d,aprime)
                [Vtempii,maxindex2]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2,N_bothz]),[],1);

                % Store
                curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                V_ford3_tilde(curraindex,:,e_c,d3_c)=shiftdim(Vtempii,1);
                Policy_ford3_tilde(curraindex,:,e_c,d3_c)=shiftdim(maxindex2,1);

                % Attempt for improved version
                maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
                for ii=1:(vfoptions.level1n-1)
                    curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                    if maxgap(ii)>0
                        loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                        % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_z
                        a1primeindexes=loweredge+(0:1:maxgap(ii));
                        % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_z
                        ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap(ii)+1,level1iidiff(ii),n_a2,n_bothz,special_n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprimez=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,maxgap+1,1,N_a2,N_bothz]; linear index into DiscountedEV_tilde [N_d2,N_a1,1,N_a2,N_bothz]
                        entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_tilde(d2aprimez),[N_d12*(maxgap(ii)+1),level1iidiff(ii)*N_a2,N_bothz]);
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        V_ford3_tilde(curraindex,:,e_c,d3_c)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d12)+1);
                        a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                        allind=dind+N_d12*a2Bind+N_d12*N_a2*bothzBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_z
                        Policy_ford3_tilde(curraindex,:,e_c,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                    else
                        loweredge=maxindex1(:,1,ii,:,:);
                        % Just use aprime(ii) for everything
                        ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,n_bothz,special_n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                        d2aprimez=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*bothzind; % [N_d12,1,1,N_a2,N_bothz]; linear index into DiscountedEV_tilde [N_d2,N_a1,1,N_a2,N_bothz]
                        entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_tilde(d2aprimez),[N_d12,level1iidiff(ii)*N_a2,N_bothz]);
                        [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                        V_ford3_tilde(curraindex,:,e_c,d3_c)=shiftdim(Vtempii,1);
                        % maxindex does not need reworking, as with expasset there is no a2prime
                        %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                        dind=(rem(maxindex-1,N_d12)+1);
                        a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                        allind=dind+N_d12*a2Bind+N_d12*N_a2*bothzBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_z
                        Policy_ford3_tilde(curraindex,:,e_c,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                    end
                end
            end
        end

    elseif vfoptions.lowmemory==2
        for d3_c=1:N_d3
            d123_gridvals=[d12_gridvals,d3_grid(d3_c).*ones(N_d12,1)];
            % Note: By definition V_Jplus1 does not depend on d (only aprime)
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d3_c,jj));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]); % contract over z', leaving a singular second dimension

            % Switch EV from being in terms of aprime to being in terms of d and a
            EV1=reshape(EV(aprimeIndex,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the lower aprime
            EV2=reshape(EV(aprimeplus1Index,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the upper aprime

            % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
            skipinterp=(EV1==EV2);
            aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
            aprimeProbs_d3(skipinterp)=0; % effectively skips interpolation

            % Apply the aprimeProbs
            EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % probability of lower grid point+ probability of upper grid point
            EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            % Already applied the probabilities from interpolating onto grid
            EV=squeeze(sum((EV.*pi_u),3)); % (d2,a1prime,a2,bothz)

            DiscountedEV_alt=beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]); % (d2,a1prime,1,a2,zprime); d1-dim is implicit singleton, broadcasts at use sites   % exponential
            DiscountedEV_tilde=beta0beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]);   % QH-perceived

            for z_c=1:N_z
                zind=(1:1:N_semiz)+N_semiz*(z_c-1);
                z_val=bothz_gridvals_J(zind,:,jj);
                DiscountedEV_z_alt=DiscountedEV_alt(:,:,:,:,zind);
                DiscountedEV_z_tilde=DiscountedEV_tilde(:,:,:,:,zind);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);

                    % n-Monotonicity
                    ReturnMatrix_ii_d3=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,vfoptions.level1n,n_a2,special_n_semiz,special_n_e, d123_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_val, e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

                    % Valt (beta): the exponential value

                    entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_z_alt,N_d1,1);

                    % First, we want a1prime conditional on (d,1,a)
                    [~,maxindex1]=max(entireRHS_ii_d3,[],2);

                    % Now, get and store the full (d,aprime)
                    [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2,N_semiz]),[],1);

                    % Store
                    curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                    V_ford3_alt(curraindex,zind,e_c,d3_c)=shiftdim(Vtempii,1);
                    Policy_ford3_alt(curraindex,zind,e_c,d3_c)=shiftdim(maxindex2alt,1);

                    % Attempt for improved version
                    maxgap_V=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                        if maxgap_V(ii)>0
                            loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                            % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_semiz
                            a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                            % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2-by-n_semiz
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap_V(ii)+1,level1iidiff(ii),n_a2,special_n_semiz,special_n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprimez=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*semizind; % [N_d12,maxgap_V+1,1,N_a2,N_semiz]; linear index into DiscountedEV_z_alt [N_d2,N_a1,1,N_a2,N_semiz]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_alt(d2aprimez),[N_d12*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2,N_semiz]);
                            [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                            V_ford3_alt(curraindex,zind,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindexalt does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                            dindalt=(rem(maxindexalt-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allindalt=dindalt+N_d12*a2Bind+N_d12*N_a2*semizBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_semiz
                            Policy_ford3_alt(curraindex,zind,e_c,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                        else
                            loweredge=maxindex1(:,1,ii,:,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,special_n_semiz,special_n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprimez=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*semizind; % [N_d12,1,1,N_a2,N_semiz]; linear index into DiscountedEV_z_alt [N_d2,N_a1,1,N_a2,N_semiz]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_alt(d2aprimez),[N_d12,level1iidiff(ii)*N_a2,N_semiz]);
                            [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                            V_ford3_alt(curraindex,zind,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindexalt does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                            dindalt=(rem(maxindexalt-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allindalt=dindalt+N_d12*a2Bind+N_d12*N_a2*semizBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_semiz
                            Policy_ford3_alt(curraindex,zind,e_c,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                        end
                    end

                    % Vtilde (beta0*beta): the QH-perceived value

                    entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_z_tilde,N_d1,1);

                    % First, we want a1prime conditional on (d,1,a)
                    [~,maxindex1]=max(entireRHS_ii_d3,[],2);

                    % Now, get and store the full (d,aprime)
                    [Vtempii,maxindex2]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2,N_semiz]),[],1);

                    % Store
                    curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                    V_ford3_tilde(curraindex,zind,e_c,d3_c)=shiftdim(Vtempii,1);
                    Policy_ford3_tilde(curraindex,zind,e_c,d3_c)=shiftdim(maxindex2,1);

                    % Attempt for improved version
                    maxgap=squeeze(max(max(max(maxindex1(:,1,2:end,:,:)-maxindex1(:,1,1:end-1,:,:),[],5),[],4),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(:,1,ii,:,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2-by-n_semiz
                            a1primeindexes=loweredge+(0:1:maxgap(ii));
                            % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2-by-n_semiz
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap(ii)+1,level1iidiff(ii),n_a2,special_n_semiz,special_n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprimez=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*semizind; % [N_d12,maxgap+1,1,N_a2,N_semiz]; linear index into DiscountedEV_z_tilde [N_d2,N_a1,1,N_a2,N_semiz]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_tilde(d2aprimez),[N_d12*(maxgap(ii)+1),level1iidiff(ii)*N_a2,N_semiz]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford3_tilde(curraindex,zind,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindex does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                            dind=(rem(maxindex-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allind=dind+N_d12*a2Bind+N_d12*N_a2*semizBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2-by-n_semiz
                            Policy_ford3_tilde(curraindex,zind,e_c,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                        else
                            loweredge=maxindex1(:,1,ii,:,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,special_n_semiz,special_n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprimez=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind+N_d2*N_a1*N_a2*semizind; % [N_d12,1,1,N_a2,N_semiz]; linear index into DiscountedEV_z_tilde [N_d2,N_a1,1,N_a2,N_semiz]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_tilde(d2aprimez),[N_d12,level1iidiff(ii)*N_a2,N_semiz]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford3_tilde(curraindex,zind,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindex does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                            dind=(rem(maxindex-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allind=dind+N_d12*a2Bind+N_d12*N_a2*semizBind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_semiz
                            Policy_ford3_tilde(curraindex,zind,e_c,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                        end
                    end
                end
            end
        end

    elseif vfoptions.lowmemory==3
        for d3_c=1:N_d3
            d123_gridvals=[d12_gridvals,d3_grid(d3_c).*ones(N_d12,1)];
            % Note: By definition V_Jplus1 does not depend on d2 (only aprime)
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d3_c,jj));

            EVinf=(EVpre==-Inf);
            EV=EVpre;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]); % contract over z', leaving a singular second dimension

            % Switch EV from being in terms of aprime to being in terms of d and a
            EV1=reshape(EV(aprimeIndex,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the lower aprime
            EV2=reshape(EV(aprimeplus1Index,:),[N_d2*N_a1,N_a2,N_u,N_bothz]); % (d2,a1prime,a2,z), the upper aprime

            % Skip interpolation when upper and lower are equal (otherwise can cause numerical rounding errors)
            skipinterp=(EV1==EV2);
            aprimeProbs_d3=aprimeProbs; % fresh per d3: skipinterp varies with d3_c, so the zeroing must not accumulate
            aprimeProbs_d3(skipinterp)=0; % effectively skips interpolation

            % Apply the aprimeProbs
            EV=EV1.*aprimeProbs_d3+EV2.*(1-aprimeProbs_d3); % probability of lower grid point+ probability of upper grid point
            EV(aprimeProbs_d3==0)=EV2(aprimeProbs_d3==0); % includes the skipinterp positions; a zero weight against an infinite node gives 0*(-Inf)=NaN
            EV(aprimeProbs_d3==1)=EV1(aprimeProbs_d3==1);
            % Already applied the probabilities from interpolating onto grid
            EV=squeeze(sum((EV.*pi_u),3)); % (d2,a1prime,a2,bothz)

            DiscountedEV_alt=beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]); % (d2,a1prime,1,a2,zprime); d1-dim is implicit singleton, broadcasts at use sites   % exponential
            DiscountedEV_tilde=beta0beta*reshape(EV,[N_d2,N_a1,1,N_a2,N_bothz]);   % QH-perceived

            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,jj);
                DiscountedEV_z_alt=DiscountedEV_alt(:,:,:,:,z_c);
                DiscountedEV_z_tilde=DiscountedEV_tilde(:,:,:,:,z_c);

                for e_c=1:N_e
                    e_val=e_gridvals_J(e_c,:,jj);

                    % n-Monotonicity
                    ReturnMatrix_ii_d3=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],n_a1,vfoptions.level1n,n_a2,special_n_bothz,special_n_e, d123_gridvals, a1_gridvals, a1_gridvals(level1ii), a2_gridvals, z_val, e_val, ReturnFnParamsCell,1,0); % Level=1, Refine=0

                    % Valt (beta): the exponential value

                    entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_z_alt,N_d1,1);

                    % First, we want a1prime conditional on (d,1,a)
                    [~,maxindex1]=max(entireRHS_ii_d3,[],2);

                    % Now, get and store the full (d,aprime)
                    [Vtempii,maxindex2alt]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2]),[],1);

                    % Store
                    curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                    V_ford3_alt(curraindex,z_c,e_c,d3_c)=shiftdim(Vtempii,1);
                    Policy_ford3_alt(curraindex,z_c,e_c,d3_c)=shiftdim(maxindex2alt,1);

                    % Attempt for improved version
                    maxgap_V=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                        if maxgap_V(ii)>0
                            loweredge=min(maxindex1(:,1,ii,:),N_a1-maxgap_V(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap_V(ii) points
                            % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                            a1primeindexes=loweredge+(0:1:maxgap_V(ii));
                            % aprime possibilities are n_d-by-maxgap_V(ii)+1-by-1-by-n_a2
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap_V(ii)+1,level1iidiff(ii),n_a2,special_n_bothz,special_n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprime=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind; % [N_d12,maxgap_V+1,1,N_a2]; linear index into DiscountedEV_z_alt [N_d2,N_a1,1,N_a2]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_alt(d2aprime),[N_d12*(maxgap_V(ii)+1),level1iidiff(ii)*N_a2]);
                            [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                            V_ford3_alt(curraindex,z_c,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindexalt does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                            dindalt=(rem(maxindexalt-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allindalt=dindalt+N_d12*a2Bind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2
                            Policy_ford3_alt(curraindex,z_c,e_c,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                        else
                            loweredge=maxindex1(:,1,ii,:,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,special_n_bothz,special_n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprime=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind; % [N_d12,1,1,N_a2]; linear index into DiscountedEV_z_alt [N_d2,N_a1,1,N_a2]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_alt(d2aprime),[N_d12,level1iidiff(ii)*N_a2]);
                            [Vtempii,maxindexalt]=max(entireRHS_ii,[],1);
                            V_ford3_alt(curraindex,z_c,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindexalt does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allindalt), need to 'add' the loweredge
                            dindalt=(rem(maxindexalt-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allindalt=dindalt+N_d12*a2Bind; % loweredge is n_d-by-1-by-1-by-n_a2
                            Policy_ford3_alt(curraindex,z_c,e_c,d3_c)=shiftdim(maxindexalt+N_d12*(loweredge(allindalt)-1),1);
                        end
                    end

                    % Vtilde (beta0*beta): the QH-perceived value

                    entireRHS_ii_d3=ReturnMatrix_ii_d3+repelem(DiscountedEV_z_tilde,N_d1,1);

                    % First, we want a1prime conditional on (d,1,a)
                    [~,maxindex1]=max(entireRHS_ii_d3,[],2);

                    % Now, get and store the full (d,aprime)
                    [Vtempii,maxindex2]=max(reshape(entireRHS_ii_d3,[N_d12*N_a1,vfoptions.level1n*N_a2]),[],1);

                    % Store
                    curraindex=repmat(level1ii',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',vfoptions.level1n,1);
                    V_ford3_tilde(curraindex,z_c,e_c,d3_c)=shiftdim(Vtempii,1);
                    Policy_ford3_tilde(curraindex,z_c,e_c,d3_c)=shiftdim(maxindex2,1);

                    % Attempt for improved version
                    maxgap=squeeze(max(max(maxindex1(:,1,2:end,:)-maxindex1(:,1,1:end-1,:),[],4),[],1));
                    for ii=1:(vfoptions.level1n-1)
                        curraindex=repmat((level1ii(ii)+1:1:level1ii(ii+1)-1)',N_a2,1)+N_a1*repelem((0:1:N_a2-1)',level1iidiff(ii),1);
                        if maxgap(ii)>0
                            loweredge=min(maxindex1(:,1,ii,:),N_a1-maxgap(ii)); % maxindex1(ii,:), but avoid going off top of grid when we add maxgap(ii) points
                            % loweredge is n_d-by-1-by-n_a2-by-1-by-n_a2
                            a1primeindexes=loweredge+(0:1:maxgap(ii));
                            % aprime possibilities are n_d-by-maxgap(ii)+1-by-1-by-n_a2
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],maxgap(ii)+1,level1iidiff(ii),n_a2,special_n_bothz,special_n_e, d123_gridvals, a1_gridvals(a1primeindexes), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprime=d2ind+N_d2*(a1primeindexes-1)+N_d2*N_a1*a2ind; % [N_d12,maxgap+1,1,N_a2]; linear index into DiscountedEV_z_tilde [N_d2,N_a1,1,N_a2]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_tilde(d2aprime),[N_d12*(maxgap(ii)+1),level1iidiff(ii)*N_a2]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford3_tilde(curraindex,z_c,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindex does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                            dind=(rem(maxindex-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allind=dind+N_d12*a2Bind; % loweredge is n_d-by-1-by-1-by-n_a2-by-n_a2
                            Policy_ford3_tilde(curraindex,z_c,e_c,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                        else
                            loweredge=maxindex1(:,1,ii,:,:);
                            % Just use aprime(ii) for everything
                            ReturnMatrix_ii_d3_dc=CreateReturnFnMatrix_ExpAsset_Disc_e(ReturnFn, n_d1,[n_d2,1],1,level1iidiff(ii),n_a2,special_n_bothz,special_n_e, d123_gridvals, a1_gridvals(loweredge), a1_gridvals(level1ii(ii)+1:level1ii(ii+1)-1), a2_gridvals, z_val, e_val, ReturnFnParamsCell,3,0); % Level=2, Refine=0
                            d2aprime=d2ind+N_d2*(loweredge-1)+N_d2*N_a1*a2ind; % [N_d12,1,1,N_a2]; linear index into DiscountedEV_z_tilde [N_d2,N_a1,1,N_a2]
                            entireRHS_ii=reshape(ReturnMatrix_ii_d3_dc+DiscountedEV_z_tilde(d2aprime),[N_d12,level1iidiff(ii)*N_a2]);
                            [Vtempii,maxindex]=max(entireRHS_ii,[],1);
                            V_ford3_tilde(curraindex,z_c,e_c,d3_c)=shiftdim(Vtempii,1);
                            % maxindex does not need reworking, as with expasset there is no a2prime
                            %  the a1prime is relative to loweredge(allind), need to 'add' the loweredge
                            dind=(rem(maxindex-1,N_d12)+1);
                            a2Bind=repelem((0:1:N_a2-1),1,level1iidiff(ii)); % already includes -1
                            allind=dind+N_d12*a2Bind; % loweredge is n_d-by-1-by-1-by-n_a2
                            Policy_ford3_tilde(curraindex,z_c,e_c,d3_c)=shiftdim(maxindex+N_d12*(loweredge(allind)-1),1);
                        end
                    end
                end
            end
        end
    end

    % Max over d3 (alt: beta -- the exponential pass)
    [V_jj,maxindex]=max(V_ford3_alt,[],4); % max over d3
    Valt(:,:,:,jj)=V_jj;
    Policy4alt(3,:,:,:,jj)=shiftdim(maxindex,-1); % d3 is just maxindex
    maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
    d12a1prime_ind=reshape(Policy_ford3_alt((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
    d12_ind=rem(d12a1prime_ind-1,N_d12)+1;
    Policy4alt(1,:,:,:,jj)=rem(d12_ind-1,N_d1)+1; % d1
    Policy4alt(2,:,:,:,jj)=ceil(d12_ind/N_d1); % d2
    Policy4alt(4,:,:,:,jj)=ceil(d12a1prime_ind/N_d12); % a1prime

    % Max over d3 (tilde: beta0*beta -- the QH-perceived pass)
    [V_jj,maxindex]=max(V_ford3_tilde,[],4); % max over d3
    Vtilde(:,:,:,jj)=V_jj;
    Policy4(3,:,:,:,jj)=shiftdim(maxindex,-1); % d3 is just maxindex
    maxindex=reshape(maxindex,[N_a*N_semiz*N_z*N_e,1]); % This is the value of d that corresponds, make it this shape for addition just below
    d12a1prime_ind=reshape(Policy_ford3_tilde((1:1:N_a*N_semiz*N_z*N_e)'+(N_a*N_semiz*N_z*N_e)*(maxindex-1)),[1,N_a,N_semiz*N_z,N_e]);
    d12_ind=rem(d12a1prime_ind-1,N_d12)+1;
    Policy4(1,:,:,:,jj)=rem(d12_ind-1,N_d1)+1; % d1
    Policy4(2,:,:,:,jj)=ceil(d12_ind/N_d1); % d2
    Policy4(4,:,:,:,jj)=ceil(d12a1prime_ind/N_d12); % a1prime

end


%% For experience asset, just output Policy as is and then use Case2 to UnKron

end
