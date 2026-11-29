function [V,Policy]=ValueFnIter_FHorz_RiskyAssetSemiExo_raw(n_d1,n_d2,n_d3,n_d4,n_a1,n_a2,n_semiz,n_z,n_u,N_j, d1_grid, d2_grid, d3_grid, d4_grid, a1_grid, a2_grid, semiz_gridvals_J, z_gridvals_J, u_grid, pi_semiz_J, pi_z_J, pi_u, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, vfoptions)
% d1: ReturnFn but not aprimeFn
% d2: aprimeFn but not ReturnFn
% d3: both ReturnFn and aprimeFn
% d4: ReturnFn but not aprimeFn, and determines semiz transitions

n_bothz=[n_semiz,n_z]; % These are the return function arguments

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d3=prod(n_d3);
N_d4=prod(n_d4);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);
N_u=prod(n_u);

% d variable for the semiz
special_n_d4=ones(1,length(n_d4));
d4_gridvals=CreateGridvals(n_d4,d4_grid,1);

N_a=N_a1*N_a2;

% For aprimeFn
n_d23=[n_d2,n_d3];
N_d23=prod(n_d23);
d23_grid=[d2_grid; d3_grid];

V=zeros(N_a,N_semiz*N_z,N_j,'gpuArray');
Policy=zeros(5,N_a,N_semiz*N_z,N_j,'gpuArray'); % d1, d2, d3, d4 and a1prime

%%
d23_grid=gpuArray(d23_grid);
a2_grid=gpuArray(a2_grid);
a1_grid=gpuArray(a1_grid);
u_grid=gpuArray(u_grid);

d1d3d4a1_gridvals=gpuArray(CreateGridvals([n_d1,n_d3,n_d4,n_a1],[d1_grid;d3_grid;d4_grid;a1_grid],1));
a1a2_gridvals=gpuArray(CreateGridvals([n_a1,n_a2],[a1_grid;a2_grid],1));

if vfoptions.lowmemory>0
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
end

aind=gpuArray(0:1:N_a-1);
bothzind=shiftdim(0:1:N_bothz-1,-1);

% Preallocate
V_ford4_jj=zeros(N_a,N_semiz*N_z,N_d4,'gpuArray');
Policy_ford4_jj=zeros(N_a,N_semiz*N_z,N_d4,'gpuArray');
d1index_ford4_jj=zeros(N_d3*N_a1,N_a,N_semiz*N_z,N_d4,'gpuArray'); % d1 refine depends on a
d2index_ford4_jj=zeros(N_d3*N_a1,N_semiz*N_z,N_d4,'gpuArray');

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];


%% j=N_j

% Create a vector containing all the return function parameters (in order)
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,N_j);

if ~isfield(vfoptions,'V_Jplus1')
    if vfoptions.lowmemory==0

        ReturnMatrix=CreateReturnFnMatrix_Case2_Disc(ReturnFn, [n_d1,n_d3,n_d4,n_a1], [n_a1,n_a2], n_bothz, d1d3d4a1_gridvals, a1a2_gridvals, bothz_gridvals_J(:,:,N_j), ReturnFnParamsCell);
        %Calc the max and it's index
        [Vtemp,maxindex]=max(ReturnMatrix,[],1);
        V(:,:,N_j)=Vtemp;
        dindex=rem(maxindex-1,N_d1*N_d3*N_d4)+1;
        d1d3_ind=rem(dindex-1,N_d1*N_d3)+1;
        Policy(1,:,:,N_j)=shiftdim(rem(d1d3_ind-1,N_d1)+1,-1); % d1
        Policy(2,:,:,N_j)=1; % d2 is meaningless
        Policy(3,:,:,N_j)=shiftdim(ceil(d1d3_ind/N_d1),-1); % d3
        Policy(4,:,:,N_j)=shiftdim(ceil(dindex/(N_d1*N_d3)),-1); % d4
        Policy(5,:,:,N_j)=shiftdim(ceil(maxindex/(N_d1*N_d3*N_d4)),-1); % a1prime

    else

        for z_c=1:N_bothz
            z_val=bothz_gridvals_J(z_c,:,N_j);
            ReturnMatrix_z=CreateReturnFnMatrix_Case2_Disc(ReturnFn, [n_d1,n_d3,n_d4,n_a1], [n_a1,n_a2], special_n_bothz, d1d3d4a1_gridvals, a1a2_gridvals, z_val, ReturnFnParamsCell);
            %Calc the max and it's index
            [Vtemp,maxindex]=max(ReturnMatrix_z,[],1);
            V(:,z_c,N_j)=Vtemp;
            dindex=rem(maxindex-1,N_d1*N_d3*N_d4)+1;
            d1d3_ind=rem(dindex-1,N_d1*N_d3)+1;
            Policy(1,:,z_c,N_j)=shiftdim(rem(d1d3_ind-1,N_d1)+1,-1);
            Policy(2,:,z_c,N_j)=1;
            Policy(3,:,z_c,N_j)=shiftdim(ceil(d1d3_ind/N_d1),-1);
            Policy(4,:,z_c,N_j)=shiftdim(ceil(dindex/(N_d1*N_d3)),-1);
            Policy(5,:,z_c,N_j)=shiftdim(ceil(maxindex/(N_d1*N_d3*N_d4)),-1);
        end
    end
else
    % Using V_Jplus1
    V_Jplus1=reshape(vfoptions.V_Jplus1,[N_a,N_bothz]);    % First, switch V_Jplus1 into Kron form

    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,N_j);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,N_j);
    [a2primeIndex,a2primeProbs]=CreateRiskyAssetFnMatrix(aprimeFn, n_d23, n_a2, n_u, d23_grid, a2_grid, u_grid, aprimeFnParamsVec,2);
    % Note: a2primeIndex is [N_d23,N_u], whereas a2primeProbs is [N_d23,N_u]

    aprimeIndex=repelem((1:1:N_a1)',N_d23,N_u)+N_a1*repmat(a2primeIndex-1,N_a1,1); % [N_d*N_a1,N_u]
    aprimeplus1Index=repelem((1:1:N_a1)',N_d23,N_u)+N_a1*repmat(a2primeIndex,N_a1,1); % [N_d*N_a1,N_u]

    if isstruct(pi_semiz_J)
        pi_semiz=gpuArray(reshape(full(pi_semiz_J.(['j',num2str(N_j)])),[N_semiz,N_semiz,N_d4]));
    else
        pi_semiz=pi_semiz_J(:,:,:,N_j);
    end

    if vfoptions.lowmemory==0

        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,N_j), pi_semiz(:,:,d4_c));
            d1_d3_special_d4_a1_gridvals=gpuArray(CreateGridvals([n_d1,n_d3,special_n_d4,n_a1], [d1_grid; d3_grid; d4_gridvals(d4_c,:)'; a1_grid], 1));
            ReturnMatrix_d4=CreateReturnFnMatrix_Case2_Disc(ReturnFn, [n_d1,n_d3,special_n_d4,n_a1], [n_a1,n_a2], n_bothz, d1_d3_special_d4_a1_gridvals, a1a2_gridvals, bothz_gridvals_J(:,:,N_j), ReturnFnParamsCell);

            EVinf=(V_Jplus1==-Inf);
            EV=V_Jplus1;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]); % contract over z', leaving a singular second dimension

            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a2primeProbs,N_a1,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a1,N_u,N_bothz]);

            EV1=EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1));
            EV2=EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1));

            EV1=reshape(EV1,[N_d23*N_a1,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV2,[N_d23*N_a1,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;

            EV=sum((EV1.*pi_u'),2)+sum((EV2.*pi_u'),2); % (d23&a1prime,1,bothz)

            % Time to refine
            % First: ReturnMatrix, we can refine out d1
            [ReturnMatrix_onlyd3,d1index]=max(reshape(ReturnMatrix_d4,[N_d1,N_d3*N_a1,N_a,N_bothz]),[],1);
            % Second: EV, we can refine out d2
            [EV_onlyd3,d2index]=max(reshape(EV,[N_d2,N_d3*N_a1,1,N_bothz]),[],1);

            entireRHS=shiftdim(ReturnMatrix_onlyd3+DiscountFactorParamsVec*EV_onlyd3,1);

            %Calc the max and it's index
            [Vtemp,maxindex]=max(entireRHS,[],1);

            V_ford4_jj(:,:,d4_c)=shiftdim(Vtemp,1);
            Policy_ford4_jj(:,:,d4_c)=shiftdim(maxindex,1);
            d1index_ford4_jj(:,:,:,d4_c)=shiftdim(d1index,1);
            d2index_ford4_jj(:,:,d4_c)=squeeze(d2index);
        end

        % Now we just max over d4
        [V_jj,maxindex]=max(V_ford4_jj,[],3); % max over d4
        V(:,:,N_j)=V_jj;
        Policy(4,:,:,N_j)=maxindex; % d4
        maxindex_d4=reshape(maxindex,[N_a*N_bothz,1]);
        d3a1prime_ind=reshape(Policy_ford4_jj((1:1:N_a*N_bothz)'+(N_a*N_bothz)*(maxindex_d4-1)),[1,N_a,N_bothz]);
        Policy(3,:,:,N_j)=shiftdim(rem(d3a1prime_ind-1,N_d3)+1,-1); % d3
        Policy(5,:,:,N_j)=shiftdim(ceil(d3a1prime_ind/N_d3),-1); % a1prime
        Policy(2,:,:,N_j)=shiftdim(d2index_ford4_jj(d3a1prime_ind+N_d3*N_a1*bothzind+N_d3*N_a1*N_bothz*shiftdim(maxindex-1,-1)),-1); % d2
        % d1 depends on (d3a1prime, a, bothz, d4); index into d1index_ford4_jj
        d1_lookup=d3a1prime_ind+N_d3*N_a1*aind+N_d3*N_a1*N_a*bothzind+N_d3*N_a1*N_a*N_bothz*shiftdim(maxindex-1,-1);
        Policy(1,:,:,N_j)=shiftdim(d1index_ford4_jj(d1_lookup),-1); % d1

    elseif vfoptions.lowmemory==1 % loop over z (markov), vectorize over semiz
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,N_j), pi_semiz(:,:,d4_c));
            d1_d3_special_d4_a1_gridvals=gpuArray(CreateGridvals([n_d1,n_d3,special_n_d4,n_a1], [d1_grid; d3_grid; d4_gridvals(d4_c,:)'; a1_grid], 1));

            EVinf=(V_Jplus1==-Inf);
            EV=V_Jplus1;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);

            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a2primeProbs,N_a1,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a1,N_u,N_bothz]);

            EV1=EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1));
            EV2=EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1));

            EV1=reshape(EV1,[N_d23*N_a1,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV2,[N_d23*N_a1,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;

            EV=sum((EV1.*pi_u'),2)+sum((EV2.*pi_u'),2);

            [EV_onlyd3,d2index]=max(reshape(EV,[N_d2,N_d3*N_a1,1,N_bothz]),[],1);
            d2index_ford4_jj(:,:,d4_c)=squeeze(d2index);

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,N_j);
                ReturnMatrix_d4z=CreateReturnFnMatrix_Case2_Disc(ReturnFn, [n_d1,n_d3,special_n_d4,n_a1], [n_a1,n_a2], [n_semiz,ones(1,length(n_z))], d1_d3_special_d4_a1_gridvals, a1a2_gridvals, z_valblock, ReturnFnParamsCell);

                [ReturnMatrix_onlyd3,d1index]=max(reshape(ReturnMatrix_d4z,[N_d1,N_d3*N_a1,N_a,N_semiz]),[],1);
                entireRHS_d4z=shiftdim(ReturnMatrix_onlyd3+DiscountFactorParamsVec*EV_onlyd3(:,:,:,semizblock),1);

                [Vtemp,maxindex]=max(entireRHS_d4z,[],1);

                V_ford4_jj(:,semizblock,d4_c)=shiftdim(Vtemp,1);
                Policy_ford4_jj(:,semizblock,d4_c)=shiftdim(maxindex,1);
                d1index_ford4_jj(:,:,semizblock,d4_c)=shiftdim(d1index,1);
            end
        end

        [V_jj,maxindex]=max(V_ford4_jj,[],3);
        V(:,:,N_j)=V_jj;
        Policy(4,:,:,N_j)=maxindex;
        maxindex_d4=reshape(maxindex,[N_a*N_bothz,1]);
        d3a1prime_ind=reshape(Policy_ford4_jj((1:1:N_a*N_bothz)'+(N_a*N_bothz)*(maxindex_d4-1)),[1,N_a,N_bothz]);
        Policy(3,:,:,N_j)=shiftdim(rem(d3a1prime_ind-1,N_d3)+1,-1); % d3
        Policy(5,:,:,N_j)=shiftdim(ceil(d3a1prime_ind/N_d3),-1); % a1prime
        Policy(2,:,:,N_j)=shiftdim(d2index_ford4_jj(d3a1prime_ind+N_d3*N_a1*bothzind+N_d3*N_a1*N_bothz*shiftdim(maxindex-1,-1)),-1); % d2
        d1_lookup=d3a1prime_ind+N_d3*N_a1*aind+N_d3*N_a1*N_a*bothzind+N_d3*N_a1*N_a*N_bothz*shiftdim(maxindex-1,-1);
        Policy(1,:,:,N_j)=shiftdim(d1index_ford4_jj(d1_lookup),-1); % d1

    elseif vfoptions.lowmemory>=2 % loop over bothz (outer semiz, inner z); also covers any higher lowmemory values
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz(:,:,d4_c));
            d1_d3_special_d4_a1_gridvals=gpuArray(CreateGridvals([n_d1,n_d3,special_n_d4,n_a1], [d1_grid; d3_grid; d4_gridvals(d4_c,:)'; a1_grid], 1));
            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,N_j);
                ReturnMatrix_d4z=CreateReturnFnMatrix_Case2_Disc(ReturnFn, [n_d1,n_d3,special_n_d4,n_a1], [n_a1,n_a2], special_n_bothz, d1_d3_special_d4_a1_gridvals, a1a2_gridvals, z_val, ReturnFnParamsCell);

                EV_z=V_Jplus1.*pi_bothz(z_c,:);
                EV_z(isnan(EV_z))=0;
                EV_z=sum(EV_z,2);

                skipinterp=logical(EV_z(aprimeIndex)==EV_z(aprimeplus1Index));
                aprimeProbs=repmat(a2primeProbs,N_a1,1);
                aprimeProbs(skipinterp)=0;

                EV1_z=aprimeProbs.*reshape(EV_z(aprimeIndex),[N_d23*N_a1,N_u]);
                EV2_z=(1-aprimeProbs).*reshape(EV_z(aprimeplus1Index),[N_d23*N_a1,N_u]);
                EV1_z(isnan(EV1_z))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
                EV2_z(isnan(EV2_z))=0;

                EV_z=sum((EV1_z.*pi_u'),2)+sum((EV2_z.*pi_u'),2);

                % Time to refine
                [ReturnMatrix_onlyd3,d1index]=max(reshape(ReturnMatrix_d4z,[N_d1,N_d3*N_a1,N_a]),[],1);
                [EV_onlyd3,d2index]=max(reshape(EV_z,[N_d2,N_d3*N_a1,1]),[],1);

                entireRHS_d4z=shiftdim(ReturnMatrix_onlyd3+DiscountFactorParamsVec*EV_onlyd3,1);

                [Vtemp,maxindex]=max(entireRHS_d4z,[],1);

                V_ford4_jj(:,z_c,d4_c)=shiftdim(Vtemp,1);
                Policy_ford4_jj(:,z_c,d4_c)=shiftdim(maxindex,1);
                d1index_ford4_jj(:,:,z_c,d4_c)=shiftdim(d1index,1);
                d2index_ford4_jj(:,z_c,d4_c)=shiftdim(d2index,1);
            end
        end

        [V_jj,maxindex]=max(V_ford4_jj,[],3); % max over d4
        V(:,:,N_j)=V_jj;
        Policy(4,:,:,N_j)=maxindex;
        maxindex_d4=reshape(maxindex,[N_a*N_bothz,1]);
        d3a1prime_ind=reshape(Policy_ford4_jj((1:1:N_a*N_bothz)'+(N_a*N_bothz)*(maxindex_d4-1)),[1,N_a,N_bothz]);
        Policy(3,:,:,N_j)=shiftdim(rem(d3a1prime_ind-1,N_d3)+1,-1);
        Policy(5,:,:,N_j)=shiftdim(ceil(d3a1prime_ind/N_d3),-1);
        Policy(2,:,:,N_j)=shiftdim(d2index_ford4_jj(d3a1prime_ind+N_d3*N_a1*bothzind+N_d3*N_a1*N_bothz*shiftdim(maxindex-1,-1)),-1);
        d1_lookup=d3a1prime_ind+N_d3*N_a1*aind+N_d3*N_a1*N_a*bothzind+N_d3*N_a1*N_a*N_bothz*shiftdim(maxindex-1,-1);
        Policy(1,:,:,N_j)=shiftdim(d1index_ford4_jj(d1_lookup),-1);
    end
end



%% Iterate backwards through j.
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i \n',jj, N_j)
    end

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
    DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

    aprimeFnParamsVec=CreateVectorFromParams(Parameters, aprimeFnParamNames,jj);
    [a2primeIndex,a2primeProbs]=CreateRiskyAssetFnMatrix(aprimeFn, n_d23, n_a2, n_u, d23_grid, a2_grid, u_grid, aprimeFnParamsVec,2);

    aprimeIndex=repelem((1:1:N_a1)',N_d23,N_u)+N_a1*repmat(a2primeIndex-1,N_a1,1);
    aprimeplus1Index=repelem((1:1:N_a1)',N_d23,N_u)+N_a1*repmat(a2primeIndex,N_a1,1);

    EV=V(:,:,jj+1);

    if isstruct(pi_semiz_J)
        pi_semiz=gpuArray(reshape(full(pi_semiz_J.(['j',num2str(jj)])),[N_semiz,N_semiz,N_d4]));
    else
        pi_semiz=pi_semiz_J(:,:,:,jj);
    end

    if vfoptions.lowmemory==0
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz(:,:,d4_c));
            d1_d3_special_d4_a1_gridvals=gpuArray(CreateGridvals([n_d1,n_d3,special_n_d4,n_a1], [d1_grid; d3_grid; d4_gridvals(d4_c,:)'; a1_grid], 1));
            ReturnMatrix_d4=CreateReturnFnMatrix_Case2_Disc(ReturnFn, [n_d1,n_d3,special_n_d4,n_a1], [n_a1,n_a2], n_bothz, d1_d3_special_d4_a1_gridvals, a1a2_gridvals, bothz_gridvals_J(:,:,jj), ReturnFnParamsCell);

            EVinf=(V(:,:,jj+1)==-Inf);
            EV=V(:,:,jj+1);
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);

            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a2primeProbs,N_a1,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a1,N_u,N_bothz]);

            EV1=EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1));
            EV2=EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1));

            EV1=reshape(EV1,[N_d23*N_a1,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV2,[N_d23*N_a1,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;

            EV=sum((EV1.*pi_u'),2)+sum((EV2.*pi_u'),2);

            % Time to refine
            [ReturnMatrix_onlyd3,d1index]=max(reshape(ReturnMatrix_d4,[N_d1,N_d3*N_a1,N_a,N_bothz]),[],1);
            [EV_onlyd3,d2index]=max(reshape(EV,[N_d2,N_d3*N_a1,1,N_bothz]),[],1);

            entireRHS=shiftdim(ReturnMatrix_onlyd3+DiscountFactorParamsVec*EV_onlyd3,1);

            [Vtemp,maxindex]=max(entireRHS,[],1);

            V_ford4_jj(:,:,d4_c)=shiftdim(Vtemp,1);
            Policy_ford4_jj(:,:,d4_c)=shiftdim(maxindex,1);
            d1index_ford4_jj(:,:,:,d4_c)=shiftdim(d1index,1);
            d2index_ford4_jj(:,:,d4_c)=squeeze(d2index);
        end

        [V_jj,maxindex]=max(V_ford4_jj,[],3);
        V(:,:,jj)=V_jj;
        Policy(4,:,:,jj)=maxindex;
        maxindex_d4=reshape(maxindex,[N_a*N_bothz,1]);
        d3a1prime_ind=reshape(Policy_ford4_jj((1:1:N_a*N_bothz)'+(N_a*N_bothz)*(maxindex_d4-1)),[1,N_a,N_bothz]);
        Policy(3,:,:,jj)=shiftdim(rem(d3a1prime_ind-1,N_d3)+1,-1);
        Policy(5,:,:,jj)=shiftdim(ceil(d3a1prime_ind/N_d3),-1);
        Policy(2,:,:,jj)=shiftdim(d2index_ford4_jj(d3a1prime_ind+N_d3*N_a1*bothzind+N_d3*N_a1*N_bothz*shiftdim(maxindex-1,-1)),-1);
        d1_lookup=d3a1prime_ind+N_d3*N_a1*aind+N_d3*N_a1*N_a*bothzind+N_d3*N_a1*N_a*N_bothz*shiftdim(maxindex-1,-1);
        Policy(1,:,:,jj)=shiftdim(d1index_ford4_jj(d1_lookup),-1);

    elseif vfoptions.lowmemory==1 % loop over z (markov), vectorize over semiz
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz(:,:,d4_c));
            d1_d3_special_d4_a1_gridvals=gpuArray(CreateGridvals([n_d1,n_d3,special_n_d4,n_a1], [d1_grid; d3_grid; d4_gridvals(d4_c,:)'; a1_grid], 1));

            EVinf=(V(:,:,jj+1)==-Inf);
            EV=V(:,:,jj+1);
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz';
            EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_bothz]);

            skipinterp=logical(EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1))==EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1)));
            aprimeProbs=repmat(a2primeProbs,N_a1,N_bothz);
            aprimeProbs(skipinterp)=0;
            aprimeProbs=reshape(aprimeProbs,[N_d23*N_a1,N_u,N_bothz]);

            EV1=EV(aprimeIndex(:)+N_a*((1:1:N_bothz)-1));
            EV2=EV(aprimeplus1Index(:)+N_a*((1:1:N_bothz)-1));

            EV1=reshape(EV1,[N_d23*N_a1,N_u,N_bothz]).*aprimeProbs;
            EV2=reshape(EV2,[N_d23*N_a1,N_u,N_bothz]).*(1-aprimeProbs);
            EV1(isnan(EV1))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
            EV2(isnan(EV2))=0;

            EV=sum((EV1.*pi_u'),2)+sum((EV2.*pi_u'),2);

            [EV_onlyd3,d2index]=max(reshape(EV,[N_d2,N_d3*N_a1,1,N_bothz]),[],1);
            d2index_ford4_jj(:,:,d4_c)=squeeze(d2index);

            for z_c=1:N_z
                semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
                z_valblock=bothz_gridvals_J(semizblock,:,jj);
                ReturnMatrix_d4z=CreateReturnFnMatrix_Case2_Disc(ReturnFn, [n_d1,n_d3,special_n_d4,n_a1], [n_a1,n_a2], [n_semiz,ones(1,length(n_z))], d1_d3_special_d4_a1_gridvals, a1a2_gridvals, z_valblock, ReturnFnParamsCell);

                [ReturnMatrix_onlyd3,d1index]=max(reshape(ReturnMatrix_d4z,[N_d1,N_d3*N_a1,N_a,N_semiz]),[],1);
                entireRHS_d4z=shiftdim(ReturnMatrix_onlyd3+DiscountFactorParamsVec*EV_onlyd3(:,:,:,semizblock),1);

                [Vtemp,maxindex]=max(entireRHS_d4z,[],1);

                V_ford4_jj(:,semizblock,d4_c)=shiftdim(Vtemp,1);
                Policy_ford4_jj(:,semizblock,d4_c)=shiftdim(maxindex,1);
                d1index_ford4_jj(:,:,semizblock,d4_c)=shiftdim(d1index,1);
            end
        end

        [V_jj,maxindex]=max(V_ford4_jj,[],3);
        V(:,:,jj)=V_jj;
        Policy(4,:,:,jj)=maxindex;
        maxindex_d4=reshape(maxindex,[N_a*N_bothz,1]);
        d3a1prime_ind=reshape(Policy_ford4_jj((1:1:N_a*N_bothz)'+(N_a*N_bothz)*(maxindex_d4-1)),[1,N_a,N_bothz]);
        Policy(3,:,:,jj)=shiftdim(rem(d3a1prime_ind-1,N_d3)+1,-1);
        Policy(5,:,:,jj)=shiftdim(ceil(d3a1prime_ind/N_d3),-1);
        Policy(2,:,:,jj)=shiftdim(d2index_ford4_jj(d3a1prime_ind+N_d3*N_a1*bothzind+N_d3*N_a1*N_bothz*shiftdim(maxindex-1,-1)),-1);
        d1_lookup=d3a1prime_ind+N_d3*N_a1*aind+N_d3*N_a1*N_a*bothzind+N_d3*N_a1*N_a*N_bothz*shiftdim(maxindex-1,-1);
        Policy(1,:,:,jj)=shiftdim(d1index_ford4_jj(d1_lookup),-1);

    elseif vfoptions.lowmemory>=2 % loop over bothz (outer semiz, inner z); also covers any higher lowmemory values
        for d4_c=1:N_d4
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz(:,:,d4_c));
            d1_d3_special_d4_a1_gridvals=gpuArray(CreateGridvals([n_d1,n_d3,special_n_d4,n_a1], [d1_grid; d3_grid; d4_gridvals(d4_c,:)'; a1_grid], 1));
            for z_c=1:N_bothz
                z_val=bothz_gridvals_J(z_c,:,jj);
                ReturnMatrix_d4z=CreateReturnFnMatrix_Case2_Disc(ReturnFn, [n_d1,n_d3,special_n_d4,n_a1], [n_a1,n_a2], special_n_bothz, d1_d3_special_d4_a1_gridvals, a1a2_gridvals, z_val, ReturnFnParamsCell);

                EV_z=EV.*pi_bothz(z_c,:);
                EV_z(isnan(EV_z))=0;
                EV_z=sum(EV_z,2);

                skipinterp=logical(EV_z(aprimeIndex)==EV_z(aprimeplus1Index));
                aprimeProbs=repmat(a2primeProbs,N_a1,1);
                aprimeProbs(skipinterp)=0;

                EV1_z=aprimeProbs.*reshape(EV_z(aprimeIndex),[N_d23*N_a1,N_u]);
                EV2_z=(1-aprimeProbs).*reshape(EV_z(aprimeplus1Index),[N_d23*N_a1,N_u]);
                EV1_z(isnan(EV1_z))=0; % a zero weight against an infinite node gives 0*(-Inf)=NaN, so the term contributes nothing
                EV2_z(isnan(EV2_z))=0;

                EV_z=sum((EV1_z.*pi_u'),2)+sum((EV2_z.*pi_u'),2);

                [ReturnMatrix_onlyd3,d1index]=max(reshape(ReturnMatrix_d4z,[N_d1,N_d3*N_a1,N_a]),[],1);
                [EV_onlyd3,d2index]=max(reshape(EV_z,[N_d2,N_d3*N_a1,1]),[],1);

                entireRHS_d4z=shiftdim(ReturnMatrix_onlyd3+DiscountFactorParamsVec*EV_onlyd3,1);

                [Vtemp,maxindex]=max(entireRHS_d4z,[],1);

                V_ford4_jj(:,z_c,d4_c)=shiftdim(Vtemp,1);
                Policy_ford4_jj(:,z_c,d4_c)=shiftdim(maxindex,1);
                d1index_ford4_jj(:,:,z_c,d4_c)=shiftdim(d1index,1);
                d2index_ford4_jj(:,z_c,d4_c)=shiftdim(d2index,1);
            end
        end

        [V_jj,maxindex]=max(V_ford4_jj,[],3);
        V(:,:,jj)=V_jj;
        Policy(4,:,:,jj)=maxindex;
        maxindex_d4=reshape(maxindex,[N_a*N_bothz,1]);
        d3a1prime_ind=reshape(Policy_ford4_jj((1:1:N_a*N_bothz)'+(N_a*N_bothz)*(maxindex_d4-1)),[1,N_a,N_bothz]);
        Policy(3,:,:,jj)=shiftdim(rem(d3a1prime_ind-1,N_d3)+1,-1);
        Policy(5,:,:,jj)=shiftdim(ceil(d3a1prime_ind/N_d3),-1);
        Policy(2,:,:,jj)=shiftdim(d2index_ford4_jj(d3a1prime_ind+N_d3*N_a1*bothzind+N_d3*N_a1*N_bothz*shiftdim(maxindex-1,-1)),-1);
        d1_lookup=d3a1prime_ind+N_d3*N_a1*aind+N_d3*N_a1*N_a*bothzind+N_d3*N_a1*N_a*N_bothz*shiftdim(maxindex-1,-1);
        Policy(1,:,:,jj)=shiftdim(d1index_ford4_jj(d1_lookup),-1);
    end
end


end
