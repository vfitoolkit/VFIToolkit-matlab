function [Vtilde,Policy,Valt,Policyalt]=ValueFnIter_FHorz_QuasiHyperbolicSemiExoN_GI2A_e_raw(n_d1, n_d2, n_a, n_z, n_semiz, n_e, N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions, beta0)
% Naive QH + SemiExo + GI2A (grid interpolation layer on the first endogenous
% state only, a2 enumerated in full), with d1, with z, with e.
%
% Naive: Valt_j   = max u + beta*E[Valt_{j+1}]         (exponential discounter)
%        Vtilde_j = max u + beta_0*beta*E[Valt_{j+1}]  (agent's choice)
% The two discount factors generally pick different midpoints, so each pass
% re-derives its own midpoint/a1primeindexes/layer-2 return matrix.

n_bothz=[n_semiz,n_z];

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=N_d1*N_d2;
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=N_semiz*N_z;
N_e=prod(n_e);

Valt=zeros(N_a,N_bothz,N_e,N_j,'gpuArray');
Vtilde=zeros(N_a,N_bothz,N_e,N_j,'gpuArray');
Policy=zeros(6,N_a,N_bothz,N_e,N_j,'gpuArray');
Policy(6,:,:,:,:)=2; % 1=all weight to lower coarse a1, 2=usual linear weights, 3=all weight to upper coarse a1
Policyalt=zeros(6,N_a,N_bothz,N_e,N_j,'gpuArray'); % exponential discounter's optimal choice
Policyalt(6,:,:,:,:)=2;

%% Split a
n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

%% Grid interpolation
n2short=vfoptions.ngridinterp;
n2long=vfoptions.ngridinterp*2+3;
a1prime_grid=interp1(1:1:N_a1,a1_grid,linspace(1,N_a1,N_a1+(N_a1-1)*n2short))';
N_a1fine=length(a1prime_grid);

%% Combine d1 and d2 grids
special_n_d=[n_d1,ones(1,length(n_d2))];
d_gridvals=[repmat(d1_gridvals,N_d2,1),repelem(d2_gridvals,N_d1,1)];
d12_gridvals=permute(reshape(d_gridvals,[N_d1,N_d2,length(n_d1)+length(n_d2)]),[1,3,2]);

%% Indexing helpers
a2ind=shiftdim(gpuArray(0:1:N_a2-1),-1);
bothzind=gpuArray(0:1:N_bothz-1);
eind=shiftdim(gpuArray(0:1:N_e-1),-1);
bothzBind=shiftdim(gpuArray(0:1:N_bothz-1),-4);
a12ind=gpuArray(0:1:N_a1*N_a2-1)';

% lowmemory: which shocks are looped vs vectorised (spec: =1 loop e; =2 outer z/inner e, vec semiz; =3 joint bothz/inner e)
if vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory==2
    special_n_z=ones(1,length(n_z));
    special_n_e=ones(1,length(n_e));
    semizind =gpuArray(0:1:N_semiz-1);              % semiz-block analogue of bothzind (L2)
    semizBind=shiftdim(gpuArray(0:1:N_semiz-1),-4); % semiz-block analogue of bothzBind (L2)
elseif vfoptions.lowmemory==3
    special_n_bothz=ones(1,length(n_semiz)+length(n_z));
    special_n_e=ones(1,length(n_e));
end

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

pi_e_J=shiftdim(pi_e_J,-2); % Move e probabilities to third dimension

%% Preallocate
V_ford2=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
d1_ford2=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
mid_ford2=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
L2a1_ford2=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
L2a2_ford2=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
flag_ford2=2*ones(N_a,N_bothz,N_e,N_d2,'gpuArray');
V_ford2alt=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
d1_ford2alt=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
mid_ford2alt=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
L2a1_ford2alt=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
L2a2_ford2alt=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
flag_ford2alt=2*ones(N_a,N_bothz,N_e,N_d2,'gpuArray');

%% j=N_j
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, N_j);

if ~isfield(vfoptions,'V_Jplus1')

  if vfoptions.lowmemory==0
    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);

        ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 1, 0);
        [~,maxindex]=max(ReturnMatrix,[],2);
        midpoint=max(min(maxindex,n_a1-1),2);

        a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 2, 0);
        [Vtempii,maxindexL2]=max(ReturnMatrix_ii,[],1);
        maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
        maxindexL2a=ceil(maxindexL2/N_d1);
        maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
        maxindexL2a2=ceil(maxindexL2a/n2long);

        % L2 flag (per d2): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
        mL2d1 = shiftdim(maxindexL2d1,1);
        mL2a1 = shiftdim(maxindexL2a1,1);
        mL2a2 = shiftdim(maxindexL2a2,1);
        linidx_lower  = mL2d1                  + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        linidx_upper  = mL2d1 + N_d1*(n2long-1) + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
        isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
        inLowerStrict = (mL2a1 >= 2)         & (mL2a1 <= n2short+1);
        inUpperStrict = (mL2a1 >= n2short+3) & (mL2a1 <= n2long-1);
        flag_ford2(:,:,:,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

        V_ford2(:,:,:,d2_c)=shiftdim(Vtempii,1);
        d1_ford2(:,:,:,d2_c)=shiftdim(maxindexL2d1,1);
        mid_ford2(:,:,:,d2_c)=midpoint(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind+N_d1*N_a2*N_a*N_bothz*eind);
        L2a1_ford2(:,:,:,d2_c)=shiftdim(maxindexL2a1,1);
        L2a2_ford2(:,:,:,d2_c)=shiftdim(maxindexL2a2,1);
    end

  elseif vfoptions.lowmemory==1 % loop e, vectorise bothz
    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);

            ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 1, 0);
            [~,maxindex]=max(ReturnMatrix,[],2);
            midpoint=max(min(maxindex,n_a1-1),2);

            a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 2, 0);
            [Vtempii,maxindexL2]=max(ReturnMatrix_ii,[],1);
            maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
            maxindexL2a=ceil(maxindexL2/N_d1);
            maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
            maxindexL2a2=ceil(maxindexL2a/n2long);

            % L2 flag (per d2,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
            mL2d1 = shiftdim(maxindexL2d1,1);
            mL2a1 = shiftdim(maxindexL2a1,1);
            mL2a2 = shiftdim(maxindexL2a2,1);
            linidx_lower  = mL2d1                  + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            linidx_upper  = mL2d1 + N_d1*(n2long-1) + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
            isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
            inLowerStrict = (mL2a1 >= 2)         & (mL2a1 <= n2short+1);
            inUpperStrict = (mL2a1 >= n2short+3) & (mL2a1 <= n2long-1);
            flag_ford2(:,:,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

            V_ford2(:,:,e_c,d2_c)=shiftdim(Vtempii,1);
            d1_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2d1,1);
            mid_ford2(:,:,e_c,d2_c)=midpoint(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind);
            L2a1_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2a1,1);
            L2a2_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2a2,1);
        end
    end

  elseif vfoptions.lowmemory==2 % outer z / inner e, vectorise semiz
    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);
        for z_c=1:N_z
            semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
            z_valblock=bothz_gridvals_J(semizblock,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);

                ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, z_valblock, e_val, ReturnFnParamsCell, 1, 0);
                [~,maxindex]=max(ReturnMatrix,[],2);
                midpoint=max(min(maxindex,n_a1-1),2);

                a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_valblock, e_val, ReturnFnParamsCell, 2, 0);
                [Vtempii,maxindexL2]=max(ReturnMatrix_ii,[],1);
                maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
                maxindexL2a=ceil(maxindexL2/N_d1);
                maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
                maxindexL2a2=ceil(maxindexL2a/n2long);

                % L2 flag (per d2,z,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
                mL2d1 = shiftdim(maxindexL2d1,1);
                mL2a1 = shiftdim(maxindexL2a1,1);
                mL2a2 = shiftdim(maxindexL2a2,1);
                linidx_lower  = mL2d1                  + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                linidx_upper  = mL2d1 + N_d1*(n2long-1) + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
                isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
                inLowerStrict = (mL2a1 >= 2)         & (mL2a1 <= n2short+1);
                inUpperStrict = (mL2a1 >= n2short+3) & (mL2a1 <= n2long-1);
                flag_ford2(:,semizblock,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

                V_ford2(:,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                d1_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2d1,1);
                mid_ford2(:,semizblock,e_c,d2_c)=midpoint(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*semizind);
                L2a1_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a1,1);
                L2a2_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a2,1);
            end
        end
    end

  elseif vfoptions.lowmemory==3 % joint bothz / inner e
    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);
        for z_c=1:N_bothz
            z_val=bothz_gridvals_J(z_c,:,N_j);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);

                ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, z_val, e_val, ReturnFnParamsCell, 1, 0);
                [~,maxindex]=max(ReturnMatrix,[],2);
                midpoint=max(min(maxindex,n_a1-1),2);

                a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_val, e_val, ReturnFnParamsCell, 2, 0);
                [Vtempii,maxindexL2]=max(ReturnMatrix_ii,[],1);
                maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
                maxindexL2a=ceil(maxindexL2/N_d1);
                maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
                maxindexL2a2=ceil(maxindexL2a/n2long);

                % L2 flag (per d2,z,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
                mL2d1 = shiftdim(maxindexL2d1,1);
                mL2a1 = shiftdim(maxindexL2a1,1);
                mL2a2 = shiftdim(maxindexL2a2,1);
                linidx_lower  = mL2d1                  + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind;
                linidx_upper  = mL2d1 + N_d1*(n2long-1) + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind;
                isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
                isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
                inLowerStrict = (mL2a1 >= 2)         & (mL2a1 <= n2short+1);
                inUpperStrict = (mL2a1 >= n2short+3) & (mL2a1 <= n2long-1);
                flag_ford2(:,z_c,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

                V_ford2(:,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                d1_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2d1,1);
                mid_ford2(:,z_c,e_c,d2_c)=midpoint(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind);
                L2a1_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a1,1);
                L2a2_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a2,1);
            end
        end
    end
  end

    [V_jj,d2_max]=max(V_ford2,[],4);
    Valt(:,:,:,N_j)=V_jj;
    Policy(2,:,:,:,N_j)=shiftdim(d2_max,-1);
    M=N_a*N_bothz*N_e;
    d2_max_lin=reshape(d2_max,[M,1]);
    idx=(1:M)'+M*(d2_max_lin-1);
    Policy(1,:,:,:,N_j)=reshape(d1_ford2(idx), [1,N_a,N_bothz,N_e]);
    Policy(3,:,:,:,N_j)=reshape(mid_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(4,:,:,:,N_j)=reshape(L2a2_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(5,:,:,:,N_j)=reshape(L2a1_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(6,:,:,:,N_j)=reshape(flag_ford2(idx),[1,N_a,N_bothz,N_e]);

    Vtilde(:,:,:,N_j)=Valt(:,:,:,N_j);
    % terminal period: QH and exponential discounter coincide
    Policyalt(:,:,:,:,N_j)=Policy(:,:,:,:,N_j);
    Policyalt(6,:,:,:,N_j)=Policy(6,:,:,:,N_j);
else
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames, N_j);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;
    V_next=sum(reshape(vfoptions.V_Jplus1,[N_a,N_bothz,N_e]).*pi_e_J(1,1,:,N_j+1),3);

    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);
        pi_bothz=kron(pi_z_J(:,:,N_j),pi_semiz_J(:,:,d2_c,N_j));

      if vfoptions.lowmemory==0
        EVinf=(V_next==-Inf);
        EV=V_next;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_bothz';
        EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_bothz]);
        EV=reshape(EV,[N_a1,N_a2,1,1,N_bothz]);
        EVinterp=interp1(a1_grid,EV,a1prime_grid);

        ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 1, 0);
        %% Valt (beta) -- exponential discounter (also gives Policyalt)
        entireRHSalt=ReturnMatrix+beta*shiftdim(EV,-1);
        [~,maxindexalt]=max(entireRHSalt,[],2);
        midpointalt=max(min(maxindexalt,n_a1-1),2);

        a1primeindexesalt=(midpointalt+(midpointalt-1)*n2short)+(-n2short-1:1:1+n2short);
        ReturnMatrix_iialt=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexesalt), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 2, 0);
        aprimealt=a1primeindexesalt+N_a1fine*a2ind+N_a1fine*N_a2*bothzBind;
        entireRHS_iialt=ReturnMatrix_iialt+beta*reshape(EVinterp(aprimealt),[N_d1*n2long*N_a2,N_a,N_bothz,N_e]);
        [Vtempiialt,maxindexL2alt]=max(entireRHS_iialt,[],1);
        maxindexL2d1alt=rem(maxindexL2alt-1,N_d1)+1;
        maxindexL2aalt=ceil(maxindexL2alt/N_d1);
        maxindexL2a1alt=rem(maxindexL2aalt-1,n2long)+1;
        maxindexL2a2alt=ceil(maxindexL2aalt/n2long);

        % L2 flag (per d2): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
        mL2d1alt = shiftdim(maxindexL2d1alt,1);
        mL2a1alt = shiftdim(maxindexL2a1alt,1);
        mL2a2alt = shiftdim(maxindexL2a2alt,1);
        linidx_loweralt  = mL2d1alt                  + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        linidx_upperalt  = mL2d1alt + N_d1*(n2long-1) + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        isInfLoweralt    = (ReturnMatrix_iialt(linidx_loweralt) == -Inf);
        isInfUpperalt    = (ReturnMatrix_iialt(linidx_upperalt) == -Inf);
        inLowerStrictalt = (mL2a1alt >= 2)         & (mL2a1alt <= n2short+1);
        inUpperStrictalt = (mL2a1alt >= n2short+3) & (mL2a1alt <= n2long-1);
        flag_ford2alt(:,:,:,d2_c) = 2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt);

        V_ford2alt(:,:,:,d2_c)=shiftdim(Vtempiialt,1);
        d1_ford2alt(:,:,:,d2_c)=shiftdim(maxindexL2d1alt,1);
        mid_ford2alt(:,:,:,d2_c)=midpointalt(shiftdim(maxindexL2d1alt,1)+N_d1*(shiftdim(maxindexL2a2alt,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind+N_d1*N_a2*N_a*N_bothz*eind);
        L2a1_ford2alt(:,:,:,d2_c)=shiftdim(maxindexL2a1alt,1);
        L2a2_ford2alt(:,:,:,d2_c)=shiftdim(maxindexL2a2alt,1);

        %% Vtilde (beta0*beta) -- the QH agent's own choice
        entireRHS=ReturnMatrix+beta0beta*shiftdim(EV,-1);
        [~,maxindex]=max(entireRHS,[],2);
        midpoint=max(min(maxindex,n_a1-1),2);

        a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_gridvals_J(:,:,N_j), ReturnFnParamsCell, 2, 0);
        aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*bothzBind;
        entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EVinterp(aprime),[N_d1*n2long*N_a2,N_a,N_bothz,N_e]);
        [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
        maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
        maxindexL2a=ceil(maxindexL2/N_d1);
        maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
        maxindexL2a2=ceil(maxindexL2a/n2long);

        % L2 flag (per d2): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
        mL2d1 = shiftdim(maxindexL2d1,1);
        mL2a1 = shiftdim(maxindexL2a1,1);
        mL2a2 = shiftdim(maxindexL2a2,1);
        linidx_lower  = mL2d1                  + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        linidx_upper  = mL2d1 + N_d1*(n2long-1) + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
        isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
        inLowerStrict = (mL2a1 >= 2)         & (mL2a1 <= n2short+1);
        inUpperStrict = (mL2a1 >= n2short+3) & (mL2a1 <= n2long-1);
        flag_ford2(:,:,:,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

        V_ford2(:,:,:,d2_c)=shiftdim(Vtempii,1);
        d1_ford2(:,:,:,d2_c)=shiftdim(maxindexL2d1,1);
        mid_ford2(:,:,:,d2_c)=midpoint(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind+N_d1*N_a2*N_a*N_bothz*eind);
        L2a1_ford2(:,:,:,d2_c)=shiftdim(maxindexL2a1,1);
        L2a2_ford2(:,:,:,d2_c)=shiftdim(maxindexL2a2,1);

      elseif vfoptions.lowmemory==1 % loop e, vectorise bothz
        EVinf=(V_next==-Inf);
        EV=V_next;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_bothz';
        EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_bothz]);
        EV=reshape(EV,[N_a1,N_a2,1,1,N_bothz]);
        EVinterp=interp1(a1_grid,EV,a1prime_grid);
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,N_j);

            ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 1, 0);
            %% Valt (beta) -- exponential discounter (also gives Policyalt)
            entireRHSalt=ReturnMatrix+beta*shiftdim(EV,-1);
            [~,maxindexalt]=max(entireRHSalt,[],2);
            midpointalt=max(min(maxindexalt,n_a1-1),2);

            a1primeindexesalt=(midpointalt+(midpointalt-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_iialt=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesalt), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 2, 0);
            aprimealt=a1primeindexesalt+N_a1fine*a2ind+N_a1fine*N_a2*bothzBind;
            entireRHS_iialt=ReturnMatrix_iialt+beta*reshape(EVinterp(aprimealt),[N_d1*n2long*N_a2,N_a,N_bothz]);
            [Vtempiialt,maxindexL2alt]=max(entireRHS_iialt,[],1);
            maxindexL2d1alt=rem(maxindexL2alt-1,N_d1)+1;
            maxindexL2aalt=ceil(maxindexL2alt/N_d1);
            maxindexL2a1alt=rem(maxindexL2aalt-1,n2long)+1;
            maxindexL2a2alt=ceil(maxindexL2aalt/n2long);

            % L2 flag (per d2,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
            mL2d1alt = shiftdim(maxindexL2d1alt,1);
            mL2a1alt = shiftdim(maxindexL2a1alt,1);
            mL2a2alt = shiftdim(maxindexL2a2alt,1);
            linidx_loweralt  = mL2d1alt                  + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            linidx_upperalt  = mL2d1alt + N_d1*(n2long-1) + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            isInfLoweralt    = (ReturnMatrix_iialt(linidx_loweralt) == -Inf);
            isInfUpperalt    = (ReturnMatrix_iialt(linidx_upperalt) == -Inf);
            inLowerStrictalt = (mL2a1alt >= 2)         & (mL2a1alt <= n2short+1);
            inUpperStrictalt = (mL2a1alt >= n2short+3) & (mL2a1alt <= n2long-1);
            flag_ford2alt(:,:,e_c,d2_c) = 2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt);

            V_ford2alt(:,:,e_c,d2_c)=shiftdim(Vtempiialt,1);
            d1_ford2alt(:,:,e_c,d2_c)=shiftdim(maxindexL2d1alt,1);
            mid_ford2alt(:,:,e_c,d2_c)=midpointalt(shiftdim(maxindexL2d1alt,1)+N_d1*(shiftdim(maxindexL2a2alt,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind);
            L2a1_ford2alt(:,:,e_c,d2_c)=shiftdim(maxindexL2a1alt,1);
            L2a2_ford2alt(:,:,e_c,d2_c)=shiftdim(maxindexL2a2alt,1);

            %% Vtilde (beta0*beta) -- the QH agent's own choice
            entireRHS=ReturnMatrix+beta0beta*shiftdim(EV,-1);
            [~,maxindex]=max(entireRHS,[],2);
            midpoint=max(min(maxindex,n_a1-1),2);

            a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,N_j), e_val, ReturnFnParamsCell, 2, 0);
            aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*bothzBind;
            entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EVinterp(aprime),[N_d1*n2long*N_a2,N_a,N_bothz]);
            [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
            maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
            maxindexL2a=ceil(maxindexL2/N_d1);
            maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
            maxindexL2a2=ceil(maxindexL2a/n2long);

            % L2 flag (per d2,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
            mL2d1 = shiftdim(maxindexL2d1,1);
            mL2a1 = shiftdim(maxindexL2a1,1);
            mL2a2 = shiftdim(maxindexL2a2,1);
            linidx_lower  = mL2d1                  + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            linidx_upper  = mL2d1 + N_d1*(n2long-1) + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
            isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
            inLowerStrict = (mL2a1 >= 2)         & (mL2a1 <= n2short+1);
            inUpperStrict = (mL2a1 >= n2short+3) & (mL2a1 <= n2long-1);
            flag_ford2(:,:,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

            V_ford2(:,:,e_c,d2_c)=shiftdim(Vtempii,1);
            d1_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2d1,1);
            mid_ford2(:,:,e_c,d2_c)=midpoint(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind);
            L2a1_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2a1,1);
            L2a2_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2a2,1);
        end

      elseif vfoptions.lowmemory==2 % outer z / inner e, vectorise semiz
        for z_c=1:N_z
            semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
            z_valblock=bothz_gridvals_J(semizblock,:,N_j);
            EVinf=(V_next==-Inf);
            EV=V_next;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz(semizblock,:)';
            EV(EVinf*(pi_bothz(semizblock,:)'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_semiz]);
            EV=reshape(EV,[N_a1,N_a2,1,1,N_semiz]);
            EVinterp=interp1(a1_grid,EV,a1prime_grid);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);

                ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, z_valblock, e_val, ReturnFnParamsCell, 1, 0);
                %% Valt (beta) -- exponential discounter (also gives Policyalt)
                entireRHSalt=ReturnMatrix+beta*shiftdim(EV,-1);
                [~,maxindexalt]=max(entireRHSalt,[],2);
                midpointalt=max(min(maxindexalt,n_a1-1),2);

                a1primeindexesalt=(midpointalt+(midpointalt-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_iialt=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesalt), a2_grid, a1_grid, a2_grid, z_valblock, e_val, ReturnFnParamsCell, 2, 0);
                aprimealt=a1primeindexesalt+N_a1fine*a2ind+N_a1fine*N_a2*semizBind;
                entireRHS_iialt=ReturnMatrix_iialt+beta*reshape(EVinterp(aprimealt),[N_d1*n2long*N_a2,N_a,N_semiz]);
                [Vtempiialt,maxindexL2alt]=max(entireRHS_iialt,[],1);
                maxindexL2d1alt=rem(maxindexL2alt-1,N_d1)+1;
                maxindexL2aalt=ceil(maxindexL2alt/N_d1);
                maxindexL2a1alt=rem(maxindexL2aalt-1,n2long)+1;
                maxindexL2a2alt=ceil(maxindexL2aalt/n2long);

                % L2 flag (per d2,z,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
                mL2d1alt = shiftdim(maxindexL2d1alt,1);
                mL2a1alt = shiftdim(maxindexL2a1alt,1);
                mL2a2alt = shiftdim(maxindexL2a2alt,1);
                linidx_loweralt  = mL2d1alt                  + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                linidx_upperalt  = mL2d1alt + N_d1*(n2long-1) + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                isInfLoweralt    = (ReturnMatrix_iialt(linidx_loweralt) == -Inf);
                isInfUpperalt    = (ReturnMatrix_iialt(linidx_upperalt) == -Inf);
                inLowerStrictalt = (mL2a1alt >= 2)         & (mL2a1alt <= n2short+1);
                inUpperStrictalt = (mL2a1alt >= n2short+3) & (mL2a1alt <= n2long-1);
                flag_ford2alt(:,semizblock,e_c,d2_c) = 2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt);

                V_ford2alt(:,semizblock,e_c,d2_c)=shiftdim(Vtempiialt,1);
                d1_ford2alt(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2d1alt,1);
                mid_ford2alt(:,semizblock,e_c,d2_c)=midpointalt(shiftdim(maxindexL2d1alt,1)+N_d1*(shiftdim(maxindexL2a2alt,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*semizind);
                L2a1_ford2alt(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a1alt,1);
                L2a2_ford2alt(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a2alt,1);

                %% Vtilde (beta0*beta) -- the QH agent's own choice
                entireRHS=ReturnMatrix+beta0beta*shiftdim(EV,-1);
                [~,maxindex]=max(entireRHS,[],2);
                midpoint=max(min(maxindex,n_a1-1),2);

                a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_valblock, e_val, ReturnFnParamsCell, 2, 0);
                aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*semizBind;
                entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EVinterp(aprime),[N_d1*n2long*N_a2,N_a,N_semiz]);
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
                maxindexL2a=ceil(maxindexL2/N_d1);
                maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
                maxindexL2a2=ceil(maxindexL2a/n2long);

                % L2 flag (per d2,z,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
                mL2d1 = shiftdim(maxindexL2d1,1);
                mL2a1 = shiftdim(maxindexL2a1,1);
                mL2a2 = shiftdim(maxindexL2a2,1);
                linidx_lower  = mL2d1                  + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                linidx_upper  = mL2d1 + N_d1*(n2long-1) + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
                isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
                inLowerStrict = (mL2a1 >= 2)         & (mL2a1 <= n2short+1);
                inUpperStrict = (mL2a1 >= n2short+3) & (mL2a1 <= n2long-1);
                flag_ford2(:,semizblock,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

                V_ford2(:,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                d1_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2d1,1);
                mid_ford2(:,semizblock,e_c,d2_c)=midpoint(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*semizind);
                L2a1_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a1,1);
                L2a2_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a2,1);
            end
        end

      elseif vfoptions.lowmemory==3 % joint bothz / inner e
        for z_c=1:N_bothz
            z_val=bothz_gridvals_J(z_c,:,N_j);
            EV=V_next.*shiftdim(pi_bothz(z_c,:)',-1);
            EV(isnan(EV))=0;
            EV=sum(EV,2);
            EV=reshape(EV,[N_a1,N_a2]);
            EVinterp=interp1(a1_grid,EV,a1prime_grid);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,N_j);

                ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, z_val, e_val, ReturnFnParamsCell, 1, 0);
                %% Valt (beta) -- exponential discounter (also gives Policyalt)
                entireRHSalt=ReturnMatrix+beta*shiftdim(EV,-1);
                [~,maxindexalt]=max(entireRHSalt,[],2);
                midpointalt=max(min(maxindexalt,n_a1-1),2);

                a1primeindexesalt=(midpointalt+(midpointalt-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_iialt=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesalt), a2_grid, a1_grid, a2_grid, z_val, e_val, ReturnFnParamsCell, 2, 0);
                aprimealt=a1primeindexesalt+N_a1fine*a2ind;
                entireRHS_iialt=ReturnMatrix_iialt+beta*reshape(EVinterp(aprimealt),[N_d1*n2long*N_a2,N_a]);
                [Vtempiialt,maxindexL2alt]=max(entireRHS_iialt,[],1);
                maxindexL2d1alt=rem(maxindexL2alt-1,N_d1)+1;
                maxindexL2aalt=ceil(maxindexL2alt/N_d1);
                maxindexL2a1alt=rem(maxindexL2aalt-1,n2long)+1;
                maxindexL2a2alt=ceil(maxindexL2aalt/n2long);

                % L2 flag (per d2,z,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
                mL2d1alt = shiftdim(maxindexL2d1alt,1);
                mL2a1alt = shiftdim(maxindexL2a1alt,1);
                mL2a2alt = shiftdim(maxindexL2a2alt,1);
                linidx_loweralt  = mL2d1alt                  + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind;
                linidx_upperalt  = mL2d1alt + N_d1*(n2long-1) + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind;
                isInfLoweralt    = (ReturnMatrix_iialt(linidx_loweralt) == -Inf);
                isInfUpperalt    = (ReturnMatrix_iialt(linidx_upperalt) == -Inf);
                inLowerStrictalt = (mL2a1alt >= 2)         & (mL2a1alt <= n2short+1);
                inUpperStrictalt = (mL2a1alt >= n2short+3) & (mL2a1alt <= n2long-1);
                flag_ford2alt(:,z_c,e_c,d2_c) = 2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt);

                V_ford2alt(:,z_c,e_c,d2_c)=shiftdim(Vtempiialt,1);
                d1_ford2alt(:,z_c,e_c,d2_c)=shiftdim(maxindexL2d1alt,1);
                mid_ford2alt(:,z_c,e_c,d2_c)=midpointalt(shiftdim(maxindexL2d1alt,1)+N_d1*(shiftdim(maxindexL2a2alt,1)-1)+N_d1*N_a2*a12ind);
                L2a1_ford2alt(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a1alt,1);
                L2a2_ford2alt(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a2alt,1);

                %% Vtilde (beta0*beta) -- the QH agent's own choice
                entireRHS=ReturnMatrix+beta0beta*shiftdim(EV,-1);
                [~,maxindex]=max(entireRHS,[],2);
                midpoint=max(min(maxindex,n_a1-1),2);

                a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_val, e_val, ReturnFnParamsCell, 2, 0);
                aprime=a1primeindexes+N_a1fine*a2ind;
                entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EVinterp(aprime),[N_d1*n2long*N_a2,N_a]);
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
                maxindexL2a=ceil(maxindexL2/N_d1);
                maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
                maxindexL2a2=ceil(maxindexL2a/n2long);

                % L2 flag (per d2,z,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
                mL2d1 = shiftdim(maxindexL2d1,1);
                mL2a1 = shiftdim(maxindexL2a1,1);
                mL2a2 = shiftdim(maxindexL2a2,1);
                linidx_lower  = mL2d1                  + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind;
                linidx_upper  = mL2d1 + N_d1*(n2long-1) + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind;
                isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
                isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
                inLowerStrict = (mL2a1 >= 2)         & (mL2a1 <= n2short+1);
                inUpperStrict = (mL2a1 >= n2short+3) & (mL2a1 <= n2long-1);
                flag_ford2(:,z_c,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

                V_ford2(:,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                d1_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2d1,1);
                mid_ford2(:,z_c,e_c,d2_c)=midpoint(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind);
                L2a1_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a1,1);
                L2a2_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a2,1);
            end
        end
      end
    end

    [Valt_jj,d2_maxalt]=max(V_ford2alt,[],4);
    Valt(:,:,:,N_j)=Valt_jj;
    Policyalt(2,:,:,:,N_j)=shiftdim(d2_maxalt,-1);
    Malt=N_a*N_bothz*N_e;
    d2_maxalt_lin=reshape(d2_maxalt,[Malt,1]);
    idxalt=(1:Malt)'+Malt*(d2_maxalt_lin-1);
    Policyalt(1,:,:,:,N_j)=reshape(d1_ford2alt(idxalt), [1,N_a,N_bothz,N_e]);
    Policyalt(3,:,:,:,N_j)=reshape(mid_ford2alt(idxalt),[1,N_a,N_bothz,N_e]);
    Policyalt(4,:,:,:,N_j)=reshape(L2a2_ford2alt(idxalt),[1,N_a,N_bothz,N_e]);
    Policyalt(5,:,:,:,N_j)=reshape(L2a1_ford2alt(idxalt),[1,N_a,N_bothz,N_e]);
    Policyalt(6,:,:,:,N_j)=reshape(flag_ford2alt(idxalt),[1,N_a,N_bothz,N_e]);

    [V_jj,d2_max]=max(V_ford2,[],4);
    Vtilde(:,:,:,N_j)=V_jj;
    Policy(2,:,:,:,N_j)=shiftdim(d2_max,-1);
    M=N_a*N_bothz*N_e;
    d2_max_lin=reshape(d2_max,[M,1]);
    idx=(1:M)'+M*(d2_max_lin-1);
    Policy(1,:,:,:,N_j)=reshape(d1_ford2(idx), [1,N_a,N_bothz,N_e]);
    Policy(3,:,:,:,N_j)=reshape(mid_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(4,:,:,:,N_j)=reshape(L2a2_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(5,:,:,:,N_j)=reshape(L2a1_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(6,:,:,:,N_j)=reshape(flag_ford2(idx),[1,N_a,N_bothz,N_e]);
end

%% Backward iteration
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i (counting backwards to 1) \n',jj, N_j)
    end

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, jj);
    DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames, jj);
    beta=prod(DiscountFactorParamsVec);
    beta0beta=beta0*beta;

    V_next=sum(Valt(:,:,:,jj+1).*pi_e_J(1,1,:,jj+1),3); % naive: continuation is the exponential value fn

    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);
        pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj));

      if vfoptions.lowmemory==0
        EVinf=(V_next==-Inf);
        EV=V_next;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_bothz';
        EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_bothz]);
        EV=reshape(EV,[N_a1,N_a2,1,1,N_bothz]);
        EVinterp=interp1(a1_grid,EV,a1prime_grid);

        ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 1, 0);
        %% Valt (beta) -- exponential discounter (also gives Policyalt)
        entireRHSalt=ReturnMatrix+beta*shiftdim(EV,-1);
        [~,maxindexalt]=max(entireRHSalt,[],2);
        midpointalt=max(min(maxindexalt,n_a1-1),2);

        a1primeindexesalt=(midpointalt+(midpointalt-1)*n2short)+(-n2short-1:1:1+n2short);
        ReturnMatrix_iialt=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexesalt), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 2, 0);
        aprimealt=a1primeindexesalt+N_a1fine*a2ind+N_a1fine*N_a2*bothzBind;
        entireRHS_iialt=ReturnMatrix_iialt+beta*reshape(EVinterp(aprimealt),[N_d1*n2long*N_a2,N_a,N_bothz,N_e]);
        [Vtempiialt,maxindexL2alt]=max(entireRHS_iialt,[],1);
        maxindexL2d1alt=rem(maxindexL2alt-1,N_d1)+1;
        maxindexL2aalt=ceil(maxindexL2alt/N_d1);
        maxindexL2a1alt=rem(maxindexL2aalt-1,n2long)+1;
        maxindexL2a2alt=ceil(maxindexL2aalt/n2long);

        % L2 flag (per d2): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
        mL2d1alt = shiftdim(maxindexL2d1alt,1);
        mL2a1alt = shiftdim(maxindexL2a1alt,1);
        mL2a2alt = shiftdim(maxindexL2a2alt,1);
        linidx_loweralt  = mL2d1alt                  + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        linidx_upperalt  = mL2d1alt + N_d1*(n2long-1) + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        isInfLoweralt    = (ReturnMatrix_iialt(linidx_loweralt) == -Inf);
        isInfUpperalt    = (ReturnMatrix_iialt(linidx_upperalt) == -Inf);
        inLowerStrictalt = (mL2a1alt >= 2)         & (mL2a1alt <= n2short+1);
        inUpperStrictalt = (mL2a1alt >= n2short+3) & (mL2a1alt <= n2long-1);
        flag_ford2alt(:,:,:,d2_c) = 2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt);

        V_ford2alt(:,:,:,d2_c)=shiftdim(Vtempiialt,1);
        d1_ford2alt(:,:,:,d2_c)=shiftdim(maxindexL2d1alt,1);
        mid_ford2alt(:,:,:,d2_c)=midpointalt(shiftdim(maxindexL2d1alt,1)+N_d1*(shiftdim(maxindexL2a2alt,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind+N_d1*N_a2*N_a*N_bothz*eind);
        L2a1_ford2alt(:,:,:,d2_c)=shiftdim(maxindexL2a1alt,1);
        L2a2_ford2alt(:,:,:,d2_c)=shiftdim(maxindexL2a2alt,1);

        %% Vtilde (beta0*beta) -- the QH agent's own choice
        entireRHS=ReturnMatrix+beta0beta*shiftdim(EV,-1);
        [~,maxindex]=max(entireRHS,[],2);
        midpoint=max(min(maxindex,n_a1-1),2);

        a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell, 2, 0);
        aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*bothzBind;
        entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EVinterp(aprime),[N_d1*n2long*N_a2,N_a,N_bothz,N_e]);
        [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
        maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
        maxindexL2a=ceil(maxindexL2/N_d1);
        maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
        maxindexL2a2=ceil(maxindexL2a/n2long);

        % L2 flag (per d2): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
        mL2d1 = shiftdim(maxindexL2d1,1);
        mL2a1 = shiftdim(maxindexL2a1,1);
        mL2a2 = shiftdim(maxindexL2a2,1);
        linidx_lower  = mL2d1                  + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        linidx_upper  = mL2d1 + N_d1*(n2long-1) + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind + N_d1*n2long*N_a2*N_a*N_bothz*eind;
        isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
        isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
        inLowerStrict = (mL2a1 >= 2)         & (mL2a1 <= n2short+1);
        inUpperStrict = (mL2a1 >= n2short+3) & (mL2a1 <= n2long-1);
        flag_ford2(:,:,:,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

        V_ford2(:,:,:,d2_c)=shiftdim(Vtempii,1);
        d1_ford2(:,:,:,d2_c)=shiftdim(maxindexL2d1,1);
        mid_ford2(:,:,:,d2_c)=midpoint(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind+N_d1*N_a2*N_a*N_bothz*eind);
        L2a1_ford2(:,:,:,d2_c)=shiftdim(maxindexL2a1,1);
        L2a2_ford2(:,:,:,d2_c)=shiftdim(maxindexL2a2,1);

      elseif vfoptions.lowmemory==1 % loop e, vectorise bothz
        EVinf=(V_next==-Inf);
        EV=V_next;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_bothz';
        EV(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_bothz]);
        EV=reshape(EV,[N_a1,N_a2,1,1,N_bothz]);
        EVinterp=interp1(a1_grid,EV,a1prime_grid);
        for e_c=1:N_e
            e_val=e_gridvals_J(e_c,:,jj);

            ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 1, 0);
            %% Valt (beta) -- exponential discounter (also gives Policyalt)
            entireRHSalt=ReturnMatrix+beta*shiftdim(EV,-1);
            [~,maxindexalt]=max(entireRHSalt,[],2);
            midpointalt=max(min(maxindexalt,n_a1-1),2);

            a1primeindexesalt=(midpointalt+(midpointalt-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_iialt=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesalt), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 2, 0);
            aprimealt=a1primeindexesalt+N_a1fine*a2ind+N_a1fine*N_a2*bothzBind;
            entireRHS_iialt=ReturnMatrix_iialt+beta*reshape(EVinterp(aprimealt),[N_d1*n2long*N_a2,N_a,N_bothz]);
            [Vtempiialt,maxindexL2alt]=max(entireRHS_iialt,[],1);
            maxindexL2d1alt=rem(maxindexL2alt-1,N_d1)+1;
            maxindexL2aalt=ceil(maxindexL2alt/N_d1);
            maxindexL2a1alt=rem(maxindexL2aalt-1,n2long)+1;
            maxindexL2a2alt=ceil(maxindexL2aalt/n2long);

            % L2 flag (per d2,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
            mL2d1alt = shiftdim(maxindexL2d1alt,1);
            mL2a1alt = shiftdim(maxindexL2a1alt,1);
            mL2a2alt = shiftdim(maxindexL2a2alt,1);
            linidx_loweralt  = mL2d1alt                  + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            linidx_upperalt  = mL2d1alt + N_d1*(n2long-1) + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            isInfLoweralt    = (ReturnMatrix_iialt(linidx_loweralt) == -Inf);
            isInfUpperalt    = (ReturnMatrix_iialt(linidx_upperalt) == -Inf);
            inLowerStrictalt = (mL2a1alt >= 2)         & (mL2a1alt <= n2short+1);
            inUpperStrictalt = (mL2a1alt >= n2short+3) & (mL2a1alt <= n2long-1);
            flag_ford2alt(:,:,e_c,d2_c) = 2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt);

            V_ford2alt(:,:,e_c,d2_c)=shiftdim(Vtempiialt,1);
            d1_ford2alt(:,:,e_c,d2_c)=shiftdim(maxindexL2d1alt,1);
            mid_ford2alt(:,:,e_c,d2_c)=midpointalt(shiftdim(maxindexL2d1alt,1)+N_d1*(shiftdim(maxindexL2a2alt,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind);
            L2a1_ford2alt(:,:,e_c,d2_c)=shiftdim(maxindexL2a1alt,1);
            L2a2_ford2alt(:,:,e_c,d2_c)=shiftdim(maxindexL2a2alt,1);

            %% Vtilde (beta0*beta) -- the QH agent's own choice
            entireRHS=ReturnMatrix+beta0beta*shiftdim(EV,-1);
            [~,maxindex]=max(entireRHS,[],2);
            midpoint=max(min(maxindex,n_a1-1),2);

            a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell, 2, 0);
            aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*bothzBind;
            entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EVinterp(aprime),[N_d1*n2long*N_a2,N_a,N_bothz]);
            [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
            maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
            maxindexL2a=ceil(maxindexL2/N_d1);
            maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
            maxindexL2a2=ceil(maxindexL2a/n2long);

            % L2 flag (per d2,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
            mL2d1 = shiftdim(maxindexL2d1,1);
            mL2a1 = shiftdim(maxindexL2a1,1);
            mL2a2 = shiftdim(maxindexL2a2,1);
            linidx_lower  = mL2d1                  + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            linidx_upper  = mL2d1 + N_d1*(n2long-1) + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*bothzind;
            isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
            isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
            inLowerStrict = (mL2a1 >= 2)         & (mL2a1 <= n2short+1);
            inUpperStrict = (mL2a1 >= n2short+3) & (mL2a1 <= n2long-1);
            flag_ford2(:,:,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

            V_ford2(:,:,e_c,d2_c)=shiftdim(Vtempii,1);
            d1_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2d1,1);
            mid_ford2(:,:,e_c,d2_c)=midpoint(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*bothzind);
            L2a1_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2a1,1);
            L2a2_ford2(:,:,e_c,d2_c)=shiftdim(maxindexL2a2,1);
        end

      elseif vfoptions.lowmemory==2 % outer z / inner e, vectorise semiz
        for z_c=1:N_z
            semizblock=(z_c-1)*N_semiz+(1:1:N_semiz);
            z_valblock=bothz_gridvals_J(semizblock,:,jj);
            EVinf=(V_next==-Inf);
            EV=V_next;
            EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV=EV*pi_bothz(semizblock,:)';
            EV(EVinf*(pi_bothz(semizblock,:)'>0)>0)=-Inf; % exact -Inf restoration
            EV=reshape(EV,[N_a,1,N_semiz]);
            EV=reshape(EV,[N_a1,N_a2,1,1,N_semiz]);
            EVinterp=interp1(a1_grid,EV,a1prime_grid);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);

                ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, z_valblock, e_val, ReturnFnParamsCell, 1, 0);
                %% Valt (beta) -- exponential discounter (also gives Policyalt)
                entireRHSalt=ReturnMatrix+beta*shiftdim(EV,-1);
                [~,maxindexalt]=max(entireRHSalt,[],2);
                midpointalt=max(min(maxindexalt,n_a1-1),2);

                a1primeindexesalt=(midpointalt+(midpointalt-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_iialt=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesalt), a2_grid, a1_grid, a2_grid, z_valblock, e_val, ReturnFnParamsCell, 2, 0);
                aprimealt=a1primeindexesalt+N_a1fine*a2ind+N_a1fine*N_a2*semizBind;
                entireRHS_iialt=ReturnMatrix_iialt+beta*reshape(EVinterp(aprimealt),[N_d1*n2long*N_a2,N_a,N_semiz]);
                [Vtempiialt,maxindexL2alt]=max(entireRHS_iialt,[],1);
                maxindexL2d1alt=rem(maxindexL2alt-1,N_d1)+1;
                maxindexL2aalt=ceil(maxindexL2alt/N_d1);
                maxindexL2a1alt=rem(maxindexL2aalt-1,n2long)+1;
                maxindexL2a2alt=ceil(maxindexL2aalt/n2long);

                % L2 flag (per d2,z,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
                mL2d1alt = shiftdim(maxindexL2d1alt,1);
                mL2a1alt = shiftdim(maxindexL2a1alt,1);
                mL2a2alt = shiftdim(maxindexL2a2alt,1);
                linidx_loweralt  = mL2d1alt                  + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                linidx_upperalt  = mL2d1alt + N_d1*(n2long-1) + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                isInfLoweralt    = (ReturnMatrix_iialt(linidx_loweralt) == -Inf);
                isInfUpperalt    = (ReturnMatrix_iialt(linidx_upperalt) == -Inf);
                inLowerStrictalt = (mL2a1alt >= 2)         & (mL2a1alt <= n2short+1);
                inUpperStrictalt = (mL2a1alt >= n2short+3) & (mL2a1alt <= n2long-1);
                flag_ford2alt(:,semizblock,e_c,d2_c) = 2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt);

                V_ford2alt(:,semizblock,e_c,d2_c)=shiftdim(Vtempiialt,1);
                d1_ford2alt(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2d1alt,1);
                mid_ford2alt(:,semizblock,e_c,d2_c)=midpointalt(shiftdim(maxindexL2d1alt,1)+N_d1*(shiftdim(maxindexL2a2alt,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*semizind);
                L2a1_ford2alt(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a1alt,1);
                L2a2_ford2alt(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a2alt,1);

                %% Vtilde (beta0*beta) -- the QH agent's own choice
                entireRHS=ReturnMatrix+beta0beta*shiftdim(EV,-1);
                [~,maxindex]=max(entireRHS,[],2);
                midpoint=max(min(maxindex,n_a1-1),2);

                a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, [n_semiz,special_n_z], special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_valblock, e_val, ReturnFnParamsCell, 2, 0);
                aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*semizBind;
                entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EVinterp(aprime),[N_d1*n2long*N_a2,N_a,N_semiz]);
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
                maxindexL2a=ceil(maxindexL2/N_d1);
                maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
                maxindexL2a2=ceil(maxindexL2a/n2long);

                % L2 flag (per d2,z,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
                mL2d1 = shiftdim(maxindexL2d1,1);
                mL2a1 = shiftdim(maxindexL2a1,1);
                mL2a2 = shiftdim(maxindexL2a2,1);
                linidx_lower  = mL2d1                  + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                linidx_upper  = mL2d1 + N_d1*(n2long-1) + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind + N_d1*n2long*N_a2*N_a*semizind;
                isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
                isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
                inLowerStrict = (mL2a1 >= 2)         & (mL2a1 <= n2short+1);
                inUpperStrict = (mL2a1 >= n2short+3) & (mL2a1 <= n2long-1);
                flag_ford2(:,semizblock,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

                V_ford2(:,semizblock,e_c,d2_c)=shiftdim(Vtempii,1);
                d1_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2d1,1);
                mid_ford2(:,semizblock,e_c,d2_c)=midpoint(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind+N_d1*N_a2*N_a*semizind);
                L2a1_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a1,1);
                L2a2_ford2(:,semizblock,e_c,d2_c)=shiftdim(maxindexL2a2,1);
            end
        end

      elseif vfoptions.lowmemory==3 % joint bothz / inner e
        for z_c=1:N_bothz
            z_val=bothz_gridvals_J(z_c,:,jj);
            EV=V_next.*shiftdim(pi_bothz(z_c,:)',-1);
            EV(isnan(EV))=0;
            EV=sum(EV,2);
            EV=reshape(EV,[N_a1,N_a2]);
            EVinterp=interp1(a1_grid,EV,a1prime_grid);
            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);

                ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, z_val, e_val, ReturnFnParamsCell, 1, 0);
                %% Valt (beta) -- exponential discounter (also gives Policyalt)
                entireRHSalt=ReturnMatrix+beta*shiftdim(EV,-1);
                [~,maxindexalt]=max(entireRHSalt,[],2);
                midpointalt=max(min(maxindexalt,n_a1-1),2);

                a1primeindexesalt=(midpointalt+(midpointalt-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_iialt=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexesalt), a2_grid, a1_grid, a2_grid, z_val, e_val, ReturnFnParamsCell, 2, 0);
                aprimealt=a1primeindexesalt+N_a1fine*a2ind;
                entireRHS_iialt=ReturnMatrix_iialt+beta*reshape(EVinterp(aprimealt),[N_d1*n2long*N_a2,N_a]);
                [Vtempiialt,maxindexL2alt]=max(entireRHS_iialt,[],1);
                maxindexL2d1alt=rem(maxindexL2alt-1,N_d1)+1;
                maxindexL2aalt=ceil(maxindexL2alt/N_d1);
                maxindexL2a1alt=rem(maxindexL2aalt-1,n2long)+1;
                maxindexL2a2alt=ceil(maxindexL2aalt/n2long);

                % L2 flag (per d2,z,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
                mL2d1alt = shiftdim(maxindexL2d1alt,1);
                mL2a1alt = shiftdim(maxindexL2a1alt,1);
                mL2a2alt = shiftdim(maxindexL2a2alt,1);
                linidx_loweralt  = mL2d1alt                  + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind;
                linidx_upperalt  = mL2d1alt + N_d1*(n2long-1) + N_d1*n2long*(mL2a2alt-1) + N_d1*n2long*N_a2*a12ind;
                isInfLoweralt    = (ReturnMatrix_iialt(linidx_loweralt) == -Inf);
                isInfUpperalt    = (ReturnMatrix_iialt(linidx_upperalt) == -Inf);
                inLowerStrictalt = (mL2a1alt >= 2)         & (mL2a1alt <= n2short+1);
                inUpperStrictalt = (mL2a1alt >= n2short+3) & (mL2a1alt <= n2long-1);
                flag_ford2alt(:,z_c,e_c,d2_c) = 2 + (inLowerStrictalt & isInfLoweralt) - (inUpperStrictalt & isInfUpperalt);

                V_ford2alt(:,z_c,e_c,d2_c)=shiftdim(Vtempiialt,1);
                d1_ford2alt(:,z_c,e_c,d2_c)=shiftdim(maxindexL2d1alt,1);
                mid_ford2alt(:,z_c,e_c,d2_c)=midpointalt(shiftdim(maxindexL2d1alt,1)+N_d1*(shiftdim(maxindexL2a2alt,1)-1)+N_d1*N_a2*a12ind);
                L2a1_ford2alt(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a1alt,1);
                L2a2_ford2alt(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a2alt,1);

                %% Vtilde (beta0*beta) -- the QH agent's own choice
                entireRHS=ReturnMatrix+beta0beta*shiftdim(EV,-1);
                [~,maxindex]=max(entireRHS,[],2);
                midpoint=max(min(maxindex,n_a1-1),2);

                a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
                ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A_e(ReturnFn, special_n_d, special_n_bothz, special_n_e, d12c_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_val, e_val, ReturnFnParamsCell, 2, 0);
                aprime=a1primeindexes+N_a1fine*a2ind;
                entireRHS_ii=ReturnMatrix_ii+beta0beta*reshape(EVinterp(aprime),[N_d1*n2long*N_a2,N_a]);
                [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
                maxindexL2d1=rem(maxindexL2-1,N_d1)+1;
                maxindexL2a=ceil(maxindexL2/N_d1);
                maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
                maxindexL2a2=ceil(maxindexL2a/n2long);

                % L2 flag (per d2,z,e): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d1, a2prime)
                mL2d1 = shiftdim(maxindexL2d1,1);
                mL2a1 = shiftdim(maxindexL2a1,1);
                mL2a2 = shiftdim(maxindexL2a2,1);
                linidx_lower  = mL2d1                  + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind;
                linidx_upper  = mL2d1 + N_d1*(n2long-1) + N_d1*n2long*(mL2a2-1) + N_d1*n2long*N_a2*a12ind;
                isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
                isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
                inLowerStrict = (mL2a1 >= 2)         & (mL2a1 <= n2short+1);
                inUpperStrict = (mL2a1 >= n2short+3) & (mL2a1 <= n2long-1);
                flag_ford2(:,z_c,e_c,d2_c) = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

                V_ford2(:,z_c,e_c,d2_c)=shiftdim(Vtempii,1);
                d1_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2d1,1);
                mid_ford2(:,z_c,e_c,d2_c)=midpoint(shiftdim(maxindexL2d1,1)+N_d1*(shiftdim(maxindexL2a2,1)-1)+N_d1*N_a2*a12ind);
                L2a1_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a1,1);
                L2a2_ford2(:,z_c,e_c,d2_c)=shiftdim(maxindexL2a2,1);
            end
        end
      end
    end

    [Valt_jj,d2_maxalt]=max(V_ford2alt,[],4);
    Valt(:,:,:,jj)=Valt_jj;
    Policyalt(2,:,:,:,jj)=shiftdim(d2_maxalt,-1);
    Malt=N_a*N_bothz*N_e;
    d2_maxalt_lin=reshape(d2_maxalt,[Malt,1]);
    idxalt=(1:Malt)'+Malt*(d2_maxalt_lin-1);
    Policyalt(1,:,:,:,jj)=reshape(d1_ford2alt(idxalt), [1,N_a,N_bothz,N_e]);
    Policyalt(3,:,:,:,jj)=reshape(mid_ford2alt(idxalt),[1,N_a,N_bothz,N_e]);
    Policyalt(4,:,:,:,jj)=reshape(L2a2_ford2alt(idxalt),[1,N_a,N_bothz,N_e]);
    Policyalt(5,:,:,:,jj)=reshape(L2a1_ford2alt(idxalt),[1,N_a,N_bothz,N_e]);
    Policyalt(6,:,:,:,jj)=reshape(flag_ford2alt(idxalt),[1,N_a,N_bothz,N_e]);

    [V_jj,d2_max]=max(V_ford2,[],4);
    Vtilde(:,:,:,jj)=V_jj;
    Policy(2,:,:,:,jj)=shiftdim(d2_max,-1);
    M=N_a*N_bothz*N_e;
    d2_max_lin=reshape(d2_max,[M,1]);
    idx=(1:M)'+M*(d2_max_lin-1);
    Policy(1,:,:,:,jj)=reshape(d1_ford2(idx), [1,N_a,N_bothz,N_e]);
    Policy(3,:,:,:,jj)=reshape(mid_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(4,:,:,:,jj)=reshape(L2a2_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(5,:,:,:,jj)=reshape(L2a1_ford2(idx),[1,N_a,N_bothz,N_e]);
    Policy(6,:,:,:,jj)=reshape(flag_ford2(idx),[1,N_a,N_bothz,N_e]);
end


%% Convert Policy(3) from midpoint to lower grid point, Policy(5) from -n2short-1:1+n2short to 1:n2short+2
adjust=(Policy(5,:,:,:,:)<1+n2short+1);
Policy(3,:,:,:,:)=Policy(3,:,:,:,:)-adjust;
Policy(5,:,:,:,:)=Policy(5,:,:,:,:)-(n2short+1)*(~adjust);

adjustalt=(Policyalt(5,:,:,:,:)<1+n2short+1); % if second layer is choosing below midpoint
Policyalt(3,:,:,:,:)=Policyalt(3,:,:,:,:)-adjustalt; % lower grid point
Policyalt(5,:,:,:,:)=Policyalt(5,:,:,:,:)-(n2short+1)*(~adjustalt);

% Policy=Policy(1,:,:,:,:)+N_d1*(Policy(2,:,:,:,:)-1)+N_d*(Policy(3,:,:,:,:)-1)+N_d*N_a1*(Policy(4,:,:,:,:)-1)+N_d*N_a1*N_a2*(Policy(5,:,:,:,:)-1)+N_d*N_a1*N_a2*(n2short+2)*(Policy(6,:,:,:,:)-1);


end
