function [V,Policy]=ValueFnIter_FHorz_GulPesendorfer_SemiExo_GI2A_nod1_noz_raw(n_d2, n_a, n_semiz, N_j, d2_gridvals, a_grid, semiz_gridvals_J, pi_semiz_J, ReturnFn, TemptationFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, TemptationFnParamNames, vfoptions)
% SemiExo + GI2A (two-endo grid interpolation), no d1, no z, no e.
% Combines the SemiExo d2/pi_semiz iteration with the 2-endo GI2A machinery.
% Treats semiz as the markov shock argument to CreateReturnFnMatrix_Disc_DC2A.
% Gul-Pesendorfer with a semi-exogenous state and the grid interpolation layer over two
% endogenous states: interpolation applies to a1prime only, a2prime is fully scanned in the
% fine stage. The tempted objective u+v+beta*EV goes through the standard per-d2 two-stage
% machinery (the coarse midpoint/argmax and the fine a1prime window are those of the TEMPTED
% objective, with the L2 -Inf flag based on u+v); the most-tempting term is the max of v over
% the FINE a1prime grid jointly with a2prime, found by the same two-stage scheme but around
% v's OWN coarse argmax (otherwise the chosen fine point could be more tempting than the
% coarse max of v, making the self-control cost negative): a per-d2 fine max is collected
% alongside each inner solve and the max over d2 is subtracted from V after the outer max
% (the '-max v' term is constant w.r.t. the choice given the state, so the subtraction after
% the d2-max is exact).

N_d2=prod(n_d2);
N_a=prod(n_a);
N_semiz=prod(n_semiz);

V=zeros(N_a,N_semiz,N_j,'gpuArray');
% Policy: 4 channels [d2, a1prime midpoint, a2prime, a1prime L2]
Policy=zeros(5,N_a,N_semiz,N_j,'gpuArray');
Policy(5,:,:,:)=2; % 1=all weight to lower coarse a1, 2=usual linear weights, 3=all weight to upper coarse a1

%% Split a into a1 and a2 (a1 is interpolated, a2 is on the standard grid)
n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=prod(n_a1);
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

%% Grid interpolation
n2short=vfoptions.ngridinterp; % evenly spaced points between each a1 grid pair
n2long=vfoptions.ngridinterp*2+3; % total a1prime points around midpoint at layer 2
a1prime_grid=interp1(1:1:N_a1,a1_grid,linspace(1,N_a1,N_a1+(N_a1-1)*n2short))';
N_a1fine=length(a1prime_grid);

%% Precompute indexing helpers (treating semiz like z)
a2ind=shiftdim(gpuArray(0:1:N_a2-1),-1);     % singleton on first dim
semizind =shiftdim(gpuArray(0:1:N_semiz-1),-1);  % singleton on first dim
semizBind=shiftdim(gpuArray(0:1:N_semiz-1),-4);  % singleton on first four dims (for aprime in layer 2)
a12ind=gpuArray(0:1:N_a1*N_a2-1);

special_n_d2=ones(1,length(n_d2));

% lowmemory: which shocks are looped vs vectorised (spec: =1 loop semiz)
if vfoptions.lowmemory==1
    special_n_semiz=ones(1,length(n_semiz));
end

%% Preallocate per-d2 storage
V_ford2=zeros(N_a,N_semiz,N_d2,'gpuArray');
mid_ford2=zeros(N_a,N_semiz,N_d2,'gpuArray');
L2a1_ford2=zeros(N_a,N_semiz,N_d2,'gpuArray');
L2a2_ford2=zeros(N_a,N_semiz,N_d2,'gpuArray');
flag_ford2=2*ones(N_a,N_semiz,N_d2,'gpuArray');
MostTempting_ford2=zeros(N_a,N_semiz,N_d2,'gpuArray'); % per-d2 fine (a1prime,a2prime) max of the temptation

%% j=N_j
ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, N_j);
TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames, N_j);

if ~isfield(vfoptions,'V_Jplus1')
    % No continuation. d2 still appears in ReturnFn — loop over d2_c.
  if vfoptions.lowmemory==0
    for d2_c=1:N_d2
        d2_val=d2_gridvals(d2_c,:);

        % Layer 1: coarse
        % CreateReturnFnMatrix_Disc_DC2A returns shape [N_d, N_a1prime, N_a2prime, N_a1, N_a2, N_z] (with special_n_d2=[1] -> N_d=1; semiz used as z)
        ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, special_n_d2, n_semiz, d2_val, a1_grid, a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,N_j), ReturnFnParamsCell, 1, 0);
        TemptationMatrix=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, n_semiz, d2_val, a1_grid, a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,N_j), TemptationFnParamsCell, 1, 0);
        [~,maxindex]=max(ReturnMatrix+TemptationMatrix,[],2); % max over a1prime (dim 2). maxindex shape: [1,1,N_a2,N_a1,N_a2,N_semiz]

        % Most-tempting term: two-stage max of v over the FINE grid, around v's own coarse argmax
        [~,maxindexT]=max(TemptationMatrix,[],2);
        midpointT=max(min(maxindexT,n_a1-1),2);
        a1primeindexesT=(midpointT+(midpointT-1)*n2short)+(-n2short-1:1:1+n2short);
        TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, n_semiz, d2_val, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,N_j), TemptationFnParamsCell, 2, 0);
        MostTempting_ford2(:,:,d2_c)=shiftdim(max(TemptationMatrix_Tii,[],1),1); % fine (a1prime,a2prime) max for this d2

        midpoint=max(min(maxindex,n_a1-1),2);

        % Layer 2: fine around midpoint
        a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short); % shape [1,n2long,N_a2,N_a1,N_a2,N_semiz]
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, special_n_d2, n_semiz, d2_val, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,N_j), ReturnFnParamsCell, 2, 0);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, n_semiz, d2_val, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,N_j), TemptationFnParamsCell, 2, 0);
        Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
        [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
        % With N_d=1, maxindexL2 ranges 1..n2long*N_a2: a1primeL2 fastest, a2prime slowest
        maxindexL2a1=rem(maxindexL2-1,n2long)+1;
        maxindexL2a2=ceil(maxindexL2/n2long);

        % L2 flag (per d2): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen a2prime)
        linidx_lower  = 1      + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind + n2long*N_a2*N_a*semizind;
        linidx_upper  = n2long + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind + n2long*N_a2*N_a*semizind;
        isInfLower    = (Ftemp_ii(linidx_lower) == -Inf);
        isInfUpper    = (Ftemp_ii(linidx_upper) == -Inf);
        inLowerStrict = (maxindexL2a1 >= 2)         & (maxindexL2a1 <= n2short+1);
        inUpperStrict = (maxindexL2a1 >= n2short+3) & (maxindexL2a1 <= n2long-1);
        flag_ford2(:,:,d2_c) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

        V_ford2(:,:,d2_c)=shiftdim(Vtempii,1);
        % midpoint shape [1,1,N_a2,N_a1,N_a2,N_semiz]; linear index:
        % i = maxindexL2a2 + N_a2*a12ind + N_a2*N_a*semizind  (a12ind = (a1-1)+N_a1*(a2-1) ranges 0..N_a-1)
        mid_ford2(:,:,d2_c)=midpoint(maxindexL2a2+N_a2*a12ind+N_a2*N_a*semizind);
        L2a1_ford2(:,:,d2_c)=shiftdim(maxindexL2a1,1);
        L2a2_ford2(:,:,d2_c)=shiftdim(maxindexL2a2,1);
    end

  elseif vfoptions.lowmemory==1 % loop semiz
    for d2_c=1:N_d2
        d2_val=d2_gridvals(d2_c,:);
        for semiz_c=1:N_semiz
            semiz_val=semiz_gridvals_J(semiz_c,:,N_j);

            % Layer 1: coarse
            ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, special_n_d2, special_n_semiz, d2_val, a1_grid, a2_grid, a1_grid, a2_grid, semiz_val, ReturnFnParamsCell, 1, 0);
            TemptationMatrix=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, special_n_semiz, d2_val, a1_grid, a2_grid, a1_grid, a2_grid, semiz_val, TemptationFnParamsCell, 1, 0);
            [~,maxindex]=max(ReturnMatrix+TemptationMatrix,[],2); % max over a1prime (dim 2)

            % Most-tempting term: two-stage max of v over the FINE grid, around v's own coarse argmax
            [~,maxindexT]=max(TemptationMatrix,[],2);
            midpointT=max(min(maxindexT,n_a1-1),2);
            a1primeindexesT=(midpointT+(midpointT-1)*n2short)+(-n2short-1:1:1+n2short);
            TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, special_n_semiz, d2_val, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, semiz_val, TemptationFnParamsCell, 2, 0);
            MostTempting_ford2(:,semiz_c,d2_c)=shiftdim(max(TemptationMatrix_Tii,[],1),1); % fine (a1prime,a2prime) max for this d2

            midpoint=max(min(maxindex,n_a1-1),2);

            % Layer 2: fine around midpoint
            a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, special_n_d2, special_n_semiz, d2_val, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, semiz_val, ReturnFnParamsCell, 2, 0);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, special_n_semiz, d2_val, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, semiz_val, TemptationFnParamsCell, 2, 0);
            Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
            [Vtempii,maxindexL2]=max(Ftemp_ii,[],1);
            maxindexL2a1=rem(maxindexL2-1,n2long)+1;
            maxindexL2a2=ceil(maxindexL2/n2long);

            % L2 flag (per d2,semiz): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen a2prime)
            linidx_lower  = 1      + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind;
            linidx_upper  = n2long + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind;
            isInfLower    = (Ftemp_ii(linidx_lower) == -Inf);
            isInfUpper    = (Ftemp_ii(linidx_upper) == -Inf);
            inLowerStrict = (maxindexL2a1 >= 2)         & (maxindexL2a1 <= n2short+1);
            inUpperStrict = (maxindexL2a1 >= n2short+3) & (maxindexL2a1 <= n2long-1);
            flag_ford2(:,semiz_c,d2_c) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

            V_ford2(:,semiz_c,d2_c)=shiftdim(Vtempii,1);
            mid_ford2(:,semiz_c,d2_c)=midpoint(maxindexL2a2+N_a2*a12ind);
            L2a1_ford2(:,semiz_c,d2_c)=shiftdim(maxindexL2a1,1);
            L2a2_ford2(:,semiz_c,d2_c)=shiftdim(maxindexL2a2,1);
        end
    end
  end

    % Take max over d2_c
    [V_jj,d2_max]=max(V_ford2,[],3); % V_jj, d2_max shape: [N_a, N_semiz]
    V(:,:,N_j)=V_jj-max(MostTempting_ford2,[],3); % subtract the most-tempting term
    Policy(1,:,:,N_j)=shiftdim(d2_max,-1);
    d2_max_lin=reshape(d2_max,[N_a*N_semiz,1]);
    idx=(1:N_a*N_semiz)'+(N_a*N_semiz)*(d2_max_lin-1); % into ford2 arrays [N_a,N_semiz,N_d2]
    Policy(2,:,:,N_j)=reshape(mid_ford2(idx), [1,N_a,N_semiz]);
    Policy(3,:,:,N_j)=reshape(L2a2_ford2(idx),[1,N_a,N_semiz]);
    Policy(4,:,:,N_j)=reshape(L2a1_ford2(idx),[1,N_a,N_semiz]);
    Policy(5,:,:,N_j)=reshape(flag_ford2(idx),[1,N_a,N_semiz]);
else
    % Using V_Jplus1 — include continuation value
    DiscountFactorParamsVec=prod(CreateVectorFromParams(Parameters, DiscountFactorParamNames, N_j));
    V_next=reshape(vfoptions.V_Jplus1,[N_a,N_semiz]);

    for d2_c=1:N_d2
        d2_val=d2_gridvals(d2_c,:);
        pi_semiz=pi_semiz_J(:,:,d2_c,N_j); % [N_semiz_from, N_semiz_to]

      if vfoptions.lowmemory==0
        % Expectation over semiz' given (semiz_from, d2): EV[a, semiz_from] = sum_{semiz_to} pi_semiz(from, to) * V(a, semiz_to)
        EVinf=(V_next==-Inf);
        EV=V_next;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_semiz';
        EV(EVinf*(pi_semiz'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_semiz]); % collapse semiz_to dim. EV shape: [N_a, 1, N_semiz_from]
        EV=reshape(EV,[N_a1,N_a2,1,1,N_semiz]); % shape for broadcasting with ReturnMatrix
        EVinterp=interp1(a1_grid,EV,a1prime_grid); % interpolate EV over a1 fine grid -> [N_a1fine, N_a2, 1, 1, N_semiz]

        % Layer 1
        ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, special_n_d2, n_semiz, d2_val, a1_grid, a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,N_j), ReturnFnParamsCell, 1, 0);
        TemptationMatrix=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, n_semiz, d2_val, a1_grid, a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,N_j), TemptationFnParamsCell, 1, 0);
        entireRHS=ReturnMatrix+TemptationMatrix+DiscountFactorParamsVec*shiftdim(EV,-1);
        [~,maxindex]=max(entireRHS,[],2);

        % Most-tempting term: two-stage max of v over the FINE grid, around v's own coarse argmax
        [~,maxindexT]=max(TemptationMatrix,[],2);
        midpointT=max(min(maxindexT,n_a1-1),2);
        a1primeindexesT=(midpointT+(midpointT-1)*n2short)+(-n2short-1:1:1+n2short);
        TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, n_semiz, d2_val, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,N_j), TemptationFnParamsCell, 2, 0);
        MostTempting_ford2(:,:,d2_c)=shiftdim(max(TemptationMatrix_Tii,[],1),1); % fine (a1prime,a2prime) max for this d2

        midpoint=max(min(maxindex,n_a1-1),2);

        % Layer 2
        a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, special_n_d2, n_semiz, d2_val, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,N_j), ReturnFnParamsCell, 2, 0);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, n_semiz, d2_val, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,N_j), TemptationFnParamsCell, 2, 0);
        Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
        aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*semizBind;
        entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp(aprime),[n2long*N_a2,N_a,N_semiz]);
        [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
        maxindexL2a1=rem(maxindexL2-1,n2long)+1;
        maxindexL2a2=ceil(maxindexL2/n2long);

        % L2 flag (per d2): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen a2prime)
        linidx_lower  = 1      + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind + n2long*N_a2*N_a*semizind;
        linidx_upper  = n2long + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind + n2long*N_a2*N_a*semizind;
        isInfLower    = (Ftemp_ii(linidx_lower) == -Inf);
        isInfUpper    = (Ftemp_ii(linidx_upper) == -Inf);
        inLowerStrict = (maxindexL2a1 >= 2)         & (maxindexL2a1 <= n2short+1);
        inUpperStrict = (maxindexL2a1 >= n2short+3) & (maxindexL2a1 <= n2long-1);
        flag_ford2(:,:,d2_c) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

        V_ford2(:,:,d2_c)=shiftdim(Vtempii,1);
        mid_ford2(:,:,d2_c)=midpoint(maxindexL2a2+N_a2*a12ind+N_a2*N_a*semizind);
        L2a1_ford2(:,:,d2_c)=shiftdim(maxindexL2a1,1);
        L2a2_ford2(:,:,d2_c)=shiftdim(maxindexL2a2,1);

      elseif vfoptions.lowmemory==1 % loop semiz
        for semiz_c=1:N_semiz
            semiz_val=semiz_gridvals_J(semiz_c,:,N_j);

            % Expectation over semiz' given (semiz_c, d2): EV[a] = sum_{semiz_to} pi_semiz(semiz_c, semiz_to) * V(a, semiz_to)
            EV=V_next.*shiftdim(pi_semiz(semiz_c,:)',-1);
            EV(isnan(EV))=0;
            EV=sum(EV,2);
            EV=reshape(EV,[N_a1,N_a2]);
            EVinterp=interp1(a1_grid,EV,a1prime_grid);

            % Layer 1
            ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, special_n_d2, special_n_semiz, d2_val, a1_grid, a2_grid, a1_grid, a2_grid, semiz_val, ReturnFnParamsCell, 1, 0);
            TemptationMatrix=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, special_n_semiz, d2_val, a1_grid, a2_grid, a1_grid, a2_grid, semiz_val, TemptationFnParamsCell, 1, 0);
            entireRHS=ReturnMatrix+TemptationMatrix+DiscountFactorParamsVec*shiftdim(EV,-1);
            [~,maxindex]=max(entireRHS,[],2);

            % Most-tempting term: two-stage max of v over the FINE grid, around v's own coarse argmax
            [~,maxindexT]=max(TemptationMatrix,[],2);
            midpointT=max(min(maxindexT,n_a1-1),2);
            a1primeindexesT=(midpointT+(midpointT-1)*n2short)+(-n2short-1:1:1+n2short);
            TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, special_n_semiz, d2_val, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, semiz_val, TemptationFnParamsCell, 2, 0);
            MostTempting_ford2(:,semiz_c,d2_c)=shiftdim(max(TemptationMatrix_Tii,[],1),1); % fine (a1prime,a2prime) max for this d2

            midpoint=max(min(maxindex,n_a1-1),2);

            % Layer 2
            a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, special_n_d2, special_n_semiz, d2_val, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, semiz_val, ReturnFnParamsCell, 2, 0);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, special_n_semiz, d2_val, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, semiz_val, TemptationFnParamsCell, 2, 0);
            Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
            aprime=a1primeindexes+N_a1fine*a2ind;
            entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp(aprime),[n2long*N_a2,N_a]);
            [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
            maxindexL2a1=rem(maxindexL2-1,n2long)+1;
            maxindexL2a2=ceil(maxindexL2/n2long);

            % L2 flag (per d2,semiz): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen a2prime)
            linidx_lower  = 1      + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind;
            linidx_upper  = n2long + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind;
            isInfLower    = (Ftemp_ii(linidx_lower) == -Inf);
            isInfUpper    = (Ftemp_ii(linidx_upper) == -Inf);
            inLowerStrict = (maxindexL2a1 >= 2)         & (maxindexL2a1 <= n2short+1);
            inUpperStrict = (maxindexL2a1 >= n2short+3) & (maxindexL2a1 <= n2long-1);
            flag_ford2(:,semiz_c,d2_c) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

            V_ford2(:,semiz_c,d2_c)=shiftdim(Vtempii,1);
            mid_ford2(:,semiz_c,d2_c)=midpoint(maxindexL2a2+N_a2*a12ind);
            L2a1_ford2(:,semiz_c,d2_c)=shiftdim(maxindexL2a1,1);
            L2a2_ford2(:,semiz_c,d2_c)=shiftdim(maxindexL2a2,1);
        end
      end
    end

    [V_jj,d2_max]=max(V_ford2,[],3);
    V(:,:,N_j)=V_jj-max(MostTempting_ford2,[],3); % subtract the most-tempting term
    Policy(1,:,:,N_j)=shiftdim(d2_max,-1);
    d2_max_lin=reshape(d2_max,[N_a*N_semiz,1]);
    idx=(1:N_a*N_semiz)'+(N_a*N_semiz)*(d2_max_lin-1);
    Policy(2,:,:,N_j)=reshape(mid_ford2(idx), [1,N_a,N_semiz]);
    Policy(3,:,:,N_j)=reshape(L2a2_ford2(idx),[1,N_a,N_semiz]);
    Policy(4,:,:,N_j)=reshape(L2a1_ford2(idx),[1,N_a,N_semiz]);
    Policy(5,:,:,N_j)=reshape(flag_ford2(idx),[1,N_a,N_semiz]);
end

%% Backward iteration
for reverse_j=1:N_j-1
    jj=N_j-reverse_j;

    if vfoptions.verbose==1
        fprintf('Finite horizon: %i of %i (counting backwards to 1) \n',jj, N_j)
    end

    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames, jj);
    TemptationFnParamsCell=CreateCellFromParams(Parameters, TemptationFnParamNames, jj);
    DiscountFactorParamsVec=prod(CreateVectorFromParams(Parameters, DiscountFactorParamNames, jj));

    V_next=V(:,:,jj+1);

    for d2_c=1:N_d2
        d2_val=d2_gridvals(d2_c,:);
        pi_semiz=pi_semiz_J(:,:,d2_c,jj);

      if vfoptions.lowmemory==0
        EVinf=(V_next==-Inf);
        EV=V_next;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_semiz';
        EV(EVinf*(pi_semiz'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_semiz]);
        EV=reshape(EV,[N_a1,N_a2,1,1,N_semiz]);
        EVinterp=interp1(a1_grid,EV,a1prime_grid);

        ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, special_n_d2, n_semiz, d2_val, a1_grid, a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,jj), ReturnFnParamsCell, 1, 0);
        TemptationMatrix=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, n_semiz, d2_val, a1_grid, a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,jj), TemptationFnParamsCell, 1, 0);
        entireRHS=ReturnMatrix+TemptationMatrix+DiscountFactorParamsVec*shiftdim(EV,-1);
        [~,maxindex]=max(entireRHS,[],2);

        % Most-tempting term: two-stage max of v over the FINE grid, around v's own coarse argmax
        [~,maxindexT]=max(TemptationMatrix,[],2);
        midpointT=max(min(maxindexT,n_a1-1),2);
        a1primeindexesT=(midpointT+(midpointT-1)*n2short)+(-n2short-1:1:1+n2short);
        TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, n_semiz, d2_val, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,jj), TemptationFnParamsCell, 2, 0);
        MostTempting_ford2(:,:,d2_c)=shiftdim(max(TemptationMatrix_Tii,[],1),1); % fine (a1prime,a2prime) max for this d2

        midpoint=max(min(maxindex,n_a1-1),2);

        a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
        ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, special_n_d2, n_semiz, d2_val, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,jj), ReturnFnParamsCell, 2, 0);
        TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, n_semiz, d2_val, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, semiz_gridvals_J(:,:,jj), TemptationFnParamsCell, 2, 0);
        Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
        aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*semizBind;
        entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp(aprime),[n2long*N_a2,N_a,N_semiz]);
        [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
        maxindexL2a1=rem(maxindexL2-1,n2long)+1;
        maxindexL2a2=ceil(maxindexL2/n2long);

        % L2 flag (per d2): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen a2prime)
        linidx_lower  = 1      + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind + n2long*N_a2*N_a*semizind;
        linidx_upper  = n2long + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind + n2long*N_a2*N_a*semizind;
        isInfLower    = (Ftemp_ii(linidx_lower) == -Inf);
        isInfUpper    = (Ftemp_ii(linidx_upper) == -Inf);
        inLowerStrict = (maxindexL2a1 >= 2)         & (maxindexL2a1 <= n2short+1);
        inUpperStrict = (maxindexL2a1 >= n2short+3) & (maxindexL2a1 <= n2long-1);
        flag_ford2(:,:,d2_c) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

        V_ford2(:,:,d2_c)=shiftdim(Vtempii,1);
        mid_ford2(:,:,d2_c)=midpoint(maxindexL2a2+N_a2*a12ind+N_a2*N_a*semizind);
        L2a1_ford2(:,:,d2_c)=shiftdim(maxindexL2a1,1);
        L2a2_ford2(:,:,d2_c)=shiftdim(maxindexL2a2,1);

      elseif vfoptions.lowmemory==1 % loop semiz
        for semiz_c=1:N_semiz
            semiz_val=semiz_gridvals_J(semiz_c,:,jj);

            EV=V_next.*shiftdim(pi_semiz(semiz_c,:)',-1);
            EV(isnan(EV))=0;
            EV=sum(EV,2);
            EV=reshape(EV,[N_a1,N_a2]);
            EVinterp=interp1(a1_grid,EV,a1prime_grid);

            ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, special_n_d2, special_n_semiz, d2_val, a1_grid, a2_grid, a1_grid, a2_grid, semiz_val, ReturnFnParamsCell, 1, 0);
            TemptationMatrix=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, special_n_semiz, d2_val, a1_grid, a2_grid, a1_grid, a2_grid, semiz_val, TemptationFnParamsCell, 1, 0);
            entireRHS=ReturnMatrix+TemptationMatrix+DiscountFactorParamsVec*shiftdim(EV,-1);
            [~,maxindex]=max(entireRHS,[],2);

            % Most-tempting term: two-stage max of v over the FINE grid, around v's own coarse argmax
            [~,maxindexT]=max(TemptationMatrix,[],2);
            midpointT=max(min(maxindexT,n_a1-1),2);
            a1primeindexesT=(midpointT+(midpointT-1)*n2short)+(-n2short-1:1:1+n2short);
            TemptationMatrix_Tii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, special_n_semiz, d2_val, a1prime_grid(a1primeindexesT), a2_grid, a1_grid, a2_grid, semiz_val, TemptationFnParamsCell, 2, 0);
            MostTempting_ford2(:,semiz_c,d2_c)=shiftdim(max(TemptationMatrix_Tii,[],1),1); % fine (a1prime,a2prime) max for this d2

            midpoint=max(min(maxindex,n_a1-1),2);

            a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
            ReturnMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(ReturnFn, special_n_d2, special_n_semiz, d2_val, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, semiz_val, ReturnFnParamsCell, 2, 0);
            TemptationMatrix_ii=CreateReturnFnMatrix_Disc_DC2A(TemptationFn, special_n_d2, special_n_semiz, d2_val, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, semiz_val, TemptationFnParamsCell, 2, 0);
            Ftemp_ii=ReturnMatrix_ii+TemptationMatrix_ii;
            aprime=a1primeindexes+N_a1fine*a2ind;
            entireRHS_ii=Ftemp_ii+DiscountFactorParamsVec*reshape(EVinterp(aprime),[n2long*N_a2,N_a]);
            [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
            maxindexL2a1=rem(maxindexL2-1,n2long)+1;
            maxindexL2a2=ceil(maxindexL2/n2long);

            % L2 flag (per d2,semiz): detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen a2prime)
            linidx_lower  = 1      + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind;
            linidx_upper  = n2long + n2long*(maxindexL2a2-1) + n2long*N_a2*a12ind;
            isInfLower    = (Ftemp_ii(linidx_lower) == -Inf);
            isInfUpper    = (Ftemp_ii(linidx_upper) == -Inf);
            inLowerStrict = (maxindexL2a1 >= 2)         & (maxindexL2a1 <= n2short+1);
            inUpperStrict = (maxindexL2a1 >= n2short+3) & (maxindexL2a1 <= n2long-1);
            flag_ford2(:,semiz_c,d2_c) = shiftdim(2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper), 1);

            V_ford2(:,semiz_c,d2_c)=shiftdim(Vtempii,1);
            mid_ford2(:,semiz_c,d2_c)=midpoint(maxindexL2a2+N_a2*a12ind);
            L2a1_ford2(:,semiz_c,d2_c)=shiftdim(maxindexL2a1,1);
            L2a2_ford2(:,semiz_c,d2_c)=shiftdim(maxindexL2a2,1);
        end
      end
    end

    [V_jj,d2_max]=max(V_ford2,[],3);
    V(:,:,jj)=V_jj-max(MostTempting_ford2,[],3); % subtract the most-tempting term
    Policy(1,:,:,jj)=shiftdim(d2_max,-1);
    d2_max_lin=reshape(d2_max,[N_a*N_semiz,1]);
    idx=(1:N_a*N_semiz)'+(N_a*N_semiz)*(d2_max_lin-1);
    Policy(2,:,:,jj)=reshape(mid_ford2(idx), [1,N_a,N_semiz]);
    Policy(3,:,:,jj)=reshape(L2a2_ford2(idx),[1,N_a,N_semiz]);
    Policy(4,:,:,jj)=reshape(L2a1_ford2(idx),[1,N_a,N_semiz]);
    Policy(5,:,:,jj)=reshape(flag_ford2(idx),[1,N_a,N_semiz]);
end


%% Convert Policy(2) from midpoint to lower grid point, Policy(4) from -n2short-1:1+n2short range to 1:n2short+2 range
adjust=(Policy(4,:,:,:)<1+n2short+1); % if second layer is choosing below midpoint
Policy(2,:,:,:)=Policy(2,:,:,:)-adjust; % lower grid point
Policy(4,:,:,:)=Policy(4,:,:,:)-(n2short+1)*(~adjust);

% Policy=Policy(1,:,:,:)+N_d2*(Policy(2,:,:,:)-1)+N_d2*N_a1*(Policy(3,:,:,:)-1)+N_d2*N_a1*N_a2*(Policy(4,:,:,:)-1)+N_d2*N_a1*N_a2*(n2short+2)*(Policy(5,:,:,:)-1);


end
