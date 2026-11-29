function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_LS2A_raw(V,n_d,n_a,n_z,N_j, d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with TWO endogenous states, finite horizon, slowOLG, with a decision variable. The V input is
% next period value fn (across all ages), the V output is this period. The restricted twin of
% ValueFnIter_FHorz_TPath_SingleStep_raw with n_a=[n_a1,n_a2] (the joint search over (d,a1prime,a2prime)).
% a1prime is restricted to a window of 2*nlocalsearch+1 grid points around aprimeReferencePolicy, CONDITIONAL
% ON (a2prime,a2) the way GI2A conditions its first layer: there is one window for each (d,a2prime) and each
% state (a1,a2,z,j); d and a2prime are searched in FULL. The max is taken in two stages: over a1prime per
% (d,a2prime), which is the new reference, then over (d,a2prime).
%
% THE REFERENCE is [N_d*N_a2,N_a,N_z,N_j], (d,a2prime) with d fastest, N_a=N_a1*N_a2 the states (a1 fastest).
% j=N_j uses EV=0. R+0 is R exactly.
%
% Policy comes out in the SAME Kron form as the unrestricted raw, the folded (d,aprime) index with d fastest
% and aprime=(a1prime,a2prime) with a1prime fastest, so the dispatcher's UnKron applies unchanged. Ties can
% break differently from the folded raw (lowest (d,a2prime) among the per-(d,a2prime) maxima); two names for
% one value, V is unaffected.

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[N_d,1,N_a2,N_a1,N_a2,N_z,N_j]); % (d,1,a2prime,a1,a2,z,j)

Policy=zeros(N_a,N_z,N_j,'gpuArray');
aprimeReferencePolicyNew=zeros(N_d*N_a2,N_a,N_z,N_j,'gpuArray');

% precompute
a2ind=shiftdim(gpuArray(0:1:N_a2-1),-1);   % a2prime, in dim 3 of a [N_d,2n+1,N_a2,...] array; already includes -1
zBind=shiftdim(gpuArray(0:1:N_z-1),-4);    % z, in dim 6; already includes -1

%% The window, one per (d,a2prime,a1,a2,z,j)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a1-2*n); % [N_d,1,N_a2,N_a1,N_a2,N_z,N_j], an a1prime index

%% Iterate backwards through j, starting from j=N_j
% Temporarily save the time period of V that is being replaced
Vtemp_j=V(:,:,N_j);

for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);

    if jj==N_j
        % terminal age has no continuation in TPath
        DiscountedEV=zeros(N_a1,N_a2,1,1,N_z,'gpuArray');
    else
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        VKronNext_j=Vtemp_j; % Has been presaved before it was replaced
        Vtemp_j=V(:,:,jj); % Grab this before it is replaced/updated

        EVinf=(VKronNext_j==-Inf);
        EV=VKronNext_j;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_z_J(:,:,jj)';
        EV(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_z]); % [N_a,1,N_z]
        DiscountedEV=DiscountFactorParamsVec*reshape(EV,[N_a1,N_a2,1,1,N_z]);
    end

    a1primeindexes=loweredge(:,:,:,:,:,:,jj)+(0:1:2*n); % [N_d,2n+1,N_a2,N_a1,N_a2,N_z], a1prime per (d,a2prime,a1,a2,z)

    %% Return matrix on the window only
    % DC2A level 2, as GI2A's second layer: a1prime values per (d,a2prime,a1,a2,z), a2prime the full a2_grid;
    % returns [N_d*(2n+1)*N_a2,N_a,N_z]
    ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A(ReturnFn,n_d,n_z,d_gridvals,a1_grid(a1primeindexes),a2_grid,a1_grid,a2_grid,z_gridvals_J(:,:,jj),ReturnFnParamsCell,2,0);

    aprimez=a1primeindexes+N_a1*a2ind+N_a1*N_a2*zBind; % linear index into DiscountedEV, which is [N_a1,N_a2,1,1,N_z]
    entireRHS=reshape(ReturnMatrix,[N_d,2*n+1,N_a2,N_a,N_z])+reshape(DiscountedEV(aprimez),[N_d,2*n+1,N_a2,N_a,N_z]);

    %% Two maxima: over a1prime per (d,a2prime) (the new reference), then over (d,a2prime)
    [Vda2,offset1]=max(entireRHS,[],2);                               % [N_d,1,N_a2,N_a,N_z]
    % COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
    loweredge_j=reshape(loweredge(:,:,:,:,:,:,jj),[N_d*N_a2,N_a,N_z]);
    a1primeRefNew_j=loweredge_j+reshape(offset1,[N_d*N_a2,N_a,N_z])-1; % [N_d*N_a2,N_a,N_z]
    aprimeReferencePolicyNew(:,:,:,jj)=a1primeRefNew_j;

    [Vtemp,da2star]=max(reshape(Vda2,[N_d*N_a2,N_a,N_z]),[],1);      % [1,N_a,N_z]
    V(:,:,jj)=reshape(Vtemp,[N_a,N_z]);
    da2star=reshape(da2star,[N_a,N_z]);

    % a1prime at the chosen (d,a2prime). The lookup must use da2star and not the state index. Reshaped because
    % a vector indexed by a vector takes the SOURCE's orientation.
    a1primestar=reshape(a1primeRefNew_j(da2star+N_d*N_a2*(0:1:N_a-1)'+N_d*N_a2*N_a*(0:1:N_z-1)),[N_a,N_z]); % [N_a,N_z]
    dstar=rem(da2star-1,N_d)+1;
    a2primestar=ceil(da2star/N_d);

    % The folded (d,aprime) index, d fastest, aprime=(a1prime,a2prime) with a1prime fastest, as the unrestricted raw
    Policy(:,:,jj)=dstar+N_d*(a1primestar-1)+N_d*N_a1*(a2primestar-1);
end

%% Output shape for policy, the same as the unrestricted raw
Policy=shiftdim(Policy,-1);

end
