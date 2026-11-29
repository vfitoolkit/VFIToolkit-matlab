function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_LS2A_nod_raw(V,n_a,n_z,N_j, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with TWO endogenous states, finite horizon, slowOLG, without a decision variable. The V input is
% next period value fn (across all ages), the V output is this period. The restricted twin of
% ValueFnIter_FHorz_TPath_SingleStep_nod_raw with n_a=[n_a1,n_a2] (the joint search over (a1prime,a2prime)).
% a1prime is restricted to a window of 2*nlocalsearch+1 grid points around aprimeReferencePolicy, CONDITIONAL
% ON (a2prime,a2) the way GI2A conditions its first layer: there is one window for each a2prime and each
% state (a1,a2,z,j); a2prime is searched in FULL. The max is taken in two stages: over a1prime per a2prime,
% which is the new reference, then over a2prime.
%
% THE REFERENCE is [N_a2,N_a,N_z,N_j], a2prime first, N_a=N_a1*N_a2 the states (a1 fastest).
% j=N_j uses EV=0. R+0 is R exactly.
%
% Policy comes out in the SAME Kron form as the unrestricted raw, the aprime index with aprime=(a1prime,a2prime)
% and a1prime fastest, so the dispatcher's UnKron applies unchanged. Ties can break differently from the folded
% raw (lowest a2prime among the per-a2prime maxima); two names for one value, V is unaffected.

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

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[1,N_a2,N_a1,N_a2,N_z,N_j]); % (1,a2prime,a1,a2,z,j)

Policy=zeros(N_a,N_z,N_j,'gpuArray');
aprimeReferencePolicyNew=zeros(N_a2,N_a,N_z,N_j,'gpuArray');

% precompute
a2ind=gpuArray(0:1:N_a2-1);               % a2prime, in dim 2 of a [2n+1,N_a2,...] array; already includes -1
zBind=shiftdim(gpuArray(0:1:N_z-1),-3);    % z, in dim 5; already includes -1

%% The window, one per (a2prime,a1,a2,z,j)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a1-2*n); % [1,N_a2,N_a1,N_a2,N_z,N_j], an a1prime index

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

    a1primeindexes=loweredge(:,:,:,:,:,jj)+(0:1:2*n)'; % [2n+1,N_a2,N_a1,N_a2,N_z], a1prime per (a2prime,a1,a2,z)

    %% Return matrix on the window only
    % DC2A_nod level 2, as GI2A_nod's second layer: a1prime values per (a2prime,a1,a2,z), a2prime the full
    % a2_grid; returns [(2n+1)*N_a2,N_a,N_z]
    ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A_nod(ReturnFn,n_z,a1_grid(a1primeindexes),a2_grid,a1_grid,a2_grid,z_gridvals_J(:,:,jj),ReturnFnParamsCell,2);

    aprimez=a1primeindexes+N_a1*a2ind+N_a1*N_a2*zBind; % linear index into DiscountedEV, which is [N_a1,N_a2,1,1,N_z]
    entireRHS=reshape(ReturnMatrix,[2*n+1,N_a2,N_a,N_z])+reshape(DiscountedEV(aprimez),[2*n+1,N_a2,N_a,N_z]);

    %% Two maxima: over a1prime per a2prime (the new reference), then over a2prime
    [Va2,offset1]=max(entireRHS,[],1);                                % [1,N_a2,N_a,N_z]
    % COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
    loweredge_j=reshape(loweredge(:,:,:,:,:,jj),[N_a2,N_a,N_z]);
    a1primeRefNew_j=loweredge_j+reshape(offset1,[N_a2,N_a,N_z])-1;    % [N_a2,N_a,N_z]
    aprimeReferencePolicyNew(:,:,:,jj)=a1primeRefNew_j;

    [Vtemp,a2primestar]=max(reshape(Va2,[N_a2,N_a,N_z]),[],1);       % [1,N_a,N_z]
    V(:,:,jj)=reshape(Vtemp,[N_a,N_z]);
    a2primestar=reshape(a2primestar,[N_a,N_z]);

    % a1prime at the chosen a2prime. The lookup must use a2primestar and not the state index. Reshaped because
    % a vector indexed by a vector takes the SOURCE's orientation.
    a1primestar=reshape(a1primeRefNew_j(a2primestar+N_a2*(0:1:N_a-1)'+N_a2*N_a*(0:1:N_z-1)),[N_a,N_z]); % [N_a,N_z]

    % The aprime index, aprime=(a1prime,a2prime) with a1prime fastest, as the unrestricted raw
    Policy(:,:,jj)=a1primestar+N_a1*(a2primestar-1);
end

%% Output shape for policy, the same as the unrestricted raw
Policy=shiftdim(Policy,-1);

end
