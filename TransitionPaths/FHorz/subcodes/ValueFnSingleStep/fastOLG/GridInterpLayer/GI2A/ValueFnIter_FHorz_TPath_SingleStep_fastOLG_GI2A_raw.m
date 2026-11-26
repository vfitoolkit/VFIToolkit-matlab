function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_GI2A_raw(V,n_d,n_a,n_z,N_j, d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% fastOLG GI2A: parallelize over "age" (j), grid-interpolation layer on the
% first endogenous state a1 (midpoint + n2long fine search), iterate (via
% broadcasting) over the second endogenous state a2.
% fastOLG layout: V is (a,j)-by-z, Policy is (channels,a,j,z)
% pi_z_J is (j,z',z) for fastOLG; it arrives with N_j-1 slices (the transitions from periods 1..N_j-1) and a j=N_j slot of zeros is appended below
% z_gridvals_J is (j,N_z,l_z) for fastOLG

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);

if vfoptions.lowmemory==1
    special_n_z=ones(1,length(n_z));
elseif vfoptions.lowmemory>=2
    error('vfoptions.lowmemory>=2 not supported')
end

% Policy: 5 channels (d, a1prime_lower, a2prime, L2ind, L2flag) — separate a1/a2
% channels so UnKronPolicyIndexes3_FHorz_z can unpack via n_d/n_a1/n_a2 divisors.
Policy=zeros(5,N_a,N_j,N_z,'gpuArray');
% THE THIRD OUTPUT is for vfoptions.localsearch, on a SEED sweep (vfoptions.localsearchseed, set by
% Step1): the COARSE a1prime argmax per ((d,a2prime),a,j,z), [N_d*N_a2,N_a,N_j,N_z] with d fastest,
% which is this raw's own midpoint. It is the unrestricted version of exactly what the restricted
% LS2A_GI2A raw's first layer produces, so the reference means one thing whichever sweep built it.
% midpoint is clamped to [2,N_a1-1], which is harmless for a window centre: loweredge slides. Only
% built when asked for (allocated after the a-split below), as it is N_d*N_a2 times Policy.

%% a-split
n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=n_a2;
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

if nargout>2
    aprimeReferencePolicyNew=zeros(N_d*N_a2,N_a,N_j,N_z,'gpuArray');
end

%% Grid interpolation
% vfoptions.ngridinterp=9;
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=vfoptions.ngridinterp*2+3; % total number of aprime points we end up looking at in second layer
a1prime_grid=interp1(1:1:N_a1,a1_grid,linspace(1,N_a1,N_a1+(N_a1-1)*n2short))';
N_a1fine=length(a1prime_grid);

% Pre-shift z_gridvals_J so the fastOLG DC2A return-fn helper can index it directly.
z_gridvals_J=shiftdim(z_gridvals_J,-5); % [1,1,1,1,1,N_j,N_z,l_z]

% precompute index helpers (all 0-based)
% For broadcasting against a1primeindexes of shape (N_d, n2long, N_a2, N_a1, N_a2, N_j, N_z):
a2ind=shiftdim(gpuArray(0:1:N_a2-1),-1);  % (1,1,N_a2)             -> a2prime axis (dim 3)
jind =shiftdim(gpuArray(0:1:N_j-1),-4);   % (1,1,1,1,1,N_j)        -> j axis (dim 6)
zBind=shiftdim(gpuArray(0:1:N_z-1),-5);   % (1,1,1,1,1,1,N_z)      -> z axis (dim 7)

% (a1,a2) flat index for picking midpoint per (a1,a2)
a12ind=repmat(gpuArray(0:1:N_a1-1),1,N_a2)+N_a1*repelem(gpuArray(0:1:N_a2-1),1,N_a1);

% Policy-time (a,j,z) flat indices: Policy layout is (channel, N_a, N_j, N_z), so
% these need to broadcast against tensors of shape (1, N_a, N_j, N_z).
aBind=gpuArray(0:1:N_a-1);                % (1,N_a)
jBind=shiftdim(gpuArray(0:1:N_j-1),-1);   % (1,1,N_j)
zind =shiftdim(gpuArray(0:1:N_z-1),-2);   % (1,1,1,N_z)

%% Age-matrix params and discount
DiscountFactor_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);

ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j);

%% Build next-period expected value (V-shift trick, no reverse_j loop)
if vfoptions.EVpre==0
    pi_z_J=cat(1,pi_z_J,zeros(1,N_z,N_z,'gpuArray')); % append a j=N_j slot of zeros: there is no continuation value in the final period (input pi_z_J has N_j-1 slices, the transitions from periods 1..N_j-1)
    EVpre=zeros(N_a,1,N_j,N_z);
    EVpre(:,1,1:N_j-1,:)=reshape(V(N_a+1:end,:),[N_a,1,N_j-1,N_z]); % zeros at j=N_j (terminal age has no continuation in TPath)
    EVinf=(EVpre==-Inf);
    EV=EVpre;
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=pagemtimes(permute(reshape(EV,[N_a1*N_a2,N_j,N_z]),[1,3,2]),permute(pi_z_J,[2,3,1])); % one matmul per age: (rows,z,j)
    EV(pagemtimes(permute(reshape(cast(EVinf,'like',EV),[N_a1*N_a2,N_j,N_z]),[1,3,2]),cast(permute(pi_z_J,[2,3,1])>0,'like',EV))>0)=-Inf; % exact -Inf restoration
    EV=reshape(permute(EV,[1,3,2]),[N_a1,N_a2,1,1,N_j,N_z]); % (a1prime,a2prime,1,1,j,z); singletons broadcast against (a1,a2)
elseif vfoptions.EVpre==1
    % 'Matched Expectations Path': input V is already E[V'|.] across z'
    % EVpre==1 is the Matched Expectations Path: the age axis is time along the path and the caller supplies the pi arrays with all N_j slices genuine (the final slice is the transition into the continuing future), so nothing is appended to them
    EV=reshape(V,[N_a,1,N_j,N_z]).*shiftdim(pi_z_J,-2);
    EV(isnan(EV))=0;
    EV=reshape(sum(EV,4),[N_a1,N_a2,1,1,N_j,N_z]);
end

% Interpolate EV over a1prime_grid (interp1 acts on the first dim)
EVinterp=interp1(a1_grid,EV,a1prime_grid); % (N_a1fine, N_a2, 1, 1, N_j, N_z)

DiscountedEV=reshape(DiscountFactor_J,[1,1,1,1,N_j]).*EV;             % (N_a1, N_a2, 1, 1, N_j, N_z)
DiscountedEVinterp=reshape(DiscountFactor_J,[1,1,1,1,N_j]).*EVinterp; % (N_a1fine, N_a2, 1, 1, N_j, N_z)

if vfoptions.lowmemory==0
    %% Level 1: coarse search to get a1prime midpoint
    ReturnMatrix=CreateReturnFnMatrix_fastOLG_Disc_DC2A(ReturnFn, n_d, n_z, N_j, d_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, z_gridvals_J, ReturnFnParamsAgeMatrix, 1);
    % Shape: (d, a1prime, a2prime, a1, a2, j, z)

    entireRHS=ReturnMatrix+shiftdim(DiscountedEV,-1); % shiftdim(-1) puts a leading singleton-d; (1, N_a1, N_a2, 1, 1, N_j, N_z) broadcasts against ReturnMatrix

    % argmax over a1prime: result shape (d, 1, a2prime, a1, a2, j, z)
    [~,maxindex]=max(entireRHS,[],2);

    % Turn this into the 'midpoint'
    midpoint=max(min(maxindex,n_a1-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
    % midpoint is (n_d, 1, n_a2, n_a1, n_a2, N_j, n_z)
    if nargout>2
        aprimeReferencePolicyNew=reshape(midpoint,[N_d*N_a2,N_a,N_j,N_z]); % seed reference, see top
    end
    a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short); % a1prime points either side of midpoint
    % a1primeindexes shape: (n_d, n2long, n_a2, n_a1, n_a2, N_j, n_z)

    %% Level 2: fine search across the n2long neighbourhood
    ReturnMatrix_ii=CreateReturnFnMatrix_fastOLG_Disc_DC2A(ReturnFn, n_d, n_z, N_j, d_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_gridvals_J, ReturnFnParamsAgeMatrix, 2);
    % Shape: (N_d*n2long*N_a2, N_a, N_j, N_z)

    % Indices into EVinterp: EVinterp is (N_a1fine, N_a2, 1, 1, N_j, N_z) but the d-broadcast is implicit.
    aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*jind+N_a1fine*N_a2*N_j*zBind;
    entireRHS_ii=ReturnMatrix_ii+reshape(DiscountedEVinterp(aprime),[N_d*n2long*N_a2,N_a,N_j,N_z]);

    [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
    % maxindexL2 indexes into (d, a1prime fine, a2prime) within the n2long window
    maxindexL2d=rem(maxindexL2-1,N_d)+1;
    maxindexL2a=ceil(maxindexL2/N_d);
    maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
    maxindexL2a2=ceil(maxindexL2a/n2long);

    V=reshape(Vtempii,[N_a*N_j,N_z]);

    % Map back to midpoint per (a,j,z): linear index into midpoint(d,1,a2prime,a1,a2,j,z) treated as (d,a2prime,a,j,z)
    midpoint_pick=maxindexL2d+N_d*(maxindexL2a2-1)+N_d*N_a2*a12ind+N_d*N_a2*N_a*jBind+N_d*N_a2*N_a*N_j*zind;
    % midpoint_pick shape: (1, N_a, N_j, N_z)
    a1prime_midpoint=midpoint(midpoint_pick); % (1, N_a, N_j, N_z)

    % L2 flag: detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen d, a2prime)
    linidx_lower = maxindexL2d                  + N_d*n2long*(maxindexL2a2-1) + N_d*n2long*N_a2*aBind + N_d*n2long*N_a2*N_a*jBind + N_d*n2long*N_a2*N_a*N_j*zind;
    linidx_upper = maxindexL2d + N_d*(n2long-1) + N_d*n2long*(maxindexL2a2-1) + N_d*n2long*N_a2*aBind + N_d*n2long*N_a2*N_a*jBind + N_d*n2long*N_a2*N_a*N_j*zind;
    isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
    isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
    inLowerStrict = (maxindexL2a1 >= 2)         & (maxindexL2a1 <= n2short+1);
    inUpperStrict = (maxindexL2a1 >= n2short+3) & (maxindexL2a1 <= n2long-1);
    PolicyL2flag  = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper); % shape (1, N_a, N_j, N_z)

    %% Fold a1prime midpoint and L2ind into the same 'lower grid point + offset' convention as fastOLG_GI1
    % Currently the midpoint is the inner-point label and maxindexL2a1 indexes the n2long fine window.
    % Switch a1prime midpoint to 'lower coarse a1 grid point' and remap maxindexL2a1 to 1..(n2short+2) counting up from the lower point.
    adjust=(maxindexL2a1<1+n2short+1); % if second layer is choosing below midpoint
    a1prime_lower=a1prime_midpoint-adjust;                                      % lower coarse a1 grid point (1..N_a1)
    a1prime_L2  =adjust.*maxindexL2a1+(1-adjust).*(maxindexL2a1-n2short-1);     % 1 (lower) to n2short+2 (upper)

    %% Pack Policy into the 5-channel form (d, a1prime_lower, a2prime, L2, L2flag) expected by UnKronPolicyIndexes3_FHorz_z with gridinterplayer==1
    Policy(1,:,:,:)=maxindexL2d; % d
    Policy(2,:,:,:)=a1prime_lower; % a1prime (lower coarse grid point)
    Policy(3,:,:,:)=maxindexL2a2; % a2prime
    Policy(4,:,:,:)=a1prime_L2; % a1primeL2
    Policy(5,:,:,:)=PolicyL2flag; % L2flag
elseif vfoptions.lowmemory==1
    V=zeros(N_a*N_j,N_z,'gpuArray');
    for z_c=1:N_z
        z_vals=z_gridvals_J(1,1,1,1,1,:,z_c,:); % [1,1,1,1,1,N_j,1,l_z]
        DiscountedEV_z=DiscountedEV(:,:,:,:,:,z_c);
        DiscountedEVinterp_z=DiscountedEVinterp(:,:,:,:,:,z_c);

        ReturnMatrix_z=CreateReturnFnMatrix_fastOLG_Disc_DC2A(ReturnFn, n_d, special_n_z, N_j, d_gridvals, a1_grid, a2_grid, a1_grid, a2_grid, z_vals, ReturnFnParamsAgeMatrix, 1);
        entireRHS_z=ReturnMatrix_z+shiftdim(DiscountedEV_z,-1);
        [~,maxindex]=max(entireRHS_z,[],2);
        midpoint=max(min(maxindex,n_a1-1),2);
        % midpoint is (n_d, 1, n_a2, n_a1, n_a2, N_j)
        if nargout>2
            aprimeReferencePolicyNew(:,:,:,z_c)=reshape(midpoint,[N_d*N_a2,N_a,N_j]); % seed reference, see top
        end
        a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short);
        % a1primeindexes shape: (n_d, n2long, n_a2, n_a1, n_a2, N_j)

        ReturnMatrix_ii_z=CreateReturnFnMatrix_fastOLG_Disc_DC2A(ReturnFn, n_d, special_n_z, N_j, d_gridvals, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_vals, ReturnFnParamsAgeMatrix, 2);
        aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*jind;
        entireRHS_ii_z=ReturnMatrix_ii_z+reshape(DiscountedEVinterp_z(aprime),[N_d*n2long*N_a2,N_a,N_j]);

        [Vtempii_z,maxindexL2]=max(entireRHS_ii_z,[],1);
        maxindexL2d=rem(maxindexL2-1,N_d)+1;
        maxindexL2a=ceil(maxindexL2/N_d);
        maxindexL2a1=rem(maxindexL2a-1,n2long)+1;
        maxindexL2a2=ceil(maxindexL2a/n2long);

        V(:,z_c)=reshape(Vtempii_z,[N_a*N_j,1]);

        midpoint_pick=maxindexL2d+N_d*(maxindexL2a2-1)+N_d*N_a2*a12ind+N_d*N_a2*N_a*jBind;
        a1prime_midpoint=midpoint(midpoint_pick); % (1, N_a, N_j)

        linidx_lower = maxindexL2d                  + N_d*n2long*(maxindexL2a2-1) + N_d*n2long*N_a2*aBind + N_d*n2long*N_a2*N_a*jBind;
        linidx_upper = maxindexL2d + N_d*(n2long-1) + N_d*n2long*(maxindexL2a2-1) + N_d*n2long*N_a2*aBind + N_d*n2long*N_a2*N_a*jBind;
        isInfLower    = (ReturnMatrix_ii_z(linidx_lower) == -Inf);
        isInfUpper    = (ReturnMatrix_ii_z(linidx_upper) == -Inf);
        inLowerStrict = (maxindexL2a1 >= 2)         & (maxindexL2a1 <= n2short+1);
        inUpperStrict = (maxindexL2a1 >= n2short+3) & (maxindexL2a1 <= n2long-1);
        PolicyL2flag  = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

        adjust=(maxindexL2a1<1+n2short+1);
        a1prime_lower=a1prime_midpoint-adjust;
        a1prime_L2  =adjust.*maxindexL2a1+(1-adjust).*(maxindexL2a1-n2short-1);

        Policy(1,:,:,z_c)=maxindexL2d;
        Policy(2,:,:,z_c)=a1prime_lower;
        Policy(3,:,:,z_c)=maxindexL2a2;
        Policy(4,:,:,z_c)=a1prime_L2;
        Policy(5,:,:,z_c)=PolicyL2flag;
    end
end


end
