function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_GI2A_nod_noz_e_raw(V,n_a,n_e,N_j, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% fastOLG GI2A (no d, no z, has e): parallelize over "age" (j), grid-interpolation
% layer on the first endogenous state a1, iterate (via broadcasting) over a2.
% fastOLG layout (noz_e): V is (a*j)-by-e, Policy is (channels, a, j, e)
% pi_e_J is (a*j, e) for fastOLG (i.i.d. e)
% e_gridvals_J is (j, N_e, l_e) for fastOLG

N_a=prod(n_a);
N_e=prod(n_e);

if vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
elseif vfoptions.lowmemory>=2
    error('vfoptions.lowmemory>=2 not supported')
end

% Policy: 4 channels (a1prime_lower, a2prime, L2ind, L2flag) — separate a1/a2
% channels so UnKronPolicyIndexes2_FHorz_z can unpack via n_a1/n_a2 divisors.
Policy=zeros(4,N_a,N_j,N_e,'gpuArray');

%% a-split
n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=n_a2;
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% THE THIRD OUTPUT is for vfoptions.localsearch, on a SEED sweep (vfoptions.localsearchseed, set by
% Step1): the COARSE a1prime argmax per (a2prime,a,j,e), [N_a2,N_a,N_j,N_e] (no d), which is this
% raw's own midpoint. It is the unrestricted version of exactly what the restricted LS2A_GI2A raw's
% first layer produces, so the reference means one thing whichever sweep built it. midpoint is
% clamped to [2,N_a1-1], which is harmless for a window centre: loweredge slides. Only built when
% asked for, as it is N_a2 times Policy.
if nargout>2
    aprimeReferencePolicyNew=zeros(N_a2,N_a,N_j,N_e,'gpuArray');
end

%% Grid interpolation
% vfoptions.ngridinterp=9;
n2short=vfoptions.ngridinterp; % number of (evenly spaced) points to put between each grid point (not counting the two points themselves)
n2long=vfoptions.ngridinterp*2+3; % total number of aprime points we end up looking at in second layer
a1prime_grid=interp1(1:1:N_a1,a1_grid,linspace(1,N_a1,N_a1+(N_a1-1)*n2short))';
N_a1fine=length(a1prime_grid);

% Pre-shift e_gridvals_J so the fastOLG DC2A_nod return-fn helper (treating e as
% its 'z') can index it directly: helper expects [1,1,1,1,N_j,N_z=N_e,l_z=l_e].
e_gridvals_J=shiftdim(e_gridvals_J,-4); % [1,1,1,1,N_j,N_e,l_e]

% precompute index helpers (all 0-based)
% For broadcasting against a1primeindexes of shape (n2long, N_a2, N_a1, N_a2, N_j, N_e):
a2ind=gpuArray(0:1:N_a2-1);               % (1,N_a2)              -> a2prime axis (dim 2)
jind =shiftdim(gpuArray(0:1:N_j-1),-3);   % (1,1,1,1,N_j)         -> j axis (dim 5)
eBind=shiftdim(gpuArray(0:1:N_e-1),-4);   % (1,1,1,1,1,N_e)       -> e axis (dim 6)

% (a1,a2) flat index for picking midpoint per (a1,a2)
a12ind=repmat(gpuArray(0:1:N_a1-1),1,N_a2)+N_a1*repelem(gpuArray(0:1:N_a2-1),1,N_a1);

% Policy-time (a,j,e) flat indices: Policy layout is (channel, N_a, N_j, N_e).
aBind=gpuArray(0:1:N_a-1);                % (1,N_a)
jBind=shiftdim(gpuArray(0:1:N_j-1),-1);   % (1,1,N_j)
eind =shiftdim(gpuArray(0:1:N_e-1),-2);   % (1,1,1,N_e)

%% Age-matrix params and discount
DiscountFactor_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);

ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j);

%% Build next-period expected value (V-shift trick, no reverse_j loop)
% V is (N_a*N_j, N_e); e is i.i.d., so EV depends only on (a',j) once we
% integrate over e' using pi_e_J.
if vfoptions.EVpre==0
    EVpre=[sum(V(N_a+1:end,:).*pi_e_J(N_a+1:end,:),2); zeros(N_a,1,'gpuArray')]; % zeros at j=N_j (terminal age has no continuation in TPath)
    EV=reshape(EVpre,[N_a1,N_a2,1,1,N_j]); % (a1prime,a2prime,1,1,j)
elseif vfoptions.EVpre==1
    % 'Matched Expectations Path': input V is already E[V'|.] across e'
    EV=reshape(V,[N_a1,N_a2,1,1,N_j]);
end

% Interpolate EV over a1prime_grid (interp1 acts on the first dim)
EVinterp=interp1(a1_grid,EV,a1prime_grid); % (N_a1fine, N_a2, 1, 1, N_j)

DiscountedEV=reshape(DiscountFactor_J,[1,1,1,1,N_j]).*EV;             % (N_a1, N_a2, 1, 1, N_j)
DiscountedEVinterp=reshape(DiscountFactor_J,[1,1,1,1,N_j]).*EVinterp; % (N_a1fine, N_a2, 1, 1, N_j)

if vfoptions.lowmemory==0
    %% Level 1: coarse search to get a1prime midpoint
    ReturnMatrix=CreateReturnFnMatrix_fastOLG_Disc_DC2A_nod(ReturnFn, n_e, N_j, a1_grid, a2_grid, a1_grid, a2_grid, e_gridvals_J, ReturnFnParamsAgeMatrix, 1);
    % Shape: (a1prime, a2prime, a1, a2, j, e)

    entireRHS=ReturnMatrix+DiscountedEV; % EV is (a1prime,a2prime,1,1,j) — broadcasts on dims 3,4 and the trailing e dim

    % argmax over a1prime: result shape (1, a2prime, a1, a2, j, e)
    [~,maxindex]=max(entireRHS,[],1);

    % Turn this into the 'midpoint'
    midpoint=max(min(maxindex,n_a1-1),2); % avoid the top end (inner), and avoid the bottom end (outer)
    % midpoint is (1, n_a2, n_a1, n_a2, N_j, n_e)
    if nargout>2
        aprimeReferencePolicyNew=reshape(midpoint,[N_a2,N_a,N_j,N_e]); % seed reference, see top
    end
    a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short)'; % a1prime points either side of midpoint (column vector)
    % a1primeindexes shape: (n2long, n_a2, n_a1, n_a2, N_j, n_e)

    %% Level 2: fine search across the n2long neighbourhood
    ReturnMatrix_ii=CreateReturnFnMatrix_fastOLG_Disc_DC2A_nod(ReturnFn, n_e, N_j, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, e_gridvals_J, ReturnFnParamsAgeMatrix, 2);
    % Shape: (n2long*N_a2, N_a, N_j, N_e)

    % Index into EVinterp (N_a1fine, N_a2, 1, 1, N_j) — strides: 1, N_a1fine, _, _, N_a1fine*N_a2.
    % E[V] does not depend on e' (i.i.d.), but aprime does (midpoint inherits e from maxindex), so the lookup is per-e.
    aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*jind; % shape (n2long, N_a2, N_a1, N_a2, N_j, N_e)
    entireRHS_ii=ReturnMatrix_ii+reshape(DiscountedEVinterp(aprime),[n2long*N_a2,N_a,N_j,N_e]);

    [Vtempii,maxindexL2]=max(entireRHS_ii,[],1);
    maxindexL2a1=rem(maxindexL2-1,n2long)+1;
    maxindexL2a2=ceil(maxindexL2/n2long);

    V=reshape(Vtempii,[N_a*N_j,N_e]);

    % Map back to midpoint per (a,j,e): linear index into midpoint(1,a2prime,a1,a2,j,e) treated as (a2prime,a,j,e)
    midpoint_pick=maxindexL2a2+N_a2*a12ind+N_a2*N_a*jBind+N_a2*N_a*N_j*eind;
    % midpoint_pick shape: (1, N_a, N_j, N_e)
    a1prime_midpoint=midpoint(midpoint_pick); % (1, N_a, N_j, N_e)

    % L2 flag: detect -Inf on the coarse a1 neighbour we'd put weight on (at chosen a2prime)
    linidx_lower = 1                  + n2long*(maxindexL2a2-1) + n2long*N_a2*aBind + n2long*N_a2*N_a*jBind + n2long*N_a2*N_a*N_j*eind;
    linidx_upper = n2long*maxindexL2a2                          + n2long*N_a2*aBind + n2long*N_a2*N_a*jBind + n2long*N_a2*N_a*N_j*eind;
    isInfLower    = (ReturnMatrix_ii(linidx_lower) == -Inf);
    isInfUpper    = (ReturnMatrix_ii(linidx_upper) == -Inf);
    inLowerStrict = (maxindexL2a1 >= 2)         & (maxindexL2a1 <= n2short+1);
    inUpperStrict = (maxindexL2a1 >= n2short+3) & (maxindexL2a1 <= n2long-1);
    PolicyL2flag  = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper); % shape (1, N_a, N_j, N_e)

    %% Fold a1prime midpoint and L2ind into 'lower grid point + offset' convention
    adjust=(maxindexL2a1<1+n2short+1);
    a1prime_lower=a1prime_midpoint-adjust;
    a1prime_L2  =adjust.*maxindexL2a1+(1-adjust).*(maxindexL2a1-n2short-1);

    %% Pack Policy (4 channels: a1prime_lower, a2prime, L2ind, L2flag)
    Policy(1,:,:,:)=a1prime_lower;
    Policy(2,:,:,:)=maxindexL2a2;
    Policy(3,:,:,:)=a1prime_L2;
    Policy(4,:,:,:)=PolicyL2flag;
elseif vfoptions.lowmemory==1
    V=zeros(N_a*N_j,N_e,'gpuArray');
    for e_c=1:N_e
        e_vals=e_gridvals_J(1,1,1,1,:,e_c,:); % [1,1,1,1,N_j,1,l_e]
        ReturnMatrix_e=CreateReturnFnMatrix_fastOLG_Disc_DC2A_nod(ReturnFn, special_n_e, N_j, a1_grid, a2_grid, a1_grid, a2_grid, e_vals, ReturnFnParamsAgeMatrix, 1);
        entireRHS_e=ReturnMatrix_e+DiscountedEV;
        [~,maxindex]=max(entireRHS_e,[],1);
        midpoint=max(min(maxindex,n_a1-1),2);
        % midpoint is (1, n_a2, n_a1, n_a2, N_j)
        if nargout>2
            aprimeReferencePolicyNew(:,:,:,e_c)=reshape(midpoint,[N_a2,N_a,N_j]); % seed reference, see top
        end
        a1primeindexes=(midpoint+(midpoint-1)*n2short)+(-n2short-1:1:1+n2short)';
        % a1primeindexes shape: (n2long, n_a2, n_a1, n_a2, N_j)

        ReturnMatrix_ii_e=CreateReturnFnMatrix_fastOLG_Disc_DC2A_nod(ReturnFn, special_n_e, N_j, a1prime_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, e_vals, ReturnFnParamsAgeMatrix, 2);
        aprime=a1primeindexes+N_a1fine*a2ind+N_a1fine*N_a2*jind;
        entireRHS_ii_e=ReturnMatrix_ii_e+reshape(DiscountedEVinterp(aprime),[n2long*N_a2,N_a,N_j]);

        [Vtempii_e,maxindexL2]=max(entireRHS_ii_e,[],1);
        maxindexL2a1=rem(maxindexL2-1,n2long)+1;
        maxindexL2a2=ceil(maxindexL2/n2long);

        V(:,e_c)=reshape(Vtempii_e,[N_a*N_j,1]);

        midpoint_pick=maxindexL2a2+N_a2*a12ind+N_a2*N_a*jBind;
        a1prime_midpoint=midpoint(midpoint_pick); % (1, N_a, N_j)

        linidx_lower = 1                  + n2long*(maxindexL2a2-1) + n2long*N_a2*aBind + n2long*N_a2*N_a*jBind;
        linidx_upper = n2long*maxindexL2a2                          + n2long*N_a2*aBind + n2long*N_a2*N_a*jBind;
        isInfLower    = (ReturnMatrix_ii_e(linidx_lower) == -Inf);
        isInfUpper    = (ReturnMatrix_ii_e(linidx_upper) == -Inf);
        inLowerStrict = (maxindexL2a1 >= 2)         & (maxindexL2a1 <= n2short+1);
        inUpperStrict = (maxindexL2a1 >= n2short+3) & (maxindexL2a1 <= n2long-1);
        PolicyL2flag  = 2 + (inLowerStrict & isInfLower) - (inUpperStrict & isInfUpper);

        adjust=(maxindexL2a1<1+n2short+1);
        a1prime_lower=a1prime_midpoint-adjust;
        a1prime_L2  =adjust.*maxindexL2a1+(1-adjust).*(maxindexL2a1-n2short-1);

        Policy(1,:,:,e_c)=a1prime_lower;
        Policy(2,:,:,e_c)=maxindexL2a2;
        Policy(3,:,:,e_c)=a1prime_L2;
        Policy(4,:,:,e_c)=PolicyL2flag;
    end
end


end
