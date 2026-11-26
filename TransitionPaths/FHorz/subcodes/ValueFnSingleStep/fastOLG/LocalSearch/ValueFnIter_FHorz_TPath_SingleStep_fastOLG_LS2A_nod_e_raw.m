function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LS2A_nod_e_raw(V,n_a,n_z,n_e,N_j, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with TWO endogenous states, finite horizon, fastOLG (all ages at once), with z and e, without
% a decision variable. fastOLG is done as (a,j,z,e): V is (a,j)-by-z-by-e, Policy is (1,a,j,z,e).
% The restricted twin of ValueFnIter_FHorz_TPath_SingleStep_fastOLG_nod_e_raw with n_a=[n_a1,n_a2]: a1prime
% is restricted to a window of 2*nlocalsearch+1 grid points around aprimeReferencePolicy, one window for
% each a2prime and each state (a1,a2,j,z,e); a2prime is searched in FULL. The max is taken in two stages:
% over a1prime per a2prime, which is the new reference, then over a2prime.
%
% THE REFERENCE is [N_a2,N_a,N_j,N_z,N_e], per a2prime (with no d, N_dref=N_a2).
% j=N_j: EV is zero there, as in the unrestricted raw.
%
% Policy comes out in the SAME form as the unrestricted raw, the aprime index with a1prime fastest. Ties can
% break differently; V is unaffected.

N_a=prod(n_a);
N_z=prod(n_z);
pi_z_J=cat(1,pi_z_J,zeros(1,N_z,N_z,'gpuArray')); % append a j=N_j slot of zeros: there is no continuation value in the final period (input pi_z_J has N_j-1 slices, the transitions from periods 1..N_j-1)
N_e=prod(n_e);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[1,N_a2,N_a1,N_a2,N_j,N_z,N_e]); % (1,a2prime,a1,a2,j,z,e)

% Pre-shift z/e grids so the fastOLG DC2A_nod_e return-fn helper can index directly:
% helper expects z at dim 6, e at dim 7, with l-component on dim 8.
z_gridvals_J=reshape(z_gridvals_J,[1,1,1,1,N_j,N_z,1,length(n_z)]); % [1,1,1,1,N_j,N_z,1,l_z]
e_gridvals_J=reshape(e_gridvals_J,[1,1,1,1,N_j,1,N_e,length(n_e)]); % [1,1,1,1,N_j,1,N_e,l_e]

% precompute (all 0-based), for broadcasting against a [2n+1,N_a2,N_a1,N_a2,N_j,N_z,N_e] array
a2ind=gpuArray(0:1:N_a2-1);               % a2prime, dim 2
jind =shiftdim(gpuArray(0:1:N_j-1),-3);   % j, dim 5
zBind=shiftdim(gpuArray(0:1:N_z-1),-4);   % z, dim 6

%% First, create the big 'next period (of transition path) expected value fn.
DiscountFactor_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

EVpre=[sum(V(N_a+1:end,:,:).*pi_e_J(N_a+1:end,:,:),3); zeros(N_a,N_z,'gpuArray')]; % I use zeros in j=N_j so that can just use pi_z_J to create expectations
EVpre=reshape(EVpre,[N_a,1,N_j,N_z]);
EVinf=(EVpre==-Inf);
EV=EVpre;
EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
EV=pagemtimes(permute(reshape(EV,[N_a1*N_a2,N_j,N_z]),[1,3,2]),permute(pi_z_J,[2,3,1])); % one matmul per age: (rows,z,j)
EV(pagemtimes(permute(reshape(cast(EVinf,'like',EV),[N_a1*N_a2,N_j,N_z]),[1,3,2]),cast(permute(pi_z_J,[2,3,1])>0,'like',EV))>0)=-Inf; % exact -Inf restoration
EV=reshape(permute(EV,[1,3,2]),[N_a1,N_a2,1,1,N_j,N_z]); % (a1prime,a2prime,1,1,j,z)

DiscountedEV=reshape(DiscountFactor_J,[1,1,1,1,N_j]).*EV; % [N_a1,N_a2,1,1,N_j,N_z]

%% The window, one per (a2prime,a1,a2,j,z,e)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a1-2*n); % [1,N_a2,N_a1,N_a2,N_j,N_z,N_e], an a1prime index
a1primeindexes=loweredge+(0:1:2*n)';                    % [2n+1,N_a2,N_a1,N_a2,N_j,N_z,N_e]

%% Return matrix on the window only
% DC2A level 2, as GI2A's second layer: returns [(2n+1)*N_a2,N_a,N_j,N_z,N_e]
ReturnMatrix=CreateReturnFnMatrix_fastOLG_Disc_DC2A_nod_e(ReturnFn, n_z, n_e, N_j, a1_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_gridvals_J, e_gridvals_J, ReturnFnParamsAgeMatrix, 2);

% E[V] does not depend on e (i.i.d.), but the window does, so the lookup is per-e
aprimejz=a1primeindexes+N_a1*a2ind+N_a1*N_a2*jind+N_a1*N_a2*N_j*zBind; % linear index into DiscountedEV, which is [N_a1,N_a2,1,1,N_j,N_z]
entireRHS=reshape(ReturnMatrix,[2*n+1,N_a2,N_a,N_j,N_z,N_e])+reshape(DiscountedEV(aprimejz),[2*n+1,N_a2,N_a,N_j,N_z,N_e]);

%% Two maxima: over a1prime per a2prime (the new reference), then over a2prime
[Va2,offset1]=max(entireRHS,[],1);                                 % [1,N_a2,N_a,N_j,N_z,N_e]
% COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
aprimeReferencePolicyNew=reshape(loweredge,[N_a2,N_a,N_j,N_z,N_e])+reshape(offset1,[N_a2,N_a,N_j,N_z,N_e])-1; % [N_a2,N_a,N_j,N_z,N_e]

[Vtemp,a2primestar]=max(reshape(Va2,[N_a2,N_a,N_j,N_z,N_e]),[],1); % [1,N_a,N_j,N_z,N_e]
V=reshape(Vtemp,[N_a*N_j,N_z,N_e]);

% a1prime at the chosen a2prime. The lookup must use a2primestar and not the state index. Reshaped because
% a vector indexed by a vector takes the SOURCE's orientation.
a1primestar=reshape(aprimeReferencePolicyNew(a2primestar+N_a2*reshape(gpuArray(0:1:N_a*N_j*N_z*N_e-1),[1,N_a,N_j,N_z,N_e])),[1,N_a,N_j,N_z,N_e]); % [1,N_a,N_j,N_z,N_e]

%% Output shape for policy, the same as the unrestricted raw
% The aprime index, aprime=(a1prime,a2prime) with a1prime fastest
Policy=a1primestar+N_a1*(a2primestar-1); % [1,N_a,N_j,N_z,N_e]

end
