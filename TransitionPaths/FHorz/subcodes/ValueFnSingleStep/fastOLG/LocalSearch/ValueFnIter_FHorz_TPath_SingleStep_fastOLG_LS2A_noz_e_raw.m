function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LS2A_noz_e_raw(V,n_d,n_a,n_e,N_j, d_gridvals, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with TWO endogenous states, finite horizon, fastOLG (all ages at once), no z, with e, with a
% decision variable. fastOLG is done as (a,j,e): V is (a,j)-by-e, Policy is (1,a,j,e).
% The restricted twin of ValueFnIter_FHorz_TPath_SingleStep_fastOLG_noz_e_raw with n_a=[n_a1,n_a2]: a1prime
% is restricted to a window of 2*nlocalsearch+1 grid points around aprimeReferencePolicy, one window for
% each (d,a2prime) and each state (a1,a2,j,e); d and a2prime are searched in FULL. The max is taken in two
% stages: over a1prime per (d,a2prime), which is the new reference, then over (d,a2prime).
%
% THE REFERENCE is [N_d*N_a2,N_a,N_j,N_e], (d,a2prime) with d fastest.
% j=N_j: EV is zero there, as in the unrestricted raw.
%
% Policy comes out in the SAME Kron form as the unrestricted raw, the folded (d,aprime) index with d fastest
% and aprime=(a1prime,a2prime) with a1prime fastest. Ties can break differently; V is unaffected.

N_d=prod(n_d);
N_a=prod(n_a);
N_e=prod(n_e);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[N_d,1,N_a2,N_a1,N_a2,N_j,N_e]); % (d,1,a2prime,a1,a2,j,e)

% Pre-shift e_gridvals_J so the fastOLG DC2A return-fn helper (treating e as its 'z') can index it
% directly: helper expects [1,1,1,1,1,N_j,N_z=N_e,l_z=l_e].
e_gridvals_J=shiftdim(e_gridvals_J,-5); % [1,1,1,1,1,N_j,N_e,l_e]

% precompute (all 0-based), for broadcasting against a [N_d,2n+1,N_a2,N_a1,N_a2,N_j,N_e] array
a2ind=shiftdim(gpuArray(0:1:N_a2-1),-1);  % a2prime, dim 3
jind =shiftdim(gpuArray(0:1:N_j-1),-4);   % j, dim 6

%% First, create the big 'next period (of transition path) expected value fn.
DiscountFactor_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

EV=[sum(V(N_a+1:end,:).*pi_e_J(N_a+1:end,:),2); zeros(N_a,1,'gpuArray')]; % I use zeros in j=N_j so that can just use pi_e_J to create expectations

DiscountedEV=reshape(DiscountFactor_J,[1,1,1,1,N_j]).*reshape(EV,[N_a1,N_a2,1,1,N_j]); % [N_a1,N_a2,1,1,N_j]

%% The window, one per (d,a2prime,a1,a2,j,e)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a1-2*n); % [N_d,1,N_a2,N_a1,N_a2,N_j,N_e], an a1prime index
a1primeindexes=loweredge+(0:1:2*n);                     % [N_d,2n+1,N_a2,N_a1,N_a2,N_j,N_e]

%% Return matrix on the window only
% DC2A level 2 with e as its 'z', as GI2A's second layer: returns [N_d*(2n+1)*N_a2,N_a,N_j,N_e]
ReturnMatrix=CreateReturnFnMatrix_fastOLG_Disc_DC2A(ReturnFn, n_d, n_e, N_j, d_gridvals, a1_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, e_gridvals_J, ReturnFnParamsAgeMatrix, 2);

% E[V] does not depend on e (i.i.d.), but the window does, so the lookup is per-e
aprimej=a1primeindexes+N_a1*a2ind+N_a1*N_a2*jind; % linear index into DiscountedEV, which is [N_a1,N_a2,1,1,N_j]
entireRHS=reshape(ReturnMatrix,[N_d,2*n+1,N_a2,N_a,N_j,N_e])+reshape(DiscountedEV(aprimej),[N_d,2*n+1,N_a2,N_a,N_j,N_e]);

%% Two maxima: over a1prime per (d,a2prime) (the new reference), then over (d,a2prime)
[Vda2,offset1]=max(entireRHS,[],2);                                % [N_d,1,N_a2,N_a,N_j,N_e]
% COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
aprimeReferencePolicyNew=reshape(loweredge,[N_d*N_a2,N_a,N_j,N_e])+reshape(offset1,[N_d*N_a2,N_a,N_j,N_e])-1; % [N_d*N_a2,N_a,N_j,N_e]

[Vtemp,da2star]=max(reshape(Vda2,[N_d*N_a2,N_a,N_j,N_e]),[],1);   % [1,N_a,N_j,N_e]
V=reshape(Vtemp,[N_a*N_j,N_e]);

% a1prime at the chosen (d,a2prime). The lookup must use da2star and not the state index. Reshaped because
% a vector indexed by a vector takes the SOURCE's orientation.
a1primestar=reshape(aprimeReferencePolicyNew(da2star+N_d*N_a2*reshape(gpuArray(0:1:N_a*N_j*N_e-1),[1,N_a,N_j,N_e])),[1,N_a,N_j,N_e]); % [1,N_a,N_j,N_e]
dstar=rem(da2star-1,N_d)+1;
a2primestar=ceil(da2star/N_d);

%% Output shape for policy, the same as the unrestricted raw
% The folded (d,aprime) index, d fastest, aprime=(a1prime,a2prime) with a1prime fastest
Policy=dstar+N_d*(a1primestar-1)+N_d*N_a1*(a2primestar-1); % [1,N_a,N_j,N_e]

end
