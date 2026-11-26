function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LS2A_nod_raw(V,n_a,n_z,N_j, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with TWO endogenous states, finite horizon, fastOLG (all ages at once), with z, without a
% decision variable. fastOLG is done as (a,j,z): V is (a,j)-by-z, Policy is (1,a,j,z).
% The restricted twin of ValueFnIter_FHorz_TPath_SingleStep_fastOLG_nod_raw with n_a=[n_a1,n_a2], and the
% no-d version of fastOLG/LocalSearch/ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LS2A_raw: a1prime is
% restricted to a window of 2*nlocalsearch+1 grid points around aprimeReferencePolicy, one window for each
% a2prime and each state (a1,a2,j,z); a2prime is searched in FULL. The max is taken in two stages: over
% a1prime per a2prime, which is the new reference, then over a2prime.
%
% THE REFERENCE is [N_a2,N_a,N_j,N_z], per a2prime (with no d, N_dref=N_a2).
% j=N_j: EV is zero there via the zero slice appended to pi_z_J, as in the unrestricted fastOLG raw.
%
% Policy comes out in the SAME form as the unrestricted raw, the aprime index with a1prime fastest. Ties can
% break differently (lowest a2prime among the per-a2prime maxima); V is unaffected.

N_a=prod(n_a);
N_z=prod(n_z);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

% ONLY THE vfoptions.EVpre==0 PATH. Local search is reachable only from a transition path, where
% EVpre=0 (EVpre=1 is the Matched Expectations Path, which never sets localsearch).
if vfoptions.EVpre~=0
    error('vfoptions.localsearch requires vfoptions.EVpre=0 (ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LS2A_nod_raw)')
end

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[1,N_a2,N_a1,N_a2,N_j,N_z]); % (1,a2prime,a1,a2,j,z)

% Pre-shift z_gridvals_J so the fastOLG DC2A return-fn helper can index it directly.
z_gridvals_J=shiftdim(z_gridvals_J,-4); % [1,1,1,1,N_j,N_z,l_z]

% precompute (all 0-based), for broadcasting against a [2n+1,N_a2,N_a1,N_a2,N_j,N_z] array
a2ind=gpuArray(0:1:N_a2-1);               % a2prime, dim 2
jind =shiftdim(gpuArray(0:1:N_j-1),-3);   % j, dim 5
zBind=shiftdim(gpuArray(0:1:N_z-1),-4);   % z, dim 6

%% First, create the big 'next period (of transition path) expected value fn.
DiscountFactor_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

pi_z_J=cat(1,pi_z_J,zeros(1,N_z,N_z,'gpuArray')); % append a j=N_j slot of zeros: there is no continuation value in the final period (input pi_z_J has N_j-1 slices, the transitions from periods 1..N_j-1)
EVpre=zeros(N_a,1,N_j,N_z);
EVpre(:,1,1:N_j-1,:)=reshape(V(N_a+1:end,:),[N_a,1,N_j-1,N_z]); % I use zeros in j=N_j so that can just use pi_z_J to create expectations
EVinf=(EVpre==-Inf);
EV=EVpre;
EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
EV=pagemtimes(permute(reshape(EV,[N_a1*N_a2,N_j,N_z]),[1,3,2]),permute(pi_z_J,[2,3,1])); % one matmul per age: (rows,z,j)
EV(pagemtimes(permute(reshape(cast(EVinf,'like',EV),[N_a1*N_a2,N_j,N_z]),[1,3,2]),cast(permute(pi_z_J,[2,3,1])>0,'like',EV))>0)=-Inf; % exact -Inf restoration
EV=reshape(permute(EV,[1,3,2]),[N_a1,N_a2,1,1,N_j,N_z]); % (a1prime,a2prime,1,1,j,z)

DiscountedEV=reshape(DiscountFactor_J,[1,1,1,1,N_j]).*EV; % [N_a1,N_a2,1,1,N_j,N_z]

%% The window, one per (a2prime,a1,a2,j,z)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a1-2*n); % [1,N_a2,N_a1,N_a2,N_j,N_z], an a1prime index
a1primeindexes=loweredge+(0:1:2*n)';                    % [2n+1,N_a2,N_a1,N_a2,N_j,N_z], a1prime per (a2prime,a1,a2,j,z)

%% Return matrix on the window only
% DC2A level 2, as GI2A's second layer: returns [(2n+1)*N_a2,N_a,N_j,N_z]
ReturnMatrix=CreateReturnFnMatrix_fastOLG_Disc_DC2A_nod(ReturnFn, n_z, N_j, a1_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, z_gridvals_J, ReturnFnParamsAgeMatrix, 2);

aprimejz=a1primeindexes+N_a1*a2ind+N_a1*N_a2*jind+N_a1*N_a2*N_j*zBind; % linear index into DiscountedEV, which is [N_a1,N_a2,1,1,N_j,N_z]
entireRHS=reshape(ReturnMatrix,[2*n+1,N_a2,N_a,N_j,N_z])+reshape(DiscountedEV(aprimejz),[2*n+1,N_a2,N_a,N_j,N_z]);

%% Two maxima: over a1prime per a2prime (the new reference), then over a2prime
[Va2,offset1]=max(entireRHS,[],1);                                 % [1,N_a2,N_a,N_j,N_z]
% COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
aprimeReferencePolicyNew=reshape(loweredge,[N_a2,N_a,N_j,N_z])+reshape(offset1,[N_a2,N_a,N_j,N_z])-1; % [N_a2,N_a,N_j,N_z]

[Vtemp,a2primestar]=max(reshape(Va2,[N_a2,N_a,N_j,N_z]),[],1);    % [1,N_a,N_j,N_z]
V=reshape(Vtemp,[N_a*N_j,N_z]);
a2primestar=reshape(a2primestar,[N_a,N_j,N_z]);

% a1prime at the chosen a2prime. The lookup must use a2primestar and not the state index. Reshaped because
% a vector indexed by a vector takes the SOURCE's orientation.
a1primestar=reshape(aprimeReferencePolicyNew(a2primestar+N_a2*(0:1:N_a-1)'+N_a2*N_a*(0:1:N_j-1)+N_a2*N_a*N_j*shiftdim((0:1:N_z-1),-1)),[N_a,N_j,N_z]); % [N_a,N_j,N_z]

%% Output shape for policy, the same as the unrestricted raw
% The aprime index, aprime=(a1prime,a2prime) with a1prime fastest
Policy=shiftdim(a1primestar+N_a1*(a2primestar-1),-1); % [1,N_a,N_j,N_z]

end
