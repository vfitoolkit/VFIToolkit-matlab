function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LS2A_nod_noz_raw(V,n_a,N_j, a_grid, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with TWO endogenous states, finite horizon, fastOLG (all ages at once), no z, no decision
% variable. fastOLG (no z): V is (a,j), Policy is (1,a,j).
% The restricted twin of ValueFnIter_FHorz_TPath_SingleStep_fastOLG_nod_noz_raw with n_a=[n_a1,n_a2], and
% the no-d no-z version of fastOLG/LocalSearch/ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LS2A_raw: a1prime
% is restricted to a window of 2*nlocalsearch+1 grid points around aprimeReferencePolicy, one window for
% each a2prime and each state (a1,a2,j); a2prime is searched in FULL. The max is taken in two stages: over
% a1prime per a2prime, which is the new reference, then over a2prime.
%
% THE REFERENCE is [N_a2,N_a,N_j], per a2prime (with no d, N_dref=N_a2).
% j=N_j: EV is zero there, as in the unrestricted raw.
%
% Policy comes out in the SAME form as the unrestricted raw, the aprime index with a1prime fastest. Ties can
% break differently; V is unaffected.

N_a=prod(n_a);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[1,N_a2,N_a1,N_a2,N_j]); % (1,a2prime,a1,a2,j)

% precompute (all 0-based), for broadcasting against a [2n+1,N_a2,N_a1,N_a2,N_j] array
a2ind=gpuArray(0:1:N_a2-1);               % a2prime, dim 2
jind =shiftdim(gpuArray(0:1:N_j-1),-3);   % j, dim 5

%% First, create the big 'next period (of transition path) expected value fn.

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

DiscountFactor_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);

EV=zeros(N_a1,N_a2,1,1,N_j,'gpuArray');
EV(:,:,1,1,1:N_j-1)=reshape(V(:,2:end),[N_a1,N_a2,1,1,N_j-1]); % zeros at j=N_j

DiscountedEV=reshape(DiscountFactor_J,[1,1,1,1,N_j]).*EV; % [N_a1,N_a2,1,1,N_j]

%% The window, one per (a2prime,a1,a2,j)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a1-2*n); % [1,N_a2,N_a1,N_a2,N_j], an a1prime index
a1primeindexes=loweredge+(0:1:2*n)';                    % [2n+1,N_a2,N_a1,N_a2,N_j]

%% Return matrix on the window only
% DC2A level 2, as GI2A's second layer: returns [(2n+1)*N_a2,N_a,N_j]
ReturnMatrix=CreateReturnFnMatrix_fastOLG_Disc_DC2A_nod_noz(ReturnFn, N_j, a1_grid(a1primeindexes), a2_grid, a1_grid, a2_grid, ReturnFnParamsAgeMatrix, 2);

aprimej=a1primeindexes+N_a1*a2ind+N_a1*N_a2*jind; % linear index into DiscountedEV, which is [N_a1,N_a2,1,1,N_j]
entireRHS=reshape(ReturnMatrix,[2*n+1,N_a2,N_a,N_j])+reshape(DiscountedEV(aprimej),[2*n+1,N_a2,N_a,N_j]);

%% Two maxima: over a1prime per a2prime (the new reference), then over a2prime
[Va2,offset1]=max(entireRHS,[],1);                                 % [1,N_a2,N_a,N_j]
% COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
aprimeReferencePolicyNew=reshape(loweredge,[N_a2,N_a,N_j])+reshape(offset1,[N_a2,N_a,N_j])-1; % [N_a2,N_a,N_j]

[Vtemp,a2primestar]=max(reshape(Va2,[N_a2,N_a,N_j]),[],1);        % [1,N_a,N_j]
V=reshape(Vtemp,[N_a,N_j]);
a2primestar=reshape(a2primestar,[N_a,N_j]);

% a1prime at the chosen a2prime. The lookup must use a2primestar and not the state index. Reshaped because
% a vector indexed by a vector takes the SOURCE's orientation.
a1primestar=reshape(aprimeReferencePolicyNew(a2primestar+N_a2*(0:1:N_a-1)'+N_a2*N_a*(0:1:N_j-1)),[N_a,N_j]); % [N_a,N_j]

%% Output shape for policy, the same as the unrestricted raw
% The aprime index, aprime=(a1prime,a2prime) with a1prime fastest
Policy=reshape(a1primestar+N_a1*(a2primestar-1),[1,N_a,N_j]);

end
