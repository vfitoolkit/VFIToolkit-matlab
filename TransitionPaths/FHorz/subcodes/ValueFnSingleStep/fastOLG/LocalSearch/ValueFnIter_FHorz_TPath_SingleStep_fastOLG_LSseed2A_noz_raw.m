function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LSseed2A_noz_raw(V,n_d,n_a,N_j, d_gridvals, a_grid, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames)
% THE SEED SWEEP with TWO endogenous states, finite horizon, fastOLG (all ages at once), no z, with a d and
% without the grid interpolation layer. An UNRESTRICTED sweep that also returns the a1prime argmax FOR EACH
% (d,a2prime), [N_d*N_a2,N_a,N_j] with d fastest, which is what vfoptions.localsearch needs as its
% reference. Reached only through vfoptions.localsearchseed.
%
% It has to agree with ValueFnIter_FHorz_TPath_SingleStep_fastOLG_noz_raw (n_a=[n_a1,n_a2]): same search
% set, same creator, same arithmetic, so V is bit-identical. That raw folds (d,a1prime,a2prime) and takes
% one max; this reshapes the SAME folded return matrix to [N_d,N_a1prime,N_a2prime,...] (the reshape is
% exact) and maxes over a1prime first, then over (d,a2prime). TIE-BREAKING IS THE ONE DIFFERENCE.
% No lowmemory branch: the noz raw has none (and takes no vfoptions).
% j=N_j: EV is zero there, as in the unrestricted raw.

N_d=prod(n_d);
N_a=prod(n_a);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);

%% First, create the big 'next period (of transition path) expected value fn.

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

DiscountFactor_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);

EV=zeros(N_a,1,N_j,'gpuArray');
EV(:,1,1:N_j-1)=V(:,2:end);

% Same products as the unrestricted raw's repelem(...,N_d,1,1)
DiscountedEV=reshape(DiscountFactor_J,[1,1,N_j]).*EV; % [N_a,1,N_j]

% The unrestricted raw's creator, unfolded by reshape: [d,a1prime,a2prime,a,j]
ReturnMatrix=reshape(CreateReturnFnMatrix_fastOLG_Disc_noz(ReturnFn, n_d, n_a, N_j, d_gridvals, a_grid, a_grid, ReturnFnParamsAgeMatrix),[N_d,N_a1,N_a2,N_a,N_j]);

entireRHS=ReturnMatrix+reshape(DiscountedEV,[1,N_a1,N_a2,1,N_j]); % [d,a1prime,a2prime,a,j]

% Two maxima. The first is over a1prime FOR EACH (d,a2prime) and is the whole point of this raw.
[Vda2,offset1]=max(entireRHS,[],2);                                % [N_d,1,N_a2,N_a,N_j]
% No window here, so the argmax is already a grid index in [1,N_a1]
aprimeReferencePolicyNew=reshape(offset1,[N_d*N_a2,N_a,N_j]);

[Vtemp,da2star]=max(reshape(Vda2,[N_d*N_a2,N_a,N_j]),[],1);       % [1,N_a,N_j]
V=reshape(Vtemp,[N_a,N_j]);
da2star=reshape(da2star,[N_a,N_j]);

% a1prime at the chosen (d,a2prime). The lookup must use da2star and not the state index. Reshaped because
% a vector indexed by a vector takes the SOURCE's orientation.
a1primestar=reshape(aprimeReferencePolicyNew(da2star+N_d*N_a2*(0:1:N_a-1)'+N_d*N_a2*N_a*(0:1:N_j-1)),[N_a,N_j]); % [N_a,N_j]
dstar=rem(da2star-1,N_d)+1;
a2primestar=ceil(da2star/N_d);

%% Output shape for policy, the same as the unrestricted raw
% The folded (d,aprime) index, d fastest, aprime=(a1prime,a2prime) with a1prime fastest
Policy=reshape(dstar+N_d*(a1primestar-1)+N_d*N_a1*(a2primestar-1),[1,N_a,N_j]);

end
