function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LSseed2A_nod_raw(V,n_a,n_z,N_j, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% THE SEED SWEEP with TWO endogenous states, finite horizon, fastOLG (all ages at once), with z, without a
% decision variable and without the grid interpolation layer. An UNRESTRICTED sweep that also returns the
% a1prime argmax FOR EACH a2prime, [N_a2,N_a,N_j,N_z], which is what vfoptions.localsearch needs as its
% reference (with no d the reference is per a2prime). Reached only through vfoptions.localsearchseed.
%
% It has to agree with ValueFnIter_FHorz_TPath_SingleStep_fastOLG_nod_raw (n_a=[n_a1,n_a2]): same search
% set, same creator, same arithmetic, so V is bit-identical. That raw takes one max over aprime; this
% reshapes the SAME return matrix to [N_a1prime,N_a2prime,...] (aprime has a1prime fastest, so the reshape
% is exact) and maxes over a1prime first, then over a2prime. TIE-BREAKING IS THE ONE DIFFERENCE.
% j=N_j: EV is zero there via the zero slice appended to pi_z_J, as in the unrestricted raw.

N_a=prod(n_a);
N_z=prod(n_z);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);

% ONLY THE vfoptions.EVpre==0 PATH. Local search is reachable only from a transition path, where
% EVpre=0 (EVpre=1 is the Matched Expectations Path, which never sets localsearch).
if vfoptions.EVpre~=0
    error('vfoptions.localsearch requires vfoptions.EVpre=0 (ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LSseed2A_nod_raw)')
end
if vfoptions.lowmemory>0
    error('vfoptions.lowmemory>0 not supported for ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LSseed2A_nod_raw')
end

z_gridvals_J=shiftdim(z_gridvals_J,-2); % [1,1,N_j,N_z,l_z]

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
EV=pagemtimes(permute(reshape(EV,[N_a,N_j,N_z]),[1,3,2]),permute(pi_z_J,[2,3,1])); % one matmul per age: (rows,z,j)
EV(pagemtimes(permute(reshape(cast(EVinf,'like',EV),[N_a,N_j,N_z]),[1,3,2]),cast(permute(pi_z_J,[2,3,1])>0,'like',EV))>0)=-Inf; % exact -Inf restoration
EV=reshape(permute(EV,[1,3,2]),[N_a,1,N_j,N_z]); % (aprime,1,j,z)

DiscountedEV=reshape(DiscountFactor_J,[1,1,N_j]).*EV; % [N_a,1,N_j,N_z]

% The unrestricted raw's creator, unfolded by reshape: [a1prime,a2prime,a,j,z]
ReturnMatrix=reshape(CreateReturnFnMatrix_fastOLG_Disc_nod(ReturnFn, n_a, n_z, N_j, a_grid, a_grid, z_gridvals_J, ReturnFnParamsAgeMatrix),[N_a1,N_a2,N_a,N_j,N_z]);

entireRHS=ReturnMatrix+reshape(DiscountedEV,[N_a1,N_a2,1,N_j,N_z]); % [a1prime,a2prime,a,j,z]

% Two maxima. The first is over a1prime FOR EACH a2prime and is the whole point of this raw.
[Va2,offset1]=max(entireRHS,[],1);                                 % [1,N_a2,N_a,N_j,N_z]
% No window here, so the argmax is already a grid index in [1,N_a1]
aprimeReferencePolicyNew=reshape(offset1,[N_a2,N_a,N_j,N_z]);

[Vtemp,a2primestar]=max(reshape(Va2,[N_a2,N_a,N_j,N_z]),[],1);    % [1,N_a,N_j,N_z]
V=reshape(Vtemp,[N_a*N_j,N_z]);
a2primestar=reshape(a2primestar,[N_a,N_j,N_z]);

% a1prime at the chosen a2prime. The lookup must use a2primestar and not the state index. Reshaped because
% a vector indexed by a vector takes the SOURCE's orientation.
a1primestar=reshape(aprimeReferencePolicyNew(a2primestar+N_a2*(0:1:N_a-1)'+N_a2*N_a*(0:1:N_j-1)+N_a2*N_a*N_j*shiftdim((0:1:N_z-1),-1)),[N_a,N_j,N_z]); % [N_a,N_j,N_z]

% The aprime index, aprime=(a1prime,a2prime) with a1prime fastest, as the unrestricted raw
Policy=a1primestar+N_a1*(a2primestar-1); % [N_a,N_j,N_z]

%% Output shape for policy, the same as the unrestricted raw
Policy=shiftdim(Policy,-1); % [1,N_a,N_j,N_z]

end
