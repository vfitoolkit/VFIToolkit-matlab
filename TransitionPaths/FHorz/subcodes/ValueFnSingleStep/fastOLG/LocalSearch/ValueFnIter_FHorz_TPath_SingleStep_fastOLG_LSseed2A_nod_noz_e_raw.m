function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LSseed2A_nod_noz_e_raw(V,n_a,n_e,N_j, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% THE SEED SWEEP with TWO endogenous states, finite horizon, fastOLG (all ages at once), no z, with e, no
% decision variable, without the grid interpolation layer. An UNRESTRICTED sweep that also returns the
% a1prime argmax FOR EACH a2prime, [N_a2,N_a,N_j,N_e], which is what vfoptions.localsearch needs as its
% reference. Reached only through vfoptions.localsearchseed.
%
% It has to agree with ValueFnIter_FHorz_TPath_SingleStep_fastOLG_nod_noz_e_raw (n_a=[n_a1,n_a2]): same
% search set, same creator, same arithmetic, so V is bit-identical. This reshapes the SAME return matrix to
% [N_a1prime,N_a2prime,...] (exact) and maxes over a1prime first, then over a2prime. TIE-BREAKING IS THE
% ONE DIFFERENCE.
%
% A seed sweep is a FULL sweep, so it honours the same lowmemory branches as the unrestricted raw
% (lowmemory=1 loops over e); the restricted sweeps ignore lowmemory (the dispatchers zero it). Each e slice
% is the lowmemory=0 arithmetic on that slice, so V, Policy and the reference are unchanged.
% j=N_j: EV is zero there, as in the unrestricted raw.

N_a=prod(n_a);
N_e=prod(n_e);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);

if vfoptions.lowmemory>1
    error('vfoptions.lowmemory=K not supported for ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LSseed2A_nod_noz_e_raw')
end

e_gridvals_J=shiftdim(e_gridvals_J,-2); % [1,1,N_j,N_e,l_e]

%% First, create the big 'next period (of transition path) expected value fn.
DiscountFactor_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

EV=[sum(V(N_a+1:end,:).*pi_e_J(N_a+1:end,:),2); zeros(N_a,1,'gpuArray')]; % I use zeros in j=N_j so that can just use pi_z_J to create expectations

discountedEV=reshape(DiscountFactor_J,[1,1,N_j]).*reshape(EV,[N_a,1,N_j]); % [N_aprime,1,N_j]

if vfoptions.lowmemory==0

    % The unrestricted raw's creator, unfolded by reshape: [a1prime,a2prime,a,j,e]
    ReturnMatrix=reshape(CreateReturnFnMatrix_fastOLG_Disc_nod(ReturnFn, n_a, n_e, N_j, a_grid, a_grid, e_gridvals_J, ReturnFnParamsAgeMatrix),[N_a1,N_a2,N_a,N_j,N_e]);

    entireRHS=ReturnMatrix+reshape(discountedEV,[N_a1,N_a2,1,N_j]); % [a1prime,a2prime,a,j,e], e autofills

    % Two maxima. The first is over a1prime FOR EACH a2prime and is the whole point of this raw.
    [Va2,offset1]=max(entireRHS,[],1);                                 % [1,N_a2,N_a,N_j,N_e]
    % No window here, so the argmax is already a grid index in [1,N_a1]
    aprimeReferencePolicyNew=reshape(offset1,[N_a2,N_a,N_j,N_e]);

    [Vtemp,a2primestar]=max(reshape(Va2,[N_a2,N_a,N_j,N_e]),[],1);    % [1,N_a,N_j,N_e]
    V=reshape(Vtemp,[N_a*N_j,N_e]);

    % a1prime at the chosen a2prime. The lookup must use a2primestar and not the state index. Reshaped because
    % a vector indexed by a vector takes the SOURCE's orientation.
    a1primestar=reshape(aprimeReferencePolicyNew(a2primestar+N_a2*reshape(gpuArray(0:1:N_a*N_j*N_e-1),[1,N_a,N_j,N_e])),[1,N_a,N_j,N_e]); % [1,N_a,N_j,N_e]

    % Output shape for policy, the same as the unrestricted raw
    % The aprime index, aprime=(a1prime,a2prime) with a1prime fastest
    Policy=a1primestar+N_a1*(a2primestar-1); % [1,N_a,N_j,N_e]

elseif vfoptions.lowmemory==1

    special_n_e=ones(1,length(n_e));
    V=zeros(N_a*N_j,N_e,'gpuArray');
    Policy=zeros(1,N_a,N_j,N_e,'gpuArray');
    aprimeReferencePolicyNew=zeros(N_a2,N_a,N_j,N_e,'gpuArray');

    for e_c=1:N_e
        e_vals=e_gridvals_J(1,1,:,e_c,:); % e_gridvals_J has shape (1,1,N_j,N_e,l_e) for fastOLG with no z

        % The unrestricted raw's creator on this e, unfolded by reshape: [a1prime,a2prime,a,j]
        ReturnMatrix_e=reshape(CreateReturnFnMatrix_fastOLG_Disc_nod(ReturnFn, n_a, special_n_e, N_j, a_grid, a_grid, e_vals, ReturnFnParamsAgeMatrix),[N_a1,N_a2,N_a,N_j]);

        entireRHS_e=ReturnMatrix_e+reshape(discountedEV,[N_a1,N_a2,1,N_j]); % [a1prime,a2prime,a,j]

        [Va2,offset1]=max(entireRHS_e,[],1);                             % [1,N_a2,N_a,N_j]
        aprimeRefNew_e=reshape(offset1,[N_a2,N_a,N_j]);
        aprimeReferencePolicyNew(:,:,:,e_c)=aprimeRefNew_e;

        [Vtemp,a2primestar]=max(reshape(Va2,[N_a2,N_a,N_j]),[],1);      % [1,N_a,N_j]
        V(:,e_c)=reshape(Vtemp,[N_a*N_j,1]);
        a2primestar=reshape(a2primestar,[N_a,N_j]);

        % a1prime at the chosen a2prime. The lookup must use a2primestar and not the state index. Reshaped
        % because a vector indexed by a vector takes the SOURCE's orientation.
        a1primestar=reshape(aprimeRefNew_e(a2primestar+N_a2*(0:1:N_a-1)'+N_a2*N_a*(0:1:N_j-1)),[N_a,N_j]); % [N_a,N_j]

        Policy(1,:,:,e_c)=shiftdim(a1primestar+N_a1*(a2primestar-1),-1);
    end

end

end
