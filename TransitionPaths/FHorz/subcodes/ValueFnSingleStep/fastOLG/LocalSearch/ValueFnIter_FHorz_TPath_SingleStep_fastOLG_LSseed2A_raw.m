function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LSseed2A_raw(V,n_d,n_a,n_z,N_j, d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% THE SEED SWEEP with TWO endogenous states, finite horizon, fastOLG (all ages at once), with z, with a d
% and without the grid interpolation layer. An UNRESTRICTED sweep that also returns the a1prime argmax FOR
% EACH (d,a2prime), [N_d*N_a2,N_a,N_j,N_z] with d fastest, which is what vfoptions.localsearch needs as its
% reference. Reached only through vfoptions.localsearchseed, which Step1 sets on the standard sweeps of a
% localsearch solve. This is slowOLG/LocalSearch/ValueFnIter_FHorz_TPath_SingleStep_LSseed2A_raw with every
% age in one kernel.
%
% It has to agree with ValueFnIter_FHorz_TPath_SingleStep_fastOLG_raw (n_a=[n_a1,n_a2]): same search set,
% same creator, same arithmetic, so V is bit-identical. That raw folds (d,a1prime,a2prime) and takes one max;
% this reshapes the SAME folded return matrix to [N_d,N_a1prime,N_a2prime,...] (the fold is d fastest, then
% a1prime, then a2prime, so the reshape is exact) and maxes over a1prime first, then over (d,a2prime).
% TIE-BREAKING IS THE ONE DIFFERENCE.
%
% A seed sweep is a FULL sweep, so it honours the same lowmemory branches as the folded raw (lowmemory=1
% loops over z); the restricted sweeps ignore lowmemory (the dispatchers zero it). Each z slice is the
% lowmemory=0 arithmetic on that slice, so V, Policy and the reference are unchanged.
% j=N_j: EV is zero there via the zero slice appended to pi_z_J, as in the folded raw.

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);

% ONLY THE vfoptions.EVpre==0 PATH. Local search is reachable only from a transition path, where
% EVpre=0 (EVpre=1 is the Matched Expectations Path, which never sets localsearch).
if vfoptions.EVpre~=0
    error('vfoptions.localsearch requires vfoptions.EVpre=0 (ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LSseed2A_raw)')
end
if vfoptions.lowmemory>1
    error('vfoptions.lowmemory=K not supported for ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LSseed2A_raw')
end

z_gridvals_J=shiftdim(z_gridvals_J,-3); % [1,1,1,N_j,N_z,l_z]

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

% EV depends on (a1prime,a2prime), dimensions 2 and 3 of the unfolded return matrix. Same products as the
% folded raw's repelem(DiscountedEV,N_d,1,1,1).
DiscountedEV=reshape(DiscountFactor_J,[1,1,N_j]).*EV; % [N_a,1,N_j,N_z]

if vfoptions.lowmemory==0

    % The folded raw's creator, unfolded by reshape: [d,a1prime,a2prime,a,j,z]
    ReturnMatrix=reshape(CreateReturnFnMatrix_fastOLG_Disc(ReturnFn, n_d, n_a, n_z, N_j, d_gridvals, a_grid, a_grid, z_gridvals_J, ReturnFnParamsAgeMatrix),[N_d,N_a1,N_a2,N_a,N_j,N_z]);

    entireRHS=ReturnMatrix+reshape(DiscountedEV,[1,N_a1,N_a2,1,N_j,N_z]); % [d,a1prime,a2prime,a,j,z]

    % Two maxima. The first is over a1prime FOR EACH (d,a2prime) and is the whole point of this raw.
    [Vda2,offset1]=max(entireRHS,[],2);                                % [N_d,1,N_a2,N_a,N_j,N_z]
    % No window here, so the argmax is already a grid index in [1,N_a1]
    aprimeReferencePolicyNew=reshape(offset1,[N_d*N_a2,N_a,N_j,N_z]);

    [Vtemp,da2star]=max(reshape(Vda2,[N_d*N_a2,N_a,N_j,N_z]),[],1);   % [1,N_a,N_j,N_z]
    V=reshape(Vtemp,[N_a*N_j,N_z]);
    da2star=reshape(da2star,[N_a,N_j,N_z]);

    % a1prime at the chosen (d,a2prime). The lookup must use da2star and not the state index. Reshaped because
    % a vector indexed by a vector takes the SOURCE's orientation.
    a1primestar=reshape(aprimeReferencePolicyNew(da2star+N_d*N_a2*(0:1:N_a-1)'+N_d*N_a2*N_a*(0:1:N_j-1)+N_d*N_a2*N_a*N_j*shiftdim((0:1:N_z-1),-1)),[N_a,N_j,N_z]); % [N_a,N_j,N_z]
    dstar=rem(da2star-1,N_d)+1;
    a2primestar=ceil(da2star/N_d);

    % The folded (d,aprime) index, d fastest, aprime=(a1prime,a2prime) with a1prime fastest, as the folded raw
    Policy=dstar+N_d*(a1primestar-1)+N_d*N_a1*(a2primestar-1); % [N_a,N_j,N_z]

elseif vfoptions.lowmemory==1

    Policy=zeros(N_a,N_j,N_z,'gpuArray');
    aprimeReferencePolicyNew=zeros(N_d*N_a2,N_a,N_j,N_z,'gpuArray');

    special_n_z=ones(1,length(n_z));

    for z_c=1:N_z
        z_vals=z_gridvals_J(1,1,1,:,z_c,:); % z_gridvals_J has shape (1,1,1,N_j,N_z,l_z) for fastOLG
        DiscountedEV_z=DiscountedEV(:,:,:,z_c); % [N_a,1,N_j]

        % The folded raw's creator on this z, unfolded by reshape: [d,a1prime,a2prime,a,j]
        ReturnMatrix_z=reshape(CreateReturnFnMatrix_fastOLG_Disc(ReturnFn, n_d, n_a, special_n_z, N_j, d_gridvals, a_grid, a_grid, z_vals, ReturnFnParamsAgeMatrix),[N_d,N_a1,N_a2,N_a,N_j]);

        entireRHS_z=ReturnMatrix_z+reshape(DiscountedEV_z,[1,N_a1,N_a2,1,N_j]); % [d,a1prime,a2prime,a,j]

        [Vda2,offset1]=max(entireRHS_z,[],2);                            % [N_d,1,N_a2,N_a,N_j]
        aprimeRefNew_z=reshape(offset1,[N_d*N_a2,N_a,N_j]);
        aprimeReferencePolicyNew(:,:,:,z_c)=aprimeRefNew_z;

        [Vtemp,da2star]=max(reshape(Vda2,[N_d*N_a2,N_a,N_j]),[],1);     % [1,N_a,N_j]
        V(:,z_c)=reshape(Vtemp,[N_a*N_j,1]);
        da2star=reshape(da2star,[N_a,N_j]);

        % a1prime at the chosen (d,a2prime). The lookup must use da2star and not the state index. Reshaped
        % because a vector indexed by a vector takes the SOURCE's orientation.
        a1primestar=reshape(aprimeRefNew_z(da2star+N_d*N_a2*(0:1:N_a-1)'+N_d*N_a2*N_a*(0:1:N_j-1)),[N_a,N_j]); % [N_a,N_j]
        dstar=rem(da2star-1,N_d)+1;
        a2primestar=ceil(da2star/N_d);

        Policy(:,:,z_c)=dstar+N_d*(a1primestar-1)+N_d*N_a1*(a2primestar-1);
    end

end

%% Output shape for policy, the same as the folded raw
Policy=shiftdim(Policy,-1); % [1,N_a,N_j,N_z]

end
