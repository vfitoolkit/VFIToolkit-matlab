function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_LSseed2A_raw(V,n_d,n_a,n_z,N_j, d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% THE SEED SWEEP with TWO endogenous states, finite horizon, slowOLG, with a d and without the grid
% interpolation layer. An UNRESTRICTED sweep that also returns the a1prime argmax FOR EACH (d,a2prime),
% [N_d*N_a2,N_a,N_z,N_j], which is what vfoptions.localsearch needs as its reference. Reached only through
% vfoptions.localsearchseed, which Step1 sets on the standard sweeps of a localsearch solve.
%
% It has to agree with ValueFnIter_FHorz_TPath_SingleStep_raw (n_a=[n_a1,n_a2]): same search set, same
% arithmetic, so V is bit-identical. That raw folds (d,a1prime,a2prime) and takes one max; this uses the
% UNFOLDED DC2A level 1 return matrix, (d,a1prime,a2prime,a1,a2,z), and maxes over a1prime first, then over
% (d,a2prime). TIE-BREAKING IS THE ONE DIFFERENCE.
% j=N_j uses EV=0. R+0 is R exactly, so V still agrees bit for bit with the folded raw.

N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);

n_a1=n_a(1);
n_a2=n_a(2:end);
N_a1=n_a1;
N_a2=prod(n_a2);
a1_grid=a_grid(1:N_a1);
a2_grid=a_grid(N_a1+1:end);

% No lowmemory branch. On the slowOLG layout TransitionPath_Case1_FHorz refuses lowmemory>0 outright,
% and this raw is reachable only from a TransitionPath_Case1_FHorz solve.
if vfoptions.lowmemory>0
    error('vfoptions.lowmemory>0 not supported for ValueFnIter_FHorz_TPath_SingleStep_LSseed2A_raw')
end

Policy=zeros(N_a,N_z,N_j,'gpuArray');
aprimeReferencePolicyNew=zeros(N_d*N_a2,N_a,N_z,N_j,'gpuArray');

%% Iterate backwards through j, starting from j=N_j
% Temporarily save the time period of V that is being replaced
Vtemp_j=V(:,:,N_j);

for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);

    % DC2A level 1 keeps d, a1prime and a2prime in separate dimensions, (d,a1prime,a2prime,a1,a2,z), which is
    % what the per-(d,a2prime) max below needs
    ReturnMatrix=CreateReturnFnMatrix_Disc_DC2A(ReturnFn,n_d,n_z,d_gridvals,a1_grid,a2_grid,a1_grid,a2_grid,z_gridvals_J(:,:,jj),ReturnFnParamsCell,1,0);
    if jj==N_j
        % terminal age has no continuation in TPath
        entireRHS=ReturnMatrix;
    else
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        VKronNext_j=Vtemp_j; % Has been presaved before it was replaced
        Vtemp_j=V(:,:,jj); % Grab this before it is replaced/updated

        EVinf=(VKronNext_j==-Inf);
        EV=VKronNext_j;
        EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
        EV=EV*pi_z_J(:,:,jj)';
        EV(EVinf*(pi_z_J(:,:,jj)'>0)>0)=-Inf; % exact -Inf restoration
        EV=reshape(EV,[N_a,1,N_z]); % [N_a,1,N_z]
        EV=reshape(EV,[N_a1,N_a2,1,1,N_z]);
        entireRHS=ReturnMatrix+DiscountFactorParamsVec*shiftdim(EV,-1); % EV is (a1prime,a2prime,1,1,z), dims 2,3 and 6
    end

    % Two maxima. The first is over a1prime FOR EACH (d,a2prime) and is the whole point of this raw.
    [Vda2,offset1]=max(entireRHS,[],2);                               % [N_d,1,N_a2,N_a1,N_a2,N_z]
    % No window here, so the argmax is already a grid index in [1,N_a1]
    a1primeRefNew_j=reshape(offset1,[N_d*N_a2,N_a,N_z]);
    aprimeReferencePolicyNew(:,:,:,jj)=a1primeRefNew_j;

    [Vtemp,da2star]=max(reshape(Vda2,[N_d*N_a2,N_a,N_z]),[],1);      % [1,N_a,N_z]
    V(:,:,jj)=reshape(Vtemp,[N_a,N_z]);
    da2star=reshape(da2star,[N_a,N_z]);

    % a1prime at the chosen (d,a2prime). Reshaped because a vector indexed by a vector takes the SOURCE's
    % orientation.
    a1primestar=reshape(a1primeRefNew_j(da2star+N_d*N_a2*(0:1:N_a-1)'+N_d*N_a2*N_a*(0:1:N_z-1)),[N_a,N_z]); % [N_a,N_z]
    dstar=rem(da2star-1,N_d)+1;
    a2primestar=ceil(da2star/N_d);

    % The folded (d,aprime) index, d fastest, aprime=(a1prime,a2prime) with a1prime fastest, as the folded raw
    Policy(:,:,jj)=dstar+N_d*(a1primestar-1)+N_d*N_a1*(a2primestar-1);
end

%% Output shape for policy, the same as the folded raw
Policy=shiftdim(Policy,-1);

end
