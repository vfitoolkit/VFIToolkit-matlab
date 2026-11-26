function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo_LSseed_raw(V,n_d1,n_d2,n_a,n_z,n_semiz,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% THE SEED SWEEP with a semi-exogenous state, finite horizon, fastOLG (all ages at once), with z, with
% d1, without the grid interpolation layer. An UNRESTRICTED sweep that also returns the aprime argmax
% FOR EACH (d1,d2), [N_d,N_a,N_j,N_bothz], N_d=N_d1*N_d2 with d1 fastest, which is what
% vfoptions.localsearch needs as its reference. Reached only through vfoptions.localsearchseed, which
% Step1 sets on the standard sweeps of a localsearch solve.
%
% It has to agree with ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo_raw: same search set, same
% creator, same arithmetic, so V is bit-identical. That raw folds (d1,d2,aprime) and takes one max; this
% forms the SAME entireRHS (same lines) and reshapes it to [N_d,N_aprime,...] (the fold is d1 fastest,
% then d2, then aprime, so the reshape is exact), and maxes over aprime first, then over d.
% TIE-BREAKING IS THE ONE DIFFERENCE (lowest d, then that d's lowest aprime, against linear order).
%
% A seed sweep is a FULL sweep, so it honours the same lowmemory branches as the unrestricted raw
% (lowmemory=1 loops over bothz).
% j=N_j: EV is zero there (EVpre is zero at j=N_j, and the j=N_j slices of pi_z_J and pi_semiz_J are the
% zero rows appended by the TPath setup), as in the unrestricted raw.

n_d=[n_d1,n_d2];
n_bothz=[n_semiz,n_z]; % These are the return function arguments

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=N_d1*N_d2;
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=N_semiz*N_z;

d_gridvals=[repmat(d1_gridvals,N_d2,1),repelem(d2_gridvals,N_d1,1)];

bothz_gridvals_J=cat(3,repmat(semiz_gridvals_J,1,N_z,1),repelem(z_gridvals_J,1,N_semiz,1)); % (j,N_bothz,l_semiz+l_z), semiz indexes fastest
bothz_gridvals_J=shiftdim(bothz_gridvals_J,-3); % [1,1,1,N_j,N_bothz,l_bothz]


%% First, create the big 'next period (of transition path) expected value fn.
% fastOLG will be N_d*N_aprime by N_a*N_j*N_bothz (note: N_aprime is just equal to N_a)

DiscountFactor_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

if vfoptions.EVpre==0
    EVpre=zeros(N_a,1,N_j,N_bothz);
    EVpre(:,1,1:N_j-1,:)=reshape(V(N_a+1:end,:),[N_a,1,N_j-1,N_bothz]); % I use zeros in j=N_j so that can just use the transition probabilities to create expectations
elseif vfoptions.EVpre==1
    % EVpre==1 is the Matched Expectations Path, where the input V is already the expected next-period value fn, integrated over all next-period exogenous shocks. That is not possible with semi-exogenous states: the semiz transition depends on the decision d2, so the expectation over semiz' can only be taken here, not by the caller
    error('vfoptions.EVpre=1 (Matched Expectations Path) is not supported with semi-exogenous states (the semiz transition depends on d2, so the caller cannot take the expectation over semiz'')')
end

% Expectations over the semi-exogenous state depend on d2: compute them for each d2 and stack over d2 (d2 indexes fastest, then aprime)
EV=zeros(N_a,1,N_j,N_bothz,N_d2,'gpuArray');
for d2_c=1:N_d2
    pi_bothz=reshape(reshape(pi_z_J,[N_j,1,N_z,1,N_z]).*reshape(pi_semiz_J(:,:,:,d2_c),[N_j,N_semiz,1,N_semiz,1]),[N_j,N_bothz,N_bothz]); % (j,bothz',bothz) [semiz indexes fastest]
    EVinf=(EVpre==-Inf);
    EV_d2=EVpre;
    EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV_d2=pagemtimes(permute(reshape(EV_d2,[N_a,N_j,N_bothz]),[1,3,2]),permute(pi_bothz,[2,3,1])); % one matmul per age: (rows,z,j)
    EV_d2(pagemtimes(permute(reshape(cast(EVinf,'like',EV_d2),[N_a,N_j,N_bothz]),[1,3,2]),cast(permute(pi_bothz,[2,3,1])>0,'like',EV_d2))>0)=-Inf; % exact -Inf restoration
    EV(:,1,:,:,d2_c)=reshape(permute(EV_d2,[1,3,2]),[N_a,1,N_j,N_bothz]); % (aprime,1,j,bothz)
end
EV=reshape(permute(EV,[5,1,2,3,4]),[N_d2*N_a,1,N_j,N_bothz]); % (d2 & aprime,1,j,bothz), d2 indexes fastest

DiscountedEV=reshape(DiscountFactor_J,[1,1,N_j]).*EV;
DiscountedEV=repelem(DiscountedEV,N_d1,1,1,1); % [(d1,d2) & aprime,1,j,bothz], d1 indexes fastest, then d2, then aprime

if vfoptions.lowmemory==0

    ReturnMatrix=CreateReturnFnMatrix_fastOLG_Disc(ReturnFn, n_d, n_a, n_bothz, N_j, d_gridvals, a_grid, a_grid, bothz_gridvals_J, ReturnFnParamsAgeMatrix);
    % fastOLG: ReturnMatrix is [d & aprime,a,j,bothz]

    entireRHS=ReturnMatrix+DiscountedEV; % [d & aprime,a,j,bothz]
    % Unfolded, d fastest (the fold is d1, then d2, then aprime), as the per-d max needs it
    entireRHS=reshape(entireRHS,[N_d,N_a,N_a,N_j,N_bothz]); % (d,aprime,a,j,bothz)

    % Two maxima. The first is over aprime FOR EACH d=(d1,d2) and is the whole point of this raw.
    [Vd,offset1]=max(entireRHS,[],2);                           % [N_d,1,N_a,N_j,N_bothz]
    % No window here, so the argmax is already a grid index in [1,N_a]
    aprimeReferencePolicyNew=reshape(offset1,[N_d,N_a,N_j,N_bothz]);

    [Vtemp,dstar]=max(reshape(Vd,[N_d,N_a,N_j,N_bothz]),[],1);  % [1,N_a,N_j,N_bothz]
    V=reshape(Vtemp,[N_a*N_j,N_bothz]);
    dstar=reshape(dstar,[N_a,N_j,N_bothz]);

    % aprime at the chosen d. The lookup must use dstar and not the state index. Reshaped because with
    % N_d=1 the source can be a vector, and a vector indexed by a vector takes the SOURCE's orientation.
    aprimestar=reshape(aprimeReferencePolicyNew(dstar+N_d*(0:1:N_a-1)'+N_d*N_a*(0:1:N_j-1)+N_d*N_a*N_j*shiftdim((0:1:N_bothz-1),-1)),[N_a,N_j,N_bothz]); % [N_a,N_j,N_bothz]

    % The joint (d1,d2,aprime) index, d1 fastest, then d2, then aprime, the same form as the unrestricted raw's Policy
    Policy=dstar+N_d*(aprimestar-1); % [N_a,N_j,N_bothz]

elseif vfoptions.lowmemory==1

    Policy=zeros(N_a,N_j,N_bothz,'gpuArray');
    aprimeReferencePolicyNew=zeros(N_d,N_a,N_j,N_bothz,'gpuArray');

    special_n_bothz=ones(1,length(n_bothz));

    for z_c=1:N_bothz
        bothz_vals=bothz_gridvals_J(1,1,1,:,z_c,:); % bothz_gridvals_J has shape [1,1,1,N_j,N_bothz,l_bothz] for fastOLG
        DiscountedEV_z=DiscountedEV(:,:,:,z_c);

        ReturnMatrix_z=CreateReturnFnMatrix_fastOLG_Disc(ReturnFn, n_d, n_a, special_n_bothz, N_j, d_gridvals, a_grid, a_grid, bothz_vals, ReturnFnParamsAgeMatrix);
        % fastOLG: ReturnMatrix is [d & aprime,a,j]

        entireRHS_z=ReturnMatrix_z+DiscountedEV_z; %(d,aprime)-by-(a,j)
        entireRHS_z=reshape(entireRHS_z,[N_d,N_a,N_a,N_j]); % (d,aprime,a,j)

        [Vd,offset1]=max(entireRHS_z,[],2);                         % [N_d,1,N_a,N_j]
        aprimeRefNew_z=reshape(offset1,[N_d,N_a,N_j]);

        [Vtemp,dstar]=max(reshape(Vd,[N_d,N_a,N_j]),[],1);          % [1,N_a,N_j]
        V(:,z_c)=reshape(Vtemp,[N_a*N_j,1]);
        dstar=reshape(dstar,[N_a,N_j]);

        % aprime at the chosen d. The lookup must use dstar and not the state index. Reshaped because with
        % N_d=1 the source can be a vector, and a vector indexed by a vector takes the SOURCE's orientation.
        aprimestar=reshape(aprimeRefNew_z(dstar+N_d*(0:1:N_a-1)'+N_d*N_a*(0:1:N_j-1)),[N_a,N_j]); % [N_a,N_j]

        Policy(:,:,z_c)=dstar+N_d*(aprimestar-1);
        aprimeReferencePolicyNew(:,:,:,z_c)=aprimeRefNew_z;
    end
elseif vfoptions.lowmemory>=2
    error('vfoptions.lowmemory=2 not supported with semi-exogenous states')
end

%% Output shape for policy, the same as the unrestricted raw
Policy=shiftdim(Policy,-1); % [1,N_a,N_j,N_bothz]
% Policy contains the joint (d1,d2,aprime) index: d1 indexes fastest, then d2, then aprime

end
