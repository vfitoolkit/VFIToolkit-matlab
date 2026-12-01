function [V,Policy,Vhat]=ValueFnIter_FHorz_TPath_SingleStep_QHS_fastOLG_raw(V,n_d,n_a,n_z,N_j, d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% fastOLG just means parallelize over "age" (j)
% fastOLG is done as (a,j,z), rather than standard (a,z,j)
% V is (a,j)-by-z (V carries Vunderbar for Sophisticated); Vhat is agent's-perspective (beta0*beta) value
% Policy is (a,j,z)
% pi_z_J is (j,z',z) for fastOLG; it arrives with N_j-1 slices (the transitions from periods 1..N_j-1) and a j=N_j slot of zeros is appended below
% z_gridvals_J is (j,N_z,l_z) for fastOLG


N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);

z_gridvals_J=shiftdim(z_gridvals_J,-3); % [1,1,1,N_j,N_z,l_z]

%% First, create the big 'next period (of transition path) expected value fn.
% fastOLG will be N_d*N_aprime by N_a*N_j*N_z (note: N_aprime is just equal to N_a)

beta_J=prod(CreateAgeMatrixFromParams(Parameters, DiscountFactorParamNames,N_j),2);
beta0beta_J=vfoptions.beta0*beta_J; % Discount factor between today and tomorrow.

% Create a matrix containing all the return function parameters (in order).
% Each column will be a specific parameter with the values at every age.
ReturnFnParamsAgeMatrix=CreateAgeMatrixFromParams(Parameters, ReturnFnParamNames,N_j); % this will be a matrix, row indexes ages and column indexes the parameters (parameters which are not dependent on age appear as a constant valued column)

if vfoptions.EVpre==0
    pi_z_J=cat(1,pi_z_J,zeros(1,N_z,N_z,'gpuArray')); % append a j=N_j slot of zeros: there is no continuation value in the final period (input pi_z_J has N_j-1 slices, the transitions from periods 1..N_j-1)
    EVpre=zeros(N_a,1,N_j,N_z);
    EVpre(:,1,1:N_j-1,:)=reshape(V(N_a+1:end,:),[N_a,1,N_j-1,N_z]); % I use zeros in j=N_j so that can just use pi_z_J to create expectations
    EVinf=(EVpre==-Inf);
    EV=EVpre;
    EV(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
    EV=pagemtimes(permute(reshape(EV,[N_a,N_j,N_z]),[1,3,2]),permute(pi_z_J,[2,3,1])); % one matmul per age: (rows,z,j)
    EV(pagemtimes(permute(reshape(cast(EVinf,'like',EV),[N_a,N_j,N_z]),[1,3,2]),cast(permute(pi_z_J,[2,3,1])>0,'like',EV))>0)=-Inf; % exact -Inf restoration
    EV=reshape(permute(EV,[1,3,2]),[N_a,1,N_j,N_z]); % (aprime,1,j,z), 2nd dim will be autofilled with a
elseif vfoptions.EVpre==1
    % This is used for 'Matched Expecations Path'
    % EVpre==1 is the Matched Expectations Path: the age axis is time along the path and the caller supplies the pi arrays with all N_j slices genuine (the final slice is the transition into the continuing future), so nothing is appended to them
    EV=reshape(V,[N_a,1,N_j,N_z]).*shiftdim(pi_z_J,-2); % input V is already of size [N_a,N_j,N_z] and we want to use the whole thing
    EV(isnan(EV))=0; %multiplications of -Inf with 0 gives NaN, this replaces them with zeros (as the zeros come from the transition probabilities)
    EV=reshape(sum(EV,4),[N_a,1,N_j,N_z]); % (aprime,1,j,z), 2nd dim will be autofilled with a
end

DiscountedEV_under=reshape(beta_J,[1,1,N_j]).*EV;
DiscountedEV_under=repelem(DiscountedEV_under,N_d,1,1,1); % [d & aprime,1,j,z]
DiscountedEV=reshape(beta0beta_J,[1,1,N_j]).*EV;
DiscountedEV=repelem(DiscountedEV,N_d,1,1,1); % [d & aprime,1,j,z]

if vfoptions.lowmemory==0

    ReturnMatrix=CreateReturnFnMatrix_fastOLG_Disc(ReturnFn, n_d, n_a, n_z, N_j, d_gridvals, a_grid, a_grid, z_gridvals_J, ReturnFnParamsAgeMatrix);
    % fastOLG: ReturnMatrix is [d & aprime,a,j,z]

    % First Policy (QH-optimal); capture Vhat (beta0*beta-step max value, agent's perspective)
    entireRHS=ReturnMatrix+DiscountedEV; %  [d & aprime,a,j,z]
    [Vhat,Policy]=max(entireRHS,[],1);
    % Now Vunderbar: evaluate at QH-optimal index with two-future-periods discount factor
    entireRHS_under=ReturnMatrix+DiscountedEV_under; %  [d & aprime,a,j,z]
    maxindexfull=Policy+(N_d*N_a)*(0:1:N_a-1)+(N_d*N_a*N_a)*shiftdim((0:1:N_j-1),-1)+(N_d*N_a*N_a*N_j)*shiftdim((0:1:N_z-1),-2);
    V=entireRHS_under(maxindexfull);

    V=reshape(V,[N_a*N_j,N_z]);
    Vhat=reshape(Vhat,[N_a*N_j,N_z]);
    Policy=squeeze(Policy);

elseif vfoptions.lowmemory==1

    Policy=zeros(N_a,N_j,N_z,'gpuArray'); %first dim indexes the optimal choice for d and aprime rest of dimensions a,z
    Vhat=zeros(N_a*N_j,N_z,'gpuArray');

    special_n_z=ones(1,length(n_z));

    for z_c=1:N_z
        z_vals=z_gridvals_J(1,1,1,:,z_c,:); % z_gridvals_J has shape (j,prod(n_z),l_z) for fastOLG
        DiscountedEV_under_z=DiscountedEV_under(:,:,:,z_c);
        DiscountedEV_z=DiscountedEV(:,:,:,z_c);

        ReturnMatrix_z=CreateReturnFnMatrix_fastOLG_Disc(ReturnFn, n_d, n_a, special_n_z, N_j, d_gridvals, a_grid, a_grid, z_vals, ReturnFnParamsAgeMatrix);
        % fastOLG: ReturnMatrix is [d,aprime,a,j]

        % First Policy; capture Vhat
        entireRHS_z=ReturnMatrix_z+DiscountedEV_z; %(d,aprime)-by-(a,j)
        [Vhattmp,maxindex]=max(entireRHS_z,[],1);
        Policy(:,:,z_c)=maxindex;
        Vhat(:,z_c)=reshape(Vhattmp,[N_a*N_j,1]);
        % Now Vunderbar
        entireRHS_under_z=ReturnMatrix_z+DiscountedEV_under_z; %(d,aprime)-by-(a,j)
        maxindexfull=maxindex+(N_d*N_a)*(0:1:N_a-1)+(N_d*N_a*N_a)*shiftdim((0:1:N_j-1),-1);
        V(:,z_c)=reshape(entireRHS_under_z(maxindexfull),[N_a*N_j,1]);
    end
end

%% fastOLG with z, so need to output to take certain shapes
% V=reshape(V,[N_a*N_j,N_z]);
% Policy=reshape(Policy,[1,N_a,N_j,N_z]);

%% Output shape for policy
Policy=shiftdim(Policy,-1); % so first dim is just one point


end
