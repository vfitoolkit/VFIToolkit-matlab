function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo_LS1_raw(V,n_d1,n_d2,n_a,n_z,n_semiz,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with a semi-exogenous state, finite horizon, fastOLG (all ages at once), with z, with d1
% (and d2, which drives the semi-exogenous transition).
% fastOLG is done as (a,j,bothz), bothz=(semiz,z) with semiz fastest: V is (a,j)-by-bothz, Policy is (1,a,j,bothz).
% The restricted twin of ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo_raw, built the way
% fastOLG/LocalSearch/ValueFnIter_FHorz_TPath_SingleStep_fastOLG_LS1_raw restricts the fastOLG raw:
% aprime is restricted to a window of 2*nlocalsearch+1 grid points around aprimeReferencePolicy, (d1,d2)
% are searched in FULL, and the reference is CONDITIONAL ON (d1,d2). The max is taken in two stages: over
% aprime per d=(d1,d2), which is the new reference, then over d. EV depends on d2 (each d2 has its own
% semiz transition), so it is gathered per d from the twin's (d1,d2)-stacked DiscountedEV.
%
% THE REFERENCE is [N_d,N_a,N_j,N_bothz], N_d=N_d1*N_d2 with d1 fastest (the order of d_gridvals).
% pi_z_J and pi_semiz_J have N_j slices, the j=N_j slice being the zero row appended by the TPath setup,
% and EVpre is zero at j=N_j, so EV=0 there, as in the unrestricted raw.
%
% Policy comes out in the SAME form as the unrestricted raw, the joint (d1,d2,aprime) index with d1
% fastest, then d2, then aprime, so the dispatcher's UnKron applies unchanged.
% Tie-breaking differs from the folded raw (lowest d among the per-d maxima, rather than linear order);
% two names for one value, V is unaffected.

n_d=[n_d1,n_d2];
n_bothz=[n_semiz,n_z]; % These are the return function arguments

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=N_d1*N_d2;
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=N_semiz*N_z;

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[N_d,N_a,N_j,N_bothz]);

d_gridvals=[repmat(d1_gridvals,N_d2,1),repelem(d2_gridvals,N_d1,1)];

bothz_gridvals_J=cat(3,repmat(semiz_gridvals_J,1,N_z,1),repelem(z_gridvals_J,1,N_semiz,1)); % (j,N_bothz,l_semiz+l_z), semiz indexes fastest
bothz_gridvals_J=shiftdim(bothz_gridvals_J,-3); % [1,1,1,N_j,N_bothz,l_bothz]

dind=gpuArray(0:1:N_d-1)';
jind=shiftdim(gpuArray(0:1:N_j-1),-2);
zind=shiftdim(gpuArray(0:1:N_bothz-1),-3);

%% First, create the big 'next period (of transition path) expected value fn.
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

%% The window, one per (d,a,j,bothz)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a-2*n);                    % [N_d,N_a,N_j,N_bothz]
aprimeindexes=reshape(loweredge,[N_d,1,N_a,N_j,N_bothz])+(0:1:2*n);       % [N_d,2n+1,N_a,N_j,N_bothz], d fastest

%% Return matrix on the window only
% Level 3 returns [N_d,N_aprime,N_a,N_j,N_bothz] without folding d and aprime together (aprime not shifted)
ReturnMatrix=CreateReturnFnMatrix_fastOLG_Disc_DC1(ReturnFn, n_d, n_bothz, N_j, d_gridvals, a_grid(aprimeindexes), a_grid, bothz_gridvals_J, ReturnFnParamsAgeMatrix,3);

% Linear index into DiscountedEV, which is [N_d*N_a,1,N_j,N_bothz] with d fastest: EV depends on d (through d2)
daprimejz=1+dind+N_d*(aprimeindexes-1)+N_d*N_a*jind+N_d*N_a*N_j*zind;
entireRHS=ReturnMatrix+DiscountedEV(daprimejz); % [N_d,2n+1,N_a,N_j,N_bothz]

%% Two maxima: over aprime per d (the new reference), then over d
[Vd,offset1]=max(entireRHS,[],2);                                  % [N_d,1,N_a,N_j,N_bothz]
% COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
coarseoffset=reshape(offset1,[N_d,N_a,N_j,N_bothz])-1;             % 0 to 2n, steps above loweredge, per d
aprimeReferencePolicyNew=loweredge+coarseoffset;                   % [N_d,N_a,N_j,N_bothz]

[Vtemp,dstar]=max(reshape(Vd,[N_d,N_a,N_j,N_bothz]),[],1);         % [1,N_a,N_j,N_bothz]
V=reshape(Vtemp,[N_a*N_j,N_bothz]);
dstar=reshape(dstar,[N_a,N_j,N_bothz]);

% aprime at the chosen d. The lookup must use dstar and not the state index. Reshaped because with
% N_d=1 the source can be a vector, and a vector indexed by a vector takes the SOURCE's orientation.
aprimestar=reshape(aprimeReferencePolicyNew(dstar+N_d*(0:1:N_a-1)'+N_d*N_a*(0:1:N_j-1)+N_d*N_a*N_j*shiftdim((0:1:N_bothz-1),-1)),[N_a,N_j,N_bothz]); % [N_a,N_j,N_bothz]

%% Output shape for policy, the same as the unrestricted raw
% Policy contains the joint (d1,d2,aprime) index: d1 indexes fastest, then d2, then aprime
Policy=shiftdim(dstar+N_d*(aprimestar-1),-1); % [1,N_a,N_j,N_bothz]

end
