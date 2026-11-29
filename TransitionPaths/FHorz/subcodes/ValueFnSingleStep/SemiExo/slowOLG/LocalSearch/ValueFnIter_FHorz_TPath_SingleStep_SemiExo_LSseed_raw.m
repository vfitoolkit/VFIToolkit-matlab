function [V,Policy3,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LSseed_raw(V,n_d1,n_d2,n_a,n_z,n_semiz,N_j, d1_gridvals, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% THE SEED SWEEP with a semi-exogenous state, finite horizon, slowOLG, with d1, without the grid
% interpolation layer. An UNRESTRICTED sweep that also returns the aprime argmax FOR EACH (d1,d2),
% [N_d,N_a,N_bothz,N_j], which is what vfoptions.localsearch needs as its reference. Reached only through
% vfoptions.localsearchseed, which Step1 sets on the standard sweeps of a localsearch solve.
%
% It has to agree with ValueFnIter_FHorz_TPath_SingleStep_SemiExo_raw: same search set, same arithmetic,
% so V is bit-identical. That raw folds (d1,aprime) and takes one max per d2; this uses the UNFOLDED
% level 1 return matrix and maxes over aprime first, then over d1, then over d2. TIE-BREAKING IS THE ONE
% DIFFERENCE. At j=N_j that raw takes one max over the folded (d,aprime); this still goes d2 by d2 with
% EV=0, R+0 is R exactly, so V agrees bit for bit there too.

n_bothz=[n_semiz,n_z]; % These are the return function arguments

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=N_d1*N_d2;
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);

% No lowmemory branch. On the slowOLG layout TransitionPath_Case1_FHorz refuses lowmemory>0 together with
% local search, and this raw is reachable only from a TransitionPath_Case1_FHorz solve.
if vfoptions.lowmemory>0
    error('vfoptions.lowmemory>0 not supported for ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LSseed_raw')
end

Policy3=zeros(3,N_a,N_bothz,N_j,'gpuArray');
aprimeReferencePolicyNew=zeros(N_d1,N_d2,N_a,N_bothz,N_j,'gpuArray');

%%
d_gridvals=[repmat(d1_gridvals,N_d2,1),repelem(d2_gridvals,N_d1,1)];
special_n_d=[n_d1,ones(1,length(n_d2))];
d12_gridvals=permute(reshape(d_gridvals,[N_d1,N_d2,length(n_d1)+length(n_d2)]),[1,3,2]); % version to use when looping over d2

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

% Preallocate
V_ford2_jj=zeros(N_a,N_bothz,N_d2,'gpuArray');
d1star_ford2_jj=zeros(N_a,N_bothz,N_d2,'gpuArray');
aprimestar_ford2_jj=zeros(N_a,N_bothz,N_d2,'gpuArray');

%% Iterate backwards through j, starting from j=N_j
% Temporarily save the time period of V that is being replaced
Vtemp_j=V(:,:,N_j);

for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);

    if jj<N_j
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        VKronNext_j=Vtemp_j; % Has been presaved before it was replaced
        Vtemp_j=V(:,:,jj); % Grab this before it is replaced/updated
    end

    for d2_c=1:N_d2
        d12c_gridvals=d12_gridvals(:,:,d2_c);

        % Level 1 keeps d1 and aprime in separate dimensions, (d1,aprime,a,bothz), which is what the per-d1
        % max below needs. EV depends on aprime, dimension 2, so it broadcasts as shiftdim(EV,-1).
        ReturnMatrix_d2=CreateReturnFnMatrix_Disc(ReturnFn, special_n_d, n_a, n_bothz, d12c_gridvals, a_grid, bothz_gridvals_J(:,:,jj), ReturnFnParamsCell,1);
        if jj==N_j
            % terminal age has no continuation in TPath
            entireRHS=ReturnMatrix_d2;
        else
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj)); % reverse order
            EVinf=(VKronNext_j==-Inf);
            EV_d2=VKronNext_j;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % [N_a,1,N_bothz]
            entireRHS=ReturnMatrix_d2+DiscountFactorParamsVec*shiftdim(EV_d2,-1);
        end

        % Two maxima. The first is over aprime FOR EACH d1 and is the whole point of this raw.
        [Vd1,offset1]=max(entireRHS,[],2);                         % [N_d1,1,N_a,N_bothz]
        % No window here, so the argmax is already a grid index in [1,N_a]
        aprimeRefNew_jd2=reshape(offset1,[N_d1,N_a,N_bothz]);
        aprimeReferencePolicyNew(:,d2_c,:,:,jj)=reshape(aprimeRefNew_jd2,[N_d1,1,N_a,N_bothz]);

        [Vtemp,d1star]=max(reshape(Vd1,[N_d1,N_a,N_bothz]),[],1); % [1,N_a,N_bothz]
        V_ford2_jj(:,:,d2_c)=reshape(Vtemp,[N_a,N_bothz]);
        d1star=reshape(d1star,[N_a,N_bothz]);
        d1star_ford2_jj(:,:,d2_c)=d1star;
        % aprime at the chosen d1. Reshaped because with N_d1=1 the source can be a vector, and a vector
        % indexed by a vector takes the SOURCE's orientation.
        aprimestar_ford2_jj(:,:,d2_c)=reshape(aprimeRefNew_jd2(d1star+N_d1*(0:1:N_a-1)'+N_d1*N_a*(0:1:N_bothz-1)),[N_a,N_bothz]);
    end
    % Now we just max over d2, and keep the policy that corresponded to that
    [V_jj,d2star]=max(V_ford2_jj,[],3); % max over d2
    V(:,:,jj)=V_jj;
    d2lin=(1:1:N_a*N_bothz)'+(N_a*N_bothz)*(reshape(d2star,[N_a*N_bothz,1])-1);
    Policy3(1,:,:,jj)=reshape(d1star_ford2_jj(d2lin),[1,N_a,N_bothz]); % d1
    Policy3(2,:,:,jj)=reshape(d2star,[1,N_a,N_bothz]); % d2
    Policy3(3,:,:,jj)=reshape(aprimestar_ford2_jj(d2lin),[1,N_a,N_bothz]); % aprime
end

aprimeReferencePolicyNew=reshape(aprimeReferencePolicyNew,[N_d,N_a,N_bothz,N_j]);

end
