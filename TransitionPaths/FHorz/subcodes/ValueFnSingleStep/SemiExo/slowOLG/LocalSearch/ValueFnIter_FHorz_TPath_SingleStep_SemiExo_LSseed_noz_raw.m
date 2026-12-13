function [V,Policy3,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LSseed_noz_raw(V,n_d1,n_d2,n_a,n_semiz,N_j, d1_gridvals, d2_gridvals, a_grid, semiz_gridvals_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% THE SEED SWEEP with a semi-exogenous state and no z, finite horizon, slowOLG, with d1, without the grid
% interpolation layer. An UNRESTRICTED sweep that also returns the aprime argmax FOR EACH (d1,d2),
% [N_d,N_a,N_semiz,N_j], which is what vfoptions.localsearch needs as its reference. Reached only through
% vfoptions.localsearchseed, which Step1 sets on the standard sweeps of a localsearch solve.
%
% It has to agree with ValueFnIter_FHorz_TPath_SingleStep_SemiExo_noz_raw: same search set, same
% arithmetic, so V is bit-identical. That raw folds (d1,aprime) and takes one max per d2; this uses the
% UNFOLDED level 1 return matrix and maxes over aprime first, then over d1, then over d2. TIE-BREAKING IS
% THE ONE DIFFERENCE. At j=N_j that raw takes one max over the folded (d,aprime); this still goes d2 by
% d2 with EV=0, R+0 is R exactly, so V agrees bit for bit there too.

N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_d=N_d1*N_d2;
N_a=prod(n_a);
N_semiz=prod(n_semiz);

% A seed sweep is a FULL sweep, so it honours lowmemory as the unrestricted raw does (transpathoptions.fastOLG=2
% runs its full sweeps on this slowOLG layout): lowmemory=1 loops over semiz (it is a shock, so there is
% something to loop over even without z), inside the loop over d2, as
% ValueFnIter_FHorz_TPath_SingleStep_SemiExo_noz_raw does. Only the return matrix is built per semiz; EV is
% the same matrix product as lowmemory=0, taken once per d2 and sliced, and the maxima run in the same order
% over the same elements, so V, Policy3 and the reference are bit-identical to lowmemory=0.
if vfoptions.lowmemory>=2
    error('vfoptions.lowmemory=2 not supported with semi-exogenous states')
end
if vfoptions.lowmemory==1
    special_n_semiz=ones(1,length(n_semiz));
end

Policy3=zeros(3,N_a,N_semiz,N_j,'gpuArray');
aprimeReferencePolicyNew=zeros(N_d1,N_d2,N_a,N_semiz,N_j,'gpuArray');

%%
d_gridvals=[repmat(d1_gridvals,N_d2,1),repelem(d2_gridvals,N_d1,1)];
special_n_d=[n_d1,ones(1,length(n_d2))];
d12_gridvals=permute(reshape(d_gridvals,[N_d1,N_d2,length(n_d1)+length(n_d2)]),[1,3,2]); % version to use when looping over d2

% Preallocate
V_ford2_jj=zeros(N_a,N_semiz,N_d2,'gpuArray');
d1star_ford2_jj=zeros(N_a,N_semiz,N_d2,'gpuArray');
aprimestar_ford2_jj=zeros(N_a,N_semiz,N_d2,'gpuArray');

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

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d12c_gridvals=d12_gridvals(:,:,d2_c);

            % Level 1 keeps d1 and aprime in separate dimensions, (d1,aprime,a,semiz), which is what the per-d1
            % max below needs. EV depends on aprime, dimension 2, so it broadcasts as shiftdim(EV,-1).
            ReturnMatrix_d2=CreateReturnFnMatrix_Disc(ReturnFn, special_n_d, n_a, n_semiz, d12c_gridvals, a_grid, semiz_gridvals_J(:,:,jj), ReturnFnParamsCell,1);
            if jj==N_j
                % terminal age has no continuation in TPath
                entireRHS=ReturnMatrix_d2;
            else
                pi_semiz=pi_semiz_J(:,:,d2_c,jj);
                EVinf=(VKronNext_j==-Inf);
                EV_d2=VKronNext_j;
                EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                EV_d2=EV_d2*pi_semiz';
                EV_d2(EVinf*(pi_semiz'>0)>0)=-Inf; % exact -Inf restoration
                EV_d2=reshape(EV_d2,[N_a,1,N_semiz]); % [N_a,1,N_semiz]
                entireRHS=ReturnMatrix_d2+DiscountFactorParamsVec*shiftdim(EV_d2,-1);
            end

            % Two maxima. The first is over aprime FOR EACH d1 and is the whole point of this raw.
            [Vd1,offset1]=max(entireRHS,[],2);                         % [N_d1,1,N_a,N_semiz]
            % No window here, so the argmax is already a grid index in [1,N_a]
            aprimeRefNew_jd2=reshape(offset1,[N_d1,N_a,N_semiz]);
            aprimeReferencePolicyNew(:,d2_c,:,:,jj)=reshape(aprimeRefNew_jd2,[N_d1,1,N_a,N_semiz]);

            [Vtemp,d1star]=max(reshape(Vd1,[N_d1,N_a,N_semiz]),[],1); % [1,N_a,N_semiz]
            V_ford2_jj(:,:,d2_c)=reshape(Vtemp,[N_a,N_semiz]);
            d1star=reshape(d1star,[N_a,N_semiz]);
            d1star_ford2_jj(:,:,d2_c)=d1star;
            % aprime at the chosen d1. Reshaped because with N_d1=1 the source can be a vector, and a vector
            % indexed by a vector takes the SOURCE's orientation.
            aprimestar_ford2_jj(:,:,d2_c)=reshape(aprimeRefNew_jd2(d1star+N_d1*(0:1:N_a-1)'+N_d1*N_a*(0:1:N_semiz-1)),[N_a,N_semiz]);
        end
    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d12c_gridvals=d12_gridvals(:,:,d2_c);

            if jj<N_j
                % The same EV as lowmemory=0, for all semiz at once; sliced per semiz below
                pi_semiz=pi_semiz_J(:,:,d2_c,jj);
                EVinf=(VKronNext_j==-Inf);
                EV_d2=VKronNext_j;
                EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                EV_d2=EV_d2*pi_semiz';
                EV_d2(EVinf*(pi_semiz'>0)>0)=-Inf; % exact -Inf restoration
                EV_d2=reshape(EV_d2,[N_a,1,N_semiz]); % [N_a,1,N_semiz]
            end

            for z_c=1:N_semiz
                z_val=semiz_gridvals_J(z_c,:,jj);
                % Level 1, (d1,aprime,a), for this semiz
                ReturnMatrix_d2z=CreateReturnFnMatrix_Disc(ReturnFn, special_n_d, n_a, special_n_semiz, d12c_gridvals, a_grid, z_val, ReturnFnParamsCell,1);
                if jj==N_j
                    % terminal age has no continuation in TPath
                    entireRHS_z=ReturnMatrix_d2z;
                else
                    entireRHS_z=ReturnMatrix_d2z+DiscountFactorParamsVec*shiftdim(EV_d2(:,1,z_c),-1); % EV over aprime, dimension 2
                end

                % Two maxima. The first is over aprime FOR EACH d1 and is the whole point of this raw.
                [Vd1,offset1]=max(entireRHS_z,[],2);                       % [N_d1,1,N_a]
                % No window here, so the argmax is already a grid index in [1,N_a]
                aprimeRefNew_jd2z=reshape(offset1,[N_d1,N_a]);
                aprimeReferencePolicyNew(:,d2_c,:,z_c,jj)=reshape(aprimeRefNew_jd2z,[N_d1,1,N_a]);

                [Vtemp,d1star]=max(reshape(Vd1,[N_d1,N_a]),[],1);          % [1,N_a]
                V_ford2_jj(:,z_c,d2_c)=reshape(Vtemp,[N_a,1]);
                d1star=reshape(d1star,[N_a,1]);
                d1star_ford2_jj(:,z_c,d2_c)=d1star;
                % aprime at the chosen d1. Reshaped because with N_d1=1 the source can be a vector, and a vector
                % indexed by a vector takes the SOURCE's orientation.
                aprimestar_ford2_jj(:,z_c,d2_c)=reshape(aprimeRefNew_jd2z(d1star+N_d1*(0:1:N_a-1)'),[N_a,1]);
            end
        end
    end
    % Now we just max over d2, and keep the policy that corresponded to that
    [V_jj,d2star]=max(V_ford2_jj,[],3); % max over d2
    V(:,:,jj)=V_jj;
    d2lin=(1:1:N_a*N_semiz)'+(N_a*N_semiz)*(reshape(d2star,[N_a*N_semiz,1])-1);
    Policy3(1,:,:,jj)=reshape(d1star_ford2_jj(d2lin),[1,N_a,N_semiz]); % d1
    Policy3(2,:,:,jj)=reshape(d2star,[1,N_a,N_semiz]); % d2
    Policy3(3,:,:,jj)=reshape(aprimestar_ford2_jj(d2lin),[1,N_a,N_semiz]); % aprime
end

aprimeReferencePolicyNew=reshape(aprimeReferencePolicyNew,[N_d,N_a,N_semiz,N_j]);

end
