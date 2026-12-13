function [V,Policy,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LSseed_nod1_e_raw(V,n_d2,n_a,n_z,n_semiz, n_e,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J,pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions)
% THE SEED SWEEP with a semi-exogenous state and e, finite horizon, slowOLG, without d1, without the grid
% interpolation layer. An UNRESTRICTED sweep that also returns the aprime argmax FOR EACH d2,
% [N_d2,N_a,N_bothz,N_e,N_j], which is what vfoptions.localsearch needs as its reference. Reached only
% through vfoptions.localsearchseed, which Step1 sets on the standard sweeps of a localsearch solve.
%
% It has to agree with ValueFnIter_FHorz_TPath_SingleStep_SemiExo_nod1_e_raw: same search set, same
% arithmetic (the same level 0 return matrix plus the same discounted EV), so V is bit-identical. With
% no d1 the per-d2 max over aprime that raw takes IS the reference. TIE-BREAKING IS THE ONE DIFFERENCE.
% At j=N_j that raw takes one max over the folded (d2,aprime); this still goes d2 by d2 with EV=0, R+0
% is R exactly, so V agrees bit for bit there too.
% EV is built EXACTLY as that raw builds it: the expectation over e UP FRONT (Vnext), then per d2.

n_bothz=[n_semiz,n_z]; % These are the return function arguments

N_d2=prod(n_d2);
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);
N_e=prod(n_e);

% A seed sweep is a FULL sweep, so it honours lowmemory as the unrestricted raw does (transpathoptions.fastOLG=2
% runs its full sweeps on this slowOLG layout): lowmemory=1 loops over e, inside the loop over d2, as
% ValueFnIter_FHorz_TPath_SingleStep_SemiExo_nod1_e_raw does. Only the return matrix is built per e; EV does
% not depend on e and is the same matrix product as lowmemory=0, taken once per d2, and the max runs over the
% same elements, so V, Policy and the reference are bit-identical to lowmemory=0.
if vfoptions.lowmemory>=2
    error('vfoptions.lowmemory=2 not supported with semi-exogenous states')
end
if vfoptions.lowmemory==1
    special_n_e=ones(1,length(n_e));
end

Policy=zeros(2,N_a,N_bothz,N_e,N_j,'gpuArray'); % d2, aprime
aprimeReferencePolicyNew=zeros(N_d2,N_a,N_bothz,N_e,N_j,'gpuArray');

%%
special_n_d2=ones(1,length(n_d2));

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

% Preallocate
V_ford2_jj=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');
aprimestar_ford2_jj=zeros(N_a,N_bothz,N_e,N_d2,'gpuArray');

pi_e_J=shiftdim(pi_e_J,-2); % Move to third dimension

Vnext=sum(V.*pi_e_J,3); % Take expectations over e: Vnext(:,:,1,jj+1) is read for current age jj, so weight V at age jj+1 by pi_e_J(:,jj+1), the distribution of the e realized in period jj+1; first column is never read

%% Iterate backwards through j, starting from j=N_j
for reverse_j=0:N_j-1
    jj=N_j-reverse_j;

    % Create a vector containing all the return function parameters (in order)
    ReturnFnParamsCell=CreateCellFromParams(Parameters, ReturnFnParamNames,jj);

    if jj<N_j
        DiscountFactorParamsVec=CreateVectorFromParams(Parameters, DiscountFactorParamNames,jj);
        DiscountFactorParamsVec=prod(DiscountFactorParamsVec);

        EV=Vnext(:,:,1,jj+1); % e expectations already taken (from the next time-period V)
    end

    if vfoptions.lowmemory==0
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);

            ReturnMatrix_d2=CreateReturnFnMatrix_Disc_e(ReturnFn, special_n_d2, n_a, n_bothz, n_e, d2_val, a_grid, bothz_gridvals_J(:,:,jj), e_gridvals_J(:,:,jj), ReturnFnParamsCell,0);
            % (aprime,a,bothz,e)
            if jj==N_j
                % terminal age has no continuation in TPath
                entireRHS=ReturnMatrix_d2;
            else
                pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz_J(:,:,d2_c,jj));
                EVinf=(EV==-Inf);
                EV_d2=EV;
                EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                EV_d2=EV_d2*pi_bothz';
                EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
                EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % [N_a,1,N_bothz]
                entireRHS=ReturnMatrix_d2+DiscountFactorParamsVec*EV_d2; % autofills a and e
            end

            % The max over aprime, for this d2, is the reference
            [Vtemp,maxindex]=max(entireRHS,[],1);                        % [1,N_a,N_bothz,N_e]
            % No window here, so the argmax is already a grid index in [1,N_a]
            aprimeRefNew_jd2=reshape(maxindex,[N_a,N_bothz,N_e]);
            aprimeReferencePolicyNew(d2_c,:,:,:,jj)=reshape(aprimeRefNew_jd2,[1,N_a,N_bothz,N_e]);

            V_ford2_jj(:,:,:,d2_c)=reshape(Vtemp,[N_a,N_bothz,N_e]);
            aprimestar_ford2_jj(:,:,:,d2_c)=aprimeRefNew_jd2;
        end
    elseif vfoptions.lowmemory==1
        for d2_c=1:N_d2
            d2_val=d2_gridvals(d2_c,:);

            if jj<N_j
                % The same EV as lowmemory=0 (it does not depend on e)
                pi_bothz=kron(pi_z_J(:,:,jj), pi_semiz_J(:,:,d2_c,jj));
                EVinf=(EV==-Inf);
                EV_d2=EV;
                EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
                EV_d2=EV_d2*pi_bothz';
                EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
                EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % [N_a,1,N_bothz]
            end

            for e_c=1:N_e
                e_val=e_gridvals_J(e_c,:,jj);
                ReturnMatrix_d2e=CreateReturnFnMatrix_Disc_e(ReturnFn, special_n_d2, n_a, n_bothz, special_n_e, d2_val, a_grid, bothz_gridvals_J(:,:,jj), e_val, ReturnFnParamsCell,0);
                % (aprime,a,bothz)
                if jj==N_j
                    % terminal age has no continuation in TPath
                    entireRHS_e=ReturnMatrix_d2e;
                else
                    entireRHS_e=ReturnMatrix_d2e+DiscountFactorParamsVec*EV_d2; % autofills a
                end

                % The max over aprime, for this d2, is the reference
                [Vtemp,maxindex]=max(entireRHS_e,[],1);                    % [1,N_a,N_bothz]
                % No window here, so the argmax is already a grid index in [1,N_a]
                aprimeRefNew_jd2e=reshape(maxindex,[N_a,N_bothz]);
                aprimeReferencePolicyNew(d2_c,:,:,e_c,jj)=reshape(aprimeRefNew_jd2e,[1,N_a,N_bothz]);

                V_ford2_jj(:,:,e_c,d2_c)=reshape(Vtemp,[N_a,N_bothz]);
                aprimestar_ford2_jj(:,:,e_c,d2_c)=aprimeRefNew_jd2e;
            end
        end
    end
    % Now we just max over d2, and keep the policy that corresponded to that
    [V_jj,d2star]=max(V_ford2_jj,[],4); % max over d2
    V(:,:,:,jj)=V_jj;
    d2lin=(1:1:N_a*N_bothz*N_e)'+(N_a*N_bothz*N_e)*(reshape(d2star,[N_a*N_bothz*N_e,1])-1);
    Policy(1,:,:,:,jj)=reshape(d2star,[1,N_a,N_bothz,N_e]); % d2
    Policy(2,:,:,:,jj)=reshape(aprimestar_ford2_jj(d2lin),[1,N_a,N_bothz,N_e]); % aprime
end

end
