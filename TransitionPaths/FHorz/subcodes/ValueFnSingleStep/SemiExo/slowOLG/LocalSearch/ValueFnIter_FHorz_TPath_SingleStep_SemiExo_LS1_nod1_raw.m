function [V,Policy3,aprimeReferencePolicyNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LS1_nod1_raw(V,n_d2,n_a,n_z,n_semiz,N_j, d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeReferencePolicy, vfoptions)
% Local search with a semi-exogenous state, finite horizon, slowOLG, without d1 (only d2, which drives the
% semi-exogenous transition). The V input is next period value fn (across all ages), the V output is
% this period. The restricted twin of ValueFnIter_FHorz_TPath_SingleStep_SemiExo_nod1_raw, and EXACTLY
% ValueFnIter_FHorz_TPath_SingleStep_SemiExo_LS1_raw with N_d1=1: aprime is restricted to a window of
% 2*nlocalsearch+1 grid points around aprimeReferencePolicy, d2 is searched in FULL, and the reference is
% CONDITIONAL ON d2. For each d2 (whose EV has its own semiz transition), max over aprime, which is the
% new reference; then max over d2.
%
% THE REFERENCE is [N_d2,N_a,N_bothz,N_j], bothz=(semiz,z) with semiz fastest (the order of V).
% j=N_j uses EV=0. R+0 is R exactly.
%
% Policy3 comes out in the SAME form as the unrestricted raw, (d2,aprime) in separate rows, so the
% dispatcher's UnKron applies unchanged. Ties can break differently from the unrestricted raw; V is
% unaffected.

n_bothz=[n_semiz,n_z]; % These are the return function arguments

N_d2=prod(n_d2);
N_a=prod(n_a);
N_semiz=prod(n_semiz);
N_z=prod(n_z);
N_bothz=prod(n_bothz);

% lowmemory is not read here. The dispatcher zeroes it before calling a restricted raw.

n=vfoptions.nlocalsearch;

aprimeReferencePolicy=reshape(aprimeReferencePolicy,[N_d2,N_a,N_bothz,N_j]);

Policy3=zeros(2,N_a,N_bothz,N_j,'gpuArray');
aprimeReferencePolicyNew=zeros(N_d2,N_a,N_bothz,N_j,'gpuArray');

%%
special_n_d2=ones(1,length(n_d2));

bothz_gridvals_J=[repmat(semiz_gridvals_J,N_z,1,1),repelem(z_gridvals_J,N_semiz,1,1)];

% Preallocate
V_ford2_jj=zeros(N_a,N_bothz,N_d2,'gpuArray');
aprimestar_ford2_jj=zeros(N_a,N_bothz,N_d2,'gpuArray');

%% The window, one per (d2,a,bothz,j)
loweredge=min(max(aprimeReferencePolicy-n,1),N_a-2*n); % [N_d2,N_a,N_bothz,N_j]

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
        d2_val=d2_gridvals(d2_c,:);

        if jj==N_j
            % terminal age has no continuation in TPath
            DiscountedEV_d2=zeros(N_a,1,N_bothz,'gpuArray');
        else
            pi_bothz=kron(pi_z_J(:,:,jj),pi_semiz_J(:,:,d2_c,jj)); % reverse order
            EVinf=(VKronNext_j==-Inf);
            EV_d2=VKronNext_j;
            EV_d2(EVinf)=-1e250; % stop -Inf*0 -> NaN inside the product
            EV_d2=EV_d2*pi_bothz';
            EV_d2(EVinf*(pi_bothz'>0)>0)=-Inf; % exact -Inf restoration
            EV_d2=reshape(EV_d2,[N_a,1,N_bothz]); % [N_a,1,N_bothz]
            DiscountedEV_d2=DiscountFactorParamsVec*EV_d2;
        end

        loweredge_jd2=reshape(loweredge(d2_c,:,:,jj),[N_a,N_bothz]);
        aprimeindexes=reshape(loweredge_jd2,[1,1,N_a,N_bothz])+(0:1:2*n); % [1,2n+1,N_a,N_bothz], a singleton (d) first

        %% Return matrix on the window only
        % Level 3 returns [1,N_aprime,N_a,N_bothz] (the single point d2_val in dim 1)
        ReturnMatrix_d2=CreateReturnFnMatrix_Disc_DC1(ReturnFn, special_n_d2, n_bothz, d2_val, a_grid(aprimeindexes), a_grid, bothz_gridvals_J(:,:,jj), ReturnFnParamsCell,3);

        aprimez=aprimeindexes+N_a*shiftdim((0:1:N_bothz-1),-2); % linear index into DiscountedEV_d2, which is [N_a,1,N_bothz]
        entireRHS=ReturnMatrix_d2+DiscountedEV_d2(aprimez);

        %% The max over aprime (the new reference)
        [Vtemp,offset1]=max(entireRHS,[],2);                            % [1,1,N_a,N_bothz]
        % COARSEOFFSET IS 0-BASED, in every localsearch raw: the grid index is loweredge+coarseoffset
        coarseoffset=reshape(offset1,[N_a,N_bothz])-1;                    % 0 to 2n, steps above loweredge
        aprimeRefNew_jd2=loweredge_jd2+coarseoffset;
        aprimeReferencePolicyNew(d2_c,:,:,jj)=reshape(aprimeRefNew_jd2,[1,N_a,N_bothz]);

        V_ford2_jj(:,:,d2_c)=reshape(Vtemp,[N_a,N_bothz]);
        aprimestar_ford2_jj(:,:,d2_c)=aprimeRefNew_jd2;
    end
    % Now we just max over d2, and keep the policy that corresponded to that
    [V_jj,d2star]=max(V_ford2_jj,[],3); % max over d2
    V(:,:,jj)=V_jj;
    d2lin=(1:1:N_a*N_bothz)'+(N_a*N_bothz)*(reshape(d2star,[N_a*N_bothz,1])-1);
    Policy3(1,:,:,jj)=reshape(d2star,[1,N_a,N_bothz]); % d2
    Policy3(2,:,:,jj)=reshape(aprimestar_ford2_jj(d2lin),[1,N_a,N_bothz]); % aprime
end

end
