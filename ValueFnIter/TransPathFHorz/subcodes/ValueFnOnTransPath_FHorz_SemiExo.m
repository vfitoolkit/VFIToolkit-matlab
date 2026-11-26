function [VPath,PolicyPath]=ValueFnOnTransPath_FHorz_SemiExo(PricePath, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, Policy_final, Parameters, n_d,n_a,n_z,n_e, N_a,N_z,N_e, N_j, d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, DiscountFactorParamNames, ReturnFn, ReturnFnParamNames, transpathoptions, vfoptions)
% Semi-exogenous state: transitions of semiz depend on the decision variable d2 (the last vfoptions.l_dsemiz decision variables).
% Note: unlike the ExpAsset/ExpAssetz versions, this is called BEFORE the standard reshapes of V_final/Policy_final in
% ValueFnOnTransPath_Case1_FHorz (because those reshapes do not know about the semiz dimension). So V_final and
% Policy_final arrive in their user shapes, and this command does all the (un)reshaping itself.
% Internally semiz and z are treated as the single composite bothz=(semiz,z), with semiz indexing fastest.

n_semiz=vfoptions.n_semiz;
N_semiz=prod(n_semiz);
N_bothz=N_semiz*max(N_z,1); % if no z, bothz is just semiz
if N_z==0
    n_bothz=n_semiz;
else
    n_bothz=[n_semiz,n_z];
end

if ~isscalar(n_a)
    error('Transition paths with semi-exogenous states only allow a single endogenous state (cannot have length(n_a)>1)')
end


%% Set up the semi-exogenous state
[semiz_gridvals_J, pi_semiz_J, ~, transpathoptions, vfoptions, ~]=SemiExogShockSetup_FHorz_TPath(n_d,N_j,d_grid,Parameters,PricePathNames,ParamPath,ParamPathNames,ParamPathSizeVec,T,transpathoptions,vfoptions,struct(),3);
% semiz_gridvals_J and pi_semiz_J are value-fn-oriented: for transpathoptions.fastOLG=1, pi_semiz_J is
% (j,semiz',semiz,d2) with an appended j=N_j zero row (and transpathoptions.pi_semiz_J_T/semiz_gridvals_J_T
% likewise when transpathoptions.semizpathtrivial=0)

% The split of the decision variables into d1 (standard) and d2 (those influencing the semi-exogenous state), as made by the setup
n_d1=vfoptions.setup_semiexo.n_d1;
n_d2=vfoptions.setup_semiexo.n_d2;
d1_gridvals=vfoptions.setup_semiexo.d1_gridvals;
d2_gridvals=vfoptions.setup_semiexo.d2_gridvals;

l_d=length(n_d);
l_aprime=1; % semiz only allows scalar n_a

if transpathoptions.fastOLG==1 && N_z>0
    % The fastOLG SemiExo value fn raws form joint bothz=(semiz,z) expectations over all N_j slices, so
    % pi_z_J needs the same appended j=N_j zero row as pi_semiz_J (no continuation value in the final
    % period; vfoptions.EVpre=0)
    pi_z_J=cat(1,pi_z_J,zeros(1,N_z,N_z,'gpuArray'));
    if transpathoptions.zpathtrivial==0
        transpathoptions.pi_z_J_T=cat(1,transpathoptions.pi_z_J_T,zeros(1,N_z,N_z,T,'gpuArray')); % so the per-period overrides below arrive pre-appended
    end
end


%% For fastOLG with e but no z, semiz means V keeps a bothz dimension, so we need the 'with z' fastOLG format for pi_e_J
if transpathoptions.fastOLG==1 && N_e>0 && N_z==0
    pi_e_J=reshape(pi_e_J,[N_a*N_j,1,N_e]); % was (N_a*N_j,N_e) from ExogShockSetup_FHorz_TPath with N_z=0
end

% Note: V_final/Policy_final arrive already reshaped. ValueFnOnTransPath_Case1_FHorz does
% it once for every branch, with N_bothz in the z slot, which is exactly what this file
% used to build for itself here.

%%
if N_e==0
    if transpathoptions.fastOLG==0
        %% fastOLG=0, no e
        VPath=zeros(N_a,N_bothz,N_j,T,'gpuArray');
        VPath(:,:,:,T)=V_final;
        PolicyPath=zeros(l_d+l_aprime+2*(vfoptions.gridinterplayer>0),N_a,N_bothz,N_j,T,'gpuArray'); %Periods 1 to T-1
        PolicyPath(:,:,:,:,T)=Policy_final;

        % Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        V=V_final;
        for ttr=1:T-1 %so t=T-i

            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if N_z>0
                if transpathoptions.zpathtrivial==0
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr);
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end
            end
            if transpathoptions.semizpathtrivial==0
                semiz_gridvals_J=transpathoptions.semiz_gridvals_J_T(:,:,:,T-ttr);
                pi_semiz_J=transpathoptions.pi_semiz_J_T(:,:,:,:,T-ttr);
            end

            if N_z==0
                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_noz(V,n_d1,n_d2,n_a,n_semiz,N_j,d1_gridvals,d2_gridvals, a_grid, semiz_gridvals_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
            else
                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo(V,n_d1,n_d2,n_a,n_z,n_semiz,N_j,d1_gridvals,d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
            end
            % The V input is next period value fn, the V output is this period.

            PolicyPath(:,:,:,:,T-ttr)=Policy;
            VPath(:,:,:,T-ttr)=V;
        end

    else
        %% fastOLG=1, no e
        % Note: fastOLG: use V as (a,j)-by-bothz and Policy as a-by-j-by-bothz
        % VPath and PolicyPath are stored in the standard layout, (a,bothz,j), one period at a time as each is solved
        % (rather than in the fastOLG layout and permuted as a whole path at the end: a single permute of a
        % whole-path gpuArray this size was seen to return zeros)
        VPath=zeros(N_a,N_bothz,N_j,T,'gpuArray');
        VPath(:,:,:,T)=permute(reshape(V_final,[N_a,N_j,N_bothz]),[1,3,2]);
        PolicyPath=zeros(l_d+l_aprime+2*(vfoptions.gridinterplayer>0),N_a,N_bothz,N_j,T,'gpuArray');
        PolicyPath(:,:,:,:,T)=permute(Policy_final,[1,2,4,3]);

        % Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr

            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if N_z>0
                if transpathoptions.zpathtrivial==0
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr); % fastOLG value function uses (j,z',z); the j=N_j zero row is already appended by the TPath setup
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end
            end
            if transpathoptions.semizpathtrivial==0
                semiz_gridvals_J=transpathoptions.semiz_gridvals_J_T(:,:,:,T-ttr); % fastOLG: (N_j,N_semiz,l_semiz)
                pi_semiz_J=transpathoptions.pi_semiz_J_T(:,:,:,:,T-ttr); % fastOLG: (j,semiz',semiz,d2), the j=N_j zero row already appended by the TPath setup
            end

            if N_z==0
                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo_noz(V,n_d1,n_d2,n_a,n_semiz,N_j,d1_gridvals,d2_gridvals, a_grid, semiz_gridvals_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
            else
                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo(V,n_d1,n_d2,n_a,n_z,n_semiz,N_j,d1_gridvals,d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
            end
            % The V input is next period value fn, the V output is this period.

            PolicyPath(:,:,:,:,T-ttr)=permute(reshape(Policy,[size(PolicyPath,1),N_a,N_j,N_bothz]),[1,2,4,3]); % fastOLG (a,j,bothz) to standard (a,bothz,j)
            VPath(:,:,:,T-ttr)=permute(reshape(V,[N_a,N_j,N_bothz]),[1,3,2]); % fastOLG (a,j)-by-bothz to standard (a,bothz,j)
        end
    end

else % N_e>0
    if transpathoptions.fastOLG==0
        %% fastOLG=0, e
        VPath=zeros(N_a,N_bothz,N_e,N_j,T,'gpuArray');
        VPath(:,:,:,:,T)=V_final;
        PolicyPath=zeros(l_d+l_aprime+2*(vfoptions.gridinterplayer>0),N_a,N_bothz,N_e,N_j,T,'gpuArray'); %Periods 1 to T-1
        PolicyPath(:,:,:,:,:,T)=Policy_final;

        % Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        V=V_final;
        for ttr=1:T-1 %so t=T-i

            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if transpathoptions.epathtrivial==0
                pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr);
                e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
            end
            if N_z>0
                if transpathoptions.zpathtrivial==0
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr);
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end
            end
            if transpathoptions.semizpathtrivial==0
                semiz_gridvals_J=transpathoptions.semiz_gridvals_J_T(:,:,:,T-ttr);
                pi_semiz_J=transpathoptions.pi_semiz_J_T(:,:,:,:,T-ttr);
            end

            if N_z==0
                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_noz_e(V,n_d1,n_d2,n_a,n_semiz,n_e,N_j,d1_gridvals,d2_gridvals, a_grid, semiz_gridvals_J, e_gridvals_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
            else
                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_e(V,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j,d1_gridvals,d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
            end
            % The V input is next period value fn, the V output is this period.

            PolicyPath(:,:,:,:,:,T-ttr)=Policy;
            VPath(:,:,:,:,T-ttr)=V;
        end

    else % transpathoptions.fastOLG==1
        %% fastOLG=1, e
        % VPath and PolicyPath are stored in the standard layout, (a,bothz,e,j), one period at a time as each is solved
        % (rather than in the fastOLG layout and permuted as a whole path at the end: a single permute of a
        % whole-path gpuArray this size was seen to return zeros)
        VPath=zeros(N_a,N_bothz,N_e,N_j,T,'gpuArray');
        VPath(:,:,:,:,T)=permute(reshape(V_final,[N_a,N_j,N_bothz,N_e]),[1,3,4,2]);
        PolicyPath=zeros(l_d+l_aprime+2*(vfoptions.gridinterplayer>0),N_a,N_bothz,N_e,N_j,T,'gpuArray');
        PolicyPath(:,:,:,:,:,T)=permute(Policy_final,[1,2,4,5,3]);

        % Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr

            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if transpathoptions.epathtrivial==0
                if N_z==0
                    pi_e_J=reshape(transpathoptions.pi_e_J_T(:,:,T-ttr),[N_a*N_j,1,N_e]); % semiz keeps the bothz dimension in V, so need pi_e_J as (a,j)-by-1-by-e
                    e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                else
                    pi_e_J=transpathoptions.pi_e_J_T(:,1,:,T-ttr);
                    e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,:,T-ttr);
                end
            end
            if N_z>0
                if transpathoptions.zpathtrivial==0
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr); % fastOLG value function uses (j,z',z); the j=N_j zero row is already appended by the TPath setup
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end
            end
            if transpathoptions.semizpathtrivial==0
                semiz_gridvals_J=transpathoptions.semiz_gridvals_J_T(:,:,:,T-ttr); % fastOLG: (N_j,N_semiz,l_semiz)
                pi_semiz_J=transpathoptions.pi_semiz_J_T(:,:,:,:,T-ttr); % fastOLG: (j,semiz',semiz,d2), the j=N_j zero row already appended by the TPath setup
            end

            if N_z==0
                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo_noz_e(V,n_d1,n_d2,n_a,n_semiz,n_e,N_j,d1_gridvals,d2_gridvals, a_grid, semiz_gridvals_J, e_gridvals_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
            else
                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo_e(V,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j,d1_gridvals,d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
            end
            % The V input is next period value fn, the V output is this period.

            PolicyPath(:,:,:,:,:,T-ttr)=permute(reshape(Policy,[size(PolicyPath,1),N_a,N_j,N_bothz,N_e]),[1,2,4,5,3]); % fastOLG (a,j,bothz,e) to standard (a,bothz,e,j)
            VPath(:,:,:,:,T-ttr)=permute(reshape(V,[N_a,N_j,N_bothz,N_e]),[1,3,4,2]); % fastOLG (a,j)-by-bothz-by-e to standard (a,bothz,e,j)
        end
    end
end


%% Unkron to get into the shape for output
% Both layouts store VPath and PolicyPath in the standard ordering (fastOLG puts each period into it as it is
% solved, see above), so all that is left is to unkron the endogenous state
if N_e==0
    VPath=reshape(VPath,[n_a,n_bothz,N_j,T]);
    PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,n_bothz,N_j,T]);
else
    VPath=reshape(VPath,[n_a,n_bothz,n_e,N_j,T]);
    PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,n_bothz,n_e,N_j,T]);
end


end
