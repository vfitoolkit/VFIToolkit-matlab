function [VPath,PolicyPath]=ValueFnOnTransPath_FHorz_ExpAsset(PricePath, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, Policy_final, Parameters, n_d,n_a,n_z,n_e, N_a,N_z,N_e, N_j, d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, DiscountFactorParamNames, ReturnFn, ReturnFnParamNames, transpathoptions, vfoptions)

if ~isfield(vfoptions,'l_dexperienceasset')
    vfoptions.l_dexperienceasset=1;
end
if length(n_d)>vfoptions.l_dexperienceasset
    n_d1=n_d(1:end-vfoptions.l_dexperienceasset);
else
    n_d1=0;
end
n_d2=n_d(end-vfoptions.l_dexperienceasset+1:end);
d2_grid=d_grid(sum(n_d1)+1:end);
d2_gridvals=CreateGridvals(n_d2,d2_grid,1);
if prod(n_d1)>0
    % d1_grid=d_grid(1:sum(n_d1));
    d_gridvals=CreateGridvals(n_d,d_grid,1);
else
    d_gridvals=[]; % wont be used
end
% Split endogenous states into the standard ones and the experience asset
if isscalar(n_a)
    n_a1=0;
else
    n_a1=n_a(1:end-vfoptions.experienceasset);
end
n_a2=n_a(end-vfoptions.experienceasset+1:end); % last vfoptions.experienceasset dims are the experience asset
a1_grid=a_grid(1:sum(n_a1));
a2_grid=a_grid(sum(n_a1)+1:end);

a1_gridvals=CreateGridvals(n_a1,a1_grid,1);

if isfield(vfoptions,'aprimeFn')
    aprimeFn=vfoptions.aprimeFn;
else
    error('To use an experience asset you must define vfoptions.aprimeFn')
end

% aprimeFnParamNames in same fashion
l_d2=length(n_d2);
l_a2=length(n_a2);
temp=getAnonymousFnInputNames(aprimeFn);
if length(temp)>(l_d2+l_a2+(l_a2>=2))  % the (l_a2>=2) term is the 'whicha' selector slot, which aprimeFn only takes when there are two experience assets
    aprimeFnParamNames={temp{l_d2+l_a2+(l_a2>=2)+1:end}}; % the first inputs are (d2,a2), plus the 'whicha' selector when l_a2>=2
else
    aprimeFnParamNames={};
end

if prod(n_a1)==0
    error('Not yet implemented transpath with experienceasset, without a standard endogenous state')
end

l_daprime=length(n_d)+length(n_a)-1; % remove experienceasset from l_aprime


%%
if N_e==0
    if N_z==0
        if transpathoptions.fastOLG==0
            %% fastOLG=0, no z, no e
            VPath=zeros(N_a,N_j,T,'gpuArray');
            VPath(:,:,T)=V_final;
            PolicyPath=zeros(l_daprime+2*(vfoptions.gridinterplayer>0),N_a,N_j,T,'gpuArray'); %Periods 1 to T-1
            PolicyPath(:,:,:,T)=Policy_final;

            % Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
            V=V_final;
            for ttr=1:T-1 %so t=T-i
                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end

                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset_noz(V,n_d1,n_d2,n_a1,n_a2,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, [], vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy is kept in the form where it is just a single-value in (d,a')

                PolicyPath(:,:,:,T-ttr)=Policy;
                VPath(:,:,T-ttr)=V;
            end
        else
            %% fastOLG=1, no z, no e
            % Unusual for fastOLG as leave it as a-by-j rather than (a,j)-by-1. Saves a reshape.

            VPath=zeros(N_a,N_j,T,'gpuArray');
            VPath(:,:,T)=V_final;
            PolicyPath=zeros(l_daprime+2*(vfoptions.gridinterplayer>0),N_a,N_j,T-1,'gpuArray'); %Periods 1 to T-1
            PolicyPath(:,:,:,T)=Policy_final;

            % Go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
            V=V_final;
            for ttr=1:T-1 %so t=T-i
                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end

                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAsset_noz(V,n_d1,n_d2,n_a1,n_a2,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, [], vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy is kept in the form where it is just a single-value in (d,a')

                PolicyPath(:,:,:,T-ttr)=Policy;
                VPath(:,:,T-ttr)=V;
            end
        end

    else % N_z>0
        if transpathoptions.fastOLG==0
            %% fastOLG=0, z, no e
            VPath=zeros(N_a,N_z,N_j,T,'gpuArray');
            VPath(:,:,:,T)=V_final;
            PolicyPath=zeros(l_daprime+2*(vfoptions.gridinterplayer>0),N_a,N_z,N_j,T,'gpuArray'); %Periods 1 to T-1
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

                if transpathoptions.zpathtrivial==0
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr);
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end

                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset(V,n_d1,n_d2,n_a1,n_a2,n_z,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, pi_z_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, [], vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy is kept in the form where it is just a single-value in (d,a')

                PolicyPath(:,:,:,:,T-ttr)=Policy;
                VPath(:,:,:,T-ttr)=V;
            end

        else
            %% fastOLG=1, z, no e
            % Note: fastOLG with z: use V as (a,j)-by-z and Policy as a-by-j-by-z
            VPath=zeros(N_a*N_j,N_z,T,'gpuArray');
            VPath(:,:,T)=V_final;
            PolicyPath=zeros(l_daprime+2*(vfoptions.gridinterplayer>0),N_a,N_j,N_z,T,'gpuArray');
            PolicyPath(:,:,:,:,T)=Policy_final;

            %First, go from T-1 to 1 calculating the Value function and Optimal
            %policy function at each step. Since we won't need to keep the value
            %functions for anything later we just store the next period one in
            %Vnext, and the current period one to be calculated in V
            V=V_final;
            for ttr=1:T-1 %so tt=T-ttr

                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end

                if transpathoptions.zpathtrivial==0
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr); % fastOLG value function uses (j,z',z)
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end

                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAsset(V,n_d1,n_d2,n_a1,n_a2,n_z,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, pi_z_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, [], vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy in fastOLG is [1,N_a*N_j*N_z] and contains the joint-index for (d,aprime)

                PolicyPath(:,:,:,:,T-ttr)=Policy; % fastOLG: so (a,j)-by-z
                VPath(:,:,T-ttr)=V;
            end
        end
    end

else % N_e
    if N_z==0
        if transpathoptions.fastOLG==0
            %% fastOLG=0, no z, e
            VPath=zeros(N_a,N_e,N_j,T,'gpuArray');
            VPath(:,:,:,T)=V_final;
            PolicyPath=zeros(l_daprime+2*(vfoptions.gridinterplayer>0),N_a,N_e,N_j,T,'gpuArray'); %Periods 1 to T-1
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

                if transpathoptions.epathtrivial==0
                    pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr);
                    e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                end

                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset_noz_e(V,n_d1,n_d2,n_a1,n_a2,n_e,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, e_gridvals_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, [], vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy is kept in the form where it is just a single-value in (d,a')

                PolicyPath(:,:,:,:,T-ttr)=Policy;
                VPath(:,:,:,T-ttr)=V;
            end

        else
            %% fastOLG=1, no z, e
            % Note: fastOLG with e: use V as (a,j)-by-e and Policy as a-by-j-by-e
            VPath=zeros(N_a*N_j,N_e,T,'gpuArray');
            VPath(:,:,T)=V_final;
            PolicyPath=zeros(l_daprime+2*(vfoptions.gridinterplayer>0),N_a,N_j,N_e,T,'gpuArray');
            PolicyPath(:,:,:,:,T)=Policy_final;

            %First, go from T-1 to 1 calculating the Value function and Optimal
            %policy function at each step. Since we won't need to keep the value
            %functions for anything later we just store the next period one in
            %Vnext, and the current period one to be calculated in V
            V=V_final;
            for ttr=1:T-1 %so tt=T-ttr

                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end

                if transpathoptions.epathtrivial==0
                    pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr); % fastOLG value function uses (j,e)
                    e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                end

                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAsset_noz_e(V,n_d1,n_d2,n_a1,n_a2,n_e,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, e_gridvals_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, [], vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy in fastOLG is [1,N_a*N_j*N_z] and contains the joint-index for (d,aprime)

                PolicyPath(:,:,:,:,T-ttr)=Policy; % fastOLG: so (a,j)-by-z
                VPath(:,:,T-ttr)=V;
            end
        end
    else % N_z>0
        if transpathoptions.fastOLG==0
            %% fastOLG=0, z, e
            VPath=zeros(N_a,N_z,N_e,N_j,T,'gpuArray');
            VPath(:,:,:,:,T)=V_final;
            PolicyPath=zeros(l_daprime+2*(vfoptions.gridinterplayer>0),N_a,N_z,N_e,N_j,T,'gpuArray'); %Periods 1 to T-1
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
                if transpathoptions.zpathtrivial==0
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr);
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end

                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset_e(V,n_d1,n_d2,n_a1,n_a2,n_z,n_e,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, [], vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy is kept in the form where it is just a single-value in (d,a')

                PolicyPath(:,:,:,:,:,T-ttr)=Policy;
                VPath(:,:,:,:,T-ttr)=V;
            end

        else % transpathoptions.fastOLG==1
            %% fastOLG=1, z, e
            VPath=zeros(N_a*N_j,N_z,N_e,T,'gpuArray');
            VPath(:,:,:,T)=V_final;
            l_dap=l_daprime+2*(vfoptions.gridinterplayer>0);
            PolicyPath=zeros([l_dap,prod(N_a),N_j,N_z,N_e,T],'gpuArray'); % size vec in brackets + prod() forces scalar dims; avoids MATLAB unpacking if N_a/N_j/etc. arrive as vectors
            Policy_final=reshape(Policy_final,[l_dap,prod(N_a),N_j,N_z,N_e]); % defensive: Policy_final from upstream may have a (n_a1,n_a2) split rather than flat N_a
            PolicyPath(:,:,:,:,:,T)=Policy_final;

            %First, go from T-1 to 1 calculating the Value function and Optimal
            %policy function at each step. Since we won't need to keep the value
            %functions for anything later we just store the next period one in
            %Vnext, and the current period one to be calculated in V
            V=V_final;
            for ttr=1:T-1 %so tt=T-ttr

                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end

                if transpathoptions.epathtrivial==0
                    pi_e_J=transpathoptions.pi_e_J_T(:,:,:,T-ttr); % fastOLG with z: pi_e_J_T is [N_a*N_j,1,N_e,T]
                    e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,:,T-ttr); % fastOLG with z: e_gridvals_J_T is [N_j,1,N_e,l_e,T]
                end
                if transpathoptions.zpathtrivial==0
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr); % fastOLG value function uses (j,z',z)
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end

                [V, Policy]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAsset_e(V,n_d1,n_d2,n_a1,n_a2,n_z,n_e, N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, [], vfoptions);
                % The VKron input is next period value fn, the VKron output is this period.
                % Policy in fastOLG is [1,N_a*N_j*N_z] and contains the joint-index for (d,aprime)

                PolicyPath(:,:,:,:,:,T-ttr)=Policy; % fastOLG: so (a,j)-by-z
                VPath(:,:,:,T-ttr)=V;
            end
        end
    end
end




%% Unkron to get into the shape for output
% Each dispatcher owns its own output shape (as in ValueFnIter_Case1_FHorz, where every
% early-returning branch hands back V/Policy already unkronned). This block used to sit in
% ValueFnOnTransPath_Case1_FHorz and be reached by falling through from the experienceasset
% branch, which was the odd one out among the four subfunctions.
if transpathoptions.fastOLG==1
    % fastOLG, so need to permute back to standard ordering
    if N_e==0
        if N_z==0
            % no need to do anything
        else
            PolicyPath=permute(PolicyPath,[1,2,4,3,5]); % was (daprime,a,j,z,t), now (daprime,a,z,j,t)
        end
    else
        if N_z==0
            PolicyPath=permute(PolicyPath,[1,2,4,3,5]); % was (daprime,a,j,e,t), now (daprime,a,e,j,t)
        else
            PolicyPath=permute(PolicyPath,[1,2,4,5,3,6]); % was (daprime,a,j,z,e,t), now (daprime,a,z,e,j,t)
        end
    end
end


% Then the unkron itself
if N_e==0
    if N_z==0
        VPath=reshape(VPath,[n_a,N_j,T]);
        PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,N_j,T]);
    else
        if transpathoptions.fastOLG==0
            VPath=reshape(VPath,[n_a,n_z,N_j,T]);
        else
            VPath=reshape(permute(reshape(VPath,[N_a,N_j,N_z,T]),[1,3,2,4]),[n_a,n_z,N_j,T]);
        end
        PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,n_z,N_j,T]);
    end
else
    if N_z==0
        if transpathoptions.fastOLG==0
            VPath=reshape(VPath,[n_a,n_e,N_j,T]);
        else
            VPath=reshape(permute(reshape(VPath,[N_a,N_j,N_e,T]),[1,3,2,4]),[n_a,n_e,N_j,T]);
        end
        PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,n_e,N_j,T]);
    else
        if transpathoptions.fastOLG==0
            VPath=reshape(VPath,[n_a,n_z,n_e,N_j,T]);
        else
            VPath=reshape(permute(reshape(VPath,[N_a,N_j,N_z,N_e,T]),[1,3,4,2,5]),[n_a,n_z,n_e,N_j,T]);
        end
        PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,n_z,n_e,N_j,T]);
    end
end


end
