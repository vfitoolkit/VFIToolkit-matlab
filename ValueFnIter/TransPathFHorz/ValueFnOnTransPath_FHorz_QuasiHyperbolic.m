function varargout=ValueFnOnTransPath_FHorz_QuasiHyperbolic(PricePath, PricePathNames, PricePathSizeVec, ParamPath, ParamPathNames, ParamPathSizeVec, T, V_final, Policy_final, Parameters, n_d,n_a,n_z,n_e, N_a,N_z,N_e, N_j, d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, DiscountFactorParamNames, ReturnFn, ReturnFnParamNames, transpathoptions, vfoptions)
% Quasi-Hyperbolic discounting on FHorz transition path (compute-only, no GE).
%
% Output convention (mirrors ValueFnIter_FHorz_QuasiHyperbolic):
%   Naive:         varargout = {VPath, PolicyPath, ValtPath, PolicyaltPath}
%     VPath         = Vtilde-path      (QH-discounted value the agent sees each period)
%     PolicyPath    = QH-optimal choice (argmax of Vtilde-step)
%     ValtPath      = Valt-path        (exp-discounter continuation value carried backwards)
%     PolicyaltPath = exp-discounter argmax (needed by ValueFnFromPolicy for Naive)
%   Sophisticated: varargout = {VPath, PolicyPath, ValtPath}
%     VPath         = Vhat-path        (QH-discounted from current self's perspective)
%     PolicyPath    = equilibrium choice (argmax of Vhat-step)
%     ValtPath      = Vunderbar-path   (realised continuation under future selves' QH choices)
%
% V_final input semantics: Naive => Valt_final; Sophisticated => Vunderbar_final.
% Both are the 3rd output of ValueFnIter_Case1_FHorz with vfoptions.exoticpreferences='QuasiHyperbolic'.

isNaive=strcmp(vfoptions.quasi_hyperbolic,'Naive');

if vfoptions.experienceasset>=1
    error('ValueFnOnTransPath_FHorz_QuasiHyperbolic: experienceasset not yet supported')
end
if isfield(vfoptions,'n_semiz')
    if prod(vfoptions.n_semiz)>0
        % Note: ValueFnOnTransPath_Case1_FHorz dispatches to here before it reaches its
        % semiz branch, and nothing below reads n_semiz, so without this the semi-exogenous
        % state would just be ignored and a no-semiz answer returned.
        error('ValueFnOnTransPath_FHorz_QuasiHyperbolic: semi-exogenous states (vfoptions.n_semiz) not yet supported')
    end
end

%% Sizes that are not passed in
N_d=prod(n_d);
if N_d==0
    l_d=0;
else
    l_d=length(n_d);
end
l_a=length(n_a);
l_aprime=l_a;

% Note: PricePath/ParamPath arrive already converted to matrix form, the shocks already as
% gridvals/pi_J, and V_final/Policy_final already reshaped. All of that is done once, in
% ValueFnOnTransPath_Case1_FHorz; this file used to carry its own duplicate of every step.

% Policy channel count (matches Case1's convention)
PolicyChannels=l_d+l_aprime+2*(vfoptions.gridinterplayer>0);

%% Dispatch on (fastOLG, N_z, N_e)
if N_e==0
    if N_z==0
        if transpathoptions.fastOLG==0
            % fastOLG=0, no z, no e
            ValtPath=zeros(N_a,N_j,T,'gpuArray');
            ValtPath(:,:,T)=V_final;
            VPath=zeros(N_a,N_j,T,'gpuArray');
            PolicyPath=zeros(PolicyChannels,N_a,N_j,T,'gpuArray');
            PolicyPath(:,:,:,T)=Policy_final;
            if isNaive
                PolicyaltPath=zeros(PolicyChannels,N_a,N_j,T,'gpuArray');
            end

            V=V_final;
            for ttr=0:T-1 %so tt=T-ttr (ttr=0 fills slot T's perspective/Policyalt)
                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end

                if isNaive
                    [V, Policy, Policyalt, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_noz(V,n_d,n_a,N_j,d_grid, a_grid, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                else
                    [V, Policy, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_noz(V,n_d,n_a,N_j,d_grid, a_grid, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                end

                VPath(:,:,T-ttr)=Vpersp;
                if ttr>0 % preserve user's slot-T inputs for ValtPath, PolicyPath
                    ValtPath(:,:,T-ttr)=V;
                    PolicyPath(:,:,:,T-ttr)=Policy;
                end
                if isNaive
                    PolicyaltPath(:,:,:,T-ttr)=Policyalt;
                end
            end

        else
            % fastOLG=1, no z, no e
            ValtPath=zeros(N_a,N_j,T,'gpuArray');
            ValtPath(:,:,T)=V_final;
            VPath=zeros(N_a,N_j,T,'gpuArray');
            PolicyPath=zeros(PolicyChannels,N_a,N_j,T,'gpuArray');
            PolicyPath(:,:,:,T)=Policy_final;
            if isNaive
                PolicyaltPath=zeros(PolicyChannels,N_a,N_j,T,'gpuArray');
            end

            V=V_final;
            for ttr=0:T-1
                for kk=1:length(PricePathNames)
                    Parameters.(PricePathNames{kk})=PricePath(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
                for kk=1:length(ParamPathNames)
                    Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end

                if isNaive
                    [V, Policy, Policyalt, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_fastOLG_noz(V,n_d,n_a,N_j,d_grid, a_grid, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                else
                    [V, Policy, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_fastOLG_noz(V,n_d,n_a,N_j,d_grid, a_grid, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                end

                VPath(:,:,T-ttr)=Vpersp;
                if ttr>0
                    ValtPath(:,:,T-ttr)=V;
                    PolicyPath(:,:,:,T-ttr)=Policy;
                end
                if isNaive
                    PolicyaltPath(:,:,:,T-ttr)=Policyalt;
                end
            end
        end

    else % N_z>0, no e
        if transpathoptions.fastOLG==0
            % fastOLG=0, z, no e
            ValtPath=zeros(N_a,N_z,N_j,T,'gpuArray');
            ValtPath(:,:,:,T)=V_final;
            VPath=zeros(N_a,N_z,N_j,T,'gpuArray');
            PolicyPath=zeros(PolicyChannels,N_a,N_z,N_j,T,'gpuArray');
            PolicyPath(:,:,:,:,T)=Policy_final;
            if isNaive
                PolicyaltPath=zeros(PolicyChannels,N_a,N_z,N_j,T,'gpuArray');
            end

            V=V_final;
            for ttr=0:T-1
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

                if isNaive
                    [V, Policy, Policyalt, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH(V,n_d,n_a,n_z,N_j,d_grid, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                else
                    [V, Policy, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH(V,n_d,n_a,n_z,N_j,d_grid, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                end

                VPath(:,:,:,T-ttr)=Vpersp;
                if ttr>0
                    ValtPath(:,:,:,T-ttr)=V;
                    PolicyPath(:,:,:,:,T-ttr)=Policy;
                end
                if isNaive
                    PolicyaltPath(:,:,:,:,T-ttr)=Policyalt;
                end
            end

        else
            % fastOLG=1, z, no e
            % VPath, ValtPath, PolicyPath and PolicyaltPath are stored in the standard layout, (a,z,j), one period at a
            % time as each is solved (rather than in the fastOLG layout and permuted as a whole path at the end: a single
            % permute of a whole-path gpuArray this size was seen to return zeros)
            ValtPath=zeros(N_a,N_z,N_j,T,'gpuArray');
            ValtPath(:,:,:,T)=permute(reshape(V_final,[N_a,N_j,N_z]),[1,3,2]);
            VPath=zeros(N_a,N_z,N_j,T,'gpuArray');
            PolicyPath=zeros(PolicyChannels,N_a,N_z,N_j,T,'gpuArray');
            PolicyPath(:,:,:,:,T)=permute(Policy_final,[1,2,4,3]);
            if isNaive
                PolicyaltPath=zeros(PolicyChannels,N_a,N_z,N_j,T,'gpuArray');
            end

            V=V_final;
            for ttr=0:T-1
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

                if isNaive
                    [V, Policy, Policyalt, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_fastOLG(V,n_d,n_a,n_z,N_j,d_grid, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                else
                    [V, Policy, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_fastOLG(V,n_d,n_a,n_z,N_j,d_grid, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                end

                VPath(:,:,:,T-ttr)=permute(reshape(Vpersp,[N_a,N_j,N_z]),[1,3,2]); % fastOLG (a,j)-by-z to standard (a,z,j)
                if ttr>0
                    ValtPath(:,:,:,T-ttr)=permute(reshape(V,[N_a,N_j,N_z]),[1,3,2]); % fastOLG (a,j)-by-z to standard (a,z,j)
                    PolicyPath(:,:,:,:,T-ttr)=permute(reshape(Policy,[size(PolicyPath,1),N_a,N_j,N_z]),[1,2,4,3]); % fastOLG (a,j,z) to standard (a,z,j)
                end
                if isNaive
                    PolicyaltPath(:,:,:,:,T-ttr)=permute(reshape(Policyalt,[size(PolicyaltPath,1),N_a,N_j,N_z]),[1,2,4,3]); % fastOLG (a,j,z) to standard (a,z,j)
                end
            end
        end
    end

else % N_e>0
    if N_z==0
        if transpathoptions.fastOLG==0
            % fastOLG=0, no z, e
            ValtPath=zeros(N_a,N_e,N_j,T,'gpuArray');
            ValtPath(:,:,:,T)=V_final;
            VPath=zeros(N_a,N_e,N_j,T,'gpuArray');
            PolicyPath=zeros(PolicyChannels,N_a,N_e,N_j,T,'gpuArray');
            PolicyPath(:,:,:,:,T)=Policy_final;
            if isNaive
                PolicyaltPath=zeros(PolicyChannels,N_a,N_e,N_j,T,'gpuArray');
            end

            V=V_final;
            for ttr=0:T-1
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

                if isNaive
                    [V, Policy, Policyalt, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_noz_e(V,n_d,n_a,n_e,N_j,d_grid, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                else
                    [V, Policy, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_noz_e(V,n_d,n_a,n_e,N_j,d_grid, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                end

                VPath(:,:,:,T-ttr)=Vpersp;
                if ttr>0
                    ValtPath(:,:,:,T-ttr)=V;
                    PolicyPath(:,:,:,:,T-ttr)=Policy;
                end
                if isNaive
                    PolicyaltPath(:,:,:,:,T-ttr)=Policyalt;
                end
            end

        else
            % fastOLG=1, no z, e
            % VPath, ValtPath, PolicyPath and PolicyaltPath are stored in the standard layout, (a,e,j), one period at a
            % time as each is solved (rather than in the fastOLG layout and permuted as a whole path at the end: a single
            % permute of a whole-path gpuArray this size was seen to return zeros)
            ValtPath=zeros(N_a,N_e,N_j,T,'gpuArray');
            ValtPath(:,:,:,T)=permute(reshape(V_final,[N_a,N_j,N_e]),[1,3,2]);
            VPath=zeros(N_a,N_e,N_j,T,'gpuArray');
            PolicyPath=zeros(PolicyChannels,N_a,N_e,N_j,T,'gpuArray');
            PolicyPath(:,:,:,:,T)=permute(Policy_final,[1,2,4,3]);
            if isNaive
                PolicyaltPath=zeros(PolicyChannels,N_a,N_e,N_j,T,'gpuArray');
            end

            V=V_final;
            for ttr=0:T-1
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

                if isNaive
                    [V, Policy, Policyalt, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_fastOLG_noz_e(V,n_d,n_a,n_e,N_j,d_grid, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                else
                    [V, Policy, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_fastOLG_noz_e(V,n_d,n_a,n_e,N_j,d_grid, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                end

                VPath(:,:,:,T-ttr)=permute(reshape(Vpersp,[N_a,N_j,N_e]),[1,3,2]); % fastOLG (a,j)-by-e to standard (a,e,j)
                if ttr>0
                    ValtPath(:,:,:,T-ttr)=permute(reshape(V,[N_a,N_j,N_e]),[1,3,2]); % fastOLG (a,j)-by-e to standard (a,e,j)
                    PolicyPath(:,:,:,:,T-ttr)=permute(reshape(Policy,[size(PolicyPath,1),N_a,N_j,N_e]),[1,2,4,3]); % fastOLG (a,j,e) to standard (a,e,j)
                end
                if isNaive
                    PolicyaltPath(:,:,:,:,T-ttr)=permute(reshape(Policyalt,[size(PolicyaltPath,1),N_a,N_j,N_e]),[1,2,4,3]); % fastOLG (a,j,e) to standard (a,e,j)
                end
            end
        end

    else % N_z>0, N_e>0
        if transpathoptions.fastOLG==0
            % fastOLG=0, z, e
            ValtPath=zeros(N_a,N_z,N_e,N_j,T,'gpuArray');
            ValtPath(:,:,:,:,T)=V_final;
            VPath=zeros(N_a,N_z,N_e,N_j,T,'gpuArray');
            PolicyPath=zeros(PolicyChannels,N_a,N_z,N_e,N_j,T,'gpuArray');
            PolicyPath(:,:,:,:,:,T)=Policy_final;
            if isNaive
                PolicyaltPath=zeros(PolicyChannels,N_a,N_z,N_e,N_j,T,'gpuArray');
            end

            V=V_final;
            for ttr=0:T-1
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

                if isNaive
                    [V, Policy, Policyalt, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_e(V,n_d,n_a,n_z,n_e,N_j,d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                else
                    [V, Policy, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_e(V,n_d,n_a,n_z,n_e,N_j,d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                end

                VPath(:,:,:,:,T-ttr)=Vpersp;
                if ttr>0
                    ValtPath(:,:,:,:,T-ttr)=V;
                    PolicyPath(:,:,:,:,:,T-ttr)=Policy;
                end
                if isNaive
                    PolicyaltPath(:,:,:,:,:,T-ttr)=Policyalt;
                end
            end

        else
            % fastOLG=1, z, e
            % VPath, ValtPath, PolicyPath and PolicyaltPath are stored in the standard layout, (a,z,e,j), one period at a
            % time as each is solved (rather than in the fastOLG layout and permuted as a whole path at the end: a single
            % permute of a whole-path gpuArray this size was seen to return zeros)
            ValtPath=zeros(N_a,N_z,N_e,N_j,T,'gpuArray');
            ValtPath(:,:,:,:,T)=permute(reshape(V_final,[N_a,N_j,N_z,N_e]),[1,3,4,2]);
            VPath=zeros(N_a,N_z,N_e,N_j,T,'gpuArray');
            PolicyPath=zeros(PolicyChannels,N_a,N_z,N_e,N_j,T,'gpuArray');
            PolicyPath(:,:,:,:,:,T)=permute(Policy_final,[1,2,4,5,3]);
            if isNaive
                PolicyaltPath=zeros(PolicyChannels,N_a,N_z,N_e,N_j,T,'gpuArray');
            end

            V=V_final;
            for ttr=0:T-1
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
                    pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr);
                    z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                end

                if isNaive
                    [V, Policy, Policyalt, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_fastOLG_e(V,n_d,n_a,n_z,n_e,N_j,d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                else
                    [V, Policy, Vpersp]=ValueFnIter_FHorz_TPath_SingleStep_QH_fastOLG_e(V,n_d,n_a,n_z,n_e,N_j,d_grid, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, vfoptions);
                end

                VPath(:,:,:,:,T-ttr)=permute(reshape(Vpersp,[N_a,N_j,N_z,N_e]),[1,3,4,2]); % fastOLG (a,j)-by-z-by-e to standard (a,z,e,j)
                if ttr>0
                    ValtPath(:,:,:,:,T-ttr)=permute(reshape(V,[N_a,N_j,N_z,N_e]),[1,3,4,2]); % fastOLG (a,j)-by-z-by-e to standard (a,z,e,j)
                    PolicyPath(:,:,:,:,:,T-ttr)=permute(reshape(Policy,[size(PolicyPath,1),N_a,N_j,N_z,N_e]),[1,2,4,5,3]); % fastOLG (a,j,z,e) to standard (a,z,e,j)
                end
                if isNaive
                    PolicyaltPath(:,:,:,:,:,T-ttr)=permute(reshape(Policyalt,[size(PolicyaltPath,1),N_a,N_j,N_z,N_e]),[1,2,4,5,3]); % fastOLG (a,j,z,e) to standard (a,z,e,j)
                end
            end
        end
    end
end


%% Unkron to get into the shape for output (mirrors Case1)
% Both layouts store VPath, ValtPath, PolicyPath and PolicyaltPath in the standard ordering (fastOLG puts each
% period into it as it is solved, see above), so all that is left is to unkron the endogenous state
if N_e==0
    if N_z==0
        VPath=reshape(VPath,[n_a,N_j,T]);
        ValtPath=reshape(ValtPath,[n_a,N_j,T]);
        PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,N_j,T]);
        if isNaive
            PolicyaltPath=reshape(PolicyaltPath,[size(PolicyaltPath,1),n_a,N_j,T]);
        end
    else
        VPath=reshape(VPath,[n_a,n_z,N_j,T]);
        ValtPath=reshape(ValtPath,[n_a,n_z,N_j,T]);
        PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,n_z,N_j,T]);
        if isNaive
            PolicyaltPath=reshape(PolicyaltPath,[size(PolicyaltPath,1),n_a,n_z,N_j,T]);
        end
    end
else
    if N_z==0
        VPath=reshape(VPath,[n_a,n_e,N_j,T]);
        ValtPath=reshape(ValtPath,[n_a,n_e,N_j,T]);
        PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,n_e,N_j,T]);
        if isNaive
            PolicyaltPath=reshape(PolicyaltPath,[size(PolicyaltPath,1),n_a,n_e,N_j,T]);
        end
    else
        VPath=reshape(VPath,[n_a,n_z,n_e,N_j,T]);
        ValtPath=reshape(ValtPath,[n_a,n_z,n_e,N_j,T]);
        PolicyPath=reshape(PolicyPath,[size(PolicyPath,1),n_a,n_z,n_e,N_j,T]);
        if isNaive
            PolicyaltPath=reshape(PolicyaltPath,[size(PolicyaltPath,1),n_a,n_z,n_e,N_j,T]);
        end
    end
end

%% varargout
if isNaive
    varargout={VPath,PolicyPath,ValtPath,PolicyaltPath};
else
    varargout={VPath,PolicyPath,ValtPath};
end

end
