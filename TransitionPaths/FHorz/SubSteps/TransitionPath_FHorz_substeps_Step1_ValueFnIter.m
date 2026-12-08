function [VPath,PolicyIndexesPath,aprimeReferencePath,lsdiag]=TransitionPath_FHorz_substeps_Step1_ValueFnIter(T,PolicyIndexesPath,aprimeReferencePath,V_final,Parameters,PricePathOld,ParamPath,PricePathSizeVec,ParamPathSizeVec,PricePathNames,ParamPathNames,n_d,n_a,n_z,n_e,N_j,N_z,N_e,d_gridvals, a_grid, z_gridvals_J,e_gridvals_J,pi_z_J,pi_e_J,ReturnFn,DiscountFactorParamNames,ReturnFnParamNames,transpathoptions,vfoptions,tminus1priceNames,tminus1paramNames,tplus1priceNames,tplus1paramNames)
% VPath is empty, but I am setting it up so that it can be included as an option later on.
VPath=[];

%% Local search: the reference policy, carried across GE iterations
% As in TransitionPath_InfHorz_substeps_Step1_ValueFnIter, with an age dimension. aprimeReferencePath
% holds, for each (j,t), the aprime index at the centre of that window -- the coarse argmax the previous
% sweep found there, per d where there is a d: [N_dref,N_a,N_z,N_j,T-1].
% With two endogenous states the window is over a1 only, CONDITIONAL ON (a2prime,a2) as GI2A conditions its first
% layer: N_dref=N_d*N_a2 (the reference is per (d,a2prime)) and the window is over n_a(1).
% STORED AS uint16, because with the age dimension it is the one big new array: 4.3 GB as double at
% N_d=9, N_a=1001, N_z=5, N_j=81, T=150, against 1.1 GB as uint16. Every entry is a grid index <= N_a,
% and TransitionPath_Case1_FHorz refuses N_a>65535. It is CAST TO DOUBLE on the one read below: uint16
% arithmetic saturates at 0 and 65535, so ref-n in the window line would silently clip rather than go
% negative.
% lsdiag is the per-sweep edge count that drives the ratchet in TransitionPath_FHorz_shooting.
lsdiag=[];
% Both defaulted HERE, above their first read: Step1 is reached from every FHorz TPath solver, and from
% the PType and MixHorz ones, which pass a vfoptions that has never heard of these fields.
if ~isfield(vfoptions,'localsearch')
    vfoptions.localsearch=0;
end
if ~isfield(vfoptions,'localsearchseed')
    vfoptions.localsearchseed=0;
end
% transpathoptions.fullsweepslowOLG is set by TransitionPath_Case1_FHorz for transpathoptions.fastOLG=2 (see the
% first branch below); the other callers of Step1 never set it, nor necessarily verbose
if ~isfield(transpathoptions,'fullsweepslowOLG')
    transpathoptions.fullsweepslowOLG=0;
end
if ~isfield(transpathoptions,'verbose')
    transpathoptions.verbose=0;
end
if vfoptions.localsearch==1 && isempty(aprimeReferencePath)
    error('vfoptions.localsearch=1 reached Step1 with no aprimeReferencePath: the first sweep of a solve has to be a standard one, which is what builds it')
end

if vfoptions.experienceasset>=1
    [VPath,PolicyIndexesPath,aprimeReferencePath,lsdiag]=TransitionPath_FHorz_substeps_Step1_ValueFnIter_ExpAsset(T,PolicyIndexesPath,aprimeReferencePath,V_final,Parameters,PricePathOld,ParamPath,PricePathSizeVec,ParamPathSizeVec,PricePathNames,ParamPathNames,vfoptions.setup_experienceasset.n_d1,vfoptions.setup_experienceasset.n_d2,vfoptions.setup_experienceasset.n_a1,vfoptions.setup_experienceasset.n_a2,n_z,n_e,N_j,N_z,N_e,d_gridvals, vfoptions.setup_experienceasset.d2_gridvals,vfoptions.setup_experienceasset.a1_gridvals,vfoptions.setup_experienceasset.a2_grid, z_gridvals_J,e_gridvals_J,pi_z_J,pi_e_J,ReturnFn,vfoptions.setup_experienceasset.aprimeFn,DiscountFactorParamNames,ReturnFnParamNames,vfoptions.setup_experienceasset.aprimeFnParamNames,transpathoptions,vfoptions);
    return
elseif vfoptions.experienceassetz>=1 % experienceassetz reuses the setup_experienceasset struct
    [VPath,PolicyIndexesPath,aprimeReferencePath,lsdiag]=TransitionPath_FHorz_substeps_Step1_ValueFnIter_ExpAssetz(T,PolicyIndexesPath,aprimeReferencePath,V_final,Parameters,PricePathOld,ParamPath,PricePathSizeVec,ParamPathSizeVec,PricePathNames,ParamPathNames,vfoptions.setup_experienceasset.n_d1,vfoptions.setup_experienceasset.n_d2,vfoptions.setup_experienceasset.n_a1,vfoptions.setup_experienceasset.n_a2,n_z,n_e,N_j,N_z,N_e,d_gridvals, vfoptions.setup_experienceasset.d2_gridvals,vfoptions.setup_experienceasset.a1_gridvals,vfoptions.setup_experienceasset.a2_grid, z_gridvals_J,e_gridvals_J,pi_z_J,pi_e_J,ReturnFn,vfoptions.setup_experienceasset.aprimeFn,DiscountFactorParamNames,ReturnFnParamNames,vfoptions.setup_experienceasset.aprimeFnParamNames,transpathoptions,vfoptions);
    return
end

if strcmp(vfoptions.exoticpreferences,'QuasiHyperbolic')
    [VPath,PolicyIndexesPath]=TransitionPath_FHorz_substeps_Step1_ValueFnIter_QuasiHyperbolic(T,PolicyIndexesPath,V_final,Parameters,PricePathOld,ParamPath,PricePathSizeVec,ParamPathSizeVec,PricePathNames,ParamPathNames,n_d,n_a,n_z,n_e,N_j,N_z,N_e,d_gridvals, a_grid, z_gridvals_J,e_gridvals_J,pi_z_J,pi_e_J,ReturnFn,DiscountFactorParamNames,ReturnFnParamNames,transpathoptions,vfoptions);
    return
end

%% Keep the path of the value fn (only when transpathoptions.CustomModelStats is used, as it is the one thing that needs it)
% VPath is [N_a*N_z*N_e*N_j,T], each period in the standard (a,z,e,j) order whatever the layout of the sweep, so that
% singlepathiter only has to reshape it. Period T is V_final.
if ~isfield(transpathoptions,'useCustomModelStats')
    transpathoptions.useCustomModelStats=0;
end
if transpathoptions.useCustomModelStats==1
    VPath=zeros(prod(n_a)*max(N_z,1)*max(N_e,1)*N_j,T,'gpuArray');
    if transpathoptions.fastOLG==0
        VPath(:,T)=reshape(V_final,[],1); % already (a,z,e,j)
    else % fastOLG=1, which includes the full sweeps of fastOLG=2 (V_final is in the fastOLG layout for both)
        VPath(:,T)=reshape(permute(reshape(V_final,[prod(n_a),N_j,max(N_z,1)*max(N_e,1)]),[1,3,2]),[],1); % from (a,j,z,e) to (a,z,e,j)
    end
end

if transpathoptions.fullsweepslowOLG==1 && vfoptions.localsearch==0
    %% transpathoptions.fastOLG=2, and this is a FULL sweep (the first of a solve, a seed or a verification sweep)
    % Everything outside this sweep is in the fastOLG layout (TransitionPath_Case1_FHorz turned fastOLG=2 into
    % fastOLG=1 plus transpathoptions.fullsweepslowOLG=1), so V_final, PolicyIndexesPath and aprimeReferencePath
    % all are. This sweep is run age by age, by the slowOLG dispatchers, on the slowOLG shock arrays set up for
    % it in transpathoptions.fullsweep: V_final is put in the slowOLG layout once, and each period's Policy and
    % seed reference are put back in the fastOLG layout before they are stored. The full sweep is the memory
    % peak of fastOLG (every age's whole return matrix at once); the restricted sweeps, a window of
    % 2*nlocalsearch+1 points per age, are where vectorising over ages pays. divideandconquer and lowmemory
    % are honoured here, as on any full sweep.
    % With transpathoptions.verbose>=1 each such sweep says so (lsdiag is left empty, as on any full sweep: the
    % shooting ratchet reads a non-empty lsdiag as a restricted sweep)
    if transpathoptions.verbose>=1
        fprintf('Transition path: a full sweep, solved age by age (transpathoptions.fastOLG=2) \n')
    end
    N_a=prod(n_a);
    N_dref=max(prod(n_d),1)*prod(n_a(2:end)); % two endogenous states: the reference is conditional on (d,a2prime) too, see top
    N_aw=n_a(1); % the window is over the first endogenous state
    z_gridvals_J=transpathoptions.fullsweep.z_gridvals_J;
    pi_z_J=transpathoptions.fullsweep.pi_z_J;
    e_gridvals_J=transpathoptions.fullsweep.e_gridvals_J;
    pi_e_J=transpathoptions.fullsweep.pi_e_J;
    if isempty(aprimeReferencePath) && vfoptions.localsearchseed==1
        if N_z==0 && N_e==0
            aprimeReferencePath=zeros(N_dref,N_a*N_j,T-1,'uint16','gpuArray');
        elseif N_e==0
            aprimeReferencePath=zeros(N_dref,N_a*N_j*N_z,T-1,'uint16','gpuArray');
        elseif N_z==0
            aprimeReferencePath=zeros(N_dref,N_a*N_j*N_e,T-1,'uint16','gpuArray');
        else
            aprimeReferencePath=zeros(N_dref,N_a*N_j*N_z*N_e,T-1,'uint16','gpuArray');
        end
    end
    if N_z==0 && N_e==0
        V=V_final; % (a,j) in both layouts
        for ttr=1:T-1 %so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                if any(strcmp(PricePathNames{kk},tminus1priceNames))
                    if T-ttr>1
                        Parameters.([PricePathNames{kk},'_tminus1'])=PricePathOld(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    else
                        Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                    end
                end
                if any(strcmp(PricePathNames{kk},tplus1priceNames))
                    Parameters.([PricePathNames{kk},'_tplus1'])=PricePathOld(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                    if T-ttr>1
                        Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    else
                        Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                    end
                end
                if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                    Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_noz(V,n_d,n_a,N_j,d_gridvals, a_grid, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
            PolicyIndexesPath(:,:,:,T-ttr)=Policy; % (a,j) in both layouts
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(V,[],1); % this sweep's V is (a,z,e,j)
            end
            if vfoptions.localsearchseed==1
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_a*N_j]);
            end
        end
    elseif N_z>0 && N_e==0
        V=permute(reshape(V_final,[N_a,N_j,N_z]),[1,3,2]); % from (a,j)-by-z to (a,z,j)
        for ttr=1:T-1 %so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                if any(strcmp(PricePathNames{kk},tminus1priceNames))
                    if T-ttr>1
                        Parameters.([PricePathNames{kk},'_tminus1'])=PricePathOld(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    else
                        Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                    end
                end
                if any(strcmp(PricePathNames{kk},tplus1priceNames))
                    Parameters.([PricePathNames{kk},'_tplus1'])=PricePathOld(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                    if T-ttr>1
                        Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    else
                        Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                    end
                end
                if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                    Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end
            end
            if transpathoptions.zpathtrivial==0
                z_gridvals_J=transpathoptions.fullsweep.z_gridvals_J_T(:,:,:,T-ttr);
                pi_z_J=transpathoptions.fullsweep.pi_z_J_T(:,:,:,T-ttr);
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep(V,n_d,n_a,n_z,N_j,d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
            PolicyIndexesPath(:,:,:,:,T-ttr)=permute(Policy,[1,2,4,3]); % from (a,z,j) to (a,j,z)
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(V,[],1); % this sweep's V is (a,z,e,j)
            end
            if vfoptions.localsearchseed==1
                aprimeReferencePath(:,:,T-ttr)=reshape(permute(reshape(aprimeRefNew,[N_dref,N_a,N_z,N_j]),[1,2,4,3]),[N_dref,N_a*N_j*N_z]);
            end
        end
    elseif N_z==0 && N_e>0
        V=permute(reshape(V_final,[N_a,N_j,N_e]),[1,3,2]); % from (a,j)-by-e to (a,e,j)
        for ttr=1:T-1 %so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                if any(strcmp(PricePathNames{kk},tminus1priceNames))
                    if T-ttr>1
                        Parameters.([PricePathNames{kk},'_tminus1'])=PricePathOld(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    else
                        Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                    end
                end
                if any(strcmp(PricePathNames{kk},tplus1priceNames))
                    Parameters.([PricePathNames{kk},'_tplus1'])=PricePathOld(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                    if T-ttr>1
                        Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    else
                        Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                    end
                end
                if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                    Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end
            end
            if transpathoptions.epathtrivial==0
                e_gridvals_J=transpathoptions.fullsweep.e_gridvals_J_T(:,:,:,T-ttr);
                pi_e_J=transpathoptions.fullsweep.pi_e_J_T(:,:,T-ttr);
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_noz_e(V,n_d,n_a,n_e,N_j,d_gridvals, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
            PolicyIndexesPath(:,:,:,:,T-ttr)=permute(Policy,[1,2,4,3]); % from (a,e,j) to (a,j,e)
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(V,[],1); % this sweep's V is (a,z,e,j)
            end
            if vfoptions.localsearchseed==1
                aprimeReferencePath(:,:,T-ttr)=reshape(permute(reshape(aprimeRefNew,[N_dref,N_a,N_e,N_j]),[1,2,4,3]),[N_dref,N_a*N_j*N_e]);
            end
        end
    else % N_z>0 && N_e>0
        V=permute(reshape(V_final,[N_a,N_j,N_z,N_e]),[1,3,4,2]); % from (a,j)-by-z-by-e to (a,z,e,j)
        for ttr=1:T-1 %so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                if any(strcmp(PricePathNames{kk},tminus1priceNames))
                    if T-ttr>1
                        Parameters.([PricePathNames{kk},'_tminus1'])=PricePathOld(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    else
                        Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                    end
                end
                if any(strcmp(PricePathNames{kk},tplus1priceNames))
                    Parameters.([PricePathNames{kk},'_tplus1'])=PricePathOld(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                    if T-ttr>1
                        Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    else
                        Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                    end
                end
                if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                    Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end
            end
            if transpathoptions.zpathtrivial==0
                z_gridvals_J=transpathoptions.fullsweep.z_gridvals_J_T(:,:,:,T-ttr);
                pi_z_J=transpathoptions.fullsweep.pi_z_J_T(:,:,:,T-ttr);
            end
            if transpathoptions.epathtrivial==0
                e_gridvals_J=transpathoptions.fullsweep.e_gridvals_J_T(:,:,:,T-ttr);
                pi_e_J=transpathoptions.fullsweep.pi_e_J_T(:,:,T-ttr);
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_e(V,n_d,n_a,n_z,n_e,N_j,d_gridvals, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
            PolicyIndexesPath(:,:,:,:,:,T-ttr)=permute(Policy,[1,2,5,3,4]); % from (a,z,e,j) to (a,j,z,e)
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(V,[],1); % this sweep's V is (a,z,e,j)
            end
            if vfoptions.localsearchseed==1
                aprimeReferencePath(:,:,T-ttr)=reshape(permute(reshape(aprimeRefNew,[N_dref,N_a,N_z,N_e,N_j]),[1,2,5,3,4]),[N_dref,N_a*N_j*N_z*N_e]);
            end
        end
    end
elseif transpathoptions.fastOLG==0
    if N_z==0 && N_e==0
        % First, go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        % Since we won't need to keep the value functions for anything later we just store the current one in V
        % LOCAL SEARCH: the reference path, see the top of this file. Stored FLATTENED, [N_dref,N_rest,T-1],
        % in the raws' own Policy order after the leading N_dref: one storage shape and one edge test then
        % serve every layout (the raws reshape it on entry; their dim orders differ between layouts).
        N_a=prod(n_a);
        N_dref=max(prod(n_d),1)*prod(n_a(2:end)); % two endogenous states: the reference is conditional on (d,a2prime) too, see top
        N_aw=n_a(1); % the window is over the first endogenous state
        N_rest=N_a*N_j;
        if isempty(aprimeReferencePath) && (vfoptions.localsearch==1 || vfoptions.localsearchseed==1)
            aprimeReferencePath=zeros(N_dref,N_rest,T-1,'uint16','gpuArray'); % allocated only when a sweep will fill it
        end
        if vfoptions.localsearch==1
            lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0; lsdiag.nedgedstar=0; lsdiag.ntotaldstar=0;
        end
        V=V_final;
        for tt=1:T-1 %so t=T-i
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-tt,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                if any(strcmp(PricePathNames{kk},tminus1priceNames))
                    if T-tt>1
                        Parameters.([PricePathNames{kk},'_tminus1'])=PricePathOld(T-tt-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    else
                        Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                    end
                end
                if any(strcmp(PricePathNames{kk},tplus1priceNames))
                    Parameters.([PricePathNames{kk},'_tplus1'])=PricePathOld(T-tt+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-tt,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                    if T-tt>1
                        Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-tt-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    else
                        Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                    end
                end
                if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                    Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-tt+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-tt)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_noz(V,n_d,n_a,N_j,d_gridvals, a_grid, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy is kept in the form where it is just a single-value in (d,a')

            PolicyIndexesPath(:,:,:,T-tt)=Policy;
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-tt)=reshape(V,[],1); % this sweep's V is (a,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, which drives the ratchet on nlocalsearch (as in InfHorz). The window is
                % recomputed from the reference this sweep was handed, by the raws' own line, and tested on
                % aprimeRefNew (each d's argmax within its own window), never on Policy. An answer at the
                % GRID's own edge is a corner solution, not a too-narrow window, so it does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_aw-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_aw);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d (a d whose window truncated it might have won on a wider one); the
                % chosen-d rate is accumulated for the report. Policy is UnKron'd, so with length(n_d)>1
                % the chosen d is spread over the first length(n_d) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    if prod(n_d)>0
                        for ll=1:length(n_d)
                            dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                            dmult=dmult*n_d(ll);
                        end
                    end
                    if ~isscalar(n_a)
                        % two endogenous states: the reference is per (d,a2prime), and a2prime is the channel after d and a1prime
                        dstar=dstar+dmult*(reshape(Policy((prod(n_d)>0)*length(n_d)+2,:),1,N_rest)-1);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-tt)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per d
                aprimeReferencePath(:,:,T-tt)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z>0 && N_e==0
        % First, go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        % Since we won't need to keep the value functions for anything later we just store the current one in V
        % LOCAL SEARCH: the reference path, see the top of this file. Stored FLATTENED, [N_dref,N_rest,T-1],
        % in the raws' own Policy order after the leading N_dref: one storage shape and one edge test then
        % serve every layout (the raws reshape it on entry; their dim orders differ between layouts).
        N_a=prod(n_a);
        N_dref=max(prod(n_d),1)*prod(n_a(2:end)); % two endogenous states: the reference is conditional on (d,a2prime) too, see top
        N_aw=n_a(1); % the window is over the first endogenous state
        N_rest=N_a*N_z*N_j;
        if isempty(aprimeReferencePath) && (vfoptions.localsearch==1 || vfoptions.localsearchseed==1)
            aprimeReferencePath=zeros(N_dref,N_rest,T-1,'uint16','gpuArray'); % allocated only when a sweep will fill it
        end
        if vfoptions.localsearch==1
            lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0; lsdiag.nedgedstar=0; lsdiag.ntotaldstar=0;
        end
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr

            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                if any(strcmp(PricePathNames{kk},tminus1priceNames))
                    if T-ttr>1
                        Parameters.([PricePathNames{kk},'_tminus1'])=PricePathOld(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    else
                        Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                    end
                end
                if any(strcmp(PricePathNames{kk},tplus1priceNames))
                    Parameters.([PricePathNames{kk},'_tplus1'])=PricePathOld(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                    if T-ttr>1
                        Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    else
                        Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                    end
                end
                if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                    Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end
            end

            if transpathoptions.zpathtrivial==0
                z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr);
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep(V,n_d,n_a,n_z,N_j,d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy is kept in the form where it is just a single-value in (d,a')

            PolicyIndexesPath(:,:,:,:,T-ttr)=Policy;
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(V,[],1); % this sweep's V is (a,z,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, which drives the ratchet on nlocalsearch (as in InfHorz). The window is
                % recomputed from the reference this sweep was handed, by the raws' own line, and tested on
                % aprimeRefNew (each d's argmax within its own window), never on Policy. An answer at the
                % GRID's own edge is a corner solution, not a too-narrow window, so it does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_aw-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_aw);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d (a d whose window truncated it might have won on a wider one); the
                % chosen-d rate is accumulated for the report. Policy is UnKron'd, so with length(n_d)>1
                % the chosen d is spread over the first length(n_d) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    if prod(n_d)>0
                        for ll=1:length(n_d)
                            dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                            dmult=dmult*n_d(ll);
                        end
                    end
                    if ~isscalar(n_a)
                        % two endogenous states: the reference is per (d,a2prime), and a2prime is the channel after d and a1prime
                        dstar=dstar+dmult*(reshape(Policy((prod(n_d)>0)*length(n_d)+2,:),1,N_rest)-1);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z==0 && N_e>0
        % First, go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        % Since we won't need to keep the value functions for anything later we just store the current one in V
        % LOCAL SEARCH: the reference path, see the top of this file. Stored FLATTENED, [N_dref,N_rest,T-1],
        % in the raws' own Policy order after the leading N_dref: one storage shape and one edge test then
        % serve every layout (the raws reshape it on entry; their dim orders differ between layouts).
        N_a=prod(n_a);
        N_dref=max(prod(n_d),1)*prod(n_a(2:end)); % two endogenous states: the reference is conditional on (d,a2prime) too, see top
        N_aw=n_a(1); % the window is over the first endogenous state
        N_rest=N_a*N_e*N_j;
        if isempty(aprimeReferencePath) && (vfoptions.localsearch==1 || vfoptions.localsearchseed==1)
            aprimeReferencePath=zeros(N_dref,N_rest,T-1,'uint16','gpuArray'); % allocated only when a sweep will fill it
        end
        if vfoptions.localsearch==1
            lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0; lsdiag.nedgedstar=0; lsdiag.ntotaldstar=0;
        end
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr

            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                if any(strcmp(PricePathNames{kk},tminus1priceNames))
                    if T-ttr>1
                        Parameters.([PricePathNames{kk},'_tminus1'])=PricePathOld(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    else
                        Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                    end
                end
                if any(strcmp(PricePathNames{kk},tplus1priceNames))
                    Parameters.([PricePathNames{kk},'_tplus1'])=PricePathOld(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                    if T-ttr>1
                        Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    else
                        Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                    end
                end
                if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                    Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end
            end

            if transpathoptions.epathtrivial==0 % with e but no z, only epathtrivial is set when e varies over the path
                e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr);
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_noz_e(V,n_d,n_a,n_e,N_j,d_gridvals, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy is kept in the form where it is just a single-value in (d,a')

            PolicyIndexesPath(:,:,:,:,T-ttr)=Policy;
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(V,[],1); % this sweep's V is (a,z,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, which drives the ratchet on nlocalsearch (as in InfHorz). The window is
                % recomputed from the reference this sweep was handed, by the raws' own line, and tested on
                % aprimeRefNew (each d's argmax within its own window), never on Policy. An answer at the
                % GRID's own edge is a corner solution, not a too-narrow window, so it does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_aw-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_aw);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d (a d whose window truncated it might have won on a wider one); the
                % chosen-d rate is accumulated for the report. Policy is UnKron'd, so with length(n_d)>1
                % the chosen d is spread over the first length(n_d) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    if prod(n_d)>0
                        for ll=1:length(n_d)
                            dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                            dmult=dmult*n_d(ll);
                        end
                    end
                    if ~isscalar(n_a)
                        % two endogenous states: the reference is per (d,a2prime), and a2prime is the channel after d and a1prime
                        dstar=dstar+dmult*(reshape(Policy((prod(n_d)>0)*length(n_d)+2,:),1,N_rest)-1);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z>0 && N_e>0
        % First, go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        % Since we won't need to keep the value functions for anything later we just store the current one in V
        % LOCAL SEARCH: the reference path, see the top of this file. Stored FLATTENED, [N_dref,N_rest,T-1],
        % in the raws' own Policy order after the leading N_dref: one storage shape and one edge test then
        % serve every layout (the raws reshape it on entry; their dim orders differ between layouts).
        N_a=prod(n_a);
        N_dref=max(prod(n_d),1)*prod(n_a(2:end)); % two endogenous states: the reference is conditional on (d,a2prime) too, see top
        N_aw=n_a(1); % the window is over the first endogenous state
        N_rest=N_a*N_z*N_e*N_j;
        if isempty(aprimeReferencePath) && (vfoptions.localsearch==1 || vfoptions.localsearchseed==1)
            aprimeReferencePath=zeros(N_dref,N_rest,T-1,'uint16','gpuArray'); % allocated only when a sweep will fill it
        end
        if vfoptions.localsearch==1
            lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0; lsdiag.nedgedstar=0; lsdiag.ntotaldstar=0;
        end
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr

            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                if any(strcmp(PricePathNames{kk},tminus1priceNames))
                    if T-ttr>1
                        Parameters.([PricePathNames{kk},'_tminus1'])=PricePathOld(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    else
                        Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                    end
                end
                if any(strcmp(PricePathNames{kk},tplus1priceNames))
                    Parameters.([PricePathNames{kk},'_tplus1'])=PricePathOld(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                    if T-ttr>1
                        Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    else
                        Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                    end
                end
                if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                    Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end
            end

            if transpathoptions.zpathtrivial==0
                z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr);
            end
            if transpathoptions.epathtrivial==0
                e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr);
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_e(V,n_d,n_a,n_z,n_e,N_j,d_gridvals, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy is kept in the form where it is just a single-value in (d,a')

            PolicyIndexesPath(:,:,:,:,:,T-ttr)=Policy;
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(V,[],1); % this sweep's V is (a,z,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, which drives the ratchet on nlocalsearch (as in InfHorz). The window is
                % recomputed from the reference this sweep was handed, by the raws' own line, and tested on
                % aprimeRefNew (each d's argmax within its own window), never on Policy. An answer at the
                % GRID's own edge is a corner solution, not a too-narrow window, so it does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_aw-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_aw);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d (a d whose window truncated it might have won on a wider one); the
                % chosen-d rate is accumulated for the report. Policy is UnKron'd, so with length(n_d)>1
                % the chosen d is spread over the first length(n_d) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    if prod(n_d)>0
                        for ll=1:length(n_d)
                            dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                            dmult=dmult*n_d(ll);
                        end
                    end
                    if ~isscalar(n_a)
                        % two endogenous states: the reference is per (d,a2prime), and a2prime is the channel after d and a1prime
                        dstar=dstar+dmult*(reshape(Policy((prod(n_d)>0)*length(n_d)+2,:),1,N_rest)-1);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    end


    %% fastOLG
elseif transpathoptions.fastOLG==1
    if N_z==0 && N_e==0
        % First, go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        % Since we won't need to keep the value functions for anything later we just store the current one in V
        % LOCAL SEARCH: the reference path, see the top of this file. Stored FLATTENED, [N_dref,N_rest,T-1],
        % in the raws' own Policy order after the leading N_dref: one storage shape and one edge test then
        % serve every layout (the raws reshape it on entry; their dim orders differ between layouts).
        N_a=prod(n_a);
        N_dref=max(prod(n_d),1)*prod(n_a(2:end)); % two endogenous states: the reference is conditional on (d,a2prime) too, see top
        N_aw=n_a(1); % the window is over the first endogenous state
        N_rest=N_a*N_j;
        if isempty(aprimeReferencePath) && (vfoptions.localsearch==1 || vfoptions.localsearchseed==1)
            aprimeReferencePath=zeros(N_dref,N_rest,T-1,'uint16','gpuArray'); % allocated only when a sweep will fill it
        end
        if vfoptions.localsearch==1
            lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0; lsdiag.nedgedstar=0; lsdiag.ntotaldstar=0;
        end
        V=V_final;
        for ttr=1:T-1 % so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                if any(strcmp(PricePathNames{kk},tminus1priceNames))
                    if T-ttr>1
                        Parameters.([PricePathNames{kk},'_tminus1'])=PricePathOld(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    else
                        Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                    end
                end
                if any(strcmp(PricePathNames{kk},tplus1priceNames))
                    Parameters.([PricePathNames{kk},'_tplus1'])=PricePathOld(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                    if T-ttr>1
                        Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    else
                        Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                    end
                end
                if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                    Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_noz(V,n_d,n_a,N_j,d_gridvals, a_grid, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy is kept in the form where it is just a single-value in (d,a')

            PolicyIndexesPath(:,:,:,T-ttr)=Policy;
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(permute(reshape(V,[prod(n_a),N_j,max(N_z,1)*max(N_e,1)]),[1,3,2]),[],1); % from fastOLG (a,j,z,e) to (a,z,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, which drives the ratchet on nlocalsearch (as in InfHorz). The window is
                % recomputed from the reference this sweep was handed, by the raws' own line, and tested on
                % aprimeRefNew (each d's argmax within its own window), never on Policy. An answer at the
                % GRID's own edge is a corner solution, not a too-narrow window, so it does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_aw-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_aw);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d (a d whose window truncated it might have won on a wider one); the
                % chosen-d rate is accumulated for the report. Policy is UnKron'd, so with length(n_d)>1
                % the chosen d is spread over the first length(n_d) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    if prod(n_d)>0
                        for ll=1:length(n_d)
                            dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                            dmult=dmult*n_d(ll);
                        end
                    end
                    if ~isscalar(n_a)
                        % two endogenous states: the reference is per (d,a2prime), and a2prime is the channel after d and a1prime
                        dstar=dstar+dmult*(reshape(Policy((prod(n_d)>0)*length(n_d)+2,:),1,N_rest)-1);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z>0 && N_e==0
        % First, go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        % Since we won't need to keep the value functions for anything later we just store the current one in V
        % LOCAL SEARCH: the reference path, see the top of this file. Stored FLATTENED, [N_dref,N_rest,T-1],
        % in the raws' own Policy order after the leading N_dref: one storage shape and one edge test then
        % serve every layout (the raws reshape it on entry; their dim orders differ between layouts).
        N_a=prod(n_a);
        N_dref=max(prod(n_d),1)*prod(n_a(2:end)); % two endogenous states: the reference is conditional on (d,a2prime) too, see top
        N_aw=n_a(1); % the window is over the first endogenous state
        N_rest=N_a*N_j*N_z;
        if isempty(aprimeReferencePath) && (vfoptions.localsearch==1 || vfoptions.localsearchseed==1)
            aprimeReferencePath=zeros(N_dref,N_rest,T-1,'uint16','gpuArray'); % allocated only when a sweep will fill it
        end
        if vfoptions.localsearch==1
            lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0; lsdiag.nedgedstar=0; lsdiag.ntotaldstar=0;
        end
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr

            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                if any(strcmp(PricePathNames{kk},tminus1priceNames))
                    if T-ttr>1
                        Parameters.([PricePathNames{kk},'_tminus1'])=PricePathOld(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    else
                        Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                    end
                end
                if any(strcmp(PricePathNames{kk},tplus1priceNames))
                    Parameters.([PricePathNames{kk},'_tplus1'])=PricePathOld(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                    if T-ttr>1
                        Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    else
                        Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                    end
                end
                if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                    Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end
            end

            if transpathoptions.zpathtrivial==0
                z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr); % fastOLG value function uses (j,z',z)
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG(V,n_d,n_a,n_z,N_j,d_gridvals, a_grid, z_gridvals_J, pi_z_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy in fastOLG is [N_a,N_j,N_z] and contains the joint-index for (d,aprime)

            PolicyIndexesPath(:,:,:,:,T-ttr)=Policy; % fastOLG: so a-by-j-by-z
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(permute(reshape(V,[prod(n_a),N_j,max(N_z,1)*max(N_e,1)]),[1,3,2]),[],1); % from fastOLG (a,j,z,e) to (a,z,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, which drives the ratchet on nlocalsearch (as in InfHorz). The window is
                % recomputed from the reference this sweep was handed, by the raws' own line, and tested on
                % aprimeRefNew (each d's argmax within its own window), never on Policy. An answer at the
                % GRID's own edge is a corner solution, not a too-narrow window, so it does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_aw-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_aw);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d (a d whose window truncated it might have won on a wider one); the
                % chosen-d rate is accumulated for the report. Policy is UnKron'd, so with length(n_d)>1
                % the chosen d is spread over the first length(n_d) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    if prod(n_d)>0
                        for ll=1:length(n_d)
                            dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                            dmult=dmult*n_d(ll);
                        end
                    end
                    if ~isscalar(n_a)
                        % two endogenous states: the reference is per (d,a2prime), and a2prime is the channel after d and a1prime
                        dstar=dstar+dmult*(reshape(Policy((prod(n_d)>0)*length(n_d)+2,:),1,N_rest)-1);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z==0 && N_e>0
        % First, go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        % Since we won't need to keep the value functions for anything later we just store the current one in V
        % LOCAL SEARCH: the reference path, see the top of this file. Stored FLATTENED, [N_dref,N_rest,T-1],
        % in the raws' own Policy order after the leading N_dref: one storage shape and one edge test then
        % serve every layout (the raws reshape it on entry; their dim orders differ between layouts).
        N_a=prod(n_a);
        N_dref=max(prod(n_d),1)*prod(n_a(2:end)); % two endogenous states: the reference is conditional on (d,a2prime) too, see top
        N_aw=n_a(1); % the window is over the first endogenous state
        N_rest=N_a*N_j*N_e;
        if isempty(aprimeReferencePath) && (vfoptions.localsearch==1 || vfoptions.localsearchseed==1)
            aprimeReferencePath=zeros(N_dref,N_rest,T-1,'uint16','gpuArray'); % allocated only when a sweep will fill it
        end
        if vfoptions.localsearch==1
            lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0; lsdiag.nedgedstar=0; lsdiag.ntotaldstar=0;
        end
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr

            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                if any(strcmp(PricePathNames{kk},tminus1priceNames))
                    if T-ttr>1
                        Parameters.([PricePathNames{kk},'_tminus1'])=PricePathOld(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    else
                        Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                    end
                end
                if any(strcmp(PricePathNames{kk},tplus1priceNames))
                    Parameters.([PricePathNames{kk},'_tplus1'])=PricePathOld(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                    if T-ttr>1
                        Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    else
                        Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                    end
                end
                if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                    Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end
            end

            if transpathoptions.epathtrivial==0 % with e but no z, only epathtrivial is set when e varies over the path
                e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr); % fastOLG value function uses (j,z',z)
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_noz_e(V,n_d,n_a,n_e,N_j,d_gridvals, a_grid, e_gridvals_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy in fastOLG is [N_a,N_j,N_e] and contains the joint-index for (d,aprime)

            PolicyIndexesPath(:,:,:,:,T-ttr)=Policy; % fastOLG: so a-by-j-by-z
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(permute(reshape(V,[prod(n_a),N_j,max(N_z,1)*max(N_e,1)]),[1,3,2]),[],1); % from fastOLG (a,j,z,e) to (a,z,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, which drives the ratchet on nlocalsearch (as in InfHorz). The window is
                % recomputed from the reference this sweep was handed, by the raws' own line, and tested on
                % aprimeRefNew (each d's argmax within its own window), never on Policy. An answer at the
                % GRID's own edge is a corner solution, not a too-narrow window, so it does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_aw-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_aw);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d (a d whose window truncated it might have won on a wider one); the
                % chosen-d rate is accumulated for the report. Policy is UnKron'd, so with length(n_d)>1
                % the chosen d is spread over the first length(n_d) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    if prod(n_d)>0
                        for ll=1:length(n_d)
                            dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                            dmult=dmult*n_d(ll);
                        end
                    end
                    if ~isscalar(n_a)
                        % two endogenous states: the reference is per (d,a2prime), and a2prime is the channel after d and a1prime
                        dstar=dstar+dmult*(reshape(Policy((prod(n_d)>0)*length(n_d)+2,:),1,N_rest)-1);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z>0 && N_e>0
        % First, go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        % Since we won't need to keep the value functions for anything later we just store the current one in V
        % LOCAL SEARCH: the reference path, see the top of this file. Stored FLATTENED, [N_dref,N_rest,T-1],
        % in the raws' own Policy order after the leading N_dref: one storage shape and one edge test then
        % serve every layout (the raws reshape it on entry; their dim orders differ between layouts).
        N_a=prod(n_a);
        N_dref=max(prod(n_d),1)*prod(n_a(2:end)); % two endogenous states: the reference is conditional on (d,a2prime) too, see top
        N_aw=n_a(1); % the window is over the first endogenous state
        N_rest=N_a*N_j*N_z*N_e;
        if isempty(aprimeReferencePath) && (vfoptions.localsearch==1 || vfoptions.localsearchseed==1)
            aprimeReferencePath=zeros(N_dref,N_rest,T-1,'uint16','gpuArray'); % allocated only when a sweep will fill it
        end
        if vfoptions.localsearch==1
            lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0; lsdiag.nedgedstar=0; lsdiag.ntotaldstar=0;
        end
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr

            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                if any(strcmp(PricePathNames{kk},tminus1priceNames))
                    if T-ttr>1
                        Parameters.([PricePathNames{kk},'_tminus1'])=PricePathOld(T-ttr-1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                    else
                        Parameters.([PricePathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(PricePathNames{kk});
                    end
                end
                if any(strcmp(PricePathNames{kk},tplus1priceNames))
                    Parameters.([PricePathNames{kk},'_tplus1'])=PricePathOld(T-ttr+1,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
                end
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                if any(strcmp(ParamPathNames{kk},tminus1paramNames))
                    if T-ttr>1
                        Parameters.([ParamPathNames{kk},'_tminus1'])=ParamPath(T-ttr-1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                    else
                        Parameters.([ParamPathNames{kk},'_tminus1'])=transpathoptions.initialvalues.(ParamPathNames{kk});
                    end
                end
                if any(strcmp(ParamPathNames{kk},tplus1paramNames))
                    Parameters.([ParamPathNames{kk},'_tplus1'])=ParamPath(T-ttr+1,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
                end
            end

            if transpathoptions.zpathtrivial==0
                pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr); % fastOLG value function uses (j,z',z)
                z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr); % [N_j,N_z,l_z,T] (this read transpathoptions.z_gridvals_J(:,:,T-ttr), which does not exist)
            end
            if transpathoptions.epathtrivial==0
                pi_e_J=transpathoptions.pi_e_J_T(:,1,:,T-ttr);
                e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,:,T-ttr);
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_e(V,n_d,n_a,n_z,n_e,N_j,d_gridvals, a_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy in fastOLG is [N_a,N_j,N_z,N_e] and contains the joint-index for (d,aprime)

            PolicyIndexesPath(:,:,:,:,:,T-ttr)=Policy; % fastOLG: so a-by-j-by-z-by-e
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(permute(reshape(V,[prod(n_a),N_j,max(N_z,1)*max(N_e,1)]),[1,3,2]),[],1); % from fastOLG (a,j,z,e) to (a,z,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, which drives the ratchet on nlocalsearch (as in InfHorz). The window is
                % recomputed from the reference this sweep was handed, by the raws' own line, and tested on
                % aprimeRefNew (each d's argmax within its own window), never on Policy. An answer at the
                % GRID's own edge is a corner solution, not a too-narrow window, so it does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_aw-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_aw);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d (a d whose window truncated it might have won on a wider one); the
                % chosen-d rate is accumulated for the report. Policy is UnKron'd, so with length(n_d)>1
                % the chosen d is spread over the first length(n_d) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    if prod(n_d)>0
                        for ll=1:length(n_d)
                            dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                            dmult=dmult*n_d(ll);
                        end
                    end
                    if ~isscalar(n_a)
                        % two endogenous states: the reference is per (d,a2prime), and a2prime is the channel after d and a1prime
                        dstar=dstar+dmult*(reshape(Policy((prod(n_d)>0)*length(n_d)+2,:),1,N_rest)-1);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    end
end
