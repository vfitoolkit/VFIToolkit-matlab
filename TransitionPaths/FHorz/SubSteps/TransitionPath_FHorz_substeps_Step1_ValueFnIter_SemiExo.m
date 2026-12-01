function [VPath,PolicyIndexesPath,aprimeReferencePath,lsdiag]=TransitionPath_FHorz_substeps_Step1_ValueFnIter_SemiExo(T,PolicyIndexesPath,aprimeReferencePath,V_final,Parameters,PricePathOld,ParamPath,PricePathSizeVec,ParamPathSizeVec,PricePathNames,ParamPathNames,n_d1,n_d2,n_a,n_semiz,n_z,n_e,N_j,N_z,N_e,d1_gridvals,d2_gridvals,a_grid,z_gridvals_J,semiz_gridvals_J,e_gridvals_J,pi_z_J,pi_semiz_J,pi_e_J,ReturnFn,DiscountFactorParamNames,ReturnFnParamNames,transpathoptions,vfoptions)
% Semi-exogenous state: transitions of semiz depend on the decision variable d2.
% The semiz state is always present, so V always keeps a 'bothz' dimension, where bothz=(semiz,z) with semiz indexing fastest (when N_z=0, bothz is just semiz).
% Inputs:
%   pi_semiz_J is (semiz,semiz',d2,j) [standard form, both for fastOLG=0 and =1]
%   semiz_gridvals_J is (N_semiz,l_semiz,N_j) if transpathoptions.fastOLG=0, and (N_j,N_semiz,l_semiz) if transpathoptions.fastOLG=1
%   z_gridvals_J/pi_z_J/e_gridvals_J/pi_e_J are in the standard ExogShockSetup_FHorz_TPath formats for the relevant fastOLG
%   [Note: for fastOLG=1 with e, pi_e_J must be (N_a*N_j,1,N_e), including when N_z=0 (because semiz keeps the bothz dimension in V)]
% VPath is empty, but I am setting it up so that it can be included as an option later on.
VPath=[];

%% Local search: the reference policy, carried across GE iterations
% As in TransitionPath_FHorz_substeps_Step1_ValueFnIter, with the reference CONDITIONAL ON (d1,d2): for each
% (j,t), the aprime index at the centre of each window, per (d1,d2), N_dref=N_d1*N_d2 (N_d2 with no d1).
% Stored FLATTENED, [N_dref,N_rest,T-1] uint16, in the raws' own Policy order after the leading N_dref
% (slowOLG (a,bothz,e,j), fastOLG (a,j,bothz,e)): one storage shape and one edge test then serve every layout.
% CAST TO DOUBLE on the one read: uint16 arithmetic saturates.
% lsdiag is the per-sweep edge count that drives the ratchet in TransitionPath_FHorz_shooting.
lsdiag=[];
% Both defaulted HERE, above their first read (see TransitionPath_FHorz_substeps_Step1_ValueFnIter)
if ~isfield(vfoptions,'localsearch')
    vfoptions.localsearch=0;
end
if ~isfield(vfoptions,'localsearchseed')
    vfoptions.localsearchseed=0;
end
if ~isfield(transpathoptions,'fullsweepslowOLG')
    transpathoptions.fullsweepslowOLG=0;
end
if ~isfield(transpathoptions,'verbose')
    transpathoptions.verbose=0;
end
if vfoptions.localsearch==1 && isempty(aprimeReferencePath)
    error('vfoptions.localsearch=1 reached Step1 with no aprimeReferencePath: the first sweep of a solve has to be a standard one, which is what builds it')
end
N_a=prod(n_a);
N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_dref=max(N_d1,1)*N_d2;
if N_d1==0
    n_dref=n_d2; % the decision variables the reference is conditional on, in the order of Policy's leading channels
else
    n_dref=[n_d1,n_d2];
end
N_bothz=prod(n_semiz)*max(N_z,1);
N_rest=N_a*N_bothz*max(N_e,1)*N_j;
if isempty(aprimeReferencePath) && (vfoptions.localsearch==1 || vfoptions.localsearchseed==1)
    aprimeReferencePath=zeros(N_dref,N_rest,T-1,'uint16','gpuArray'); % allocated only when a sweep will fill it
end
if vfoptions.localsearch==1
    lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0; lsdiag.nedgedstar=0; lsdiag.ntotaldstar=0;
end

%% Keep the path of the value fn (only when transpathoptions.CustomModelStats is used, as it is the one thing that needs it)
% VPath is [N_a*N_bothz*N_e*N_j,T], each period in the standard (a,semiz,z,e,j) order whatever the layout of the sweep,
% so that singlepathiter only has to reshape it. Period T is V_final.
if ~isfield(transpathoptions,'useCustomModelStats')
    transpathoptions.useCustomModelStats=0;
end
if transpathoptions.useCustomModelStats==1
    VPath=zeros(N_a*N_bothz*max(N_e,1)*N_j,T,'gpuArray');
    if transpathoptions.fastOLG==0
        VPath(:,T)=reshape(V_final,[],1); % already (a,bothz,e,j)
    else % fastOLG=1, which includes the full sweeps of fastOLG=2 (V_final is in the fastOLG layout for both)
        VPath(:,T)=reshape(permute(reshape(V_final,[N_a,N_j,N_bothz*max(N_e,1)]),[1,3,2]),[],1); % from (a,j,bothz,e) to (a,bothz,e,j)
    end
end

if transpathoptions.fullsweepslowOLG==1 && vfoptions.localsearch==0
    %% transpathoptions.fastOLG=2, and this is a FULL sweep (the first of a solve, a seed or a verification sweep)
    % As in TransitionPath_FHorz_substeps_Step1_ValueFnIter: everything outside this sweep is in the fastOLG
    % layout, so V_final, PolicyIndexesPath and aprimeReferencePath all are. This sweep is run age by age, by the
    % slowOLG semi-exogenous dispatchers, on the slowOLG shock arrays set up for it in transpathoptions.fullsweep:
    % V_final is put in the slowOLG layout once, and each period's Policy and seed reference are put back in the
    % fastOLG layout before they are stored. divideandconquer and lowmemory are honoured here, as on any full sweep.
    if transpathoptions.verbose>=1
        fprintf('Transition path: a full sweep, solved age by age (transpathoptions.fastOLG=2) \n')
    end
    z_gridvals_J=transpathoptions.fullsweep.z_gridvals_J;
    pi_z_J=transpathoptions.fullsweep.pi_z_J;
    e_gridvals_J=transpathoptions.fullsweep.e_gridvals_J;
    pi_e_J=transpathoptions.fullsweep.pi_e_J;
    semiz_gridvals_J=transpathoptions.fullsweep.semiz_gridvals_J;
    pi_semiz_J=transpathoptions.fullsweep.pi_semiz_J;
    N_ee=max(N_e,1);
    V=permute(reshape(V_final,[N_a,N_j,N_bothz,N_ee]),[1,3,4,2]); % from (a,j)-by-bothz(-by-e) to (a,bothz,e,j)
    if N_e==0
        V=reshape(V,[N_a,N_bothz,N_j]);
    end
    for ttr=1:T-1 %so tt=T-ttr
        for kk=1:length(PricePathNames)
            Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
        end
        for kk=1:length(ParamPathNames)
            Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
        end
        if transpathoptions.zpathtrivial==0 && N_z>0
            z_gridvals_J=transpathoptions.fullsweep.z_gridvals_J_T(:,:,:,T-ttr);
            pi_z_J=transpathoptions.fullsweep.pi_z_J_T(:,:,:,T-ttr);
        end
        if transpathoptions.epathtrivial==0 && N_e>0
            e_gridvals_J=transpathoptions.fullsweep.e_gridvals_J_T(:,:,:,T-ttr);
            pi_e_J=transpathoptions.fullsweep.pi_e_J_T(:,:,T-ttr);
        end
        if transpathoptions.semizpathtrivial==0
            semiz_gridvals_J=transpathoptions.fullsweep.semiz_gridvals_J_T(:,:,:,T-ttr);
            pi_semiz_J=transpathoptions.fullsweep.pi_semiz_J_T(:,:,:,:,T-ttr);
        end
        if N_z==0 && N_e==0
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_noz(V,n_d1,n_d2,n_a,n_semiz,N_j,d1_gridvals,d2_gridvals, a_grid, semiz_gridvals_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
        elseif N_z>0 && N_e==0
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo(V,n_d1,n_d2,n_a,n_z,n_semiz,N_j,d1_gridvals,d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
        elseif N_z==0 && N_e>0
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_noz_e(V,n_d1,n_d2,n_a,n_semiz,n_e,N_j,d1_gridvals,d2_gridvals, a_grid, semiz_gridvals_J, e_gridvals_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
        else
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_e(V,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j,d1_gridvals,d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, [], vfoptions);
        end
        % from (a,bothz,e,j) to the fastOLG (a,j,bothz,e)
        l_P=size(Policy,1);
        PolicyF=permute(reshape(Policy,[l_P,N_a,N_bothz,N_ee,N_j]),[1,2,5,3,4]);
        if N_e==0
            PolicyIndexesPath(:,:,:,:,T-ttr)=reshape(PolicyF,[l_P,N_a,N_j,N_bothz]);
        else
            PolicyIndexesPath(:,:,:,:,:,T-ttr)=PolicyF;
        end
        if transpathoptions.useCustomModelStats==1
            VPath(:,T-ttr)=reshape(V,[],1); % this sweep's V is (a,bothz,e,j)
        end
        if vfoptions.localsearchseed==1
            aprimeReferencePath(:,:,T-ttr)=reshape(permute(reshape(aprimeRefNew,[N_dref,N_a,N_bothz,N_ee,N_j]),[1,2,5,3,4]),[N_dref,N_rest]);
        end
    end
elseif transpathoptions.fastOLG==0
    if N_z==0 && N_e==0
        % First, go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        % Since we won't need to keep the value functions for anything later we just store the current one in V
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if transpathoptions.semizpathtrivial==0
                semiz_gridvals_J=transpathoptions.semiz_gridvals_J_T(:,:,:,T-ttr);
                pi_semiz_J=transpathoptions.pi_semiz_J_T(:,:,:,:,T-ttr);
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_noz(V,n_d1,n_d2,n_a,n_semiz,N_j,d1_gridvals,d2_gridvals, a_grid, semiz_gridvals_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.

            PolicyIndexesPath(:,:,:,:,T-ttr)=Policy;
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(V,[],1); % this sweep's V is (a,bothz,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each (d1,d2)'s argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY (d1,d2); the chosen-(d1,d2) rate is accumulated for the report. Policy is UnKron'd,
                % so the chosen (d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    for ll=1:length(n_dref)
                        dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                        dmult=dmult*n_dref(ll);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per (d1,d2)
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z>0 && N_e==0
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if transpathoptions.zpathtrivial==0
                z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr);
            end
            if transpathoptions.semizpathtrivial==0
                semiz_gridvals_J=transpathoptions.semiz_gridvals_J_T(:,:,:,T-ttr);
                pi_semiz_J=transpathoptions.pi_semiz_J_T(:,:,:,:,T-ttr);
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo(V,n_d1,n_d2,n_a,n_z,n_semiz,N_j,d1_gridvals,d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.

            PolicyIndexesPath(:,:,:,:,T-ttr)=Policy;
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(V,[],1); % this sweep's V is (a,bothz,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each (d1,d2)'s argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY (d1,d2); the chosen-(d1,d2) rate is accumulated for the report. Policy is UnKron'd,
                % so the chosen (d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    for ll=1:length(n_dref)
                        dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                        dmult=dmult*n_dref(ll);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per (d1,d2)
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z==0 && N_e>0
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if transpathoptions.epathtrivial==0
                e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr);
            end
            if transpathoptions.semizpathtrivial==0
                semiz_gridvals_J=transpathoptions.semiz_gridvals_J_T(:,:,:,T-ttr);
                pi_semiz_J=transpathoptions.pi_semiz_J_T(:,:,:,:,T-ttr);
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_noz_e(V,n_d1,n_d2,n_a,n_semiz,n_e,N_j,d1_gridvals,d2_gridvals, a_grid, semiz_gridvals_J, e_gridvals_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.

            PolicyIndexesPath(:,:,:,:,:,T-ttr)=Policy;
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(V,[],1); % this sweep's V is (a,bothz,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each (d1,d2)'s argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY (d1,d2); the chosen-(d1,d2) rate is accumulated for the report. Policy is UnKron'd,
                % so the chosen (d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    for ll=1:length(n_dref)
                        dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                        dmult=dmult*n_dref(ll);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per (d1,d2)
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z>0 && N_e>0
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if transpathoptions.zpathtrivial==0
                z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr);
            end
            if transpathoptions.epathtrivial==0
                e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr);
            end
            if transpathoptions.semizpathtrivial==0
                semiz_gridvals_J=transpathoptions.semiz_gridvals_J_T(:,:,:,T-ttr);
                pi_semiz_J=transpathoptions.pi_semiz_J_T(:,:,:,:,T-ttr);
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_SemiExo_e(V,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j,d1_gridvals,d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.

            PolicyIndexesPath(:,:,:,:,:,T-ttr)=Policy;
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(V,[],1); % this sweep's V is (a,bothz,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each (d1,d2)'s argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY (d1,d2); the chosen-(d1,d2) rate is accumulated for the report. Policy is UnKron'd,
                % so the chosen (d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    for ll=1:length(n_dref)
                        dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                        dmult=dmult*n_dref(ll);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per (d1,d2)
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    end


    %% fastOLG
elseif transpathoptions.fastOLG==1
    if N_z==0 && N_e==0
        % First, go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        % Since we won't need to keep the value functions for anything later we just store the current one in V
        V=V_final;
        for ttr=1:T-1 % so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if transpathoptions.semizpathtrivial==0
                semiz_gridvals_J=transpathoptions.semiz_gridvals_J_T(:,:,:,T-ttr); % fastOLG: (N_j,N_semiz,l_semiz)
                pi_semiz_J=transpathoptions.pi_semiz_J_T(:,:,:,:,T-ttr); % fastOLG: (j,semiz',semiz,d2), the j=N_j zero row already appended by the TPath setup
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo_noz(V,n_d1,n_d2,n_a,n_semiz,N_j,d1_gridvals,d2_gridvals, a_grid, semiz_gridvals_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.

            PolicyIndexesPath(:,:,:,:,T-ttr)=Policy; % fastOLG: so a-by-j-by-semiz
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(permute(reshape(V,[N_a,N_j,N_bothz*max(N_e,1)]),[1,3,2]),[],1); % from fastOLG (a,j,bothz,e) to (a,bothz,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each (d1,d2)'s argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY (d1,d2); the chosen-(d1,d2) rate is accumulated for the report. Policy is UnKron'd,
                % so the chosen (d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    for ll=1:length(n_dref)
                        dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                        dmult=dmult*n_dref(ll);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per (d1,d2)
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z>0 && N_e==0
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if transpathoptions.zpathtrivial==0
                z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr); % fastOLG value function uses (j,z',z); with semiz the j=N_j zero row is already appended by the TPath setup
            end
            if transpathoptions.semizpathtrivial==0
                semiz_gridvals_J=transpathoptions.semiz_gridvals_J_T(:,:,:,T-ttr); % fastOLG: (N_j,N_semiz,l_semiz)
                pi_semiz_J=transpathoptions.pi_semiz_J_T(:,:,:,:,T-ttr); % fastOLG: (j,semiz',semiz,d2), the j=N_j zero row already appended by the TPath setup
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo(V,n_d1,n_d2,n_a,n_z,n_semiz,N_j,d1_gridvals,d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, pi_z_J, pi_semiz_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.

            PolicyIndexesPath(:,:,:,:,T-ttr)=Policy; % fastOLG: so a-by-j-by-bothz
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(permute(reshape(V,[N_a,N_j,N_bothz*max(N_e,1)]),[1,3,2]),[],1); % from fastOLG (a,j,bothz,e) to (a,bothz,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each (d1,d2)'s argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY (d1,d2); the chosen-(d1,d2) rate is accumulated for the report. Policy is UnKron'd,
                % so the chosen (d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    for ll=1:length(n_dref)
                        dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                        dmult=dmult*n_dref(ll);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per (d1,d2)
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z==0 && N_e>0
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if transpathoptions.epathtrivial==0
                e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                pi_e_J=reshape(transpathoptions.pi_e_J_T(:,:,T-ttr),[prod(n_a)*N_j,1,prod(n_e)]); % semiz keeps the bothz dimension in V, so need pi_e_J as (a,j)-by-1-by-e
            end
            if transpathoptions.semizpathtrivial==0
                semiz_gridvals_J=transpathoptions.semiz_gridvals_J_T(:,:,:,T-ttr); % fastOLG: (N_j,N_semiz,l_semiz)
                pi_semiz_J=transpathoptions.pi_semiz_J_T(:,:,:,:,T-ttr); % fastOLG: (j,semiz',semiz,d2), the j=N_j zero row already appended by the TPath setup
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo_noz_e(V,n_d1,n_d2,n_a,n_semiz,n_e,N_j,d1_gridvals,d2_gridvals, a_grid, semiz_gridvals_J, e_gridvals_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.

            PolicyIndexesPath(:,:,:,:,:,T-ttr)=Policy; % fastOLG: so a-by-j-by-semiz-by-e
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(permute(reshape(V,[N_a,N_j,N_bothz*max(N_e,1)]),[1,3,2]),[],1); % from fastOLG (a,j,bothz,e) to (a,bothz,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each (d1,d2)'s argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY (d1,d2); the chosen-(d1,d2) rate is accumulated for the report. Policy is UnKron'd,
                % so the chosen (d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    for ll=1:length(n_dref)
                        dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                        dmult=dmult*n_dref(ll);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per (d1,d2)
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z>0 && N_e>0
        V=V_final;
        for ttr=1:T-1 %so tt=T-ttr
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-ttr,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-ttr,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if transpathoptions.zpathtrivial==0
                pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr); % fastOLG value function uses (j,z',z); with semiz the j=N_j zero row is already appended by the TPath setup
                z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
            end
            if transpathoptions.epathtrivial==0
                pi_e_J=transpathoptions.pi_e_J_T(:,1,:,T-ttr);
                e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,:,T-ttr);
            end
            if transpathoptions.semizpathtrivial==0
                semiz_gridvals_J=transpathoptions.semiz_gridvals_J_T(:,:,:,T-ttr); % fastOLG: (N_j,N_semiz,l_semiz)
                pi_semiz_J=transpathoptions.pi_semiz_J_T(:,:,:,:,T-ttr); % fastOLG: (j,semiz',semiz,d2), the j=N_j zero row already appended by the TPath setup
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_SemiExo_e(V,n_d1,n_d2,n_a,n_z,n_semiz,n_e,N_j,d1_gridvals,d2_gridvals, a_grid, z_gridvals_J, semiz_gridvals_J, e_gridvals_J, pi_z_J, pi_semiz_J, pi_e_J, ReturnFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.

            PolicyIndexesPath(:,:,:,:,:,T-ttr)=Policy; % fastOLG: so a-by-j-by-bothz-by-e
            if transpathoptions.useCustomModelStats==1
                VPath(:,T-ttr)=reshape(permute(reshape(V,[N_a,N_j,N_bothz*max(N_e,1)]),[1,3,2]),[],1); % from fastOLG (a,j,bothz,e) to (a,bothz,e,j)
            end

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each (d1,d2)'s argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY (d1,d2); the chosen-(d1,d2) rate is accumulated for the report. Policy is UnKron'd,
                % so the chosen (d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
                if N_dref>1
                    dstar=ones(1,N_rest,'gpuArray');
                    dmult=1;
                    for ll=1:length(n_dref)
                        dstar=dstar+dmult*(reshape(Policy(ll,:),1,N_rest)-1);
                        dmult=dmult*n_dref(ll);
                    end
                    linstar=dstar+N_dref*(0:1:N_rest-1);
                    lsdiag.nedgedstar=lsdiag.nedgedstar+gather(sum(hitedge(linstar),'all'));
                    lsdiag.ntotaldstar=lsdiag.ntotaldstar+N_rest;
                end
                % movemax is BOUNDED BY THE WINDOW: reported, never used to set nlocalsearch
                lsdiag.movemax=max(lsdiag.movemax,gather(max(abs(aprimeRefNew-refslot),[],'all')));
                aprimeReferencePath(:,:,T-ttr)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse argmax per (d1,d2)
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    end
end

end
