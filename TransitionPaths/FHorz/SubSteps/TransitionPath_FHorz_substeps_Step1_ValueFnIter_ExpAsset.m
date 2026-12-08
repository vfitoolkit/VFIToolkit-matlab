function [VPath,PolicyIndexesPath,aprimeReferencePath,lsdiag]=TransitionPath_FHorz_substeps_Step1_ValueFnIter_ExpAsset(T,PolicyIndexesPath,aprimeReferencePath,V_final,Parameters,PricePathOld,ParamPath,PricePathSizeVec,ParamPathSizeVec,PricePathNames,ParamPathNames,n_d1,n_d2,n_a1,n_a2,n_z,n_e,N_j,N_z,N_e,d_gridvals, d2_gridvals, a1_gridvals, a2_grid, z_gridvals_J,e_gridvals_J,pi_z_J,pi_e_J,ReturnFn,aprimeFn,DiscountFactorParamNames,ReturnFnParamNames,aprimeFnParamNames,transpathoptions,vfoptions)
% VPath is empty, but I am setting it up so that it can be included as an option later on.
VPath=[];


%% Local search: the reference policy, carried across GE iterations
% As in TransitionPath_FHorz_substeps_Step1_ValueFnIter, with the window over a1prime only and the reference
% CONDITIONAL ON d=(d1,d2), as the experience asset divide-and-conquer conditions on (d,a2,z) (a2prime is set by
% aprimeFn, it is not a choice): for each (j,t), the a1prime index at the centre of each window, per d,
% N_dref=N_d1*N_d2 (N_d2 with no d1). Stored FLATTENED, [N_dref,N_rest,T-1] uint16, in the raws' own Policy order
% after the leading N_dref (slowOLG (a,z,e,j), fastOLG (a,j,z,e), z and e present or not), N_a=N_a1*N_a2: one
% storage shape and one edge test then serve every layout. CAST TO DOUBLE on the one read: uint16 arithmetic saturates.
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
N_a1=prod(n_a1);
N_a=N_a1*prod(n_a2);
N_d1=prod(n_d1);
N_d2=prod(n_d2);
N_dref=max(N_d1,1)*N_d2;
if N_d1==0
    n_dref=n_d2; % the decision variables the reference is conditional on, in the order of Policy's leading channels
else
    n_dref=[n_d1,n_d2];
end
N_rest=N_a*max(N_z,1)*max(N_e,1)*N_j;
if isempty(aprimeReferencePath) && (vfoptions.localsearch==1 || vfoptions.localsearchseed==1)
    aprimeReferencePath=zeros(N_dref,N_rest,T-1,'uint16','gpuArray'); % allocated only when a sweep will fill it
end
if vfoptions.localsearch==1
    lsdiag.movemax=0; lsdiag.nedge=0; lsdiag.ntotal=0; lsdiag.nedgedstar=0; lsdiag.ntotaldstar=0;
end

if transpathoptions.fullsweepslowOLG==1 && vfoptions.localsearch==0
    %% transpathoptions.fastOLG=2, and this is a FULL sweep (the first of a solve, a seed or a verification sweep)
    % As in TransitionPath_FHorz_substeps_Step1_ValueFnIter: everything outside this sweep is in the fastOLG
    % layout, so V_final, PolicyIndexesPath and aprimeReferencePath all are. This sweep is run age by age, by the
    % slowOLG experience asset dispatchers, on the slowOLG shock arrays set up for it in transpathoptions.fullsweep:
    % V_final is put in the slowOLG layout once, and each period's Policy and seed reference are put back in the
    % fastOLG layout before they are stored. divideandconquer and lowmemory are honoured here, as on any full sweep.
    if transpathoptions.verbose>=1
        fprintf('Transition path: a full sweep, solved age by age (transpathoptions.fastOLG=2) \n')
    end
    if N_z>0
        z_gridvals_J=transpathoptions.fullsweep.z_gridvals_J;
        pi_z_J=transpathoptions.fullsweep.pi_z_J;
    end
    if N_e>0
        e_gridvals_J=transpathoptions.fullsweep.e_gridvals_J;
        pi_e_J=transpathoptions.fullsweep.pi_e_J;
    end
    N_zz=max(N_z,1);
    N_ee=max(N_e,1);
    % from fastOLG (a,j)-by-z(-by-e) to slowOLG (a,z,e,j), without the z and e dims when they are absent
    V=permute(reshape(V_final,[N_a,N_j,N_zz,N_ee]),[1,3,4,2]);
    if N_z==0 && N_e==0
        V=reshape(V,[N_a,N_j]);
    elseif N_z>0 && N_e==0
        V=reshape(V,[N_a,N_z,N_j]);
    elseif N_z==0 && N_e>0
        V=reshape(V,[N_a,N_e,N_j]);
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
        if N_z==0 && N_e==0
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset_noz(V,n_d1,n_d2,n_a1,n_a2,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, [], vfoptions);
        elseif N_z>0 && N_e==0
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset(V,n_d1,n_d2,n_a1,n_a2,n_z,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, pi_z_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, [], vfoptions);
        elseif N_z==0 && N_e>0
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset_noz_e(V,n_d1,n_d2,n_a1,n_a2,n_e,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, e_gridvals_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, [], vfoptions);
        else
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset_e(V,n_d1,n_d2,n_a1,n_a2,n_z,n_e,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, [], vfoptions);
        end
        % from slowOLG (a,z,e,j) to the fastOLG (a,j,z,e), each without the absent z and e dims
        l_P=size(Policy,1);
        PolicyF=permute(reshape(Policy,[l_P,N_a,N_zz,N_ee,N_j]),[1,2,5,3,4]);
        if N_z==0 && N_e==0
            PolicyIndexesPath(:,:,:,T-ttr)=reshape(PolicyF,[l_P,N_a,N_j]);
        elseif N_z>0 && N_e==0
            PolicyIndexesPath(:,:,:,:,T-ttr)=reshape(PolicyF,[l_P,N_a,N_j,N_z]);
        elseif N_z==0 && N_e>0
            PolicyIndexesPath(:,:,:,:,T-ttr)=reshape(PolicyF,[l_P,N_a,N_j,N_e]);
        else
            PolicyIndexesPath(:,:,:,:,:,T-ttr)=PolicyF;
        end
        if vfoptions.localsearchseed==1
            aprimeReferencePath(:,:,T-ttr)=reshape(permute(reshape(aprimeRefNew,[N_dref,N_a,N_zz,N_ee,N_j]),[1,2,5,3,4]),[N_dref,N_rest]);
        end
    end
elseif transpathoptions.fastOLG==0
    if N_z==0 && N_e==0
        % First, go from T-1 to 1 calculating the Value function and Optimal policy function at each step.
        % Since we won't need to keep the value functions for anything later we just store the current one in V
        V=V_final;
        for tt=1:T-1 %so t=T-i
            for kk=1:length(PricePathNames)
                Parameters.(PricePathNames{kk})=PricePathOld(T-tt,PricePathSizeVec(1,kk):PricePathSizeVec(2,kk));
            end
            for kk=1:length(ParamPathNames)
                Parameters.(ParamPathNames{kk})=ParamPath(T-tt,ParamPathSizeVec(1,kk):ParamPathSizeVec(2,kk));
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-tt)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset_noz(V,n_d1,n_d2,n_a1,n_a2,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy is kept in the form where it is just a single-value in (d,a')

            PolicyIndexesPath(:,:,:,T-tt)=Policy;

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each d's a1prime argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count. The window
                % is over a1 only, so the grid is the a1 grid.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a1-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a1);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d; the chosen-d rate is accumulated for the report. Policy is UnKron'd, so the chosen
                % d=(d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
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
                aprimeReferencePath(:,:,T-tt)=aprimeRefNew;
            elseif vfoptions.localsearchseed==1
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse a1prime argmax per d
                aprimeReferencePath(:,:,T-tt)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z>0 && N_e==0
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

            if transpathoptions.zpathtrivial==0
                z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr);
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset(V,n_d1,n_d2,n_a1,n_a2,n_z,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, pi_z_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy is kept in the form where it is just a single-value in (d,a')

            PolicyIndexesPath(:,:,:,:,T-ttr)=Policy;

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each d's a1prime argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count. The window
                % is over a1 only, so the grid is the a1 grid.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a1-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a1);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d; the chosen-d rate is accumulated for the report. Policy is UnKron'd, so the chosen
                % d=(d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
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
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse a1prime argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z==0 && N_e>0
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

            if transpathoptions.epathtrivial==0 % with e but no z, only epathtrivial is set when e varies over the path
                e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr);
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset_noz_e(V,n_d1,n_d2,n_a1,n_a2,n_e,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, e_gridvals_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy is kept in the form where it is just a single-value in (d,a')

            PolicyIndexesPath(:,:,:,:,T-ttr)=Policy;

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each d's a1prime argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count. The window
                % is over a1 only, so the grid is the a1 grid.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a1-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a1);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d; the chosen-d rate is accumulated for the report. Policy is UnKron'd, so the chosen
                % d=(d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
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
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse a1prime argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z>0 && N_e>0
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
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_ExpAsset_e(V,n_d1,n_d2,n_a1,n_a2,n_z,n_e,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy is kept in the form where it is just a single-value in (d,a')

            PolicyIndexesPath(:,:,:,:,:,T-ttr)=Policy;

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each d's a1prime argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count. The window
                % is over a1 only, so the grid is the a1 grid.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a1-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a1);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d; the chosen-d rate is accumulated for the report. Policy is UnKron'd, so the chosen
                % d=(d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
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
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse a1prime argmax per d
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

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAsset_noz(V,n_d1,n_d2,n_a1,n_a2,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy is kept in the form where it is just a single-value in (d,a')

            PolicyIndexesPath(:,:,:,T-ttr)=Policy;

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each d's a1prime argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count. The window
                % is over a1 only, so the grid is the a1 grid.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a1-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a1);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d; the chosen-d rate is accumulated for the report. Policy is UnKron'd, so the chosen
                % d=(d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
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
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse a1prime argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z>0 && N_e==0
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

            if transpathoptions.zpathtrivial==0
                z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
                pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr); % fastOLG value function uses (j,z',z)
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAsset(V,n_d1,n_d2,n_a1,n_a2,n_z,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, pi_z_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy in fastOLG is [N_a,N_j,N_z] and contains the joint-index for (d,aprime)

            PolicyIndexesPath(:,:,:,:,T-ttr)=Policy; % fastOLG: so a-by-j-by-z

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each d's a1prime argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count. The window
                % is over a1 only, so the grid is the a1 grid.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a1-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a1);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d; the chosen-d rate is accumulated for the report. Policy is UnKron'd, so the chosen
                % d=(d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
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
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse a1prime argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z==0 && N_e>0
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

            if transpathoptions.epathtrivial==0 % with e but no z, only epathtrivial is set when e varies over the path
                e_gridvals_J=transpathoptions.e_gridvals_J_T(:,:,:,T-ttr);
                pi_e_J=transpathoptions.pi_e_J_T(:,:,T-ttr); % fastOLG value function uses (j,z',z)
            end

            if vfoptions.localsearch==1
                refslot=double(aprimeReferencePath(:,:,T-ttr)); % CAST, see top: uint16 arithmetic saturates
            else
                refslot=[];
            end
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAsset_noz_e(V,n_d1,n_d2,n_a1,n_a2,n_e,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, e_gridvals_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy in fastOLG is [N_a,N_j,N_e] and contains the joint-index for (d,aprime)

            PolicyIndexesPath(:,:,:,:,T-ttr)=Policy; % fastOLG: so a-by-j-by-z

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each d's a1prime argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count. The window
                % is over a1 only, so the grid is the a1 grid.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a1-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a1);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d; the chosen-d rate is accumulated for the report. Policy is UnKron'd, so the chosen
                % d=(d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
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
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse a1prime argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    elseif N_z>0 && N_e>0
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

            if transpathoptions.zpathtrivial==0
                pi_z_J=transpathoptions.pi_z_J_T(:,:,:,T-ttr); % fastOLG value function uses (j,z',z)
                z_gridvals_J=transpathoptions.z_gridvals_J_T(:,:,:,T-ttr);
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
            [V, Policy, aprimeRefNew]=ValueFnIter_FHorz_TPath_SingleStep_fastOLG_ExpAsset_e(V,n_d1,n_d2,n_a1,n_a2,n_z,n_e,N_j,d_gridvals,d2_gridvals,a1_gridvals,a2_grid, z_gridvals_J, e_gridvals_J, pi_z_J, pi_e_J, ReturnFn, aprimeFn, Parameters, DiscountFactorParamNames, ReturnFnParamNames, aprimeFnParamNames, refslot, vfoptions);
            % The V input is next period value fn, the V output is this period.
            % Policy in fastOLG is [N_a,N_j,N_z,N_e] and contains the joint-index for (d,aprime)

            PolicyIndexesPath(:,:,:,:,:,T-ttr)=Policy; % fastOLG: so a-by-j-by-z-by-e

            if vfoptions.localsearch==1
                % THE EDGE TEST, as in TransitionPath_FHorz_substeps_Step1_ValueFnIter: the window recomputed from the
                % reference this sweep was handed, tested on aprimeRefNew (each d's a1prime argmax within its own window),
                % never on Policy; an answer at the GRID's own edge is a corner solution and does not count. The window
                % is over a1 only, so the grid is the a1 grid.
                aprimeRefNew=reshape(aprimeRefNew,[N_dref,N_rest]);
                nls=vfoptions.nlocalsearch;
                loweredge=min(max(refslot-nls,1),N_a1-2*nls);
                hitbottom=(aprimeRefNew==loweredge) & (loweredge>1);
                hittop=(aprimeRefNew==loweredge+2*nls) & (loweredge+2*nls<N_a1);
                hitedge=(hitbottom | hittop);
                lsdiag.nedge=lsdiag.nedge+gather(sum(hitedge,'all'));
                lsdiag.ntotal=lsdiag.ntotal+numel(refslot);
                % Counted over EVERY d; the chosen-d rate is accumulated for the report. Policy is UnKron'd, so the chosen
                % d=(d1,d2) is spread over the first length(n_dref) channels and is re-folded here.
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
                % A SEED SWEEP: unrestricted, but the dispatcher returned the coarse a1prime argmax per d
                aprimeReferencePath(:,:,T-ttr)=reshape(aprimeRefNew,[N_dref,N_rest]);
            end
        end
    end
end
