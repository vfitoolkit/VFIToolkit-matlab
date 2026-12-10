function AgeConditionalStats=LifeCycleProfiles_FHorz_PType2L(StationaryDist,Policy,FnsToEvaluate,Parameters,n_d,n_a,n_z,N_j,Names_i,N_i,d_grid,a_grid,z_grid,simoptions)
% Life-cycle profiles with two layers of permanent types (FHorz).
%
% Top layer is named (Names_i, cell array), and anything that depends on it is a structure keyed by Names_i.
% Bottom layer is N_i (a number, or a cell of names; may be a structure keyed by Names_i when the number of
% bottom types differs by top type), and anything that depends on it is given as for the one-layer PType
% commands (a structure keyed by the bottom names, or a vector/trailing dimension of length N_i).
%
% Expects StationaryDist as produced by StationaryDist_FHorz_PType2L:
%   StationaryDist.(topname).(bottomname)  agent distribution of that (top,bottom) type (mass one)
%   StationaryDist.(topname).ptweights     weights of the bottom types within that top type
%   StationaryDist.topptweights            weights of the top types
%
% Output (FnsToEvaluate must be a structure), every statistic for each age group at three levels:
%   AgeConditionalStats.(fn).<stat>                         the whole population (all types pooled)  [simoptions.grouptopptypesforstats=1, default]
%   AgeConditionalStats.(fn).(topname).<stat>               conditional on the top type              [simoptions.groupptypesforstats=1, default]
%   AgeConditionalStats.(fn).(topname).(bottomname).<stat>  conditional on the (top,bottom) type
% with <stat> each of the fields of StatsFromWeightedGrid, as selected by simoptions.whichstats, each a row (a matrix for
% LorenzCurve, QuantileCutoffs and QuantileMeans) over the age groups simoptions.agegroupings (default: every period).
% The pooled levels are computed, age group by age group, from the stacked values and masses of their types, each
% (top,bottom) type weighted by topptweights*ptweights times its mass in the age group (the types can have different age
% weights and different N_j), as the one-layer PType commands do across their types. The pooled Mean and StdDeviation are
% then recomputed directly from the per-type ones (within plus between), also as the one-layer PType commands do.
%
% With simoptions.conditionalrestrictions, the same three levels for each restriction:
%   AgeConditionalStats.(restrname).(fn).<stat>, .(restrname).(fn).(topname).<stat>, .(restrname).(fn).(topname).(bottomname).<stat>
%   AgeConditionalStats.(restrname).RestrictedSampleMass.(topname).(bottomname)  mass at each age in the restriction, as a share of the (top,bottom) type
%   AgeConditionalStats.(restrname).RestrictedSampleMass.(topname).ByAge         mass at each age in the restriction, as a share of the top type
%   AgeConditionalStats.(restrname).RestrictedSampleMass.(topname).ByPType       share of each bottom type in the restriction
%   AgeConditionalStats.(restrname).RestrictedSampleMass.(topname).Total         share of the top type in the restriction
%   AgeConditionalStats.(restrname).RestrictedSampleMass.ByAge                   mass at each age in the restriction, as a share of the population
%   AgeConditionalStats.(restrname).RestrictedSampleMass.Total                   share of the population in the restriction
%
% Not implemented for two layers (refused): simoptions.groupusingtdigest=1, simoptions.whichcombos, simoptions.whichstats other
% than a 1x7 vector, simoptions.agegroupings that differ by type, simoptions.agejshifter, simoptions.logwhichcombos, and
% simoptions.ntimeperiods other than 1.

if ~iscell(Names_i)
    error('Names_i must be a cell array of top-level PType names for the two-level PType command.')
end
N_topi=length(Names_i);

if ~isstruct(FnsToEvaluate)
    error('You can only use PType2L when FnsToEvaluate is a structure')
end
FnsToEvalNames=fieldnames(FnsToEvaluate);
numFnsToEvaluate=length(FnsToEvalNames);

if ~exist('simoptions','var')
    simoptions=struct();
end
if ~isfield(simoptions,'grouptopptypesforstats')
    simoptions.grouptopptypesforstats=1; % the whole-population stats
end
if ~isfield(simoptions,'groupptypesforstats')
    simoptions.groupptypesforstats=1; % the stats conditional on the top type
end
if ~isfield(simoptions,'ptypestorecpu')
    simoptions.ptypestorecpu=0; % GPU memory is limited, so switch solutions to the cpu (off by default)
end
if ~isfield(simoptions,'groupusingtdigest')
    simoptions.groupusingtdigest=0;
end
if ~isfield(simoptions,'verbose')
    simoptions.verbose=0;
end
if ~isfield(simoptions,'verboseparams')
    simoptions.verboseparams=0;
end
if ~isfield(simoptions,'warnzerorestrictedmass')
    simoptions.warnzerorestrictedmass=2; % =2 (default) warns when a conditional restriction has zero mass; =1 only warns at the population level; =0 silences both
end
if ~isfield(simoptions,'nquantiles')
    simoptions.nquantiles=20; % by default gives ventiles
end
if ~isfield(simoptions,'npoints')
    simoptions.npoints=100; % number of points for lorenz curve (note this lorenz curve is also used to calculate the gini coefficient
elseif simoptions.npoints==0
    error('simoptions.npoints must be a positive (non-zero) integer')
end
if ~isfield(simoptions,'tolerance')
    simoptions.tolerance=10^(-12); % Numerical tolerance used when calculating min and max values.
end
if ~isfield(simoptions,'whichstats')
    simoptions.whichstats=[1,1,1,2,1,2,1]; % See StatsFromWeightedGrid(), zeros skip some stats and can be used to reduce runtimes
end
if ~isfield(simoptions,'gridinterplayer')
    simoptions.gridinterplayer=0;
end
% When calling as a subcommand, the following is used internally
if ~isfield(simoptions,'alreadygridvals')
    simoptions.alreadygridvals=0;
end
if ~isfield(simoptions,'alreadygridvals_semiexo')
    simoptions.alreadygridvals_semiexo=0;
end

%% Options that are not implemented with two layers of permanent types
if simoptions.groupusingtdigest==1
    error('LifeCycleProfiles_FHorz_PType2L: simoptions.groupusingtdigest=1 is not implemented with two layers of permanent types (PType2L)')
end
if isfield(simoptions,'whichcombos')
    error('LifeCycleProfiles_FHorz_PType2L: simoptions.whichcombos is not implemented with two layers of permanent types (PType2L)')
end
if ~isnumeric(simoptions.whichstats) || numel(simoptions.whichstats)~=7
    error('LifeCycleProfiles_FHorz_PType2L: simoptions.whichstats must be a 1x7 vector with two layers of permanent types (PType2L) (per-combination whichstats are not implemented)')
end
if isfield(simoptions,'agegroupings') && isstruct(simoptions.agegroupings)
    error('LifeCycleProfiles_FHorz_PType2L: simoptions.agegroupings must be the same for every permanent type with two layers of permanent types (PType2L) (a vector, not a structure)')
end
if isfield(simoptions,'agejshifter') && (isstruct(simoptions.agejshifter) || any(simoptions.agejshifter(:)~=0))
    error('LifeCycleProfiles_FHorz_PType2L: simoptions.agejshifter is not implemented with two layers of permanent types (PType2L)')
end
if isfield(simoptions,'logwhichcombos') && (isstruct(simoptions.logwhichcombos) || any(simoptions.logwhichcombos(:)~=0))
    error('LifeCycleProfiles_FHorz_PType2L: simoptions.logwhichcombos is not implemented with two layers of permanent types (PType2L)')
end
if isfield(simoptions,'ntimeperiods') && (isstruct(simoptions.ntimeperiods) || ~isequal(simoptions.ntimeperiods,1))
    error('LifeCycleProfiles_FHorz_PType2L: simoptions.ntimeperiods (multi-period sums/averages) is not implemented with two layers of permanent types (PType2L)')
end
ws=reshape(gather(simoptions.whichstats),[1,7]); % whichstats of every stat at every level
wsType=ws; % whichstats of the per-type stats: the pooled StdDeviation is rebuilt from every type's Mean and StdDeviation, so it needs the type Means too
wsType(1)=max(ws(1),ws(3));

%% Conditional restrictions
useCondlRest=0;
if isfield(simoptions,'conditionalrestrictions')
    useCondlRest=1;
    CondlRestnFnNames=fieldnames(simoptions.conditionalrestrictions);
    nRestr=length(CondlRestnFnNames);
else
    nRestr=0;
end

topptweights=StationaryDist.topptweights(:);

%% Pass 0: per-type setup, for every (top,bottom) type, done once and kept for the loop over FnsToEvaluate
% Types are ordered top-major: all the bottom types of the first top type, then all those of the second, and so on.
PT=struct(); % PT(kk) is the setup of type kk
N_bottomi=zeros(N_topi,1); % number of bottom types of each top type
Names_bottom=cell(N_topi,1); % names of the bottom types of each top type
typeTop=zeros(0,1); % top type of type kk
typeWeight=zeros(0,1); % population weight of type kk: topptweights*ptweights
typeWeightInTop=zeros(0,1); % weight of type kk within its top type: ptweights
FnsAndPTypeIndicator=zeros(numFnsToEvaluate,0); % which FnsToEvaluate apply to type kk
RestrictedMassByAge=cell(0,nRestr); % mass at each age in each restriction, as a share of type kk (1-by-N_j of the type)
RestrictionMask=cell(0,nRestr); % the restrictions, as logical masks over the (a,z) x j grid of type kk
N_j_max=0; % largest N_j of all the types
kk=0;
for ii_top=1:N_topi
    topstr=Names_i{ii_top};

    % Everything which might depend on the top type (struct keyed by Names_i)
    simoptions_top=PType_Options_2L(simoptions,topstr);
    if simoptions_top.verbose==1
        fprintf('Top-level permanent type: %i of %i (%s)\n',ii_top,N_topi,topstr)
    end
    [n_d_top,n_a_top,d_grid_top,a_grid_top]=PType_setup_da(topstr,n_d,n_a,d_grid,a_grid);
    if isstruct(N_j)
        N_j_top=N_j.(topstr);
    else
        N_j_top=N_j;
    end
    if isstruct(N_i)
        N_i_top=N_i.(topstr);
    else
        N_i_top=N_i;
    end
    [n_z_top,z_grid_top,~,simoptions_top]=PType_setup_ExogShocks(ii_top,topstr,N_topi,n_z,z_grid,[],simoptions_top,1);
    Parameters_top=PType_setup_Parameters(ii_top,topstr,N_topi,Parameters,1);
    % FnsToEvaluate: a function given as a structure with a field for this top type is that field (which can itself be a structure keyed by the bottom names)
    FnsToEvaluate_top=struct();
    for ff=1:numFnsToEvaluate
        if isstruct(FnsToEvaluate.(FnsToEvalNames{ff})) && isfield(FnsToEvaluate.(FnsToEvalNames{ff}),topstr)
            FnsToEvaluate_top.(FnsToEvalNames{ff})=FnsToEvaluate.(FnsToEvalNames{ff}).(topstr);
        else
            FnsToEvaluate_top.(FnsToEvalNames{ff})=FnsToEvaluate.(FnsToEvalNames{ff});
        end
    end

    % The bottom types of this top type
    if iscell(N_i_top)
        Names_bottom{ii_top}=N_i_top;
        N_bottomi(ii_top)=length(N_i_top);
    else
        N_bottomi(ii_top)=N_i_top;
        Names_bottom{ii_top}=cell(1,N_i_top);
        for ii=1:N_i_top
            if ii<10
                Names_bottom{ii_top}{ii}=['ptype00',num2str(ii)];
            elseif ii<100
                Names_bottom{ii_top}{ii}=['ptype0',num2str(ii)];
            elseif ii<1000
                Names_bottom{ii_top}{ii}=['ptype',num2str(ii)];
            end
        end
    end
    ptweights_top=StationaryDist.(topstr).ptweights(:);

    for ii=1:N_bottomi(ii_top)
        iistr=Names_bottom{ii_top}{ii};
        kk=kk+1;
        typeTop(kk,1)=ii_top;
        typeWeight(kk,1)=topptweights(ii_top)*ptweights_top(ii);
        typeWeightInTop(kk,1)=ptweights_top(ii);

        % Everything which might depend on the bottom type (struct keyed by the bottom names, or vector/trailing dimension of length N_i)
        simoptions_temp=PType_Options(simoptions_top,iistr);
        if simoptions_temp.verbose==1
            fprintf('Permanent type: %i of %i (%s), within top-level permanent type %s\n',ii,N_bottomi(ii_top),iistr,topstr)
        end
        if simoptions.ptypestorecpu==1
            PolicyIndexes_temp=gpuArray(Policy.(topstr).(iistr));
        else
            PolicyIndexes_temp=Policy.(topstr).(iistr);
        end
        if isstruct(N_j_top)
            N_j_temp=N_j_top.(iistr);
        else
            N_j_temp=N_j_top;
        end
        N_j_max=max(N_j_max,N_j_temp);
        [n_d_temp,n_a_temp,d_grid_temp,a_grid_temp]=PType_setup_da(iistr,n_d_top,n_a_top,d_grid_top,a_grid_top);
        [n_z_temp,z_grid_temp,~,simoptions_temp]=PType_setup_ExogShocks(ii,iistr,N_bottomi(ii_top),n_z_top,z_grid_top,[],simoptions_temp,3);
        Parameters_temp=PType_setup_Parameters(ii,iistr,N_bottomi(ii_top),Parameters_top,3);

        if simoptions_temp.verboseparams==1
            fprintf('Parameter values for the current permanent type \n')
            Parameters_temp
        end

        if n_d_temp(1)==0
            l_d_temp=0;
        else
            l_d_temp=1;
        end
        l_a_temp=length(n_a_temp);
        N_a_temp=prod(n_a_temp);

        a_gridvals_temp=CreateGridvals(n_a_temp,a_grid_temp,1);
        % Turn (semiz,z,e) into z_gridvals_J_temp as FnsToEvalute do not distinguish them
        [n_z_temp,z_gridvals_J_temp,N_z_temp,l_z_temp,simoptions_temp]=CreateGridvals_FnsToEvaluate_FHorz(n_z_temp,z_grid_temp,N_j_temp,simoptions_temp,Parameters_temp);
        if N_z_temp==0
            N_z_temp=1; % Just makes things easier below
        end

        % Switch to PolicyVals
        PolicyValues_temp=PolicyInd2Val_FHorz(PolicyIndexes_temp,n_d_temp,n_a_temp,n_z_temp,N_j_temp,d_grid_temp,a_grid_temp,simoptions_temp,1);
        if l_z_temp==0
            PolicyValuesPermute_temp=permute(PolicyValues_temp,[2,3,1]); % (N_a,N_j,l_daprime)
        else
            PolicyValuesPermute_temp=permute(PolicyValues_temp,[2,3,4,1]); % (N_a,N_z,N_j,l_daprime)
        end
        l_daprime_temp=size(PolicyValues_temp,1);

        [FnsToEvaluate_temp,~,~,FnsAndPTypeIndicator_ii]=PType_FnsToEvaluate(FnsToEvaluate_top,Names_bottom{ii_top},ii,l_d_temp,l_a_temp,l_z_temp,0);
        FnsAndPTypeIndicator(:,kk)=FnsAndPTypeIndicator_ii;

        %% Conditional restrictions for this type, kept as logical masks (note: these use simoptions.conditionalrestrictions, the same for every type)
        if useCondlRest==1
            StationaryDist_ii=reshape(StationaryDist.(topstr).(iistr),[N_a_temp*N_z_temp,N_j_temp]); % mass one within the type (includes its age weights)
            if simoptions.ptypestorecpu==1
                StationaryDist_ii=gpuArray(StationaryDist_ii);
            end
            for rr=1:nRestr
                CondlRestnFn=simoptions.conditionalrestrictions.(CondlRestnFnNames{rr});
                temp2=getAnonymousFnInputNames(CondlRestnFn);
                if length(temp2)>(l_daprime_temp+l_a_temp+l_z_temp)
                    CondlRestnFnParamNames={temp2{l_daprime_temp+l_a_temp+l_z_temp+1:end}}; % the first inputs will always be (d,aprime,a,z)
                else
                    CondlRestnFnParamNames={};
                end
                if l_z_temp==0
                    CellOverAgeOfParamValues=CreateCellOverAgeFromParams(Parameters_temp,CondlRestnFnParamNames,N_j_temp,2); % j in 2nd dimension: (a,j,l_d+l_a)
                    RestrictionValues=logical(EvalFnOnAgentDist_Grid_J(CondlRestnFn,CellOverAgeOfParamValues,PolicyValuesPermute_temp,l_daprime_temp,n_a_temp,0,a_gridvals_temp,[]));
                else
                    CellOverAgeOfParamValues=CreateCellOverAgeFromParams(Parameters_temp,CondlRestnFnParamNames,N_j_temp,3); % j in 3rd dimension: (a,z,j,l_d+l_a)
                    RestrictionValues=logical(EvalFnOnAgentDist_Grid_J(CondlRestnFn,CellOverAgeOfParamValues,PolicyValuesPermute_temp,l_daprime_temp,n_a_temp,n_z_temp,a_gridvals_temp,z_gridvals_J_temp));
                end
                RestrictionValues=reshape(RestrictionValues,[N_a_temp*N_z_temp,N_j_temp]);

                RestrictedMassByAge{kk,rr}=gather(sum(StationaryDist_ii.*RestrictionValues,1)); % mass at each age that satisfies the restriction, as a share of the type (already includes the age weights)
                if simoptions.ptypestorecpu==1
                    RestrictionMask{kk,rr}=gather(RestrictionValues);
                else
                    RestrictionMask{kk,rr}=RestrictionValues;
                end
                AgeConditionalStats.(CondlRestnFnNames{rr}).RestrictedSampleMass.(topstr).(iistr)=RestrictedMassByAge{kk,rr};
                if all(RestrictedMassByAge{kk,rr}==0) && simoptions.warnzerorestrictedmass==2
                    warning(['One of the conditional restrictions evaluates to a zero mass (at all j) for permanent type ',topstr,'.',iistr])
                    fprintf(['Specifically, the restriction called ',CondlRestnFnNames{rr},' has a restricted sample that is of zero mass for this permanent type \n'])
                end
            end
        end

        % Keep the per-type setup for the loop over FnsToEvaluate
        PT(kk).topstr=topstr;
        PT(kk).iistr=iistr;
        PT(kk).Parameters_temp=Parameters_temp;
        PT(kk).n_a_temp=n_a_temp;
        PT(kk).n_z_temp=n_z_temp;
        PT(kk).N_j_temp=N_j_temp;
        PT(kk).l_a_temp=l_a_temp;
        PT(kk).l_z_temp=l_z_temp;
        PT(kk).N_a_temp=N_a_temp;
        PT(kk).N_z_temp=N_z_temp;
        PT(kk).a_gridvals_temp=a_gridvals_temp;
        PT(kk).z_gridvals_J_temp=z_gridvals_J_temp;
        PT(kk).l_daprime_temp=l_daprime_temp;
        PT(kk).FnsToEvaluate_temp=FnsToEvaluate_temp;
        if simoptions.ptypestorecpu==1
            PT(kk).PolicyValuesPermute_temp=gather(PolicyValuesPermute_temp);
        else
            PT(kk).PolicyValuesPermute_temp=PolicyValuesPermute_temp;
        end
    end % ii over bottom types
end % ii_top over top types
N_types=kk;
clear PolicyValues_temp PolicyValuesPermute_temp PolicyIndexes_temp RestrictionValues StationaryDist_ii

%% Age groupings, the same for every type (the default is every period, up to the largest N_j)
if ~isfield(simoptions,'agegroupings')
    simoptions.agegroupings=1:1:N_j_max;
end
agegroupings=gather(simoptions.agegroupings(:)');
ngroups=length(agegroupings);

%% Restricted sample masses of the top types and of the population
if useCondlRest==1
    for rr=1:nRestr
        ByAgeAll=zeros(1,N_j_max);
        for ii_top=1:N_topi
            topstr=Names_i{ii_top};
            ByAgeTop=zeros(1,N_j_max);
            ByPTypeTop=zeros(N_bottomi(ii_top),1);
            intop=find(typeTop==ii_top)';
            for kk=intop
                N_j_temp=PT(kk).N_j_temp;
                ByAgeTop(1:N_j_temp)=ByAgeTop(1:N_j_temp)+typeWeightInTop(kk)*RestrictedMassByAge{kk,rr};
                ByAgeAll(1:N_j_temp)=ByAgeAll(1:N_j_temp)+typeWeight(kk)*RestrictedMassByAge{kk,rr};
                ByPTypeTop(kk-intop(1)+1)=sum(RestrictedMassByAge{kk,rr});
            end
            AgeConditionalStats.(CondlRestnFnNames{rr}).RestrictedSampleMass.(topstr).ByAge=ByAgeTop; % mass at each age in the restriction, as a share of the top type
            AgeConditionalStats.(CondlRestnFnNames{rr}).RestrictedSampleMass.(topstr).ByPType=ByPTypeTop; % share of each bottom type in the restriction
            AgeConditionalStats.(CondlRestnFnNames{rr}).RestrictedSampleMass.(topstr).Total=sum(ByAgeTop); % share of the top type in the restriction
        end
        AgeConditionalStats.(CondlRestnFnNames{rr}).RestrictedSampleMass.ByAge=ByAgeAll; % mass at each age in the restriction, as a share of the population
        AgeConditionalStats.(CondlRestnFnNames{rr}).RestrictedSampleMass.Total=sum(ByAgeAll); % share of the population in the restriction
        if sum(ByAgeAll)==0 && simoptions.warnzerorestrictedmass>=1
            warning('One of the conditional restrictions evaluates to a zero mass (for every permanent type, at all j)')
            fprintf(['Specifically, the restriction called ',CondlRestnFnNames{rr},' has a restricted sample that is of zero mass \n'])
        end
    end
end

%% Main loop: for each FnsToEvaluate, evaluate it for every type; then for each age group, each (top,bottom) type: its stats,
%% appended to the pooled list of its top type and to that of the population
for ff=1:numFnsToEvaluate
    fnstr=FnsToEvalNames{ff};

    %% Pass 1: evaluate the function on the grid of every type (kept for all types, this function only), and preallocate its outputs as NaN
    ValuesOnGrid_ff=cell(N_types,1);
    for kk=1:N_types
        if FnsAndPTypeIndicator(ff,kk)==1 % this function is relevant to this type
            Parameters_temp=PT(kk).Parameters_temp;
            l_daprime_temp=PT(kk).l_daprime_temp;
            l_a_temp=PT(kk).l_a_temp;
            l_z_temp=PT(kk).l_z_temp;
            N_j_temp=PT(kk).N_j_temp;
            if simoptions.ptypestorecpu==1
                PolicyValuesPermute_temp=gpuArray(PT(kk).PolicyValuesPermute_temp);
            else
                PolicyValuesPermute_temp=PT(kk).PolicyValuesPermute_temp;
            end
            tempnames=getAnonymousFnInputNames(PT(kk).FnsToEvaluate_temp.(fnstr));
            if length(tempnames)>(l_daprime_temp+l_a_temp+l_z_temp)
                FnsToEvaluateParamNames={tempnames{l_daprime_temp+l_a_temp+l_z_temp+1:end}}; % the first inputs will always be (d,aprime,a,z)
            else
                FnsToEvaluateParamNames={};
            end
            if l_z_temp==0
                CellOverAgeOfParamValues=CreateCellOverAgeFromParams(Parameters_temp,FnsToEvaluateParamNames,N_j_temp,2);
            else
                CellOverAgeOfParamValues=CreateCellOverAgeFromParams(Parameters_temp,FnsToEvaluateParamNames,N_j_temp,3);
            end
            ValuesOnGrid_ffkk=EvalFnOnAgentDist_Grid_J(PT(kk).FnsToEvaluate_temp.(fnstr),CellOverAgeOfParamValues,PolicyValuesPermute_temp,l_daprime_temp,PT(kk).n_a_temp,PT(kk).n_z_temp,PT(kk).a_gridvals_temp,PT(kk).z_gridvals_J_temp);
            ValuesOnGrid_ffkk=reshape(ValuesOnGrid_ffkk,[PT(kk).N_a_temp*PT(kk).N_z_temp,N_j_temp]);
            if simoptions.ptypestorecpu==1
                ValuesOnGrid_ff{kk}=gather(ValuesOnGrid_ffkk);
            else
                ValuesOnGrid_ff{kk}=ValuesOnGrid_ffkk;
            end
        end
    end
    clear ValuesOnGrid_ffkk PolicyValuesPermute_temp

    % Preallocate the outputs as NaN: every relevant (top,bottom) type, then every top type with a relevant bottom type, then the population
    for pp=1:(1+nRestr)
        for lvl=1:3 % 1: (top,bottom) types, 2: top types, 3: population
            if lvl==1
                nslots=N_types;
            elseif lvl==2
                nslots=N_topi*(simoptions.groupptypesforstats==1);
            else
                nslots=1*(simoptions.grouptopptypesforstats==1);
            end
            for slot=1:nslots
                if lvl==1 && FnsAndPTypeIndicator(ff,slot)==0
                    continue
                end
                if lvl==2 && ~any(FnsAndPTypeIndicator(ff,typeTop==slot))
                    continue
                end
                if lvl==3 && ~any(FnsAndPTypeIndicator(ff,:))
                    continue
                end
                SS=struct();
                if ws(1)==1 || (lvl==1 && wsType(1)==1)
                    SS.Mean=nan(1,ngroups,'gpuArray');
                end
                if ws(2)==1
                    SS.Median=nan(1,ngroups,'gpuArray');
                    if ws(1)==1 || (lvl==1 && wsType(1)==1)
                        SS.RatioMeanToMedian=nan(1,ngroups,'gpuArray');
                    end
                end
                if ws(3)==1
                    SS.Variance=nan(1,ngroups,'gpuArray');
                    SS.StdDeviation=nan(1,ngroups,'gpuArray');
                end
                if ws(4)>=1
                    SS.Gini=nan(1,ngroups,'gpuArray');
                    if ws(4)<3
                        SS.LorenzCurve=nan(simoptions.npoints,ngroups,'gpuArray');
                    end
                end
                if ws(5)==1
                    SS.Minimum=nan(1,ngroups,'gpuArray');
                    SS.Maximum=nan(1,ngroups,'gpuArray');
                end
                if ws(6)>=1
                    SS.QuantileCutoffs=nan(simoptions.nquantiles+1,ngroups,'gpuArray'); % Includes the min and max values
                    SS.QuantileMeans=nan(simoptions.nquantiles,ngroups,'gpuArray');
                end
                if ws(7)==1
                    SS.MoreInequality.Top1share=nan(1,ngroups,'gpuArray');
                    SS.MoreInequality.Top5share=nan(1,ngroups,'gpuArray');
                    SS.MoreInequality.Top10share=nan(1,ngroups,'gpuArray');
                    SS.MoreInequality.Bottom50share=nan(1,ngroups,'gpuArray');
                    SS.MoreInequality.Percentile50th=nan(1,ngroups,'gpuArray');
                    SS.MoreInequality.Percentile90th=nan(1,ngroups,'gpuArray');
                    SS.MoreInequality.Percentile95th=nan(1,ngroups,'gpuArray');
                    SS.MoreInequality.Percentile99th=nan(1,ngroups,'gpuArray');
                end
                SSnames=fieldnames(SS);
                for aa=1:length(SSnames)
                    if pp==1
                        if lvl==1
                            AgeConditionalStats.(fnstr).(PT(slot).topstr).(PT(slot).iistr).(SSnames{aa})=SS.(SSnames{aa});
                        elseif lvl==2
                            AgeConditionalStats.(fnstr).(Names_i{slot}).(SSnames{aa})=SS.(SSnames{aa});
                        else
                            AgeConditionalStats.(fnstr).(SSnames{aa})=SS.(SSnames{aa});
                        end
                    else
                        if lvl==1
                            AgeConditionalStats.(CondlRestnFnNames{pp-1}).(fnstr).(PT(slot).topstr).(PT(slot).iistr).(SSnames{aa})=SS.(SSnames{aa});
                        elseif lvl==2
                            AgeConditionalStats.(CondlRestnFnNames{pp-1}).(fnstr).(Names_i{slot}).(SSnames{aa})=SS.(SSnames{aa});
                        else
                            AgeConditionalStats.(CondlRestnFnNames{pp-1}).(fnstr).(SSnames{aa})=SS.(SSnames{aa});
                        end
                    end
                end
            end
        end
    end

    %% Pass 2: age groups; within each, the top types, and within each top type its bottom types
    for jj=1:ngroups
        MeanVec=zeros(N_types,1); % the per-type Means and StdDeviations in this age group, for the direct calculation of the pooled ones
        StdDevVec=zeros(N_types,1);
        GroupMassVec=zeros(N_types,1); % mass of each type in this age group (as a share of the type; the types can have different age weights and N_j)

        % The pooled list of the population
        PoolValuesAll=[];
        PoolWeightsAll=[];
        PoolRestrWeightsAll=cell(nRestr,1);

        for ii_top=1:N_topi
            topstr=Names_i{ii_top};
            % The pooled list of this top type
            PoolValuesTop=[];
            PoolWeightsTop=[];
            PoolRestrWeightsTop=cell(nRestr,1);

            for kk=find(typeTop==ii_top)'
                N_j_temp=PT(kk).N_j_temp;
                j1=agegroupings(jj);
                if jj<ngroups
                    jend=min(agegroupings(jj+1)-1,N_j_temp);
                else
                    jend=N_j_temp;
                end
                if FnsAndPTypeIndicator(ff,kk)==1 && j1<=N_j_temp % this function is relevant to this type, and the type has this age group
                    iistr=PT(kk).iistr;
                    N_a_temp=PT(kk).N_a_temp;
                    N_z_temp=PT(kk).N_z_temp;

                    StationaryDist_ii=reshape(StationaryDist.(topstr).(iistr),[N_a_temp*N_z_temp,N_j_temp]); % mass one within the type (includes its age weights)
                    if simoptions.ptypestorecpu==1
                        StationaryDist_ii=gpuArray(StationaryDist_ii);
                    end
                    StationaryDistVec_jj=reshape(StationaryDist_ii(:,j1:jend),[N_a_temp*N_z_temp*(jend-j1+1),1]);
                    if simoptions.ptypestorecpu==1
                        Values_jj=gpuArray(reshape(ValuesOnGrid_ff{kk}(:,j1:jend),[N_a_temp*N_z_temp*(jend-j1+1),1]));
                    else
                        Values_jj=reshape(ValuesOnGrid_ff{kk}(:,j1:jend),[N_a_temp*N_z_temp*(jend-j1+1),1]);
                    end

                    % Eliminate all the zero-weighted points
                    temp=logical(StationaryDistVec_jj==0);
                    StationaryDistVec_jj=StationaryDistVec_jj(~temp);
                    Values_jj=Values_jj(~temp);

                    [SortedValues_jj,~,sortindex]=unique(Values_jj);
                    SortedWeights_jj=accumarray(sortindex,StationaryDistVec_jj,[],@sum);

                    groupmass_jj=gather(sum(SortedWeights_jj(:))); % mass of this type in this age group
                    GroupMassVec(kk)=groupmass_jj;
                    SortedWeights_jj=SortedWeights_jj/groupmass_jj; % normalize conditional on the age group (is later reweighted by the type weight times groupmass_jj for the pooled stats)

                    %% The stats of this (top,bottom) type in this age group
                    tempStats=StatsFromWeightedGrid(SortedValues_jj,SortedWeights_jj,simoptions.npoints,simoptions.nquantiles,simoptions.tolerance,1,wsType); % 1 is presorted
                    if wsType(1)==1
                        AgeConditionalStats.(fnstr).(topstr).(iistr).Mean(jj)=tempStats.Mean;
                        MeanVec(kk)=gather(tempStats.Mean);
                    end
                    if wsType(2)==1
                        AgeConditionalStats.(fnstr).(topstr).(iistr).Median(jj)=tempStats.Median;
                        if wsType(1)==1
                            AgeConditionalStats.(fnstr).(topstr).(iistr).RatioMeanToMedian(jj)=tempStats.RatioMeanToMedian;
                        end
                    end
                    if wsType(3)==1
                        AgeConditionalStats.(fnstr).(topstr).(iistr).Variance(jj)=tempStats.Variance;
                        AgeConditionalStats.(fnstr).(topstr).(iistr).StdDeviation(jj)=tempStats.StdDeviation;
                        StdDevVec(kk)=gather(tempStats.StdDeviation);
                    end
                    if wsType(4)>=1
                        AgeConditionalStats.(fnstr).(topstr).(iistr).Gini(jj)=tempStats.Gini;
                        if wsType(4)<3
                            AgeConditionalStats.(fnstr).(topstr).(iistr).LorenzCurve(:,jj)=tempStats.LorenzCurve;
                        end
                    end
                    if wsType(5)==1
                        AgeConditionalStats.(fnstr).(topstr).(iistr).Minimum(jj)=tempStats.Minimum;
                        AgeConditionalStats.(fnstr).(topstr).(iistr).Maximum(jj)=tempStats.Maximum;
                    end
                    if wsType(6)>=1
                        AgeConditionalStats.(fnstr).(topstr).(iistr).QuantileCutoffs(:,jj)=tempStats.QuantileCutoffs;
                        AgeConditionalStats.(fnstr).(topstr).(iistr).QuantileMeans(:,jj)=tempStats.QuantileMeans;
                    end
                    if wsType(7)==1
                        AgeConditionalStats.(fnstr).(topstr).(iistr).MoreInequality.Top1share(jj)=tempStats.MoreInequality.Top1share;
                        AgeConditionalStats.(fnstr).(topstr).(iistr).MoreInequality.Top5share(jj)=tempStats.MoreInequality.Top5share;
                        AgeConditionalStats.(fnstr).(topstr).(iistr).MoreInequality.Top10share(jj)=tempStats.MoreInequality.Top10share;
                        AgeConditionalStats.(fnstr).(topstr).(iistr).MoreInequality.Bottom50share(jj)=tempStats.MoreInequality.Bottom50share;
                        AgeConditionalStats.(fnstr).(topstr).(iistr).MoreInequality.Percentile50th(jj)=tempStats.MoreInequality.Percentile50th;
                        AgeConditionalStats.(fnstr).(topstr).(iistr).MoreInequality.Percentile90th(jj)=tempStats.MoreInequality.Percentile90th;
                        AgeConditionalStats.(fnstr).(topstr).(iistr).MoreInequality.Percentile95th(jj)=tempStats.MoreInequality.Percentile95th;
                        AgeConditionalStats.(fnstr).(topstr).(iistr).MoreInequality.Percentile99th(jj)=tempStats.MoreInequality.Percentile99th;
                    end

                    % Append to the pooled lists: within the top type with weight ptweights times the mass in the age group, in the population with weight topptweights*ptweights times the mass in the age group
                    if simoptions.groupptypesforstats==1
                        if simoptions.ptypestorecpu==1
                            PoolValuesTop=[PoolValuesTop; gather(SortedValues_jj)];
                            PoolWeightsTop=[PoolWeightsTop; gather(SortedWeights_jj)*typeWeightInTop(kk)*groupmass_jj];
                        else
                            PoolValuesTop=[PoolValuesTop; SortedValues_jj];
                            PoolWeightsTop=[PoolWeightsTop; SortedWeights_jj*typeWeightInTop(kk)*groupmass_jj];
                        end
                    end
                    if simoptions.grouptopptypesforstats==1
                        if simoptions.ptypestorecpu==1
                            PoolValuesAll=[PoolValuesAll; gather(SortedValues_jj)];
                            PoolWeightsAll=[PoolWeightsAll; gather(SortedWeights_jj)*typeWeight(kk)*groupmass_jj];
                        else
                            PoolValuesAll=[PoolValuesAll; SortedValues_jj];
                            PoolWeightsAll=[PoolWeightsAll; SortedWeights_jj*typeWeight(kk)*groupmass_jj];
                        end
                    end

                    %% Conditional restrictions (the restricted weights come from the stored masks)
                    for rr=1:nRestr
                        restrmass_jj=sum(RestrictedMassByAge{kk,rr}(j1:jend)); % mass of this type in the restriction in this age group (as a share of the type)
                        if simoptions.ptypestorecpu==1
                            RestrictedSortedWeights=StationaryDist_ii(:,j1:jend).*gpuArray(RestrictionMask{kk,rr}(:,j1:jend));
                        else
                            RestrictedSortedWeights=StationaryDist_ii(:,j1:jend).*RestrictionMask{kk,rr}(:,j1:jend);
                        end
                        RestrictedSortedWeights=reshape(RestrictedSortedWeights,[N_a_temp*N_z_temp*(jend-j1+1),1]);
                        RestrictedSortedWeights=RestrictedSortedWeights(~temp); % drop the zero masses (ignoring the restriction; this is just to match what was done to SortedValues_jj)
                        RestrictedSortedWeights=accumarray(sortindex,RestrictedSortedWeights,[],@sum); % the restricted mass of this type in this age group on its sorted support (un-normalised)
                        if restrmass_jj~=0
                            tempStatsRestricted=StatsFromWeightedGrid(SortedValues_jj,RestrictedSortedWeights/sum(RestrictedSortedWeights),simoptions.npoints,simoptions.nquantiles,simoptions.tolerance,2,wsType); % 2: sorted, with zero weights (outside the restriction)
                            if wsType(1)==1
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).Mean(jj)=tempStatsRestricted.Mean;
                            end
                            if wsType(2)==1
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).Median(jj)=tempStatsRestricted.Median;
                                if wsType(1)==1
                                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).RatioMeanToMedian(jj)=tempStatsRestricted.RatioMeanToMedian;
                                end
                            end
                            if wsType(3)==1
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).Variance(jj)=tempStatsRestricted.Variance;
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).StdDeviation(jj)=tempStatsRestricted.StdDeviation;
                            end
                            if wsType(4)>=1
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).Gini(jj)=tempStatsRestricted.Gini;
                                if wsType(4)<3
                                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).LorenzCurve(:,jj)=tempStatsRestricted.LorenzCurve;
                                end
                            end
                            if wsType(5)==1
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).Minimum(jj)=tempStatsRestricted.Minimum;
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).Maximum(jj)=tempStatsRestricted.Maximum;
                            end
                            if wsType(6)>=1
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).QuantileCutoffs(:,jj)=tempStatsRestricted.QuantileCutoffs;
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).QuantileMeans(:,jj)=tempStatsRestricted.QuantileMeans;
                            end
                            if wsType(7)==1
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).MoreInequality.Top1share(jj)=tempStatsRestricted.MoreInequality.Top1share;
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).MoreInequality.Top5share(jj)=tempStatsRestricted.MoreInequality.Top5share;
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).MoreInequality.Top10share(jj)=tempStatsRestricted.MoreInequality.Top10share;
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).MoreInequality.Bottom50share(jj)=tempStatsRestricted.MoreInequality.Bottom50share;
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).MoreInequality.Percentile50th(jj)=tempStatsRestricted.MoreInequality.Percentile50th;
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).MoreInequality.Percentile90th(jj)=tempStatsRestricted.MoreInequality.Percentile90th;
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).MoreInequality.Percentile95th(jj)=tempStatsRestricted.MoreInequality.Percentile95th;
                                AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr).MoreInequality.Percentile99th(jj)=tempStatsRestricted.MoreInequality.Percentile99th;
                            end
                        end % (a type with no restricted mass in this age group keeps NaN, and contributes zeros to the pooled lists)
                        % Append to the pooled lists, by the restricted mass (RestrictedSortedWeights already is the restricted mass in the age group, as a share of the type)
                        if simoptions.groupptypesforstats==1
                            if simoptions.ptypestorecpu==1
                                PoolRestrWeightsTop{rr}=[PoolRestrWeightsTop{rr}; gather(RestrictedSortedWeights)*typeWeightInTop(kk)];
                            else
                                PoolRestrWeightsTop{rr}=[PoolRestrWeightsTop{rr}; RestrictedSortedWeights*typeWeightInTop(kk)];
                            end
                        end
                        if simoptions.grouptopptypesforstats==1
                            if simoptions.ptypestorecpu==1
                                PoolRestrWeightsAll{rr}=[PoolRestrWeightsAll{rr}; gather(RestrictedSortedWeights)*typeWeight(kk)];
                            else
                                PoolRestrWeightsAll{rr}=[PoolRestrWeightsAll{rr}; RestrictedSortedWeights*typeWeight(kk)];
                            end
                        end
                    end
                end % this function is relevant to this type, and the type has this age group
            end % kk over the bottom types of this top type

            %% The stats conditional on this top type in this age group, from its pooled list
            if simoptions.groupptypesforstats==1 && ~isempty(PoolValuesTop) && sum(PoolWeightsTop)>0
                [PoolValuesTop,~,sortindex]=unique(PoolValuesTop);
                PoolWeightsTop=accumarray(sortindex,PoolWeightsTop,[],@sum);
                tempStats=StatsFromWeightedGrid(PoolValuesTop,PoolWeightsTop/sum(PoolWeightsTop),simoptions.npoints,simoptions.nquantiles,simoptions.tolerance,2,ws); % 2: sorted, but a type of zero mass contributes zero weights
                if ws(1)==1
                    AgeConditionalStats.(fnstr).(topstr).Mean(jj)=tempStats.Mean;
                end
                if ws(2)==1
                    AgeConditionalStats.(fnstr).(topstr).Median(jj)=tempStats.Median;
                    if ws(1)==1
                        AgeConditionalStats.(fnstr).(topstr).RatioMeanToMedian(jj)=tempStats.RatioMeanToMedian;
                    end
                end
                if ws(3)==1
                    AgeConditionalStats.(fnstr).(topstr).Variance(jj)=tempStats.Variance;
                    AgeConditionalStats.(fnstr).(topstr).StdDeviation(jj)=tempStats.StdDeviation;
                end
                if ws(4)>=1
                    AgeConditionalStats.(fnstr).(topstr).Gini(jj)=tempStats.Gini;
                    if ws(4)<3
                        AgeConditionalStats.(fnstr).(topstr).LorenzCurve(:,jj)=tempStats.LorenzCurve;
                    end
                end
                if ws(5)==1
                    AgeConditionalStats.(fnstr).(topstr).Minimum(jj)=tempStats.Minimum;
                    AgeConditionalStats.(fnstr).(topstr).Maximum(jj)=tempStats.Maximum;
                end
                if ws(6)>=1
                    AgeConditionalStats.(fnstr).(topstr).QuantileCutoffs(:,jj)=tempStats.QuantileCutoffs;
                    AgeConditionalStats.(fnstr).(topstr).QuantileMeans(:,jj)=tempStats.QuantileMeans;
                end
                if ws(7)==1
                    AgeConditionalStats.(fnstr).(topstr).MoreInequality.Top1share(jj)=tempStats.MoreInequality.Top1share;
                    AgeConditionalStats.(fnstr).(topstr).MoreInequality.Top5share(jj)=tempStats.MoreInequality.Top5share;
                    AgeConditionalStats.(fnstr).(topstr).MoreInequality.Top10share(jj)=tempStats.MoreInequality.Top10share;
                    AgeConditionalStats.(fnstr).(topstr).MoreInequality.Bottom50share(jj)=tempStats.MoreInequality.Bottom50share;
                    AgeConditionalStats.(fnstr).(topstr).MoreInequality.Percentile50th(jj)=tempStats.MoreInequality.Percentile50th;
                    AgeConditionalStats.(fnstr).(topstr).MoreInequality.Percentile90th(jj)=tempStats.MoreInequality.Percentile90th;
                    AgeConditionalStats.(fnstr).(topstr).MoreInequality.Percentile95th(jj)=tempStats.MoreInequality.Percentile95th;
                    AgeConditionalStats.(fnstr).(topstr).MoreInequality.Percentile99th(jj)=tempStats.MoreInequality.Percentile99th;
                end

                % Mean and StdDeviation recomputed directly from those of the bottom types (within plus between); the weight of a
                % bottom type is ptweights times its mass in the age group
                intop=find(typeTop==ii_top);
                wvec=FnsAndPTypeIndicator(ff,intop)'.*typeWeightInTop(intop).*GroupMassVec(intop);
                relevant=(wvec>0);
                SigmaNxi=sum(wvec(relevant));
                Mvec=MeanVec(intop);
                Svec=StdDevVec(intop);
                if ws(1)==1
                    AgeConditionalStats.(fnstr).(topstr).Mean(jj)=sum(wvec(relevant).*Mvec(relevant))/SigmaNxi;
                end
                if ws(3)==1
                    temp2=zeros(length(intop),1);
                    for ii=2:length(intop)
                        if relevant(ii)
                            meandiff=Mvec(1:(ii-1))-Mvec(ii);
                            meandiff(~relevant(1:(ii-1)))=0;
                            temp2(ii)=wvec(ii)*sum(wvec(1:(ii-1)).*(meandiff.^2));
                        end
                    end
                    AgeConditionalStats.(fnstr).(topstr).StdDeviation(jj)=sqrt(sum(wvec(relevant).*(Svec(relevant).^2))/SigmaNxi + sum(temp2)/(SigmaNxi^2));
                    AgeConditionalStats.(fnstr).(topstr).Variance(jj)=(AgeConditionalStats.(fnstr).(topstr).StdDeviation(jj))^2;
                end
            end
            % Restricted stats conditional on this top type in this age group
            for rr=1:nRestr
                if simoptions.groupptypesforstats==1 && ~isempty(PoolValuesTop) && sum(PoolRestrWeightsTop{rr})>0 % (sortindex is that of the unique() above, which runs whenever PoolValuesTop is not empty, as the top type then has mass in the age group)
                    PoolRestrWeightsTop{rr}=accumarray(sortindex,PoolRestrWeightsTop{rr},[],@sum);
                    tempStatsRestricted=StatsFromWeightedGrid(PoolValuesTop,PoolRestrWeightsTop{rr}/sum(PoolRestrWeightsTop{rr}),simoptions.npoints,simoptions.nquantiles,simoptions.tolerance,2,ws); % normalised by the restricted mass of the top type in the age group
                    if ws(1)==1
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).Mean(jj)=tempStatsRestricted.Mean;
                    end
                    if ws(2)==1
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).Median(jj)=tempStatsRestricted.Median;
                        if ws(1)==1
                            AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).RatioMeanToMedian(jj)=tempStatsRestricted.RatioMeanToMedian;
                        end
                    end
                    if ws(3)==1
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).Variance(jj)=tempStatsRestricted.Variance;
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).StdDeviation(jj)=tempStatsRestricted.StdDeviation;
                    end
                    if ws(4)>=1
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).Gini(jj)=tempStatsRestricted.Gini;
                        if ws(4)<3
                            AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).LorenzCurve(:,jj)=tempStatsRestricted.LorenzCurve;
                        end
                    end
                    if ws(5)==1
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).Minimum(jj)=tempStatsRestricted.Minimum;
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).Maximum(jj)=tempStatsRestricted.Maximum;
                    end
                    if ws(6)>=1
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).QuantileCutoffs(:,jj)=tempStatsRestricted.QuantileCutoffs;
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).QuantileMeans(:,jj)=tempStatsRestricted.QuantileMeans;
                    end
                    if ws(7)==1
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).MoreInequality.Top1share(jj)=tempStatsRestricted.MoreInequality.Top1share;
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).MoreInequality.Top5share(jj)=tempStatsRestricted.MoreInequality.Top5share;
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).MoreInequality.Top10share(jj)=tempStatsRestricted.MoreInequality.Top10share;
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).MoreInequality.Bottom50share(jj)=tempStatsRestricted.MoreInequality.Bottom50share;
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).MoreInequality.Percentile50th(jj)=tempStatsRestricted.MoreInequality.Percentile50th;
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).MoreInequality.Percentile90th(jj)=tempStatsRestricted.MoreInequality.Percentile90th;
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).MoreInequality.Percentile95th(jj)=tempStatsRestricted.MoreInequality.Percentile95th;
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).MoreInequality.Percentile99th(jj)=tempStatsRestricted.MoreInequality.Percentile99th;
                    end
                end
            end
        end % ii_top over top types

        %% The whole-population stats in this age group, from the pooled list of all the types
        if simoptions.grouptopptypesforstats==1 && ~isempty(PoolValuesAll) && sum(PoolWeightsAll)>0
            [PoolValuesAll,~,sortindex]=unique(PoolValuesAll);
            PoolWeightsAll=accumarray(sortindex,PoolWeightsAll,[],@sum);
            tempStats=StatsFromWeightedGrid(PoolValuesAll,PoolWeightsAll/sum(PoolWeightsAll),simoptions.npoints,simoptions.nquantiles,simoptions.tolerance,2,ws); % 2: sorted, but a type of zero mass contributes zero weights
            if ws(1)==1
                AgeConditionalStats.(fnstr).Mean(jj)=tempStats.Mean;
            end
            if ws(2)==1
                AgeConditionalStats.(fnstr).Median(jj)=tempStats.Median;
                if ws(1)==1
                    AgeConditionalStats.(fnstr).RatioMeanToMedian(jj)=tempStats.RatioMeanToMedian;
                end
            end
            if ws(3)==1
                AgeConditionalStats.(fnstr).Variance(jj)=tempStats.Variance;
                AgeConditionalStats.(fnstr).StdDeviation(jj)=tempStats.StdDeviation;
            end
            if ws(4)>=1
                AgeConditionalStats.(fnstr).Gini(jj)=tempStats.Gini;
                if ws(4)<3
                    AgeConditionalStats.(fnstr).LorenzCurve(:,jj)=tempStats.LorenzCurve;
                end
            end
            if ws(5)==1
                AgeConditionalStats.(fnstr).Minimum(jj)=tempStats.Minimum;
                AgeConditionalStats.(fnstr).Maximum(jj)=tempStats.Maximum;
            end
            if ws(6)>=1
                AgeConditionalStats.(fnstr).QuantileCutoffs(:,jj)=tempStats.QuantileCutoffs;
                AgeConditionalStats.(fnstr).QuantileMeans(:,jj)=tempStats.QuantileMeans;
            end
            if ws(7)==1
                AgeConditionalStats.(fnstr).MoreInequality.Top1share(jj)=tempStats.MoreInequality.Top1share;
                AgeConditionalStats.(fnstr).MoreInequality.Top5share(jj)=tempStats.MoreInequality.Top5share;
                AgeConditionalStats.(fnstr).MoreInequality.Top10share(jj)=tempStats.MoreInequality.Top10share;
                AgeConditionalStats.(fnstr).MoreInequality.Bottom50share(jj)=tempStats.MoreInequality.Bottom50share;
                AgeConditionalStats.(fnstr).MoreInequality.Percentile50th(jj)=tempStats.MoreInequality.Percentile50th;
                AgeConditionalStats.(fnstr).MoreInequality.Percentile90th(jj)=tempStats.MoreInequality.Percentile90th;
                AgeConditionalStats.(fnstr).MoreInequality.Percentile95th(jj)=tempStats.MoreInequality.Percentile95th;
                AgeConditionalStats.(fnstr).MoreInequality.Percentile99th(jj)=tempStats.MoreInequality.Percentile99th;
            end

            % Mean and StdDeviation recomputed directly from those of all the (top,bottom) types (within plus between); the weight
            % of a type is topptweights*ptweights times its mass in the age group
            wvec=FnsAndPTypeIndicator(ff,:)'.*typeWeight.*GroupMassVec;
            relevant=(wvec>0);
            SigmaNxi=sum(wvec(relevant));
            if ws(1)==1
                AgeConditionalStats.(fnstr).Mean(jj)=sum(wvec(relevant).*MeanVec(relevant))/SigmaNxi;
            end
            if ws(3)==1
                temp2=zeros(N_types,1);
                for ii=2:N_types
                    if relevant(ii)
                        meandiff=MeanVec(1:(ii-1))-MeanVec(ii);
                        meandiff(~relevant(1:(ii-1)))=0;
                        temp2(ii)=wvec(ii)*sum(wvec(1:(ii-1)).*(meandiff.^2));
                    end
                end
                AgeConditionalStats.(fnstr).StdDeviation(jj)=sqrt(sum(wvec(relevant).*(StdDevVec(relevant).^2))/SigmaNxi + sum(temp2)/(SigmaNxi^2));
                AgeConditionalStats.(fnstr).Variance(jj)=(AgeConditionalStats.(fnstr).StdDeviation(jj))^2;
            end
        end
        % Restricted whole-population stats in this age group
        for rr=1:nRestr
            if simoptions.grouptopptypesforstats==1 && ~isempty(PoolValuesAll) && sum(PoolRestrWeightsAll{rr})>0 % (sortindex is that of the unique() above, which runs whenever PoolValuesAll is not empty, as the population then has mass in the age group)
                PoolRestrWeightsAll{rr}=accumarray(sortindex,PoolRestrWeightsAll{rr},[],@sum);
                tempStatsRestricted=StatsFromWeightedGrid(PoolValuesAll,PoolRestrWeightsAll{rr}/sum(PoolRestrWeightsAll{rr}),simoptions.npoints,simoptions.nquantiles,simoptions.tolerance,2,ws); % normalised by the restricted mass of the population in the age group
                if ws(1)==1
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).Mean(jj)=tempStatsRestricted.Mean;
                end
                if ws(2)==1
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).Median(jj)=tempStatsRestricted.Median;
                    if ws(1)==1
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).RatioMeanToMedian(jj)=tempStatsRestricted.RatioMeanToMedian;
                    end
                end
                if ws(3)==1
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).Variance(jj)=tempStatsRestricted.Variance;
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).StdDeviation(jj)=tempStatsRestricted.StdDeviation;
                end
                if ws(4)>=1
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).Gini(jj)=tempStatsRestricted.Gini;
                    if ws(4)<3
                        AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).LorenzCurve(:,jj)=tempStatsRestricted.LorenzCurve;
                    end
                end
                if ws(5)==1
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).Minimum(jj)=tempStatsRestricted.Minimum;
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).Maximum(jj)=tempStatsRestricted.Maximum;
                end
                if ws(6)>=1
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).QuantileCutoffs(:,jj)=tempStatsRestricted.QuantileCutoffs;
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).QuantileMeans(:,jj)=tempStatsRestricted.QuantileMeans;
                end
                if ws(7)==1
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).MoreInequality.Top1share(jj)=tempStatsRestricted.MoreInequality.Top1share;
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).MoreInequality.Top5share(jj)=tempStatsRestricted.MoreInequality.Top5share;
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).MoreInequality.Top10share(jj)=tempStatsRestricted.MoreInequality.Top10share;
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).MoreInequality.Bottom50share(jj)=tempStatsRestricted.MoreInequality.Bottom50share;
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).MoreInequality.Percentile50th(jj)=tempStatsRestricted.MoreInequality.Percentile50th;
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).MoreInequality.Percentile90th(jj)=tempStatsRestricted.MoreInequality.Percentile90th;
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).MoreInequality.Percentile95th(jj)=tempStatsRestricted.MoreInequality.Percentile95th;
                    AgeConditionalStats.(CondlRestnFnNames{rr}).(fnstr).MoreInequality.Percentile99th(jj)=tempStatsRestricted.MoreInequality.Percentile99th;
                end
            end
        end
    end % jj over age groups
    clear ValuesOnGrid_ff
end % ff over FnsToEvaluate


end
