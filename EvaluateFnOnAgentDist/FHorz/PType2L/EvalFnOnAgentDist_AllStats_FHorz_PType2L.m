function AllStats=EvalFnOnAgentDist_AllStats_FHorz_PType2L(StationaryDist,Policy,FnsToEvaluate,Parameters,n_d,n_a,n_z,N_j,Names_i,N_i,d_grid,a_grid,z_grid,simoptions)
% AllStats with two layers of permanent types (FHorz).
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
% Output (FnsToEvaluate must be a structure), every statistic at three levels:
%   AllStats.(fn).<stat>                      the whole population (all types pooled)    [simoptions.grouptopptypesforstats=1, default]
%   AllStats.(fn).(topname).<stat>            conditional on the top type                [simoptions.groupptypesforstats=1, default]
%   AllStats.(fn).(topname).(bottomname).<stat>  conditional on the (top,bottom) type
% with <stat> each of the fields of StatsFromWeightedGrid (Mean, Median, RatioMeanToMedian, Variance, StdDeviation,
% LorenzCurve, Gini, Minimum, Maximum, QuantileCutoffs, QuantileMeans, MoreInequality), as selected by simoptions.whichstats.
% The pooled levels are computed from the stacked values and masses of their types (each (top,bottom) type weighted by
% topptweights*ptweights), as the one-layer PType commands do across their types. The pooled Mean and StdDeviation are then
% recomputed directly from the per-type ones (within plus between), also as the one-layer PType commands do.
%
% With simoptions.conditionalrestrictions, the same three levels for each restriction:
%   AllStats.(restrname).(fn).<stat>, AllStats.(restrname).(fn).(topname).<stat>, AllStats.(restrname).(fn).(topname).(bottomname).<stat>
%   AllStats.(restrname).RestrictedSampleMass.TotalAllPTypes                  population mass in the restriction
%   AllStats.(restrname).RestrictedSampleMass.(topname).TotalAllPTypes        mass in the restriction within the top type
%   AllStats.(restrname).RestrictedSampleMass.(topname).(bottomname)          mass in the restriction within the (top,bottom) type
%
% Not implemented for two layers (refused): simoptions.groupusingtdigest=1, simoptions.whichcombos, and simoptions.whichstats
% other than a 1x7 vector.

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
    simoptions.whichstats=ones(1,7); % See StatsFromWeightedGrid(), zeros skip some stats and can be used to reduce runtimes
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
    error('EvalFnOnAgentDist_AllStats_FHorz_PType2L: simoptions.groupusingtdigest=1 is not implemented with two layers of permanent types (PType2L)')
end
if isfield(simoptions,'whichcombos')
    error('EvalFnOnAgentDist_AllStats_FHorz_PType2L: simoptions.whichcombos is not implemented with two layers of permanent types (PType2L)')
end
if ~isnumeric(simoptions.whichstats) || numel(simoptions.whichstats)~=7
    error('EvalFnOnAgentDist_AllStats_FHorz_PType2L: simoptions.whichstats must be a 1x7 vector with two layers of permanent types (PType2L) (per-combination whichstats are not implemented)')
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
typeBottom=zeros(0,1); % bottom type (index within its top type) of type kk
typeWeight=zeros(0,1); % population weight of type kk: topptweights*ptweights
typeWeightInTop=zeros(0,1); % weight of type kk within its top type: ptweights
FnsAndPTypeIndicator=zeros(numFnsToEvaluate,0); % which FnsToEvaluate apply to type kk
restrictedsamplemass=zeros(0,nRestr); % mass in each restriction within type kk
RestrictionMask=cell(0,nRestr); % the restrictions, as logical masks over the (a,z,j) grid of type kk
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
        typeBottom(kk,1)=ii;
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
            StationaryDist_ii=reshape(StationaryDist.(topstr).(iistr),[N_a_temp*N_z_temp*N_j_temp,1]); % mass one within the type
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
                RestrictionValues=reshape(RestrictionValues,[N_a_temp*N_z_temp*N_j_temp,1]);

                restrictedsamplemass(kk,rr)=gather(sum(StationaryDist_ii.*RestrictionValues)); % mass within this type that satisfies the restriction
                if simoptions.ptypestorecpu==1
                    RestrictionMask{kk,rr}=gather(RestrictionValues);
                else
                    RestrictionMask{kk,rr}=RestrictionValues;
                end
                % If the restriction is zero mass for this type its restricted stats are NaN (0/0 below): the conditional moment of a group that does not exist is unknown.
                AllStats.(CondlRestnFnNames{rr}).RestrictedSampleMass.(topstr).(iistr)=restrictedsamplemass(kk,rr);
                if restrictedsamplemass(kk,rr)==0 && simoptions.warnzerorestrictedmass==2
                    warning(['One of the conditional restrictions evaluates to a zero mass for permanent type ',topstr,'.',iistr])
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

%% Restricted sample masses of the top types and of the population
if useCondlRest==1
    for rr=1:nRestr
        for ii_top=1:N_topi
            intop=(typeTop==ii_top);
            AllStats.(CondlRestnFnNames{rr}).RestrictedSampleMass.(Names_i{ii_top}).TotalAllPTypes=sum(typeWeightInTop(intop).*restrictedsamplemass(intop,rr)); % within the top type
        end
        AllStats.(CondlRestnFnNames{rr}).RestrictedSampleMass.TotalAllPTypes=sum(typeWeight.*restrictedsamplemass(:,rr)); % in the population
        if AllStats.(CondlRestnFnNames{rr}).RestrictedSampleMass.TotalAllPTypes==0 && simoptions.warnzerorestrictedmass>=1
            warning('One of the conditional restrictions evaluates to a zero mass (for every permanent type)')
            fprintf(['Specifically, the restriction called ',CondlRestnFnNames{rr},' has a restricted sample that is of zero mass \n'])
        end
    end
end

%% Main loop: for each FnsToEvaluate, each (top,bottom) type: its stats, appended to the pooled list of its top type and to that of the population
for ff=1:numFnsToEvaluate
    fnstr=FnsToEvalNames{ff};
    MeanVec=zeros(N_types,1); % the per-type Means and StdDeviations, for the direct calculation of the pooled ones
    StdDevVec=zeros(N_types,1);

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
            if FnsAndPTypeIndicator(ff,kk)==1 % this function is relevant to this type
                iistr=PT(kk).iistr;
                Parameters_temp=PT(kk).Parameters_temp;
                n_a_temp=PT(kk).n_a_temp;
                n_z_temp=PT(kk).n_z_temp;
                N_j_temp=PT(kk).N_j_temp;
                l_a_temp=PT(kk).l_a_temp;
                l_z_temp=PT(kk).l_z_temp;
                N_a_temp=PT(kk).N_a_temp;
                N_z_temp=PT(kk).N_z_temp;
                l_daprime_temp=PT(kk).l_daprime_temp;
                if simoptions.ptypestorecpu==1
                    PolicyValuesPermute_temp=gpuArray(PT(kk).PolicyValuesPermute_temp);
                else
                    PolicyValuesPermute_temp=PT(kk).PolicyValuesPermute_temp;
                end

                StationaryDist_ii=reshape(StationaryDist.(topstr).(iistr),[N_a_temp*N_z_temp*N_j_temp,1]); % mass one within the type
                if simoptions.ptypestorecpu==1
                    StationaryDist_ii=gpuArray(StationaryDist_ii);
                end
                temp=logical(StationaryDist_ii~=0); % the points with mass
                StationaryDist_ii=StationaryDist_ii(temp);

                % Parameter names for the current FnsToEvaluate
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

                ValuesOnGrid_ii=EvalFnOnAgentDist_Grid_J(PT(kk).FnsToEvaluate_temp.(fnstr),CellOverAgeOfParamValues,PolicyValuesPermute_temp,l_daprime_temp,n_a_temp,n_z_temp,PT(kk).a_gridvals_temp,PT(kk).z_gridvals_J_temp);
                ValuesOnGrid_ii=reshape(ValuesOnGrid_ii,[N_a_temp*N_z_temp*N_j_temp,1]);
                ValuesOnGrid_ii=ValuesOnGrid_ii(temp);

                [SortedValues,~,sortindex]=unique(ValuesOnGrid_ii);
                SortedWeights=accumarray(sortindex,StationaryDist_ii,[],@sum);

                %% The stats of this (top,bottom) type
                AllStats.(fnstr).(topstr).(iistr)=StatsFromWeightedGrid(SortedValues,SortedWeights,simoptions.npoints,simoptions.nquantiles,simoptions.tolerance,1,wsType); % 1 is presorted
                if wsType(1)==1
                    MeanVec(kk)=gather(AllStats.(fnstr).(topstr).(iistr).Mean);
                end
                if wsType(3)==1
                    StdDevVec(kk)=gather(AllStats.(fnstr).(topstr).(iistr).StdDeviation);
                end

                % Append to the pooled lists: within the top type with weight ptweights, in the population with weight topptweights*ptweights
                if simoptions.groupptypesforstats==1
                    if simoptions.ptypestorecpu==1
                        PoolValuesTop=[PoolValuesTop; gather(SortedValues)];
                        PoolWeightsTop=[PoolWeightsTop; gather(SortedWeights)*typeWeightInTop(kk)];
                    else
                        PoolValuesTop=[PoolValuesTop; SortedValues];
                        PoolWeightsTop=[PoolWeightsTop; SortedWeights*typeWeightInTop(kk)];
                    end
                end
                if simoptions.grouptopptypesforstats==1
                    if simoptions.ptypestorecpu==1
                        PoolValuesAll=[PoolValuesAll; gather(SortedValues)];
                        PoolWeightsAll=[PoolWeightsAll; gather(SortedWeights)*typeWeight(kk)];
                    else
                        PoolValuesAll=[PoolValuesAll; SortedValues];
                        PoolWeightsAll=[PoolWeightsAll; SortedWeights*typeWeight(kk)];
                    end
                end

                %% Conditional restrictions (the restricted weights come from the stored masks)
                for rr=1:nRestr
                    if simoptions.ptypestorecpu==1
                        RestrictionMask_kkrr=gpuArray(RestrictionMask{kk,rr});
                    else
                        RestrictionMask_kkrr=RestrictionMask{kk,rr};
                    end
                    RestrictedSortedWeights=accumarray(sortindex,StationaryDist_ii.*RestrictionMask_kkrr(temp),[],@sum); % the restricted mass of this type on its sorted support (un-normalised)
                    AllStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(iistr)=StatsFromWeightedGrid(SortedValues,RestrictedSortedWeights/restrictedsamplemass(kk,rr),simoptions.npoints,simoptions.nquantiles,simoptions.tolerance,2,wsType); % normalised to mass one (0/0 is NaN for a zero-mass restriction); 2: sorted, with zero weights (outside the restriction)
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
            end % this function is relevant to this type
        end % kk over the bottom types of this top type

        %% The stats conditional on this top type, from its pooled list
        if simoptions.groupptypesforstats==1 && ~isempty(PoolValuesTop)
            [PoolValuesTop,~,sortindex]=unique(PoolValuesTop);
            PoolWeightsTop=accumarray(sortindex,PoolWeightsTop,[],@sum);
            tempStats=StatsFromWeightedGrid(PoolValuesTop,PoolWeightsTop/sum(PoolWeightsTop),simoptions.npoints,simoptions.nquantiles,simoptions.tolerance,2,ws); % 2: sorted, but a type of zero mass contributes zero weights
            allstatnames=fieldnames(tempStats);
            for aa=1:length(allstatnames)
                AllStats.(fnstr).(topstr).(allstatnames{aa})=tempStats.(allstatnames{aa}); % (field by field, as the struct already holds the bottom types)
            end

            % Mean and StdDeviation recomputed directly from those of the bottom types (within plus between)
            intop=find(typeTop==ii_top);
            wvec=FnsAndPTypeIndicator(ff,intop)'.*typeWeightInTop(intop); % weights of the relevant bottom types within the top type
            SigmaNxi=sum(wvec);
            Mvec=MeanVec(intop);
            Svec=StdDevVec(intop);
            if ws(1)==1
                AllStats.(fnstr).(topstr).Mean=sum(wvec.*Mvec)/SigmaNxi;
            end
            if ws(3)==1
                if length(intop)==1
                    AllStats.(fnstr).(topstr).StdDeviation=Svec;
                else
                    temp2=zeros(length(intop),1);
                    for ii=2:length(intop)
                        if wvec(ii)>0
                            meandiff=Mvec(1:(ii-1))-Mvec(ii);
                            temp2(ii)=wvec(ii)*sum(wvec(1:(ii-1)).*(meandiff.^2));
                        end
                    end
                    AllStats.(fnstr).(topstr).StdDeviation=sqrt(sum(wvec.*(Svec.^2))/SigmaNxi + sum(temp2)/(SigmaNxi^2));
                end
                AllStats.(fnstr).(topstr).Variance=(AllStats.(fnstr).(topstr).StdDeviation)^2;
            end

            % Restricted stats conditional on this top type
            for rr=1:nRestr
                PoolRestrWeightsTop{rr}=accumarray(sortindex,PoolRestrWeightsTop{rr},[],@sum);
                tempStatsRestricted=StatsFromWeightedGrid(PoolValuesTop,PoolRestrWeightsTop{rr}/sum(PoolRestrWeightsTop{rr}),simoptions.npoints,simoptions.nquantiles,simoptions.tolerance,2,ws); % normalised by the mass in the restriction within the top type (0/0 is NaN when it is zero)
                rallstatnames=fieldnames(tempStatsRestricted);
                for aa=1:length(rallstatnames)
                    AllStats.(CondlRestnFnNames{rr}).(fnstr).(topstr).(rallstatnames{aa})=tempStatsRestricted.(rallstatnames{aa});
                end
            end
        end
    end % ii_top over top types

    %% The whole-population stats, from the pooled list of all the types
    if simoptions.grouptopptypesforstats==1 && ~isempty(PoolValuesAll)
        [PoolValuesAll,~,sortindex]=unique(PoolValuesAll);
        PoolWeightsAll=accumarray(sortindex,PoolWeightsAll,[],@sum);
        tempStats=StatsFromWeightedGrid(PoolValuesAll,PoolWeightsAll/sum(PoolWeightsAll),simoptions.npoints,simoptions.nquantiles,simoptions.tolerance,2,ws); % 2: sorted, but a type of zero mass contributes zero weights
        allstatnames=fieldnames(tempStats);
        for aa=1:length(allstatnames)
            AllStats.(fnstr).(allstatnames{aa})=tempStats.(allstatnames{aa}); % (field by field, as the struct already holds the top types)
        end

        % Mean and StdDeviation recomputed directly from those of all the (top,bottom) types (within plus between)
        wvec=FnsAndPTypeIndicator(ff,:)'.*typeWeight; % population weights of the relevant types
        SigmaNxi=sum(wvec);
        if ws(1)==1
            AllStats.(fnstr).Mean=sum(wvec.*MeanVec)/SigmaNxi;
        end
        if ws(3)==1
            if N_types==1
                AllStats.(fnstr).StdDeviation=StdDevVec;
            else
                temp2=zeros(N_types,1);
                for ii=2:N_types
                    if wvec(ii)>0
                        meandiff=MeanVec(1:(ii-1))-MeanVec(ii);
                        temp2(ii)=wvec(ii)*sum(wvec(1:(ii-1)).*(meandiff.^2));
                    end
                end
                AllStats.(fnstr).StdDeviation=sqrt(sum(wvec.*(StdDevVec.^2))/SigmaNxi + sum(temp2)/(SigmaNxi^2));
            end
            AllStats.(fnstr).Variance=(AllStats.(fnstr).StdDeviation)^2;
        end

        % Restricted whole-population stats
        for rr=1:nRestr
            PoolRestrWeightsAll{rr}=accumarray(sortindex,PoolRestrWeightsAll{rr},[],@sum);
            tempStatsRestricted=StatsFromWeightedGrid(PoolValuesAll,PoolRestrWeightsAll{rr}/sum(PoolRestrWeightsAll{rr}),simoptions.npoints,simoptions.nquantiles,simoptions.tolerance,2,ws); % normalised by the population mass in the restriction (0/0 is NaN when it is zero)
            rallstatnames=fieldnames(tempStatsRestricted);
            for aa=1:length(rallstatnames)
                AllStats.(CondlRestnFnNames{rr}).(fnstr).(rallstatnames{aa})=tempStatsRestricted.(rallstatnames{aa});
            end
        end
    end
end % ff over FnsToEvaluate


end
