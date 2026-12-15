function AggVars=EvalFnOnAgentDist_AggVars_FHorz_Case1_CPU(StationaryDist,Policy, FnsToEvaluate,Parameters,FnsToEvaluateParamNames,n_d,n_a,n_z,N_j,d_grid,a_grid,z_grid,simoptions)

if n_d(1)==0
    l_d=0;
else
    l_d=length(n_d);
end
l_a=length(n_a);
N_a=prod(n_a);

% Exogenous shock grids (handles z, semiz, e, age-dependent z_gridvals_J, and N_z==0)
[n_z,z_gridvals_J,N_z,l_z,simoptions]=CreateGridvals_FnsToEvaluate_FHorz(n_z,z_grid,N_j,simoptions,Parameters);

sizePolicyIndexes=size(Policy);
if N_z==0
    Policy=reshape(Policy,[sizePolicyIndexes(1),N_a,1,N_j]);
else
    Policy=reshape(Policy,[sizePolicyIndexes(1),N_a,N_z,N_j]);
end

% Exact l_daprime count from Policy (accounts for experienceasset*, riskyasset, residualasset, gridinterplayer)
l_daprime=size(Policy,1)-2*simoptions.gridinterplayer;
l_aprime=l_daprime-l_d;

%% Parse FnsToEvaluate struct & parameter names
if isstruct(FnsToEvaluate)
    FnsToEvaluateStruct=1;
    clear FnsToEvaluateParamNames
    AggVarNames=fieldnames(FnsToEvaluate);
    for ff=1:length(AggVarNames)
        temp=getAnonymousFnInputNames(FnsToEvaluate.(AggVarNames{ff}));
        if length(temp)>(l_daprime+l_a+l_z)
            FnsToEvaluateParamNames(ff).Names={temp{l_daprime+l_a+l_z+1:end}};
        else
            FnsToEvaluateParamNames(ff).Names={};
        end
        FnsToEvaluate2{ff}=FnsToEvaluate.(AggVarNames{ff});
    end
    FnsToEvaluate=FnsToEvaluate2;
else
    FnsToEvaluateStruct=0;
end
if isfield(simoptions,'outputasstructure')
    if simoptions.outputasstructure==1
        FnsToEvaluateStruct=1;
        AggVarNames=simoptions.AggVarNames;
    elseif simoptions.outputasstructure==0
        FnsToEvaluateStruct=0;
    end
end

%% simoptions.whichcombos support
if ~isfield(simoptions,'whichcombos')
    whichcombos=ones(length(FnsToEvaluate),1);
else
    whichcombos=double(simoptions.whichcombos(:));
end

%% Precompute endogenous state grid columns once across cohorts
N_z_eff=max(N_z,1);
N_az=N_a*N_z_eff;
a_gridvals=CreateGridvals(n_a,a_grid,1); % [N_a x l_a]
a_cols=cell(1,l_a);
for k=1:l_a
    a_cols{k}=repmat(a_gridvals(:,k),N_z_eff,1);
end

StationaryDistVec=reshape(StationaryDist,[N_az*N_j,1]);

% Precompute policy & exogenous shock column cells per age jj once (reused across all FnsToEvaluate)
da_cols_J=cell(N_j,1);
z_cols_J=cell(N_j,1);
z_is_3d=(N_z>0) && (ndims(z_gridvals_J)==3 || size(z_gridvals_J,3)==N_j);
if N_z>0 && ~z_is_3d
    z_cols_static=cell(1,l_z);
    for k=1:l_z
        z_cols_static{k}=repelem(z_gridvals_J(:,k),N_a,1);
    end
end

for jj=1:N_j
    [d_gv,aprime_gv]=CreateGridvals_Policy(Policy(:,:,:,jj),n_d,n_a,n_a,n_z,d_grid,a_grid,simoptions,1,1);
    row_cells=cell(1,l_daprime);
    for k=1:l_d
        row_cells{k}=d_gv(:,k);
    end
    for k=1:l_aprime
        row_cells{l_d+k}=aprime_gv(:,k);
    end
    da_cols_J{jj}=row_cells;

    if N_z==0
        z_cols_J{jj}=cell(1,0);
    elseif z_is_3d
        zc=cell(1,l_z);
        for k=1:l_z
            zc{k}=repelem(z_gridvals_J(:,k,jj),N_a,1);
        end
        z_cols_J{jj}=zc;
    else
        z_cols_J{jj}=z_cols_static;
    end
end

%% Evaluate FnsToEvaluate via vectorized arrayfun
AggVars=NaN(length(FnsToEvaluate),1);
for ii=1:length(FnsToEvaluate)
    if whichcombos(ii)==0
        continue
    end
    Values=zeros(N_az,N_j);
    has_params=~isempty(FnsToEvaluateParamNames(ii).Names);
    for jj=1:N_j
        if has_params
            FnToEvaluateParamsCell=num2cell(double(gather(CreateVectorFromParams(Parameters,FnsToEvaluateParamNames(ii).Names,jj))));
            v_jj=arrayfun(FnsToEvaluate{ii},da_cols_J{jj}{:},a_cols{:},z_cols_J{jj}{:},FnToEvaluateParamsCell{:});
        else
            v_jj=arrayfun(FnsToEvaluate{ii},da_cols_J{jj}{:},a_cols{:},z_cols_J{jj}{:});
        end
        if isscalar(v_jj)
            Values(:,jj)=v_jj;
        else
            Values(:,jj)=reshape(v_jj,[N_az,1]);
        end
    end
    AggVars(ii)=sum(reshape(Values,[N_az*N_j,1]).*StationaryDistVec);
end

%% Pack struct if requested
if FnsToEvaluateStruct==1
    AggVars2=AggVars;
    clear AggVars
    AggVars=struct();
    for ff=1:length(AggVarNames)
        AggVars.(AggVarNames{ff}).Mean=AggVars2(ff);
    end
end

end