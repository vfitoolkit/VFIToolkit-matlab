function StationaryDist_treatment=StationaryDist_FHorz_FieldExp_Treatment(StationaryDist_Control, AgeWeightParamNames, Policy,n_d,n_a,n_z,N_j,pi_z,Parameters, TreatmentAgeRange, TreatmentDuration,simoptions)
% The agent distribution of the control-group is effectively the 'initial' distribution from which
% the treatment-group are drawn.
% The treatment group agent distribution does not include the information about the 'age weights'
% because these are kept in the control group.

if exist('simoptions','var')==0
    simoptions.nsims=10^4;
    simoptions.parallel=3-(gpuDeviceCount>0); % 3 (sparse) if cpu, 2 if gpu
    simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
    simoptions.verbose=0;
    try
        PoolDetails=gcp;
        simoptions.ncores=PoolDetails.NumWorkers;
    catch
        simoptions.ncores=1;
    end
    simoptions.iterate=1;
    simoptions.tolerance=10^(-9);
    simoptions.outputkron=0; % If 1 then leave output in Kron form
    simoptions.loopovere=0; % default is parallel over e, 1 will loop over e, 2 will parfor loop over e
    % Exogenous shocks
    simoptions.n_e=0;
    simoptions.n_semiz=0;
else
    %Check simoptions for missing fields, if there are some fill them with
    %the defaults
    if ~isfield(simoptions,'tolerance')
        simoptions.tolerance=10^(-9);
    end
    if ~isfield(simoptions,'nsims')
        simoptions.nsims=10^4;
    end
    if ~isfield(simoptions,'parallel')
        simoptions.parallel=3-(gpuDeviceCount>0); % 3 (sparse) if cpu, 2 if gpu
    end
    if ~isfield(simoptions,'gpusparse')
        simoptions.gpusparse=0; % =0 iterate the agent dist with sparse cpu matrices, =1 sparse gpu matrices, =2 full gpu matrices
    end
    if ~isfield(simoptions,'verbose')
        simoptions.verbose=0;
    end
    if ~isfield(simoptions,'ncores')
        try
            PoolDetails=gcp;
            simoptions.ncores=PoolDetails.NumWorkers;
        catch
            simoptions.ncores=1;
        end
    end
    if ~isfield(simoptions,'iterate')
        simoptions.iterate=1;
    end
    if isfield(simoptions,'ExogShockFn') % If using ExogShockFn then figure out the parameter names
        simoptions.ExogShockFnParamNames=getAnonymousFnInputNames(simoptions.ExogShockFn);
    end
    if isfield(simoptions,'EiidShockFn') % If using ExogShockFn then figure out the parameter names
        simoptions.EiidShockFnParamNames=getAnonymousFnInputNames(simoptions.EiidShockFn);
    end
    if ~isfield(simoptions,'outputkron')
        simoptions.outputkron=0; % If 1 then leave output in Kron form
    end
    if ~isfield(simoptions,'loopovere')
        simoptions.loopovere=0; % default is parallel over e, 1 will loop over e, 2 will parfor loop over e
    end
    % Exogenous shocks
    if ~isfield(simoptions,'n_e')
        simoptions.n_e=0;
    end
    if ~isfield(simoptions,'n_semiz')
        simoptions.n_semiz=0;
    end
end

if simoptions.gpusparse>0 && simoptions.parallel~=2
    error('simoptions.gpusparse=1 or =2 puts the agent distribution iteration on the gpu, so requires simoptions.parallel=2 (a gpu)')
end

%%
N_d=prod(n_d);
N_a=prod(n_a);
N_z=prod(n_z);
N_e=prod(simoptions.n_e);
if N_z>0 && N_e>0
    N_ze=N_z*N_e;
else
    N_ze=N_z+N_e;
end
if N_ze>0
    StationaryDist_Control=reshape(StationaryDist_Control,[N_a,N_ze,N_j]);
    StationaryDist_treatment=zeros(N_a,N_ze,TreatmentDuration,TreatmentAgeRange(2)-TreatmentAgeRange(1)+1); % Note: temp(1:end-1) is going to be all the dimensions of that agent dist except age
else
    StationaryDist_Control=reshape(StationaryDist_Control,[N_a,N_j]);
    StationaryDist_treatment=zeros(N_a,TreatmentDuration,TreatmentAgeRange(2)-TreatmentAgeRange(1)+1); % Note: temp(1:end-1) is going to be all the dimensions of that agent dist except age
end

% Inline aprime-combine: produce Policy_aprime directly in the shape the iteration raws expect
if N_d==0
    l_d=0;
else
    l_d=length(n_d);
end
l_a=length(n_a);
Policy=reshape(Policy,[l_d+l_a,N_a,max(N_ze,1),N_j]);
if l_a==1
    Policy_aprime=reshape(Policy(l_d+1,:,:,:),[N_a,max(N_ze,1),N_j]);
elseif l_a==2
    Policy_aprime=reshape(Policy(l_d+1,:,:,:)+n_a(1)*(Policy(l_d+2,:,:,:)-1),[N_a,max(N_ze,1),N_j]);
elseif l_a==3
    Policy_aprime=reshape(Policy(l_d+1,:,:,:)+n_a(1)*(Policy(l_d+2,:,:,:)-1)+n_a(1)*n_a(2)*(Policy(l_d+3,:,:,:)-1),[N_a,max(N_ze,1),N_j]);
elseif l_a==4
    Policy_aprime=reshape(Policy(l_d+1,:,:,:)+n_a(1)*(Policy(l_d+2,:,:,:)-1)+n_a(1)*n_a(2)*(Policy(l_d+3,:,:,:)-1)+n_a(1)*n_a(2)*n_a(3)*(Policy(l_d+4,:,:,:)-1),[N_a,max(N_ze,1),N_j]);
end
if N_z>0 && N_e>0
    Policy_aprime=reshape(Policy_aprime,[N_a,N_z,N_e,N_j]); % split combined N_ze back into (N_z, N_e)
end
if N_ze==0
    Policy_aprime=reshape(Policy_aprime,[N_a,N_j]); % drop singleton middle dim
end

if simoptions.parallel~=2 && simoptions.parallel~=4
    Policy_aprime=gather(Policy_aprime);
    StationaryDist_Control=gather(StationaryDist_Control);
    pi_z=gather(pi_z);
end

%% Just in case z depends on j we need to create pi_z_J and then pass only the relevant part
if isfield(simoptions,'pi_z_J')
    pi_z_J=simoptions.pi_z_J;
elseif isfield(simoptions,'ExogShockFn')
    pi_z_J=zeros(N_z,N_z,N_j);
    for jj=1:N_j
        if isfield(simoptions,'ExogShockFnParamNames')
            ExogShockFnParamsVec=CreateVectorFromParams(Parameters, simoptions.ExogShockFnParamNames,jj);
            ExogShockFnParamsCell=cell(length(ExogShockFnParamsVec),1);
            for ii=1:length(ExogShockFnParamsVec)
                ExogShockFnParamsCell(ii,1)={ExogShockFnParamsVec(ii)};
            end
            [~,pi_z]=simoptions.ExogShockFn(ExogShockFnParamsCell{:});
        else
            [~,pi_z]=simoptions.ExogShockFn(jj);
        end
        pi_z_J(:,:,jj)=gather(pi_z);
    end
else
    % This is just so that it makes things easier below because I can
    % take it as given that pi_z_J and z_grid_J exist
    pi_z_J=zeros(N_z,N_z,N_j);
    for jj=1:N_j
        pi_z_J(:,:,jj)=pi_z;
    end
end
% And same for e if that is used
if N_e>0
    if isfield(simoptions,'pi_e_J')
        pi_e_J=simoptions.pi_e_J;
    elseif isfield(simoptions,'EiidShockFn')
        pi_e_J=zeros(N_e,N_j);
        for jj=1:N_j
            if isfield(simoptions,'EiidShockFnParamNames')
                EiidShockFnParamsVec=CreateVectorFromParams(Parameters, simoptions.EiidShockFnParamNames,jj);
                EiidShockFnParamsCell=cell(length(EiidShockFnParamsVec),1);
                for ii=1:length(EiidShockFnParamsVec)
                    EiidShockFnParamsCell(ii,1)={EiidShockFnParamsVec(ii)};
                end
                [~,pi_e]=simoptions.EiidShockFn(EiidShockFnParamsCell{:});
            else
                [~,pi_e]=simoptions.EiidShockFn(jj);
            end
            pi_e_J(:,jj)=gather(pi_e);
        end
    else
        % This is just so that it makes things easier below because I can
        % take it as given that pi_e_J and e_grid_J exist
        pi_e_J=zeros(N_e,N_j);
        for jj=1:N_j
            pi_e_J(:,jj)=simoptions.pi_e;
        end
    end
end

% Identify the age-dependent parameters so that we can easily use just the
% parts relevant to the treatment ages (might be needed due to age-dependent z or e set up as functions)
AgeDepParams=struct();
paramnames=fieldnames(Parameters);
for nn=1:length(paramnames)
    if length(Parameters.(paramnames{nn}))==N_j
        AgeDepParams.(paramnames{nn})=Parameters.(paramnames{nn});
    end
end
agedepparamnames=fieldnames(AgeDepParams);

%%

for j_p=TreatmentAgeRange(1):TreatmentAgeRange(2)
    % Pull the appropriate initial distribution of agents
    if N_ze==0
        jequaloneDistKron=reshape(StationaryDist_Control(:,j_p),[N_a,1]);
        Policy_aprime_treat=Policy_aprime(:,j_p:j_p+TreatmentDuration-1); % (N_a, TreatmentDuration)
    else
        jequaloneDistKron=reshape(StationaryDist_Control(:,:,j_p),[N_a*N_ze,1]);
        if N_z>0 && N_e>0 % z and e
            Policy_aprime_treat=Policy_aprime(:,:,:,j_p:j_p+TreatmentDuration-1); % (N_a, N_z, N_e, TreatmentDuration)
        else % just z, or just e
            Policy_aprime_treat=Policy_aprime(:,:,j_p:j_p+TreatmentDuration-1); % (N_a, N_z/N_e, TreatmentDuration)
        end
    end
    % Normalize the mass of this initial distribution to one
    jequaloneDistKron=jequaloneDistKron./sum(jequaloneDistKron(:));

    % Replace all age dependent parameters with those required
    for nn=1:length(agedepparamnames)
        temp=AgeDepParams.(agedepparamnames{nn});
        Parameters.(agedepparamnames{nn})=temp(j_p:j_p+TreatmentDuration-1);
    end
    % Replace age weights with the appropriate age weights.
    Parameters.(AgeWeightParamNames{1})=ones(1,TreatmentDuration)/TreatmentDuration; % Note: This is ones() because it is inside the j_p loop. It is not the final age weights of the treatment group. (This is effectively assuming zero attrition in the field experiment.)

    % Create the agent dist for the current j_p
    if N_ze==0
        StationaryDist_treatment(:,:,j_p-TreatmentAgeRange(1)+1)=StationaryDist_FHorz_Iteration_noz_raw(jequaloneDistKron,AgeWeightParamNames,Policy_aprime_treat,N_a,TreatmentDuration,Parameters,simoptions.gpusparse);
    else
        if N_z>0
            simoptions.pi_z_J=pi_z_J(:,:,j_p:j_p+TreatmentDuration);
        end
        if N_e>0
            simoptions.pi_e_J=pi_e_J(:,j_p:j_p+TreatmentDuration);
        end
        if N_e==0
            StationaryDist_treatment(:,:,:,j_p)=reshape(StationaryDist_FHorz_Iteration_raw(jequaloneDistKron,AgeWeightParamNames,Policy_aprime_treat,N_a,N_z,TreatmentDuration,pi_z_J,Parameters,simoptions.gpusparse),[N_a,N_z,TreatmentDuration]);
        elseif N_z==0
            StationaryDist_treatment(:,:,:,j_p)=reshape(StationaryDist_FHorz_Iteration_noz_e_raw(jequaloneDistKron,AgeWeightParamNames,Policy_aprime_treat,N_a,N_e,TreatmentDuration,pi_e_J,Parameters,simoptions.gpusparse),[N_a,N_e,TreatmentDuration]); % e but no z
        else
            StationaryDist_treatment(:,:,:,j_p)=reshape(StationaryDist_FHorz_Iteration_e_raw(jequaloneDistKron,AgeWeightParamNames,Policy_aprime_treat,N_a,N_z,N_e,TreatmentDuration,pi_z_J,pi_e_J,Parameters,simoptions.gpusparse),[N_a,N_z*N_e,TreatmentDuration]);
        end
    end

end

% UnKron the output
if simoptions.outputkron==0
    if N_z>0 && N_e>0
        StationaryDist_treatment=reshape(StationaryDist_treatment,[n_a,n_z,n_e,TreatmentDuration,TreatmentAgeRange(2)-TreatmentAgeRange(1)+1]);
    elseif N_z>0
        StationaryDist_treatment=reshape(StationaryDist_treatment,[n_a,n_z,TreatmentDuration,TreatmentAgeRange(2)-TreatmentAgeRange(1)+1]);
    elseif N_e>0
        StationaryDist_treatment=reshape(StationaryDist_treatment,[n_a,n_e,TreatmentDuration,TreatmentAgeRange(2)-TreatmentAgeRange(1)+1]);
    else
        StationaryDist_treatment=reshape(StationaryDist_treatment,[n_a,TreatmentDuration,TreatmentAgeRange(2)-TreatmentAgeRange(1)+1]);
    end
end

end
