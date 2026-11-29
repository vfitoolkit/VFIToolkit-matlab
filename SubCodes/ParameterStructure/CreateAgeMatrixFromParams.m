function AgeMatrixOfParamValues=CreateAgeMatrixFromParams(Parameters,ParamNames,N_j)
%
% AgeMatrixOfParamValues=CreateAgeMatrixFromParams(Parameters,ParamNames,N_j)
%
% CreateAgeMatrixFromParams looks in structure called 'Parameters' and
% then creates a matrix with each column contains the values of it's fields that
% correspond to those field names in ParamNames (and in the order
% given by ParamNames) and each row is a different age (j).

nParams=length(ParamNames);

AgeMatrixOfParamValues=zeros(N_j,nParams);
for pp=1:nParams
    if ~isfield(Parameters,ParamNames{pp})
        error(['Failed to find parameter ',ParamNames{pp}])
    end
    temp=gather(Parameters.(ParamNames{pp}));
    AgeMatrixOfParamValues(:,pp)=reshape(temp,[length(temp),1]).*ones(N_j,1);
    % Note, if parameter depends on age this is just the column vector, if parameter does not depend on age then this turns it into a constant valued column vector
end


end
