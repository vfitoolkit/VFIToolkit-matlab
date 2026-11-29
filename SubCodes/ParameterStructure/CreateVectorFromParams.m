function VectorOfParamValues=CreateVectorFromParams(Parameters,ParamNames,index1,index2)
%
% VectorOfParamValues=CreateVectorFromParams(Parameters,ParamNames)
% VectorOfParamValues=CreateVectorFromParams(Parameters,ParamNames,index1)
% VectorOfParamValues=CreateVectorFromParams(Parameters,ParamNames,index1,index2)
%
% CreateVectorFromParams looks in structure called 'Parameters' and
% then creates a row vector containing the values of it's fields that
% correspond to those field names in ParamNames (and in the order
% given by ParamNames)
%
% Some parameters are stored in the Parameters structure as vectors or
% matrices (eg., because the parameter values depends on age). In these
% cases 'index1' (and 'index2') can be used to specify which is the relevant element.
%
% A name that is not a field of Parameters is an error (it used to be a warning, with the
% parameter then silently set to zero).


nParams=length(ParamNames);

VectorOfParamValues=zeros(1,nParams);
if nargin==2
    for pp=1:nParams
        if ~isfield(Parameters,ParamNames{pp})
            error(['Failed to find parameter ',ParamNames{pp}])
        end
        VectorOfParamValues(pp)=gather(Parameters.(ParamNames{pp}));
    end
elseif nargin==3
    for pp=1:nParams
        if ~isfield(Parameters,ParamNames{pp})
            error(['Failed to find parameter ',ParamNames{pp}])
        end
        temp=gather(Parameters.(ParamNames{pp}));
        if isscalar(temp) % Some parameters will depend on the index, some will not.
            VectorOfParamValues(pp)=temp;
        else
            VectorOfParamValues(pp)=temp(index1);
        end
    end
elseif nargin==4
    for pp=1:nParams
        if ~isfield(Parameters,ParamNames{pp})
            error(['Failed to find parameter ',ParamNames{pp}])
        end
        temp=gather(Parameters.(ParamNames{pp}));
        if isscalar(temp) % parameter is scalar, so just store it
            VectorOfParamValues(pp)=temp;
        elseif numel(temp)>length(temp) % Some parameters will depend on both index1 and index2
            VectorOfParamValues(pp)=temp(index1,index2);
        elseif size(temp,1)==length(temp) % Some parameters will depend only on index1.
            VectorOfParamValues(pp)=temp(index1);
        elseif size(temp,2)==length(temp) % Some parameters will depend only on index2.
            VectorOfParamValues(pp)=temp(1,index2);
        end
    end
end

end
