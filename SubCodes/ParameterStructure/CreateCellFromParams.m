function CellOfParamValues=CreateCellFromParams(Parameters,ParamNames,index1,index2)
%
% CellOfParamValues=CreateCellFromParams(Parameters,ParamNames)
% CellOfParamValues=CreateCellFromParams(Parameters,ParamNames,index1)
% CellOfParamValues=CreateCellFromParams(Parameters,ParamNames,index1,index2)
%
% CreateCellFromParams looks in structure called 'Parameters' and
% then creates a cell containing the values of it's fields that
% correspond to those field names in ParamNames (and in the order
% given by ParamNames)
%
% Some parameters are stored in the Parameters structure as vectors or
% matrices (eg., because the parameter values depends on age). In these
% cases 'index1' (and 'index2') can be used to specify which is the relevant element.
%
% Each value is stored as double(value): the same class that CreateVectorFromParams produced (it
% writes into zeros(1,n)), so a single or integer parameter gives the same answers as before.
% There is no gather: a cell has no single-class constraint, so each value stays on whatever
% device it is on. Moving parameters between CPU and GPU is decided by the entry functions,
% which know vfoptions.parallel.

if isempty(ParamNames)
    CellOfParamValues=cell(0);
    return
end

nParams=length(ParamNames);

CellOfParamValues=cell(1,nParams);
if nargin==2
    for pp=1:nParams
        if ~isfield(Parameters,ParamNames{pp})
            error(['Failed to find parameter ',ParamNames{pp}])
        end
        CellOfParamValues{pp}=double(Parameters.(ParamNames{pp}));
    end
elseif nargin==3
    for pp=1:nParams
        if ~isfield(Parameters,ParamNames{pp})
            error(['Failed to find parameter ',ParamNames{pp}])
        end
        temp=Parameters.(ParamNames{pp});
        if isscalar(temp) % Some parameters will depend on the index, some will not.
            CellOfParamValues{pp}=double(temp);
        else
            CellOfParamValues{pp}=double(temp(index1));
        end
    end
elseif nargin==4
    for pp=1:nParams
        if ~isfield(Parameters,ParamNames{pp})
            error(['Failed to find parameter ',ParamNames{pp}])
        end
        temp=Parameters.(ParamNames{pp});
        if isscalar(temp) % parameter is scalar, so just store it
            CellOfParamValues{pp}=double(temp);
        elseif numel(temp)>length(temp) % Some parameters will depend on both index1 and index2
            CellOfParamValues{pp}=double(temp(index1,index2));
        elseif size(temp,1)==length(temp) % Some parameters will depend only on index1.
            CellOfParamValues{pp}=double(temp(index1));
        elseif size(temp,2)==length(temp) % Some parameters will depend only on index2.
            CellOfParamValues{pp}=double(temp(1,index2));
        end
    end
end


end
