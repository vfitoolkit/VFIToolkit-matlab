function output = getIMFData(database_id, series_code, observation_start, observation_end, vintage_id)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
% Easiest way to use:
% https://data.imf.org/en/Data-Explorer
% Navigate to data you want, click (i) info button on left of the variable
% and it will say something like "AUS.NETAL_P.NIIP.USD.A"
% This is the series_code. The Data Explorer URL contains the database_id,
% e.g. datasetUrn=IMF.STA:IIP(13.0.0) means database_id='IIP'.
% So that is all the info we need to use getIMFData to pull the same data:
%   output=getIMFData('IIP','AUS.NETAL_P.NIIP.USD.A')
%
% Some examples:
%   Net International Investment Position, Australia, USD, annual
%     getIMFData('IIP','AUS.NETAL_P.NIIP.USD.A')
%   GDP, Australia, current prices, domestic currency, annual
%     getIMFData('ANEA','AUS.B1GQ.V.XDC.A')
%   (National accounts are 'ANEA' for annual and 'QNEA' for quarterly, there is no 'NEA')
%   GDP in USD from the World Economic Outlook (WEO codes have only three parts)
%     getIMFData('WEO','AUS.NGDPD.A')
%   CPI, USA, all items, index, monthly, from 2020-01 to 2020-12
%     getIMFData('CPI','USA.CPI._T.IX.M','2020-01-01','2020-12-31')
%
% If the only input is the database_id='' the output lists all the
% datasets (with the IMF department/agency that maintains them), and the
% 3-letter country codes (with county names), and the frequency values
% (monthly, quarterly, annual,etc.).
%
% If the only input is a database_id, e.g. getIMFData('WEO'), the output
% lists the variables in that database: output.SeriesCodeFormat says what
% the parts of a series_code are (e.g., 'COUNTRY.INDICATOR.FREQUENCY'), and
% for each part there is a table of the codes that appear in that database
% together with their names (e.g., output.INDICATOR for WEO). It also lists
% the vintages of that database (output.Vintages), and the period covered.
%
% database_id: supports essentially all IMF databases, including
% Balance of Payments (BOP), International Investment Position (IIP),
% National Economic Accounts (ANEA, QNEA), World Economic Outlook (WEO),
% Consumer Price Index (CPI), International Trade in Goods (IMTS, formerly DOT),
% Portfolio Investment Positions (PIP, formerly CPIS), Financial Soundness Indicators (FSIBSIS),
% Government Finance Statistics (GFS_COFOG, GFS_BS, QGFS, etc.), and many more.
% (Note: the old International Financial Statistics (IFS) database no longer
% exists, its contents are now split across MFS_*, ER, CPI, QNEA, IL, etc.)
%
% -----------
% Inputs:
%  - database_id: name of the IMF database, e.g. 'BOP' or 'ANEA'
%  - series_code: the code for the data series, as given by the (i) info
%      button in IMF Data Explorer, e.g., 'AUS.NETAL_P.NIIP.USD.A'
%      The number of parts (separated by .) differs across databases, e.g.,
%      WEO has three (country.indicator.frequency), IIP has five.
%
% Optional Inputs:
%  - If you do not input observation_start and observation_end you will be
%    given data for all available dates. Equivalently, set
%    observation_start=[], and similarly for observation_end=[].
%    Dates are 'yyyy-mm-dd' (e.g., '2015-01-01') or just a year 'yyyy' (e.g., '2015').
%    A year as observation_start means from the start of that year, a year as
%    observation_end means to the end of that year.
%  - To access vintage data you need to include a 'vintage_id'. This is a
%    string with the year and month of the vintage, e.g., '2025M10' or
%    '2025-10' for the October 2025 vintage. e.g.,
%      getIMFData('WEO','AUS.NGDPD.A',[],[],'2025M10')
%    (The IMF stores each vintage as a separate database, e.g., 'WEO_2025_OCT_VINTAGE'.
%    Use getIMFData('WEO') to see which vintages exist. Only recent
%    vintages are available, and only for some databases.)
%
% I have deliberately made it so that the actual output is similar to that
% from getFredData().
% In particular, the dates are in output.Dates and the data are in output.Data
%
% Some examples of usage can be found on my website, or on my github.
%
% 2019, updated for new IMF API in 2025
% Robert Kirkby
% robertdkirkby.com
% Special thanks to Mikhail Nicolaev for implementing the GFS databases (in a previous version).
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%
%
% Connects to IMF database and retrieves the data series identified.
%
% Three websites I found useful to figure out the 'codes' for making a request
% https://datasupport.imf.org/knowledge?id=knowledge_category&sys_kb_id=967337049388ea50102cf4647aba1024&category_id=4e49be7c1b6391903dba646fbd4bcb00
% https://data.imf.org/en/Resource-Pages/IMF-API
% https://portal.api.imf.org/api-details#api=idata-sdmx-api-3-0&operation=get-data-context-agencyid-resourceid-version-key
%
% Use regular IMF Data Explorer website to find the data you want
% https://data.imf.org/en/Data-Explorer
% and just copy the series info from there to use in getIMFData() command.
%
%%%%%


output=struct();


%% If you set only one input, and it is empty, then returns a list of all the relevant IMF databases
% As well as the info about country codes and frequency codes
if nargin==1 && isempty(database_id)

    % Names and ID codes for all the databases
    JSONdata = webread('https://api.imf.org/external/sdmx/3.0/structure/dataflow');
    % Some databases have no description, and then webread returns the
    % dataflows as a cell array (when all have the same fields it is a struct array).
    % So convert to a cell array either way, and loop over it.
    dataflows=JSONdata.data.dataflows;
    if isstruct(dataflows)
        dataflows=num2cell(dataflows);
    end
    output.DatabaseIDs=table('Size',[length(dataflows),4],'VariableTypes',{'string','string','string','string'});
    output.DatabaseIDs.Properties.VariableNames = ["Database ID","Database Name","Description","Agency"];
    for ii=1:length(dataflows)
        output.DatabaseIDs(ii,1)={dataflows{ii}.id};
        output.DatabaseIDs(ii,2)={dataflows{ii}.name};
        if isfield(dataflows{ii},'description')
            output.DatabaseIDs(ii,3)={dataflows{ii}.description};
        else
            output.DatabaseIDs(ii,3)={''};
        end
        output.DatabaseIDs(ii,4)={dataflows{ii}.agencyID};
    end

    % Country Codes
    JSONdata_countries = webread('https://api.imf.org/external/sdmx/3.0/structure/codelist/IMF/CL_COUNTRY');
    countrycodes={JSONdata_countries.data.codelists.codes};
    countrycodes=countrycodes{1};
    output.CountryCodes=table('Size',[length(countrycodes),2],'VariableTypes',{'string','string'});
    output.CountryCodes.Properties.VariableNames = ["Country Code","Country Name"];
    for ii=1:length(countrycodes)
        output.CountryCodes(ii,1)={countrycodes{ii}.id};
        output.CountryCodes(ii,2)={countrycodes{ii}.name};
    end


    % Frequency Codes (e.g., weekly, monthly)
    JSONdata_frequencies= webread('https://api.imf.org/external/sdmx/3.0/structure/codelist/IMF/CL_FREQ');
    freqcodes={JSONdata_frequencies.data.codelists.codes};
    freqcodes=freqcodes{1};
    output.FrequencyCodes=table('Size',[length(freqcodes),2],'VariableTypes',{'string','string'});
    output.FrequencyCodes.Properties.VariableNames = ["Freq. Code","Frequency"];
    for ii=1:length(freqcodes)
        output.FrequencyCodes(ii,1)={freqcodes(ii).id};
        output.FrequencyCodes(ii,2)={freqcodes(ii).name};
    end

    return
end

%% IMF docs explaining the API are:
% https://portal.api.imf.org/api-details#api=idata-sdmx-api-3-0&operation=get-data-context-agencyid-resourceid-version-key
%
% Explains that a 'Data Query' is formatted as,
% https://api.imf.org/external/sdmx/3.0/data/{context}/{agencyID}/{resourceID}/{version}/{key}[?c][&updatedAfter][&firstNObservations][&lastNObservations][&dimensionAtObservation][&attributes][&measures][&includeHistory][&asOf]
% where {} are the required inputs, and [] the optional inputs.
%
% Apparently this is based on a data protocol called the SDMX 3.0 API
% (https://sdmx.org/) which is used by IMF, UN, World Bank, ECB, OECD and
% more, so maybe can easily adapt this command for those resources?

%% The agencyID is the IMF department that maintains the database
% (e.g., IMF.STA for Statistics, IMF.RES for Research which does WEO,
% IMF.FAD for Fiscal Affairs). Look it up from the list of all databases.
JSONdataflows = webread('https://api.imf.org/external/sdmx/3.0/structure/dataflow?detail=allstubs');
% webread returns the dataflows as a struct array if all have the same
% fields, and otherwise as a cell array. So convert to a cell array either way.
dataflows=JSONdataflows.data.dataflows;
if isstruct(dataflows)
    dataflows=num2cell(dataflows);
end
databaselist=cell(length(dataflows),1);
databaseagency=cell(length(dataflows),1);
for ii=1:length(dataflows)
    databaselist{ii}=dataflows{ii}.id;
    databaseagency{ii}=dataflows{ii}.agencyID;
end
if ~any(strcmp(databaselist,database_id))
    error(['getIMFData: database_id ''',database_id,''' is not an IMF database (use getIMFData('''') to list all databases; e.g., national accounts are ''ANEA'' and ''QNEA'', not ''NEA'')'])
end

%% Vintages: the IMF stores each vintage as a separate database, named <database_id>_<yyyy>_<MONTH>_VINTAGE
% where MONTH is sometimes three letters (e.g., OCT) and sometimes the full name (e.g., SEPTEMBER)
vintagelist={};
for ii=1:length(databaselist)
    if ~isempty(regexp(databaselist{ii},['^',database_id,'_\d{4}_[A-Z]+_VINTAGE$'],'once'))
        vintagelist{end+1,1}=databaselist{ii};
    end
end
database_id_full=database_id;
if nargin==5
    if ~isempty(vintage_id)
        % vintage_id is 'yyyyMmm' or 'yyyy-mm' (e.g., '2025M10' or '2025-10')
        vintage_year=vintage_id(1:4);
        vintage_month=str2double(vintage_id(6:end));
        if isnan(vintage_month) || vintage_month<1 || vintage_month>12
            error(['getIMFData: vintage_id ''',vintage_id,''' should be year and month, e.g., ''2025M10'' or ''2025-10'''])
        end
        monthnames3={'JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC'};
        monthnamesfull={'JANUARY','FEBRUARY','MARCH','APRIL','MAY','JUNE','JULY','AUGUST','SEPTEMBER','OCTOBER','NOVEMBER','DECEMBER'};
        vintage_id_3=[database_id,'_',vintage_year,'_',monthnames3{vintage_month},'_VINTAGE'];
        vintage_id_full=[database_id,'_',vintage_year,'_',monthnamesfull{vintage_month},'_VINTAGE'];
        if any(strcmp(databaselist,vintage_id_3))
            database_id_full=vintage_id_3;
        elseif any(strcmp(databaselist,vintage_id_full))
            database_id_full=vintage_id_full;
        elseif isempty(vintagelist)
            error(['getIMFData: there are no vintages of the ',database_id,' database'])
        else
            error(['getIMFData: there is no ',vintage_id,' vintage of the ',database_id,' database, the vintages are: ',strjoin(vintagelist',', ')])
        end
    end
end
dbindex=find(strcmp(databaselist,database_id_full));

%% If the only input is the database_id, list the variables in that database
if nargin==1
    str_agencyID=databaseagency{dbindex};
    output.Database=database_id;
    output.Agency=str_agencyID;

    % The dataflow says which data structure definition (DSD) the database uses
    JSONdataflow=webread(['https://api.imf.org/external/sdmx/3.0/structure/dataflow/',str_agencyID,'/',database_id,'/+']);
    output.DatabaseName=JSONdataflow.data.dataflows(1).name;
    % structure is like 'urn:sdmx:org.sdmx.infomodel.datastructure.DataStructure=IMF.RES:DSD_WEO(9.0.0)'
    temp=extractAfter(JSONdataflow.data.dataflows(1).structure,'=');
    dsd_agency=extractBefore(temp,':');
    dsd_id=extractBetween(temp,':','(');
    dsd_version=extractBetween(temp,'(',')');
    % Get the DSD, with the concept schemes that it uses (references=children)
    JSONdsd=webread(['https://api.imf.org/external/sdmx/3.0/structure/datastructure/',dsd_agency,'/',dsd_id{1},'/',strrep(dsd_version{1},'+','%2B'),'?references=children']);

    % The dimensions of the DSD are the parts of the series_code (in order)
    dims=JSONdsd.data.dataStructures(1).dataStructureComponents.dimensionList.dimensions;
    if isstruct(dims) % webread gives a struct array if all have the same fields, otherwise a cell array
        dims=num2cell(dims);
    end

    % Each dimension is a 'concept', and the concept says which codelist contains the codes for that dimension.
    % Concepts are identified as agency:conceptscheme.concept
    conceptkeys={};
    conceptcodelists={};
    conceptschemes=JSONdsd.data.conceptSchemes;
    if isstruct(conceptschemes)
        conceptschemes=num2cell(conceptschemes);
    end
    for ii=1:length(conceptschemes)
        concepts=conceptschemes{ii}.concepts;
        if isstruct(concepts)
            concepts=num2cell(concepts);
        end
        for jj=1:length(concepts)
            conceptkeys{end+1}=[conceptschemes{ii}.agencyID,':',conceptschemes{ii}.id,'.',concepts{jj}.id];
            conceptcodelists{end+1}='';
            if isfield(concepts{jj},'coreRepresentation')
                if isfield(concepts{jj}.coreRepresentation,'enumeration')
                    conceptcodelists{end}=concepts{jj}.coreRepresentation.enumeration;
                end
            end
        end
    end

    % Availability says which codes actually appear in the database (codelists often contain many more codes)
    JSONavail=webread(['https://api.imf.org/external/sdmx/3.0/availability/dataflow/',str_agencyID,'/',database_id,'/+/*/*']);
    availcomponents=JSONavail.data.dataConstraints(1).cubeRegions(1).components;
    if isstruct(availcomponents)
        availcomponents=num2cell(availcomponents);
    end
    availids=cell(length(availcomponents),1);
    for ii=1:length(availcomponents)
        availids{ii}=availcomponents{ii}.id;
    end
    annotations=JSONavail.data.dataConstraints(1).annotations;
    for ii=1:length(annotations)
        if strcmp(annotations(ii).id,'time_period_start')
            output.TimePeriodStart=annotations(ii).title;
        elseif strcmp(annotations(ii).id,'time_period_end')
            output.TimePeriodEnd=annotations(ii).title;
        end
    end

    dimids=cell(1,length(dims));
    for ii=1:length(dims)
        dimids{ii}=dims{ii}.id;
        % Find the codelist for this dimension
        % conceptIdentity is like 'urn:sdmx:org.sdmx.infomodel.conceptscheme.Concept=IMF.RES:CS_WEO(4.0+.0).INDICATOR', drop the version to match the concept keys
        conceptkey=regexprep(extractAfter(dims{ii}.conceptIdentity,'='),'\(.*\)','');
        codelisturn=conceptcodelists{strcmp(conceptkeys,conceptkey)};
        if isfield(dims{ii},'localRepresentation') % a dimension can overrule the codelist of the concept
            if isfield(dims{ii}.localRepresentation,'enumeration')
                codelisturn=dims{ii}.localRepresentation.enumeration;
            end
        end
        % codelisturn is like 'urn:sdmx:org.sdmx.infomodel.codelist.Codelist=IMF.RES:CL_WEO_INDICATOR(2.0+.0)'
        temp=extractAfter(codelisturn,'=');
        cl_agency=extractBefore(temp,':');
        cl_id=extractBetween(temp,':','(');
        cl_version=extractBetween(temp,'(',')');
        JSONcodelist=webread(['https://api.imf.org/external/sdmx/3.0/structure/codelist/',cl_agency,'/',cl_id{1},'/',strrep(cl_version{1},'+','%2B')]);
        codes=JSONcodelist.data.codelists(1).codes;
        if isstruct(codes)
            codes=num2cell(codes);
        end
        codeids=cell(length(codes),1);
        codenames=cell(length(codes),1);
        for jj=1:length(codes)
            codeids{jj}=codes{jj}.id;
            codenames{jj}=codes{jj}.name;
        end

        % Keep only the codes that appear in the database
        availvalues=availcomponents{strcmp(availids,dimids{ii})}.values;
        availcodes={availvalues.value}';
        availnames=cell(length(availcodes),1);
        for jj=1:length(availcodes)
            cc=find(strcmp(codeids,availcodes{jj}),1);
            if isempty(cc)
                availnames{jj}='';
            else
                availnames{jj}=codenames{cc};
            end
        end
        output.(dimids{ii})=table(string(availcodes),string(availnames),'VariableNames',["Code","Name"]);
    end
    output.SeriesCodeFormat=strjoin(dimids,'.');
    output.Vintages=vintagelist;

    return
end

%% Set up the data request based on the inputs
str_context='dataflow';
str_agencyID=databaseagency{dbindex};
str_resourceID=database_id_full;% resource ID will be the database the user asked for (or the vintage of it)
str_version='+'; % the latest stable version (I should make it an option for the user to overwrite this)
str_key=series_code; % The key is the series code from IMF Data Explorer, e.g., 'AUS.NETAL_P.NIIP.USD.A'

str_root=['https://api.imf.org/external/sdmx/3.0/data/',str_context,'/',str_agencyID,'/',str_resourceID,'/',str_version,'/'];

str_request=[str_root,str_key];

%% Dates: the filter is c[TIME_PERIOD]=ge:yyyy-mm-dd+le:yyyy-mm-dd
% Note: the IMF API needs full yyyy-mm-dd dates, if you just give a year it
% silently ignores the filter (or returns no data at all).
str_start='';
str_end='';
if nargin>=3
    if ~isempty(observation_start)
        if length(observation_start)==4 % just a year
            str_start=[observation_start,'-01-01'];
        else
            str_start=observation_start;
        end
    end
end
if nargin>=4
    if ~isempty(observation_end)
        if length(observation_end)==4 % just a year
            str_end=[observation_end,'-12-31'];
        else
            str_end=observation_end;
        end
    end
end
if ~isempty(str_start) && ~isempty(str_end)
    str_request=[str_request,'?c%5BTIME_PERIOD%5D=ge:',str_start,'%2Ble:',str_end]; % %5B and %5D are [ and ], %2B is +
elseif ~isempty(str_start)
    str_request=[str_request,'?c%5BTIME_PERIOD%5D=ge:',str_start];
elseif ~isempty(str_end)
    str_request=[str_request,'?c%5BTIME_PERIOD%5D=le:',str_end];
end

options = weboptions("ContentType","json"); % this line is not really needed, just here so we can see we are getting JSON
JSONdata = webread(str_request,options);

% JSONdata.meta is empty
% JSONdata.data is a rather odd structure, but data is buried in there

%% Data is in JSONdata, now parse it into something easier to use
% If there is no data, warn and return empty Data and Dates (rather than error, so that you can loop over, e.g., countries)
if ~isfield(JSONdata.data.dataSets,'series')
    warning(['getIMFData: there is no data for series_code ''',series_code,''' in the ',database_id_full,' database (use getIMFData(''',database_id,''') to list the codes in that database), have returned empty Data and Dates'])
    output.Data=nan(0,1);
    output.Dates=NaT(0,1);
    output.DataSeriesID=str_key;
    return
end
vlist=fieldnames(JSONdata.data.dataSets.series); % is singular as long as you are not using wildcard entries
if length(vlist)>1
    error('getIMFData: your series_code matches more than one data series (wildcards, or empty parts of the series_code, are not supported)')
end
if isempty(JSONdata.data.structures.dimensions.observation.values)
    % IMF sometimes has a series with no observations (e.g., BOP has series in domestic currency, XDC, but the observations are only in USD)
    warning(['getIMFData: series_code ''',series_code,''' exists in the ',database_id_full,' database but has no observations (for the dates requested), have returned empty Data and Dates. (Often another unit has the data, e.g., USD instead of XDC)'])
    output.Data=nan(0,1);
    output.Dates=NaT(0,1);
    output.DataSeriesID=str_key;
    return
end
dates={JSONdata.data.structures.dimensions.observation.values.value}';
nperiods=length(dates);
output.Data=nan(nperiods,1);
temp=JSONdata.data.dataSets.series.(vlist{1}).observations;
obsnames=fieldnames(temp); % For whatever reason, the JSON is set up to have each observation in a separate field, named x0, x1, ... (the number is the index into dates, counting from zero)
for ii=1:length(obsnames)
    temp_ii=temp.(obsnames{ii}); % a cell, first is value, the others are attributes
    output.Data(str2double(obsnames{ii}(2:end))+1)=str2double(temp_ii{1});
end

% Dates come as 'yyyy' (annual), 'yyyy-Ss' (half-yearly), 'yyyy-Qq' (quarterly), 'yyyy-Mmm' (monthly)
output.Dates=NaT(nperiods,1);
for ii=1:nperiods
    if length(dates{ii})==4
        output.Dates(ii)=datetime(str2double(dates{ii}),1,1);
    elseif length(dates{ii})==7 && strcmp(dates{ii}(5:6),'-S')
        output.Dates(ii)=datetime(str2double(dates{ii}(1:4)),6*(str2double(dates{ii}(7))-1)+1,1);
    elseif length(dates{ii})==7 && strcmp(dates{ii}(5:6),'-Q')
        output.Dates(ii)=datetime(str2double(dates{ii}(1:4)),3*(str2double(dates{ii}(7))-1)+1,1);
    elseif length(dates{ii})==8 && strcmp(dates{ii}(5:6),'-M')
        output.Dates(ii)=datetime(str2double(dates{ii}(1:4)),str2double(dates{ii}(7:8)),1);
    else
        error(['getIMFData: I have not yet implemented this frequency (date is ',dates{ii},'), email me so I fix it'])
    end
end

% Collect the ID for the data, should match what was input. This is half
% done as double-check, half so that the data id is stored alongside the
% data itself.
seriesdims=JSONdata.data.structures.dimensions.series;
output.DataSeriesID=seriesdims(1).values.id;
for ii=2:length(seriesdims)
    output.DataSeriesID=[output.DataSeriesID,'.',seriesdims(ii).values.id];
end
if ~strcmp(output.DataSeriesID,str_key)
    warning('DataSeriesID of the data does not seem to match the requested inputs')
end


end
