function [output, files] = getIPUMSdata(api_key, collection, varList, yearStart, yearEnd, ...
                                          sampleType, keepFiles, dataDir, jobname, options)
% Submit, poll, download and parse an IPUMS microdata extract via the
% IPUMS Extract API (v2). Blocking call: returns when the parsed data is
% in `output`.
%
% Currently supports collections 'cps' (IPUMS CPS) and 'census' (IPUMS
% USA: the decennial census samples and the American Community Survey);
% other IPUMS collections (e.g. 'ipumsi', 'atus') are stubs that will need
% their own sample-ID expander and parser.
%
% Inputs
%   api_key      IPUMS API key (required). Generate one at
%                  https://account.ipums.org/api_keys after creating a
%                  (free) IPUMS account. If empty, the function prints
%                  instructions and errors out.
%   collection   string: 'cps' (IPUMS CPS) or 'census' (IPUMS USA)
%   varList      cellstr of IPUMS variable mnemonics, e.g.
%                  {'YEAR','SEX','AGE','EDUC','WKSWORK1','UHRSWORKLY', ...
%                   'ASECWT','ASECFLAG'}
%   yearStart    integer survey-year lower bound, e.g. 1976
%   yearEnd      integer survey-year upper bound, e.g. 2008
%   sampleType   (optional) selects which samples to include.
%                For 'cps':
%                  'asec' (default) -> cps<yyyy>_03s
%                  'basic'          -> reserved for future
%                For 'census' (one sample per year in yearStart:yearEnd
%                that has one; years without a sample, e.g. 1890, are
%                skipped):
%                  'decennial' (default) -> the 1% national sample of each
%                       census year 1850-2000 (1970: Form 1 state sample,
%                       us1970a), plus the 2010 10% sample (the 2010 census
%                       had no long form, so it has basic demographics only)
%                  'decennial5' -> as 'decennial', but the 5% sample in the
%                       years that have one (1900, 1930, 1960, 1980, 1990,
%                       2000)
%                  'acs'  -> the 1-year American Community Survey,
%                       2000-2024 (us2000d, then us<yyyy>a)
%                  a cellstr of IPUMS USA sample IDs, e.g.
%                       {'us1970a','us1970b','us1990b'}, to choose the
%                       samples directly (yearStart/yearEnd are then only
%                       used in the extract description); the list of IDs is
%                       at https://usa.ipums.org/usa-action/samples/sample_ids
%   keepFiles    (optional) 0 (default) deletes the downloaded data and
%                metadata files after parsing; 1 leaves them on disk
%   dataDir      (optional) folder to download into; defaults to pwd
%   jobname      (optional) filename stem under dataDir. Defaults to
%                  ipums_<collection>_<yyyymmdd>_<HHMMSS>
%   options      REQUIRED: options.datatype, 'rawdata' or 'randomize', passed with
%                the rest of options to ImportCPSdata, which parses the download
%                (see ImportCPSdata for 'randomize' and its other options).
%                Checked before anything is submitted to IPUMS.
%
% Outputs
%   output       struct with one field per requested IPUMS variable, each
%                holding .value (Nx1 double), .label, .valuelabel. Matches
%                the layout returned by ImportCPSdata, so it is a drop-in
%                replacement at the call site.
%   files        struct with .dat, .sps_txt, and (if kept) .dat_gz paths,
%                so the user can re-parse later without re-pulling.
%
% Notes
%   The poll interval defaults to 5 minutes and the maximum wait to 3
%   hours. Override by editing the constants below if your extract is
%   tiny or huge.

%% ------------------------------------------------------------------
%  Constants
%% ------------------------------------------------------------------
apiBase          = 'https://api.ipums.org';
apiVersion       = '2';
pollIntervalSec  = 300;                                   % 5 minutes
maxWaitMin       = 180;                                   % 3 hours
httpTimeoutSec   = 60;                                    % per API call
downloadTimeoutSec = 600;                                 % per file download

%% ------------------------------------------------------------------
%  Input defaults and validation
%% ------------------------------------------------------------------
if nargin<5
    error('getIPUMSdata: requires at least api_key, collection, varList, yearStart, yearEnd');
end
if nargin<6, sampleType = [];    end
% options.datatype must be set (checked here, before anything is submitted; ImportCPSdata checks the rest)
if nargin<10 || ~isstruct(options) || ~isfield(options,'datatype') || ~(ischar(options.datatype) || (isstring(options.datatype) && isscalar(options.datatype))) || ~any(strcmp(options.datatype,{'randomize','rawdata'}))
    error("getIPUMSdata: you must set options.datatype (10th input) to either 'randomize' or 'rawdata' (there is no default); it is passed to ImportCPSdata")
end
if nargin<7 || isempty(keepFiles),  keepFiles  = 0;         end
if nargin<8 || isempty(dataDir),    dataDir    = pwd;       end
if nargin<9 || isempty(jobname)
    jobname = sprintf('ipums_%s_%s', lower(collection), datestr(now,'yyyymmdd_HHMMSS'));
end

% Resolve the API key as the very first thing. If empty, print
% instructions on how to get one before erroring out.
if isstring(api_key), api_key = char(api_key); end
if isempty(api_key)
    fprintf('\n');
    fprintf('getIPUMSdata: no IPUMS API key was provided.\n');
    fprintf('\n');
    fprintf('  To use this function you need a (free) IPUMS API key:\n');
    fprintf('    1. Create or sign in to an IPUMS account at\n');
    fprintf('         https://uma.pop.umn.edu/usa/user/new\n');
    fprintf('       (the same account works for IPUMS CPS, USA, etc.)\n');
    fprintf('    2. Generate a key at\n');
    fprintf('         https://account.ipums.org/api_keys\n');
    fprintf('    3. Pass the key string as the first argument to\n');
    fprintf('         getIPUMSdata(api_key, collection, varList, ...)\n');
    fprintf('\n');
    error('getIPUMSdata: api_key is required (see instructions above).');
end

if ~ischar(collection) && ~isstring(collection)
    error('getIPUMSdata: collection must be a string');
end
collection = lower(char(collection));

if ~iscellstr(varList) && ~isstring(varList) %#ok<ISCLSTR>
    error('getIPUMSdata: varList must be a cellstr of IPUMS variable mnemonics');
end
varList = cellstr(varList);

if ~isnumeric(yearStart) || ~isnumeric(yearEnd) || yearStart>yearEnd
    error('getIPUMSdata: yearStart and yearEnd must be integers with yearStart<=yearEnd');
end

% apiCollection is the collection name the IPUMS API uses ('census' is IPUMS USA)
if strcmp(collection,'cps')
    apiCollection = 'cps';
    if isempty(sampleType), sampleType = 'asec'; end
elseif strcmp(collection,'census')
    apiCollection = 'usa';
    if isempty(sampleType), sampleType = 'decennial'; end
else
    error(['getIPUMSdata: collection ''%s'' is not yet supported ', ...
           '(only ''cps'' and ''census'' are wired up). Add a branch in expandSampleRange ', ...
           'and parseDownload to support a new IPUMS collection.'], collection);
end
if ischar(sampleType) || isstring(sampleType)
    sampleType = char(sampleType);
    sampleTypeLabel = sampleType;
elseif iscellstr(sampleType) && strcmp(collection,'census') %#ok<ISCLSTR>
    sampleTypeLabel = 'samples chosen directly';
else
    error('getIPUMSdata: sampleType must be a string (or, for ''census'', a cellstr of IPUMS USA sample IDs)');
end

if exist(dataDir,'dir')~=7
    mkdir(dataDir);
end

%% ------------------------------------------------------------------
%  Phase 1: build and submit the extract request
%% ------------------------------------------------------------------
sampleIds = expandSampleRange(collection, yearStart, yearEnd, sampleType);
if isempty(sampleIds)
    error('getIPUMSdata: no IPUMS samples in range %d-%d for collection %s / sampleType %s', ...
          yearStart, yearEnd, collection, sampleTypeLabel);
end

% Build the JSON body. We use jsonencode rather than letting webwrite
% serialise a struct so that empty objects render as {} (which IPUMS
% needs) and not as null.
body = struct();
body.description    = sprintf('getIPUMSdata %s %d-%d', collection, yearStart, yearEnd);
body.dataStructure.rectangular.on = 'P';
body.dataFormat     = 'fixed_width';
body.samples        = struct();
for ii=1:numel(sampleIds)
    body.samples.(sampleIds{ii}) = struct();
end
body.variables      = struct();
for ii=1:numel(varList)
    body.variables.(upper(varList{ii})) = struct();
end
jsonBody = jsonencode(body);

submitUrl = sprintf('%s/extracts?collection=%s&version=%s', apiBase, apiCollection, apiVersion);

fprintf('\n');
fprintf('getIPUMSdata: requesting an IPUMS %s extract\n', upper(collection));
fprintf('  samples:   %d (survey years %d-%d, %s: %s)\n', numel(sampleIds), yearStart, yearEnd, sampleTypeLabel, strjoin(sampleIds, ', '));
fprintf('  variables: %d (%s)\n', numel(varList), strjoin(varList, ', '));
fprintf('  jobname:   %s (saving to %s)\n', jobname, dataDir);
fprintf('Sending request to IPUMS...\n');
submitResp = httpSendJson(submitUrl, 'POST', jsonBody, api_key, httpTimeoutSec);

extractId = [];
if isfield(submitResp,'number'),  extractId = submitResp.number;
elseif isfield(submitResp,'id'),  extractId = submitResp.id;
end
if isempty(extractId)
    error('getIPUMSdata: submit response did not contain an extract id. Full response: %s', ...
          jsonencode(submitResp));
end
fprintf('Request has been sent to IPUMS (extract #%d). Waiting for the\n', extractId);
fprintf('dataset to be built on the IPUMS servers before retrieval; this\n');
fprintf('typically takes 5-30 minutes for a CPS extract. Will poll every\n');
fprintf('%d minutes for up to %d minutes total.\n', round(pollIntervalSec/60), maxWaitMin);

%% ------------------------------------------------------------------
%  Phase 2: poll until ready (blocking)
%% ------------------------------------------------------------------
statusUrl = sprintf('%s/extracts/%d?collection=%s&version=%s', ...
                    apiBase, extractId, apiCollection, apiVersion);
info = waitForExtract(statusUrl, api_key, pollIntervalSec, maxWaitMin, httpTimeoutSec);

%% ------------------------------------------------------------------
%  Phase 3: download the data and metadata files
%% ------------------------------------------------------------------
[dataUrl, metaUrl] = pickDownloadLinks(info);

datGzPath  = fullfile(dataDir, [jobname '.dat.gz']);
spsPath    = fullfile(dataDir, [jobname '.sps']);
spsTxtPath = fullfile(dataDir, [jobname '_sps.txt']);
datPath    = fullfile(dataDir, [jobname '.dat']);

fprintf('Downloading data file (.dat.gz) from IPUMS...\n');
downloadOne(dataUrl, datGzPath, api_key, downloadTimeoutSec);

fprintf('Downloading SPSS metadata file (.sps) from IPUMS...\n');
downloadOne(metaUrl, spsPath,   api_key, downloadTimeoutSec);

fprintf('Decompressing data file...\n');
gunzip(datGzPath, dataDir);                  % writes <jobname>.dat alongside .dat.gz
movefile(spsPath, spsTxtPath);               % rename .sps to _sps.txt so parser treats it as text

%% ------------------------------------------------------------------
%  Phase 4: parse into MATLAB
%% ------------------------------------------------------------------
fprintf('Parsing fixed-width data into MATLAB workspace...\n');
output = parseDownload(collection, fullfile(dataDir, jobname), options);

%% ------------------------------------------------------------------
%  Phase 5: cleanup unless keepFiles==1
%% ------------------------------------------------------------------
files = struct();
if keepFiles==1
    fprintf('Keeping downloaded files (keepFiles==1):\n');
    fprintf('  %s\n', datGzPath);
    fprintf('  %s\n', datPath);
    fprintf('  %s\n', spsTxtPath);
    files.dat     = datPath;
    files.sps_txt = spsTxtPath;
    files.dat_gz  = datGzPath;
else
    fprintf('Cleaning up downloaded files (set keepFiles=1 to retain them).\n');
    delete(datGzPath);
    delete(datPath);
    delete(spsTxtPath);
end

fprintf('getIPUMSdata: done. Returned struct has %d variables.\n', numel(fieldnames(output)));

end


% ====================================================================
%  Local helpers
% ====================================================================

function sampleIds = expandSampleRange(collection, yearStart, yearEnd, sampleType)
% Convert a (collection, year range, sampleType) into a cell array of
% IPUMS sample-ID strings. Each collection gets one branch.

sampleIds = {};
switch collection
    case 'cps'
        switch lower(sampleType)
            case 'asec'
                % ASEC samples are named cps<yyyy>_03s
                for yy = yearStart:yearEnd
                    sampleIds{end+1} = sprintf('cps%d_03s', yy); %#ok<AGROW>
                end
            case 'basic'
                error('getIPUMSdata: sampleType ''basic'' not yet implemented for CPS');
            otherwise
                error('getIPUMSdata: unknown sampleType ''%s'' for CPS', sampleType);
        end
    case 'census'
        % IPUMS USA sample IDs: us<year><letter>, see https://usa.ipums.org/usa-action/samples/sample_ids
        if iscellstr(sampleType) %#ok<ISCLSTR>
            sampleIds = sampleType(:)';
            return
        end
        % Columns: census year, 1% national sample, 5% sample ('' where there is none)
        censusSamples = {1850,'us1850a','';  1860,'us1860a','';  1870,'us1870a','';  1880,'us1880a','';
                         1900,'us1900k','us1900j';  1910,'us1910k','';  1920,'us1920a','';  1930,'us1930a','us1930b';
                         1940,'us1940a','';  1950,'us1950a','';  1960,'us1960a','us1960b';  1970,'us1970a','';
                         1980,'us1980b','us1980a';  1990,'us1990b','us1990a';  2000,'us2000g','us2000a';  2010,'us2010g',''};
        switch lower(sampleType)
            case {'decennial','decennial5'}
                for ii=1:size(censusSamples,1)
                    if censusSamples{ii,1}>=yearStart && censusSamples{ii,1}<=yearEnd
                        if strcmpi(sampleType,'decennial5') && ~isempty(censusSamples{ii,3})
                            sampleIds{end+1} = censusSamples{ii,3}; %#ok<AGROW>
                        else
                            sampleIds{end+1} = censusSamples{ii,2}; %#ok<AGROW>
                        end
                    end
                end
            case 'acs'
                % 1-year ACS: us2000d for 2000, then us<yyyy>a
                for yy = max(yearStart,2000):min(yearEnd,2024)
                    if yy==2000
                        sampleIds{end+1} = 'us2000d'; %#ok<AGROW>
                    else
                        sampleIds{end+1} = sprintf('us%da', yy); %#ok<AGROW>
                    end
                end
            otherwise
                error('getIPUMSdata: unknown sampleType ''%s'' for census (use ''decennial'', ''decennial5'', ''acs'', or a cellstr of sample IDs)', sampleType);
        end
    otherwise
        error('expandSampleRange: collection ''%s'' not implemented', collection);
end
end


function resp = httpSendJson(url, method, jsonBody, api_key, timeoutSec)
% POST/PUT a JSON body to the IPUMS API. Uses matlab.net.http rather
% than webwrite because the older webwrite/webread family silently
% strips the Authorization header on some MATLAB versions, which
% manifests as a server-side 401.
%
% Important: we set MessageBody.Payload to the raw UTF-8 bytes of
% jsonBody rather than passing jsonBody as the body argument to
% RequestMessage. The latter form makes matlab.net.http re-encode the
% string and wrap it in {"_json": "<string>"} when the Content-Type is
% application/json, which the IPUMS server then rejects with a 400
% complaining about the extra "_json" property.
authH = matlab.net.http.HeaderField('Authorization', api_key);
ctH   = matlab.net.http.HeaderField('Content-Type',  'application/json');
accH  = matlab.net.http.HeaderField('Accept',        'application/json');

body = matlab.net.http.MessageBody;
body.Payload = uint8(jsonBody);

req  = matlab.net.http.RequestMessage(method, [authH ctH accH], body);
opts = matlab.net.http.HTTPOptions('ConnectTimeout', timeoutSec);
respMsg = req.send(matlab.net.URI(url), opts);
resp = parseHttpResponse(respMsg, method, url);
end


function resp = httpGetJson(url, api_key, timeoutSec)
% GET a JSON resource from the IPUMS API. matlab.net.http path, same
% reasoning as in httpSendJson.
authH = matlab.net.http.HeaderField('Authorization', api_key);
accH  = matlab.net.http.HeaderField('Accept',        'application/json');
req   = matlab.net.http.RequestMessage('GET', [authH accH]);
opts  = matlab.net.http.HTTPOptions('ConnectTimeout', timeoutSec);
respMsg = req.send(matlab.net.URI(url), opts);
resp = parseHttpResponse(respMsg, 'GET', url);
end


function resp = parseHttpResponse(respMsg, method, url)
% Common response handler. Errors out with the URL, HTTP status, and
% any response body so 401s/422s from IPUMS show an actionable message.
statusCode = double(respMsg.StatusCode);

% Stringify the body once for both error reporting and (when needed)
% JSON decoding.
bodyStr = '';
if ~isempty(respMsg.Body) && ~isempty(respMsg.Body.Data)
    raw = respMsg.Body.Data;
    if ischar(raw) || isstring(raw)
        bodyStr = char(raw);
    elseif isnumeric(raw)
        bodyStr = native2unicode(uint8(raw(:)'), 'UTF-8');
    elseif isstruct(raw) || iscell(raw)
        bodyStr = jsonencode(raw);
    end
end

if statusCode < 200 || statusCode >= 300
    error('getIPUMSdata: %s %s -> HTTP %d %s\nResponse body: %s', ...
          method, url, statusCode, char(respMsg.StatusCode), bodyStr);
end

% Return MATLAB's already-parsed struct if Content-Type was JSON,
% otherwise decode the captured string.
if ~isempty(respMsg.Body) && isstruct(respMsg.Body.Data)
    resp = respMsg.Body.Data;
elseif ~isempty(bodyStr)
    resp = jsondecode(bodyStr);
else
    resp = struct();
end
end


function info = waitForExtract(statusUrl, api_key, pollIntervalSec, maxWaitMin, timeoutSec)
% Poll the status endpoint until the extract reaches 'completed', or
% error out on 'failed'/'canceled', or time out after maxWaitMin.

tStart = tic;
maxSeconds = maxWaitMin * 60;
firstPoll = true;
while true
    info = httpGetJson(statusUrl, api_key, timeoutSec);
    elapsedSec = round(toc(tStart));
    if ~isfield(info,'status')
        error('waitForExtract: response missing ''status'' field. Body: %s', jsonencode(info));
    end
    fprintf('  [%s] elapsed %s, IPUMS extract status: %s\n', ...
            datestr(now,'yyyy-mm-dd HH:MM:SS'), formatElapsed(elapsedSec), info.status);

    switch lower(info.status)
        case 'completed'
            fprintf('Extract is ready on IPUMS, downloading now.\n');
            return
        case {'failed','canceled','cancelled'}
            msg = '';
            if isfield(info,'errors'), msg = jsonencode(info.errors); end
            error('getIPUMSdata: extract ended with status ''%s''. Errors: %s', info.status, msg);
        case {'queued','started','produced','published'}
            % keep polling
        otherwise
            warning('getIPUMSdata: unrecognised status ''%s''; continuing to poll', info.status);
    end

    if elapsedSec > maxSeconds
        error('getIPUMSdata: extract still %s after %d minutes; giving up', ...
              info.status, maxWaitMin);
    end

    % First poll fires immediately so the user sees the initial state;
    % subsequent polls wait pollIntervalSec.
    if firstPoll
        firstPoll = false;
    end
    pause(pollIntervalSec);
end
end


function [dataUrl, metaUrl] = pickDownloadLinks(info)
% Read the data URL and the SPSS-metadata URL out of the extract info
% struct. IPUMS v2 puts these under info.downloadLinks; field names are
% camelCase but the exact spellings have moved around historically, so
% we try a couple of plausible names for each.
if ~isfield(info,'downloadLinks')
    error('pickDownloadLinks: response missing ''downloadLinks''');
end
links = info.downloadLinks;

dataUrl = pickField(links, {'data','dataFile','dataFiles'});
metaUrl = pickField(links, {'spssCommandFile','spss','sps','spssSyntax'});

if isempty(dataUrl)
    error('pickDownloadLinks: could not find a data download link. Available fields: %s', ...
          strjoin(fieldnames(links), ', '));
end
if isempty(metaUrl)
    error('pickDownloadLinks: could not find an SPSS-metadata link. Available fields: %s', ...
          strjoin(fieldnames(links), ', '));
end

dataUrl = extractUrl(dataUrl);
metaUrl = extractUrl(metaUrl);
end


function v = pickField(s, candidates)
% Return s.(first candidate that exists), or '' if none.
v = '';
fn = fieldnames(s);
for ii=1:numel(candidates)
    hit = find(strcmpi(fn, candidates{ii}), 1);
    if ~isempty(hit)
        v = s.(fn{hit});
        return
    end
end
end


function s = formatElapsed(sec)
% Pretty-print an elapsed-seconds count as Hh MMm SSs (or shorter).
h = floor(sec/3600);
m = floor(mod(sec,3600)/60);
s_ = mod(sec,60);
if h>0
    s = sprintf('%dh %02dm %02ds', h, m, s_);
elseif m>0
    s = sprintf('%dm %02ds', m, s_);
else
    s = sprintf('%ds', s_);
end
end


function u = extractUrl(linkField)
% Each entry under downloadLinks is sometimes a string and sometimes a
% struct of the form struct('url', '...'). Normalise.
if ischar(linkField) || isstring(linkField)
    u = char(linkField);
elseif isstruct(linkField) && isfield(linkField,'url')
    u = char(linkField.url);
else
    error('extractUrl: cannot extract a URL from %s', class(linkField));
end
end


function downloadOne(url, localPath, api_key, timeoutSec)
% Stream a binary response straight to disk. We use matlab.net.http
% with a FileConsumer rather than websave so the Authorization header
% is preserved on the request (websave shares webwrite's header-
% stripping issue on some MATLAB versions).
authH    = matlab.net.http.HeaderField('Authorization', api_key);
req      = matlab.net.http.RequestMessage('GET', authH);
opts     = matlab.net.http.HTTPOptions('ConnectTimeout', timeoutSec);
consumer = matlab.net.http.io.FileConsumer(localPath);
respMsg  = req.send(matlab.net.URI(url), opts, consumer);
statusCode = double(respMsg.StatusCode);
if statusCode < 200 || statusCode >= 300
    error('getIPUMSdata: download %s -> HTTP %d %s', ...
          url, statusCode, char(respMsg.StatusCode));
end
end


function output = parseDownload(collection, jobnamePath, options)
% Hand off to the collection-specific parser. jobnamePath is the path
% stem (no extension); the parser appends .dat / _sps.txt etc.
switch collection
    case {'cps','census'}
        % ImportCPSdata reads any IPUMS fixed-width extract (.dat plus the .sps metadata), so it serves both
        output = ImportCPSdata(jobnamePath, options);
    otherwise
        error('parseDownload: collection ''%s'' not implemented', collection);
end
end
