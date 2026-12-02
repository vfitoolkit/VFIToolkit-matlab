function output=ImportCPSdata(jobname)
% Imports an IPUMS CPS extract (fixed-width .dat plus SPSS .sps metadata)
% into a MATLAB struct.
%
% Usage:
%   CPSdata = ImportCPSdata('./Data/CPS/cps_00001')
%
% Requires two files to sit next to each other, sharing a common stem:
%   <jobname>.dat       - the fixed-width data file produced by IPUMS
%   <jobname>_sps.txt   - a copy of the IPUMS-supplied <jobname>.sps file
%                         renamed so that MATLAB will read it as text
%
% Output is a struct with one field per CPS variable. Each variable has:
%   .value       (Nx1 double, NaN where the source field was blank)
%   .label       (string from the SPSS 'variable labels' block)
%   .valuelabel  (cell array of {numericvalue, labelstring} pairs from the
%                 SPSS 'value labels' block, when present)
%
% IPUMS records implied decimal places on real-valued fields by writing
% "(d)" after the column range in the .sps file (e.g. "ASECWT 55-65 (4)").
% This function honours the indicator and divides the raw integer by 10^d.
%
% Works for any IPUMS fixed-width extract (CPS, USA/census, ...).
%
% Implementation note: reads the whole .dat file as bytes, one record per
% column of a [record length x number of records] uint8 matrix, and builds
% each variable from its own columns (fromcol:tocol), one digit at a time.
% So a blank field is NaN and never affects the fields next to it (IPUMS
% leaves a field blank where the variable does not exist for a sample,
% e.g. exact hours worked in the 1970 census). Peak RAM is about the file
% size plus a few Nx1 vectors.

filename_dat = [jobname,'.dat'];
filename_sps = [jobname,'_sps.txt'];

if exist(filename_sps,'file')~=2
    error(['ImportCPSdata: cannot find ', filename_sps, ...
           '. IPUMS ships the metadata as <jobname>.sps; rename a copy to ', ...
           '<jobname>_sps.txt so MATLAB will open it as text.']);
end
if exist(filename_dat,'file')~=2
    error(['ImportCPSdata: cannot find ', filename_dat]);
end

%% Parse the .sps file
[varnames, fromcol, tocol, decimals, labels, valuelabels] = parseSps(filename_sps);
nvars = numel(varnames);

%% Bulk-read the .dat file as fixed-width
fprintf('ImportCPSdata: reading %s (%d variables)\n', filename_dat, nvars);

fid = fopen(filename_dat,'r');
raw = fread(fid, Inf, '*uint8');
fclose(fid);

% Records all have the same length; lines end in LF (or CR LF)
firstLF = find(raw==10, 1, 'first');
if isempty(firstLF)
    raw = [raw; uint8(10)]; % a single record with no line end
    firstLF = numel(raw);
end
if raw(end)~=10
    raw = [raw; uint8(10)]; % last record has no line end
end
reclen = firstLF; % bytes per record including the line end
if mod(numel(raw), reclen)~=0
    error('ImportCPSdata: %s does not have records of equal length (first record is %d bytes), so it cannot be read as fixed-width', filename_dat, reclen);
end
raw = reshape(raw, reclen, []); % one record per column
nrec = size(raw, 2);
if any(raw(reclen,:)~=10)
    error('ImportCPSdata: %s does not have records of equal length (first record is %d bytes), so it cannot be read as fixed-width', filename_dat, reclen);
end
if max(tocol) > reclen-1
    error('ImportCPSdata: the .sps file has a variable ending in column %d, but records in %s are only %d characters long', max(tocol), filename_dat, reclen-1);
end

%% Assemble output, applying implied-decimal divisors
output = struct();
for vv=1:nvars
    % Build the number digit by digit from its columns. Blanks are skipped; a field that is all blank is NaN; a
    % minus sign makes it negative; any other character makes the field NaN.
    v = zeros(nrec, 1);
    anydigit = false(nrec, 1);
    isneg = false(nrec, 1);
    isbad = false(nrec, 1);
    for cc=fromcol(vv):tocol(vv)
        ch = raw(cc,:)';
        isdigit = (ch>=48) & (ch<=57);
        v(isdigit) = 10*v(isdigit) + double(ch(isdigit)) - 48;
        anydigit = anydigit | isdigit;
        isneg = isneg | (ch==45);
        isbad = isbad | ~(isdigit | ch==32 | ch==45);
    end
    v(isneg) = -v(isneg);
    v(~anydigit | isbad) = NaN;
    if decimals(vv) > 0
        v = v / 10^decimals(vv);
    end
    output.(varnames{vv}).value = v;
    if isfield(labels, varnames{vv})
        output.(varnames{vv}).label = labels.(varnames{vv});
    end
    if isfield(valuelabels, varnames{vv})
        output.(varnames{vv}).valuelabel = valuelabels.(varnames{vv});
    end
end

end


% ====================================================================
%  Local SPS parser
% ====================================================================

function [varnames, fromcol, tocol, decimals, labels, valuelabels] = parseSps(filename_sps)
% Pulls variable definitions, labels, and value labels out of an IPUMS .sps
% file. Recognises the optional "(d)" implied-decimal indicator after a
% column range.

varnames    = {};
fromcol     = [];
tocol       = [];
decimals    = [];
labels      = struct();
valuelabels = struct();

fid = fopen(filename_sps,'r');
cleaner = onCleanup(@() fclose(fid));

% --- skip to the "data list file" block ----------------------------
tline = fgetl(fid);
while ischar(tline)
    if length(tline)>=14 && strcmpi(strtrim(tline(1:min(14,end))), 'data list file')
        break
    end
    tline = fgetl(fid);
end

% --- read variable definitions until a line starting with '.' -------
tline = fgetl(fid);
while ischar(tline)
    raw = strtrim(tline);
    if isempty(raw) || raw(1)=='.'
        break
    end
    % Format of each line: "  VARNAME   from-to" optionally followed by " (d)"
    tok = regexp(raw, '^(\S+)\s+(\d+)\s*-\s*(\d+)', 'tokens', 'once');
    if ~isempty(tok)
        varnames{end+1} = tok{1};           %#ok<AGROW>
        fromcol(end+1)  = str2double(tok{2});%#ok<AGROW>
        tocol(end+1)    = str2double(tok{3});%#ok<AGROW>
        % The "(d)" is matched on its own: MATLAB's regexp drops the token of an optional group, so a single pattern
        % with "(?:\s*\((\d+)\))?" never returned it
        dtok = regexp(raw, '^\S+\s+\d+\s*-\s*\d+\s*\((\d+)\)', 'tokens', 'once');
        if ~isempty(dtok)
            decimals(end+1) = str2double(dtok{1});%#ok<AGROW>
        else
            decimals(end+1) = 0;%#ok<AGROW>
        end
    end
    tline = fgetl(fid);
end

% --- variable labels --------------------------------------------------
while ischar(tline)
    if length(tline)>=15 && strcmpi(strtrim(tline(1:min(15,end))), 'variable labels')
        break
    end
    tline = fgetl(fid);
end
tline = fgetl(fid);
while ischar(tline)
    raw = strtrim(tline);
    if isempty(raw) || raw(1)=='.'
        break
    end
    tok = regexp(raw, '^(\S+)\s+"(.*)"\s*$', 'tokens', 'once');
    if ~isempty(tok)
        labels.(tok{1}) = tok{2};
    end
    tline = fgetl(fid);
end

% --- value labels -----------------------------------------------------
while ischar(tline)
    if length(tline)>=12 && strcmpi(strtrim(tline(1:min(12,end))), 'value labels')
        break
    end
    tline = fgetl(fid);
end
currvarname = '';
tline = fgetl(fid);
while ischar(tline)
    raw = strtrim(tline);
    if isempty(raw) || raw(1)=='.'
        break
    end
    if raw(1)=='/'
        currvarname = strtrim(raw(2:end));
        valuelabels.(currvarname) = {};
    else
        tok = regexp(raw, '^(\S+)\s+"(.*)"\s*$', 'tokens', 'once');
        if ~isempty(tok) && ~isempty(currvarname)
            valuelabels.(currvarname){end+1,1} = ...
                {str2double(tok{1}), tok{2}};
        end
    end
    tline = fgetl(fid);
end

end
