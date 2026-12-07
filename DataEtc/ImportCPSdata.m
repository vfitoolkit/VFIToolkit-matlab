function output=ImportCPSdata(jobname,options)
% Imports an IPUMS CPS extract (fixed-width .dat plus SPSS .sps metadata)
% into a MATLAB struct.
%
% Usage:
%   options.datatype='rawdata';   % or 'randomize'
%   CPSdata = ImportCPSdata('./Data/CPS/cps_00001',options)
%
% options.datatype is REQUIRED, and must be exactly one of:
%   'rawdata':   the data as downloaded.
%   'randomize': a randomized copy that keeps the 'shape' of the data, but in which no
%                person's record is real. Intended for building and debugging
%                data-analysis code without seeing the micro-data (e.g. when working
%                with an AI). Once the code runs, do a single run with 'rawdata' that
%                outputs only aggregate results. Results from 'randomize' are meaningless
%                numbers; they only show that the code runs.
% There is no default; ImportCPSdata errors if options.datatype is not set.
%
% What 'randomize' does (variable types are from the codebook, see below):
%   'id' variables (by IPUMS name: YEAR, MONTH, SAMPLE, SERIAL, CBSERIAL, HRHHID, HRHHID2,
%      PERNUM, LINENO, CPSID, CPSIDP, CPSIDV, ASECFLAG, HFLAG, MISH, GQ, RELATE, SPLOC,
%      MOMLOC, POPLOC, MOMLOC2, POPLOC2, FAMUNIT, plus options.idvariables) are kept as they
%      are, so the structure (who is in which household, sample, year) is the real one.
%   Every other variable is shuffled across persons, separately for each variable (so
%      cross-variable relations are destroyed). Valid values and special codes (e.g.
%      99999999=NIU, 99999998=Missing) are shuffled alike. Blank cells stay.
%      The shuffle is within groups of persons: same YEAR (and MONTH, SAMPLE, ASECFLAG,
%      HFLAG, when in the extract), and head / spouse / other (from RELATE, when in the
%      extract). The groups are in output.randomizegroups.
%   Household-level variables (those with the same value for every member of each
%      household in the real data, e.g. household weights, tenure, household income) are
%      shuffled across households (within the same YEAR etc.) and copied to every member,
%      so they stay the same within a household. They are listed in
%      output.randomizehouseholdvars. Households are identified by SERIAL (within YEAR,
%      MONTH, SAMPLE); without SERIAL there are no household-level variables.
%   Small groups: within a group the counts of each value are kept, so a person alone in
%      a group would keep their real value. So, for each variable, groups with fewer than
%      options.mingroupsize non-blank cells are pooled; if the pool is still smaller than
%      that, it is merged into the largest group (with a warning saying how many). Which
%      groups were merged is in output.randomizemerges.
%   'continuous' variables are additionally jittered within each year (valid values only;
%      special codes are moved by the shuffle but never changed): with the valid values
%      of the year sorted, the value of rank i is replaced by a uniform draw between two
%      adjacent sorted values, at a rank drawn at random within options.noisewindow*N
%      ranks of its own (reflected back at the ends). The jittered values keep the shape
%      of each year's distribution, including the tails and any mass point (e.g. at a
%      top-code), and stay within the year's min and max. Variables whose values are all
%      integers are rounded back to integers.
%   Extra 'injected' persons are appended so that every value-labelled code of every
%      variable appears at least once (including codes that do not occur in the real
%      data). Each is a household of its own: it copies the id variables of a random real
%      person, but gets a new SERIAL (larger than any real one) and PERNUM=1, and its
%      links to other persons or years (CPSID, CPSIDP, CPSIDV, SPLOC, MOMLOC, POPLOC,
%      MOMLOC2, POPLOC2, LINENO) are 0. They are flagged by output.isInjected.
%   Every call randomizes afresh (the random number generator gets its whole state from a
%   secure random source, java.security.SecureRandom), and there is deliberately no seed
%   option: anyone who knows the seed could undo the shuffle. So 'randomize' gives
%   different data every time; save the output if you want to reuse it.
%
% Optional:
%   options.noisewindow=0.05: jitter window as a fraction of the number of valid values of
%                            the variable in the year (0 means just shuffle).
%   options.idvariables={}:  names of further variables to treat as 'id' (kept as they are).
%   options.mingroupsize=10: smallest number of non-blank cells a variable's group may have
%                            before it is merged (see above).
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
%   .codebook    label, type ('id'|'categorical'|'continuous'), codes (the value labels
%                 that are codes: a label that is just the number itself, as IPUMS gives
%                 for every age, is not a code), specialcodes (codes that 'randomize' never
%                 jitters: for continuous variables all codes, for categorical variables
%                 those labelled NIU, Missing, Unknown, Blank, Refused, ...).
%                 'categorical' if every observed value is a code, else 'continuous'.
%                 The codebook is public IPUMS documentation (from the .sps file).
% and the fields:
%   .datatype    'rawdata' or 'randomize' (put this in the filenames of anything produced
%                 from the data, so randomized results cannot be mistaken for real ones)
%   .isInjected  Nx1 logical, true for the injected persons ('rawdata': all false)
%   .randomizegroups ('randomize' only): group (Nx1, real persons; the groups of the
%                 shuffle of person-level variables), yeargroup (Nx1; the groups of the
%                 jitter, and of the shuffle of household-level variables), basedon (the id
%                 variables that define them)
%   .randomizehouseholdvars ('randomize' only): names of the household-level variables
%   .randomizemerges ('randomize' only): for each variable with merged groups, a matrix
%                 with rows [group, group it was shuffled with] (of randomizegroups.group,
%                 or for household-level variables of randomizegroups.yeargroup)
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

%% options.datatype must be set, to exactly 'randomize' or 'rawdata' (no default, no partial matches)
if nargin<2 || ~isstruct(options) || ~isfield(options,'datatype') || ~(ischar(options.datatype) || (isstring(options.datatype) && isscalar(options.datatype))) || ~any(strcmp(options.datatype,{'randomize','rawdata'}))
    error("ImportCPSdata: you must set options.datatype to either 'randomize' or 'rawdata' (there is no default)")
end
options.datatype=char(options.datatype);
if isfield(options,'seed')
    error('ImportCPSdata: there is no options.seed; randomize uses a fresh secure random state every call (a known seed would let anyone undo the randomization)')
end
if ~isfield(options,'noisewindow')
    options.noisewindow=0.05;
end
if ~isfield(options,'idvariables')
    options.idvariables={};
end
if ~isfield(options,'mingroupsize')
    options.mingroupsize=10;
end
if options.noisewindow<0 || options.noisewindow>=1
    error('ImportCPSdata: options.noisewindow must be in [0,1)')
end
if ~isscalar(options.mingroupsize) || options.mingroupsize<1 || options.mingroupsize~=round(options.mingroupsize)
    error('ImportCPSdata: options.mingroupsize must be a positive integer')
end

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
clear raw

%% Codebook (public IPUMS documentation: the variable labels and value labels of the .sps file)
idnamelist=[{'YEAR','MONTH','SAMPLE','SERIAL','CBSERIAL','HRHHID','HRHHID2','PERNUM','LINENO','CPSID','CPSIDP','CPSIDV', ...
    'ASECFLAG','HFLAG','MISH','GQ','RELATE','SPLOC','MOMLOC','POPLOC','MOMLOC2','POPLOC2','FAMUNIT'},options.idvariables(:)'];
% Value labels matching missingpattern are the special codes of categorical variables (for continuous variables every code is special)
missingpattern='(^|\W)(NIU|N/A|NA|DK)(\W|$)|NOT IN UNIVERSE|MISSING|UNKNOWN|BLANK|REFUS|DON''T KNOW|DO NOT KNOW|NOT REPORTED|NOT ASCERTAINED';
ntype=zeros(1,3); % counts of id, categorical, continuous
idnames={};
for vv=1:nvars
    name=varnames{vv};
    x=output.(name).value;
    codevalues=zeros(0,1);
    codelabels=cell(0,1);
    if isfield(valuelabels,name)
        for cc=1:numel(valuelabels.(name))
            thisvalue=valuelabels.(name){cc}{1};
            thislabel=strtrim(valuelabels.(name){cc}{2});
            % A label that is just the number itself (IPUMS labels every age: '1', '2', ...) is not a code
            if ~isnan(thisvalue) && ~(str2double(thislabel)==thisvalue)
                codevalues(end+1,1)=thisvalue/10^decimals(vv); %#ok<AGROW>
                codelabels{end+1,1}=thislabel; %#ok<AGROW>
            end
        end
    end
    if isfield(output.(name),'label')
        thisvarlabel=output.(name).label;
    else
        thisvarlabel='';
    end
    if any(strcmp(name,idnamelist))
        vartype='id';
        specialcodes=zeros(0,1);
        ntype(1)=ntype(1)+1;
        idnames{end+1}=name; %#ok<AGROW>
    elseif ~isempty(codevalues) && all(isnan(x) | ismember(x,codevalues))
        % every observed value is a code
        vartype='categorical';
        ismissingcode=false(length(codevalues),1);
        for cc=1:length(codevalues)
            ismissingcode(cc)=~isempty(regexp(upper(codelabels{cc}),missingpattern,'once'));
        end
        specialcodes=codevalues(ismissingcode);
        ntype(2)=ntype(2)+1;
    else
        vartype='continuous';
        specialcodes=codevalues;
        ntype(3)=ntype(3)+1;
    end
    output.(name).codebook=struct('label',thisvarlabel,'type',vartype,'codes',struct('value',num2cell(codevalues),'label',codelabels),'specialcodes',specialcodes);
end
fprintf('ImportCPSdata: codebook classifies %i variables as id, %i as categorical, %i as continuous \n',ntype(1),ntype(2),ntype(3))
fprintf('ImportCPSdata: id variables (kept as they are by randomize): %s \n',strjoin(idnames,', '))

%% Randomize
output.datatype=options.datatype;
output.isInjected=false(nrec,1);
if strcmp(options.datatype,'randomize')
    fprintf('ImportCPSdata: randomizing the data \n')
    % Own stream (does not touch the global rng). Its whole state (624 words) comes from a secure random
    % source, so it cannot be reproduced or brute-forced (a 32-bit seed could be). Never printed or stored.
    securerandom=java.security.SecureRandom();
    mtstate=zeros(624,1,'uint32');
    for kk=1:624
        mtstate(kk)=typecast(int32(securerandom.nextInt()),'uint32');
    end
    randstream=RandStream('mt19937ar');
    randstream.State=[mtstate;uint32(624)]; % last element is the position in the state (624: regenerate before the next draw)
    clear securerandom mtstate

    % Groups. yeargroup: same YEAR, MONTH, SAMPLE, ASECFLAG, HFLAG (those in the extract); group: yeargroup and
    % head / spouse / other / blank (from RELATE: 1 or 101 head; 2, 201, 202, 203 spouse; IPUMS CPS and USA codes)
    yearcols={};
    yearkey=zeros(nrec,0);
    for cc={'YEAR','MONTH','SAMPLE','ASECFLAG','HFLAG'}
        if any(strcmp(cc{1},varnames))
            yearcols{end+1}=cc{1}; %#ok<AGROW>
            thiscol=output.(cc{1}).value;
            thiscol(isnan(thiscol))=-1;
            yearkey(:,end+1)=thiscol; %#ok<AGROW>
        end
    end
    if isempty(yearcols)
        yeargroup=ones(nrec,1);
    else
        [~,~,yeargroup]=unique(yearkey,'rows');
    end
    clear yearkey thiscol
    basedon=yearcols;
    if any(strcmp('RELATE',varnames))
        relvalue=output.RELATE.value;
        role=3*ones(nrec,1);
        role(ismember(relvalue,[1,101]))=1;
        role(ismember(relvalue,[2,201,202,203]))=2;
        role(isnan(relvalue))=4;
        [~,~,group]=unique([yeargroup,role],'rows');
        basedon{end+1}='RELATE';
        clear relvalue role
    else
        group=yeargroup;
    end
    % Households: same yeargroup and SERIAL. hhfirst: the first member of each household; hhindex: the household of each person
    hasHouseholds=any(strcmp('SERIAL',varnames));
    if hasHouseholds
        serialvalue=output.SERIAL.value;
        serialvalue(isnan(serialvalue))=-1;
        [~,hhfirst,hhindex]=unique([yeargroup,serialvalue],'rows');
        clear serialvalue
        hasHouseholds=(numel(hhfirst)<nrec); % no household has more than one member: no household-level variables
    end
    if ~hasHouseholds
        hhfirst=(1:nrec)';
        hhindex=(1:nrec)';
    end
    hhyeargroup=yeargroup(hhfirst);
    fprintf('ImportCPSdata: randomize shuffles within %i groups (from %s), jitters within %i years \n',max(group),strjoin(basedon,', '),max(yeargroup))

    % Number of injected persons: enough that every code of every non-id variable appears once
    nInject=0;
    for vv=1:nvars
        if ~strcmp(output.(varnames{vv}).codebook.type,'id')
            nInject=max(nInject,numel(output.(varnames{vv}).codebook.codes));
        end
    end
    donors=randi(randstream,nrec,nInject,1); % injected persons copy the id variables of these real persons

    randomizemerges=struct();
    householdvars={};
    nmergevars=0; nmergegroups=0; nmergecells=0; ntoofewvars=0; % for the warning about small groups
    for vv=1:nvars
        name=varnames{vv};
        cb=output.(name).codebook;
        x=output.(name).value;
        if strcmp(cb.type,'id')
            xinj=x(donors);
            if any(strcmp(name,{'SERIAL','CBSERIAL'}))
                % each injected person is a household of its own, with a SERIAL larger than any real one
                xinj=max(x)+(1:nInject)';
            elseif strcmp(name,'PERNUM')
                xinj=ones(nInject,1);
            elseif any(strcmp(name,{'CPSID','CPSIDP','CPSIDV','SPLOC','MOMLOC','POPLOC','MOMLOC2','POPLOC2','LINENO'}))
                % not linked to other persons or years
                xinj=zeros(nInject,1);
            end
        else
            % Household-level: the same value for every member of each household (blank counts as a value)
            isHouseholdVar=false;
            if hasHouseholds
                xfirst=x(hhfirst(hhindex));
                isHouseholdVar=all(x==xfirst | (isnan(x) & isnan(xfirst)));
                clear xfirst
            end
            if isHouseholdVar
                householdvars{end+1}=name; %#ok<AGROW>
                xh=x(hhfirst); % one value per household
                grp=hhyeargroup;
                jgrp=hhyeargroup;
            else
                xh=x;
                grp=group;
                jgrp=yeargroup;
            end
            % Small groups: pool the groups with fewer than options.mingroupsize non-blank cells; if the pool is
            % still too small, merge it into the largest group
            ngroup=accumarray(grp(~isnan(xh)),1,[max(grp),1])';
            issmall=(ngroup>0 & ngroup<options.mingroupsize);
            if any(issmall)
                smallgroups=find(issmall);
                poolgroup=smallgroups(1);
                if sum(ngroup(smallgroups))<options.mingroupsize && any(ngroup>=options.mingroupsize)
                    [~,poolgroup]=max(ngroup.*(~issmall));
                end
                if numel(smallgroups)>1 || poolgroup~=smallgroups(1)
                    grp(ismember(grp,smallgroups))=poolgroup;
                    randomizemerges.(name)=[smallgroups(:),poolgroup*ones(numel(smallgroups),1)];
                    nmergevars=nmergevars+1;
                    nmergegroups=nmergegroups+numel(smallgroups);
                    nmergecells=nmergecells+sum(ngroup(smallgroups));
                end
                if sum(~isnan(xh))<options.mingroupsize
                    ntoofewvars=ntoofewvars+1;
                end
            end
            % Shuffle every non-blank cell (valid values and special codes alike) within its group
            shufflepos=find(~isnan(xh));
            [~,order]=sort(grp(shufflepos));
            shufflepos=shufflepos(order);
            blockends=[find(diff(grp(shufflepos))~=0);numel(shufflepos)];
            blockstarts=[1;blockends(1:end-1)+1];
            for bb=1:numel(blockends)
                blockpos=shufflepos(blockstarts(bb):blockends(bb));
                xh(blockpos)=xh(blockpos(randperm(randstream,numel(blockpos))));
            end
            % Jitter the valid (non-special) values of a continuous variable, within each year
            if strcmp(cb.type,'continuous') && options.noisewindow>0
                validpos=find(~isnan(xh) & ~ismember(xh,cb.specialcodes));
                allinteger=all(xh(validpos)==round(xh(validpos)));
                [~,order]=sortrows([jgrp(validpos),xh(validpos)]);
                validpos=validpos(order);
                blockends=[find(diff(jgrp(validpos))~=0);numel(validpos)];
                blockstarts=[1;blockends(1:end-1)+1];
                for bb=1:numel(blockends)
                    blockpos=validpos(blockstarts(bb):blockends(bb)); % this year's valid values, sorted
                    nvalid=numel(blockpos);
                    if nvalid>1
                        % The value of rank i is replaced by a uniform draw from the gap between adjacent order
                        % statistics [xsorted(j),xsorted(j+1)], j=1,...,ngaps=nvalid-1, where j is i plus a uniform
                        % offset in -hh,...,hh, reflected back at the ends. Reflection makes the choice of gap
                        % symmetric between i and j, so every gap gets one value in expectation: the jittered data
                        % keep the shape of the year's distribution, including its tails, and stay within its min
                        % and max (a mass point stays a mass point, as its gaps have width zero).
                        xsorted=xh(blockpos);
                        ngaps=nvalid-1;
                        hh=min(max(1,round(options.noisewindow*nvalid)),ngaps); % hh<=ngaps, so one reflection suffices
                        jj=min((1:nvalid)',ngaps)+floor(rand(randstream,nvalid,1)*(2*hh+1))-hh;
                        jj(jj<1)=1-jj(jj<1);
                        jj(jj>ngaps)=2*ngaps+1-jj(jj>ngaps);
                        xnew=xsorted(jj)+rand(randstream,nvalid,1).*(xsorted(jj+1)-xsorted(jj));
                        if allinteger
                            xnew=round(xnew);
                        end
                        % never turn a valid value into a special code
                        xnew(ismember(xnew,cb.specialcodes))=xsorted(ismember(xnew,cb.specialcodes));
                        xh(blockpos)=xnew;
                    end
                end
            end
            if isHouseholdVar
                x=xh(hhindex); % the household's value to every member
            else
                x=xh;
            end
            clear xh grp jgrp shufflepos validpos order blockpos
            % Injected persons: the codes, then randomized values from the real persons
            ncodes=numel(cb.codes);
            xinj=zeros(nInject,1);
            fillfrom=randi(randstream,nrec,nInject,1);
            for rr=1:nInject
                if rr<=ncodes
                    xinj(rr)=cb.codes(rr).value;
                else
                    xinj(rr)=x(fillfrom(rr));
                end
            end
        end
        output.(name).value=[x;xinj];
    end
    output.isInjected=[false(nrec,1);true(nInject,1)];
    output.randomizegroups=struct('group',uint32(group),'yeargroup',uint32(yeargroup),'basedon',{basedon});
    output.randomizehouseholdvars=householdvars;
    output.randomizemerges=randomizemerges;
    if nmergevars>0 || ntoofewvars>0
        warning('ImportCPSdata: randomize merged %i groups with fewer than %i non-blank cells (%i cells in all, in %i variables) into larger groups; %i variables have fewer than %i non-blank cells in all, so are shuffled as one small group',nmergegroups,options.mingroupsize,nmergecells,nmergevars,ntoofewvars,options.mingroupsize)
    end
    clear randstream
    fprintf('ImportCPSdata: randomized data; household-level variables: %s; %i injected persons appended (flagged by isInjected) \n',strjoin(householdvars,', '),nInject)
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
