function xcorr_check_sets(sets, which)
% XCORR_CHECK_SETS  Run the original detector on reviewed check sets over its range of settings.
%
%   xcorr_check_sets({'check_GC_all','check_MC_all'})
%   xcorr_check_sets({'check_GC_all'}, 4)      only setting 4 (the one in use)
%
% For each set and setting, score_detector runs ../xcorr_original/xcorr_airgun_df100.m
% (as written, with only the floor on the squared correlation and the median
% offset changed, the same 11 settings as sweep_pr.m) on the set's windows and
% writes <set>/detections_xcorr_<k>.csv. compare_check_set.py --xcorr then
% draws the original detector's curve beside the network's.
% Settings already run are skipped.

%        floor     offset   in use
S = {'1e17',   '0.15',  0
     '5e16',   '0.15',  0
     '2e16',   '0.15',  0
     '7e15',   '0.15',  1
     '3e15',   '0.15',  0
     '1e15',   '0.15',  0
     '3e14',   '0.15',  0
     '1e14',   '0.15',  0
     '0',      '0.15',  0
     '0',      '0.05',  0
     '0',      '0',     0};
here = fileparts(mfilename('fullpath'));
if nargin < 2, which = 1:size(S,1); end
for s = 1:numel(sets)
    fid = fopen(fullfile(here,sets{s},'xcorr_settings.csv'),'w');
    fprintf(fid,'setting,floor,offset,in_use\n');
    for k = 1:size(S,1), fprintf(fid,'%d,%s,%s,%d\n',k,S{k,:}); end
    fclose(fid);
    for k = which
        if exist(fullfile(here,sets{s},sprintf('detections_xcorr_%d.csv',k)),'file'), continue, end
        t = tic;
        evalc('score_detector(sprintf(''xcorr_%d'',k),{''minCorrThresh'',S{k,1}; ''parm.c2_offset'',S{k,2}},'''',sets{s})');
        fprintf('%s setting %d (floor %s, offset %s): %.0f s\n',sets{s},k,S{k,1},S{k,2},toc(t));
    end
end
