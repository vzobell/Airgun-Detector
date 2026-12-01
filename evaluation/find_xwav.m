function d = find_xwav(site, file)
% FIND_XWAV  Locate a df100 xwav of a GOM deployment on the decimated shares
%   (or df10, for the MARP deployments that have no df100: GA, SL_01/02, ...).
%   d = find_xwav('GC_18','GOM_GC_18_250705_145800_df100.x.wav') returns the dir() entry.
%   site is the deployment folder without 'GOM_' (e.g. 'MR_03_00');
%   2010-2015 deployments use their whole folder name:
%   d = find_xwav('GofMX_GC05','GofMX_GC05_d01_120312_232845.d100.x.wav')
roots = {'//frosty.ucsd.edu/GofMX_Decimated_8','//frosty.ucsd.edu/GofMX_Decimated_10', ...
         '//frosty.ucsd.edu/GofMX_Decimated_12','//frosty.ucsd.edu/GofMX_Decimated_11', ...
         '//frosty.ucsd.edu/GofMX_Decimated_9','//frosty.ucsd.edu/GofMX_Decimated_7', ...
         '//frosty.ucsd.edu/GofMX_Decimated_6_BU','//snowman.ucsd.edu/GofMX_Decimated_5', ...
         '//snowman.ucsd.edu/GofMX_Decimated_4','//snowman.ucsd.edu/GofMX_Decimated_3', ...
         '//frosty.ucsd.edu/GofMX_Decimated_2','//frosty.ucsd.edu/GofMX_Decimated_1'};
folder = "GOM_" + site;
if startsWith(site, "GofMX_")
    folder = string(site);
end
for k = 1:numel(roots)
    d = dir(fullfile(roots{k},folder,'*_df100',file));
    if ~isempty(d), return, end
end
stem = erase(string(file), ".x.wav");    % results names can drop '.df100' (e.g. GOM_MC_12_d01_160720_133300.df100.x.wav)
for k = 1:numel(roots)                   % df100 folders only: a df20 copy of the same file sits beside it
    d = dir(fullfile(roots{k},folder,'*df100*',stem + "*.x.wav"));
    if ~isempty(d), d = d(1); return, end
end
for k = 1:numel(roots)                   % df10-only deployments (MARPs, 2 kHz); CC_01 has one more folder level
    for sub = ["*_df10", "*_df10/*_df10"]
        d = dir(fullfile(roots{k},folder,sub,file));
        if ~isempty(d), d = d(1); return, end
    end
end
