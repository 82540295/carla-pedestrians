function transV = stereo_trans(frameIndex, cache)
% STEREO_TRANS  Per-frame translation in metres, measured instead of scaled.
%
%   transV = STEREO_TRANS(frameIndex) reads experiments/vo/results/stereo_disp_*.csv
%   and returns the translation between frameIndex and the next frame, in metres.
%
%   Replaces the dorsal line
%       transV = minDiffIntensityRot * ODO_TRANS_V_SCALE;
%   with a measurement: disparity gives depth in metres at the left frame, PnP against
%   the next left frame gives the motion, so no gain constant enters and nothing is
%   bound to the frame rate. ODO_TRANS_V_SCALE exists only because a monocular camera
%   leaves the scale of a translation unobservable; a rectified pair removes the
%   reason for the constant, not just its value.
%
%   A row that could not be solved is stored as -1 and returned as NaN, so a caller
%   that forgets to check fails loudly instead of integrating a zero.
%
%   See experiments/vo/stereo_displacement.py (producer) and docs/STEREO_DORSAL.md.
persistent T
if nargin > 1 && isempty(cache)
    T = [];   % explicit reset, e.g. when switching sequences
end
if isempty(T)
    here = fileparts(mfilename('fullpath'));
    repo = fileparts(fileparts(here));
    f = fullfile(repo, 'experiments', 'vo', 'results', 'stereo_disp_00.csv');
    if ~isfile(f)
        error('stereo_trans:noTable', 'missing %s; run stereo_displacement.py', f);
    end
    T = readtable(f);
end
row = find(T.frame == frameIndex, 1);
if isempty(row)
    transV = NaN;
    return
end
transV = T.dist_m(row);
if transV < 0
    transV = NaN;
end
end