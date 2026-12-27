function transV = stereo_trans(frameIndex, seq)
% STEREO_TRANS  Per-frame translation in metres, measured instead of scaled.
%
%   transV = STEREO_TRANS(frameIndex, seq) reads
%   experiments/vo/results/stereo_disp_<seq>.csv and returns the translation between
%   frameIndex and the next frame, in metres.
%
%   Replaces the dorsal line
%       transV = minDiffIntensityRot * ODO_TRANS_V_SCALE;
%   with a measurement: disparity gives depth in metres at the left frame, PnP against
%   the next left frame gives the motion, so no gain constant enters and nothing is
%   bound to the frame rate. ODO_TRANS_V_SCALE exists only because a monocular camera
%   leaves the scale of a translation unobservable; a rectified pair removes the reason
%   for the constant, not just its value.
%
%   The table is per sequence on purpose. The monocular path carried one constant per
%   dataset (KITTI, EuRoC, CARLA, a high-speed preset); falling back to another
%   sequence's table would reintroduce exactly that, silently, in metres.
%
%   A row that could not be solved is stored as -1 and returned as NaN, so a caller
%   that forgets to check fails loudly instead of integrating a zero.
%
%   See experiments/vo/stereo_displacement.py (producer) and docs/STEREO_DORSAL.md.
persistent cache
if isempty(cache)
    cache = struct('seq', {}, 'table', {});
end
if nargin < 2 || isempty(seq)
    if isempty(cache)
        error('stereo_trans:noSequence', 'first call needs a sequence name, e.g. ''00''');
    end
    seq = cache(end).seq;
end

k = find(strcmp({cache.seq}, seq), 1);
if isempty(k)
    here = fileparts(mfilename('fullpath'));
    repo = fileparts(fileparts(here));
    f = fullfile(repo, 'experiments', 'vo', 'results', sprintf('stereo_disp_%s.csv', seq));
    if ~isfile(f)
        error('stereo_trans:noTable', ...
            'no displacement table for sequence %s: expected %s. Run stereo_displacement.py.', seq, f);
    end
    cache(end + 1) = struct('seq', seq, 'table', readtable(f));
    k = numel(cache);
end

T = cache(k).table;
row = find(T.frame == frameIndex, 1);
if isempty(row)
    error('stereo_trans:noFrame', 'frame %d is not in the table for sequence %s', frameIndex, seq);
end
transV = T.dist_m(row);
if transV < 0
    transV = NaN;
end
end