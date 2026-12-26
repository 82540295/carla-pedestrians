% Reproduce the core's translational proxy exactly, then correlate it with truth.
% Constants taken from neuro/06_main/main.m:176-191.
addpath('D:\bilm_tip\carla-pedestrians\neuro\03_visual_odometry\03_visual_odometry');
logf = 'D:\bilm_tip\logs\proxy_core.txt';
try

Y = 20:100; X = 30:130; RS = [32 32]; SHIFT = 10; SCALE = 0.1;
imgDir = 'D:\bilm_tip\data\kitti_odom\dataset\sequences\00\image_0';
gt = load('D:\bilm_tip\data\kitti_odom\dataset\poses\00.txt');

files = dir(fullfile(imgDir, '*.png'));
STEP = 5;                       % every Nth frame: widen the displacement range
idxs = 1:STEP:min(numel(files), 200 * STEP);
N = numel(idxs);
proxy = zeros(N-1, 1); truth = zeros(N-1, 1); prev = [];
for kk = 1:N
    k = idxs(kk);
    img = imread(fullfile(imgDir, files(k).name));
    if size(img, 3) == 3, img = rgb2gray(img); end
    [h, w] = size(img);
    yr = Y(Y <= h); xr = X(X <= w);
    sub = imresize(img(yr, xr), RS);
    p = double(sum(sub));
    p = p / mean(p);
    if ~isempty(prev)
        [~, d] = compare_segments(p, prev, SHIFT, numel(p));
        proxy(kk-1) = d * SCALE;
        truth(kk-1) = norm(gt(k, 4) - gt(k - STEP, 4));
    end
    prev = p;
end

keep = truth > 0.05;
p1 = proxy(keep); t1 = truth(keep);
r = corrcoef(p1, t1);
c = (p1' * t1) / (p1' * p1);
rel = abs(c * p1 - t1) ./ t1;

fid = fopen(logf, 'w');
fprintf(fid, 'frames %d\n', numel(p1));
fprintf(fid, 'image_size %dx%d\n', h, w);
fprintf(fid, 'pearson %.3f\n', r(1, 2));
fprintf(fid, 'proxy_median %.5f\n', median(p1));
fprintf(fid, 'truth_median_m %.2f\n', median(t1));
fprintf(fid, 'fitted_constant %.1f\n', c);
fprintf(fid, 'median_rel_err_pct %.1f\n', median(rel) * 100);
fclose(fid);
csv = fopen('D:\bilm_tip\logs\proxy_series.csv', 'w');
fprintf(csv, 'proxy,truth\n');
for i = 1:numel(p1)
    fprintf(csv, '%.6f,%.4f\n', p1(i), t1(i));
end
fclose(csv);
catch err
    fid = fopen(logf, 'w');
    fprintf(fid, 'ERROR %s\n', err.message);
    if ~isempty(err.stack)
        fprintf(fid, 'AT %s line %d\n', err.stack(1).name, err.stack(1).line);
    end
    fclose(fid);
end