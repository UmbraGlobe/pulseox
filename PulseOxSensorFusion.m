
close all;
clc; clear;

%% File Path and Macros
f1 = 'data\PPG1.csv';
f2 = 'data\PPG2.csv';
f3 = 'data\PPG3.csv';
r1 = 'data\FHR1.csv';
r2 = 'data\FHR2.csv';
r3 = 'data\FHR3.csv';

Fs = 80;
nDet = 5;
nWL  = 2;
nCh = nDet * nWL;

bp_band = [0.2 15];   % bandpass passband [Hz]

%% Load Data
T = readtable(f3);
ref = readmatrix(r3);

data   = cell(1, nCh);
labels = cell(1, nCh);
for det = 1:nDet
    for wl = 1:nWL
        idx = getIdx(det, wl, nWL);
        data{idx}   = T.(sprintf('ch%dvoltsWL%d', det, wl))';
        labels{idx} = sprintf('D%d WL%d', det, wl);
    end
end

ref_f = 1;
t_ref = (0:length(ref)-1) / ref_f / 60;

%% Bandpass all channels

bpData = cell(1, nCh);

for det = 1:nDet
    for wl = 1:nWL
        idx = getIdx(det, wl, nWL);
        bpData{idx} = bp(data{idx}, Fs, bp_band);
    end
end

%% Processing

% Initialize the RLS Filter
M       = 100;     % Filter order
delta   = 1;       % Initial input covariance estimate
rls_ff  = 0.9999;  % Forgetting factor
P0      = (1/delta)*eye(M,M); % Initial setting for the P matrix
rlsfilt = dsp.RLSFilter(M, ForgettingFactor=rls_ff, InitialInverseCovariance=P0);

% Apply RLS to each channel using the first detector as reference, use same wavelength as reference for each detector
y = cell(1, nCh-2);
e = cell(1, nCh-2);

for det = 2:nDet
    for wl = 1:nWL
        idx    = getIdx(det, wl, nWL);
        refIdx = getIdx(1, wl, nWL);
        reset(rlsfilt);
        [y{idx}, e{idx}] = rlsfilt(bpData{refIdx}(:), bpData{idx}(:));
    end
end


% Clean up spectrograms
window_sec = 12;
overlap_sec = 11;   % 92% overlap -> 1 second stride

window_samples = window_sec * Fs;
overlap_samples = overlap_sec * Fs;


%band of FHR
min_fhr_hz = 110 / 60;  % ~1.83 Hz
max_fhr_hz = 270 / 60;  % 4.50 Hz
thresh_frac = 0.20;     % keep PSD bins above this fraction of in-band peak

cleaned_P = cell(1, nCh);

for det = 2:nDet
    for wl = 1:nWL
        idx = getIdx(det, wl, nWL);

        [~, f, t, P] = spectrogram(e{idx}(:), hann(window_samples), overlap_samples, window_samples, Fs, 'power');


        %FHR band isolation + thresholding + normalization
        band_idx = f >= min_fhr_hz & f <= max_fhr_hz;
        df       = f(2) - f(1);

        Pclean = zeros(size(P));
        for i = 1:size(P, 2)
            slice           = zeros(size(f));
            in_band         = P(band_idx, i);
            thresh          = thresh_frac * max(in_band);
            in_band(in_band < thresh) = 0;
            slice(band_idx) = in_band;

            % Normalize area to 1
            area = sum(slice) * df;
            if area > 0
                slice = slice / area;
            end
            Pclean(:, i) = slice;
        end

        cleaned_P{idx} = Pclean;
    end
end


%% Model Parameters (prior + measurement likelihood)
% state-transition distribution 
prior_gauss_std_bpm = sqrt(5);   % Gaussian FHR step std-dev [BPM]
prior_poiss_lambda  = 0.1;       % Poisson rate (upward hypoxia drift) [BPM]
prior_gauss_std_hz  = prior_gauss_std_bpm / 60;   % Hz, used by the PF

% Measurement likelihood 
detector_lambda = [1 1  2 2  3 3  2 2] / 16;  % D2w1 D2w2 D3w1 D3w2 D4w1 D4w2 D5w1 D5w2
sigmoid_alpha   = 470/60;        % sigmoid steepness
sigmoid_beta    = 4.5e-2*60;     % sigmoid inflection point
std_fhr_bpm     = 1.0;           % FHR Gaussian width in reward curve [BPM]
std_mhr_bpm     = 0.5;           % MHR Gaussian width in reward curve [BPM]
std_fhr_hz      = std_fhr_bpm / 60;
std_mhr_hz      = std_mhr_bpm / 60;


%% Particle Filter


num_particles  = 200;
resample_ratio = 0.75;

pf = particleFilter(@stateTransitionFn, @measurementLikelihoodFn);
initialize(pf, num_particles, [min_fhr_hz max_fhr_hz]);   % uniform over FHR band
pf.ResamplingMethod                           = 'systematic';
pf.ResamplingPolicy.TriggerMethod             = 'ratio';
pf.ResamplingPolicy.MinEffectiveParticleRatio = resample_ratio; 

%% Precompute axes & maternal reference
num_windows = size(cleaned_P{getIdx(2,1,nWL)}, 2);

f_band_idx = f >= min_fhr_hz & f <= max_fhr_hz;
f_band = f(f_band_idx);

MHR = estimateMHR(bpData{getIdx(1,1,nWL)}, Fs, window_samples, overlap_samples);

%%  Main loop: predict every 1 s, correct every 1 s 
predict_dt    = 1; % s, 1 second between predictions
meas_dt       = window_sec - overlap_sec; % s between spectrogram windows (= 1)
steps_per_win = round(meas_dt / predict_dt); % predicts per correction (= 1)

%% ===== Parameter summary =====
fprintf('\n================ PARAMETERS ================\n');
fprintf('Acquisition\n');
fprintf('  Sampling rate Fs            : %g Hz\n', Fs);
fprintf('  Detectors x wavelengths     : %d x %d  (%d channels)\n', nDet, nWL, nCh);
fprintf('Pre-processing\n');
fprintf('  Bandpass passband           : [%g, %g] Hz\n', bp_band(1), bp_band(2));
fprintf('  RLS order / forget / delta  : %d / %.4f / %g\n', M, rls_ff, delta);
fprintf('  Spectrogram window/overlap  : %g s / %g s  (%d / %d samples)\n', window_sec, overlap_sec, window_samples, overlap_samples);
fprintf('  FHR band                    : [%.0f, %.0f] BPM  ([%.3f, %.3f] Hz)\n', min_fhr_hz*60, max_fhr_hz*60, min_fhr_hz, max_fhr_hz);
fprintf('  PSD threshold fraction      : %.2f  (%.0f%% of in-band peak)\n', thresh_frac, thresh_frac*100);
fprintf('Particle filter\n');
fprintf('  Particles                   : %d\n', num_particles);
fprintf('  Resampling                  : %s (ratio %.2f)\n', pf.ResamplingMethod, resample_ratio);
fprintf('  Predict / measure period    : %g s / %g s  (%d predicts per correction)\n', predict_dt, meas_dt, steps_per_win);
fprintf('Prior (state transition, per 1 s)\n');
fprintf('  Gaussian step std           : %.3f BPM  (%.5f Hz)\n', prior_gauss_std_bpm, prior_gauss_std_hz);
fprintf('  Poisson rate lambda         : %.2f BPM\n', prior_poiss_lambda);
fprintf('Measurement likelihood\n');
fprintf('  Detector weights lambda     : %s / 16\n', mat2str(round(detector_lambda*16)));
fprintf('  Sigmoid alpha / beta        : %.4f / %.5f\n', sigmoid_alpha, sigmoid_beta);
fprintf('  Reward FHR / MHR std        : %.2f / %.2f BPM\n', std_fhr_bpm, std_mhr_bpm);
fprintf('============================================\n\n');

num_seconds      = num_windows * steps_per_win;
fhr_estimates_Hz = zeros(1, num_seconds); 

chList = [getIdx(2,1,nWL), getIdx(2,2,nWL), ...
          getIdx(3,1,nWL), getIdx(3,2,nWL), ...
          getIdx(4,1,nWL), getIdx(4,2,nWL), ...
          getIdx(5,1,nWL), getIdx(5,2,nWL)];

for k = 1:num_windows
    meas    = struct();
    meas.f  = f_band;
    meas.Z  = MHR(k);
    meas.lambda  = detector_lambda;
    meas.alpha   = sigmoid_alpha;
    meas.beta    = sigmoid_beta;
    meas.std_fhr = std_fhr_hz;
    meas.std_mhr = std_mhr_hz;
    meas.Y  = zeros(numel(chList), numel(f_band));
    for c = 1:numel(chList)
        slice = cleaned_P{chList(c)}(:, k);
        meas.Y(c, :) = slice(f_band_idx).';
    end

    for s = 1:steps_per_win
        statePred = predict(pf, prior_gauss_std_hz, prior_poiss_lambda);              
        idx = (k-1)*steps_per_win + s;
        if s == steps_per_win
            fhr_estimates_Hz(idx) = correct(pf, meas);   
        else
            fhr_estimates_Hz(idx) = statePred;           
        end
    end
end


function particles = stateTransitionFn(particles, gauss_std_hz, poiss_lambda)
    N = numel(particles);
    g = particles + (gauss_std_hz * randn(N, 1))';
    p = particles + (poissrnd(poiss_lambda, N, 1)/60)';
    pool = [g; p];

    particles = pool(randperm(2*N, N));
    assert(isequal(size(particles), [1, N]));
end

function lhood = measurementLikelihoodFn(particles, meas)
    lambda  = meas.lambda;   % detector fusion weights
    alpha   = meas.alpha;    % sigmoid steepness
    beta    = meas.beta;     % sigmoid inflection

    f = meas.f(:).';  
    Y = meas.Y;       
    Z = meas.Z;
    df = f(2) - f(1);
    
    std_fhr = meas.std_fhr;
    std_mhr = meas.std_mhr;
    
    X = particles(:); 
    
    gauss_mhr  = (1/4) * (1/(std_mhr*sqrt(2*pi))) * exp(-0.5 * ((f - Z)/std_mhr).^2);
    gauss_mhr2 = (1/4) * (1/(std_mhr*sqrt(2*pi))) * exp(-0.5 * ((f - 2*Z)/std_mhr).^2);
    gauss_fhr = (1/2) * (1/(std_fhr*sqrt(2*pi))) * exp(-0.5 * ((f - X)/std_fhr).^2);
    
    target_curve = gauss_fhr + gauss_mhr + gauss_mhr2;
    
    % Matrix multiplication instead of integral
    reward_per_ch = (target_curve * Y.') * df; 
    
    % Apply lambda weights and sum across channels
    total = reward_per_ch * lambda(:); % Result is [N x 1]
    
    % Apply sigmoid
    lhood = 1 ./ (1 + exp(alpha * (-total + beta)));
end

%% Plotting

close all;
t_min    = t / 60;       
t_pf_min = (1:num_seconds) * predict_dt / 60;   
fhr_estimates_BPM = fhr_estimates_Hz * 60;
MHR_BPM           = MHR * 60;

% Pick a channel for the spectrogram 
showIdx = getIdx(3, 1, nWL);   % D3 WL1
f_BPM   = f * 60;

ref_on_t  = interp1(t_ref, ref, t_pf_min, 'linear');   
err_BPM   = fhr_estimates_BPM - ref_on_t;              
scoreMask = (t_pf_min >= 1) & ~isnan(ref_on_t);        

RMSE_BPM = sqrt(mean(err_BPM(scoreMask).^2)); 
MAE_BPM  = mean(abs(err_BPM(scoreMask)));

cc = corrcoef(fhr_estimates_BPM(scoreMask), ref_on_t(scoreMask));
R2 = cc(1,2)^2; 

fprintf('\n FHR tracking accuracy (t >= 1 min) \n');
fprintf('   RMSE = %6.2f BPM\n', RMSE_BPM);
fprintf('   MAE  = %6.2f BPM\n', MAE_BPM);
fprintf('   R^2  = %6.3f\n\n',   R2);

specCMap = parula;
C.ref   = [0.65 0.15 0.65];   % Purple - reference FHR
C.kubai = [1.00 0 0];   % red - KUBAI estimate
C.mhr   = [1.00 0.65 0.20];   % orange - maternal heart rate (MHR) reference
C.prior = [0.20 0.65 1.00];   % blue - prior stages (raw, bandpass, RLS fetal)
C.err   = [1.00 0.65 0.20];   % orange- error trace
C.zero  = [0.65 0.65 0.72];   % gray - zero / identity reference lines

% Fig 1: time-domain stages (raw -> bandpass -> RLS fetal)
Nsig    = numel(data{showIdx});
segLen  = min(10*Fs, Nsig);                 % 10 s window
seg     = floor(Nsig/2) + (1:segLen);
seg     = seg(seg <= Nsig);
tseg    = (seg - seg(1)) / Fs;              % s, starting at 0

figure('Name','1) Time-domain stages','Position',[60 60 900 700]);
subplot(3,1,1);
plot(tseg, data{showIdx}(seg), 'Color', C.prior); grid on;
ylabel('Raw (V)'); title(sprintf('Time-domain stages — %s', labels{showIdx}));
subplot(3,1,2);
plot(tseg, bpData{showIdx}(seg), 'Color', C.prior); grid on;
ylabel('Bandpassed');
subplot(3,1,3);
plot(tseg, e{showIdx}(seg), 'Color', C.prior); grid on;
xlabel('Time (s)'); ylabel('RLS fetal (e)');

% Fig 2: PSD before vs after RLS
[Pmix, fpsd] = pwelch(bpData{showIdx}(:), hann(window_samples), overlap_samples, window_samples, Fs);
[Pfet, ~   ] = pwelch(e{showIdx}(:),      hann(window_samples), overlap_samples, window_samples, Fs);
fpsd_bpm = fpsd * 60;

figure('Name','2) RLS maternal suppression','Position',[80 80 800 450]);
plot(fpsd_bpm, 10*log10(Pmix + eps), 'Color', C.kubai, 'LineWidth', 1.4); hold on;
plot(fpsd_bpm, 10*log10(Pfet + eps), 'Color', C.prior, 'LineWidth', 1.4);
xline(60,':','Color',C.zero); xline(120,':','Color',C.zero);
xline(110,':','Color',C.mhr);  xline(270,':','Color',C.mhr);
xlim([0 320]); grid on;
xlabel('Frequency (BPM)'); ylabel('PSD (dB)');
legend('Mixed (pre-RLS)','Fetal (post-RLS)','MHR band edges','FHR band edges');
title(sprintf('PSD before/after RLS — %s', labels{showIdx}));

% Fig 3: raw vs processed spectrogram for the representative channel 
[~, fr, tr, Praw] = spectrogram(e{showIdx}(:), hann(window_samples), overlap_samples, window_samples, Fs, 'power');

figure('Name','3) Raw vs processed PSD','Position',[100 100 1150 470]);

subplot(1,2,1);
Draw = 10*log10(Praw + eps);
imagesc(tr/60, fr*60, Draw); axis xy; ylim([60 300]);
colormap(gca, specCMap); clim([max(Draw(:))-40, max(Draw(:))]);
cb = colorbar; cb.Label.String = 'Power (dB)';
hold on; plot(t_ref, ref, '--', 'Color', C.ref, 'LineWidth', 1.3);
xlabel('Time (min)'); ylabel('Frequency (BPM)');
title(sprintf('Raw fetal PSD — %s', labels{showIdx}));

subplot(1,2,2);
Dcln = 10*log10(cleaned_P{showIdx} + eps);
imagesc(t_min, f_BPM, Dcln); axis xy; ylim([60 300]);
colormap(gca, specCMap); clim([max(Dcln(:))-35, max(Dcln(:))]);
cb = colorbar; cb.Label.String = 'Power (dB)';
hold on; plot(t_ref, ref, '--', 'Color', C.ref, 'LineWidth', 1.3);
xlabel('Time (min)'); ylabel('Frequency (BPM)');
title('Processed PSD (thresholded + normalized + band-limited)');
legend('Reference FHR','TextColor','w','Color',[0 0 0 0.4],'Location','northeast');

sgtitle('Spectrogram before and after processing');

% Fig 4: MHR estimate sanity check on the D1 (maternal) spectrogram 
sigD1 = bpData{getIdx(1,1,nWL)};
[~, fD1, tD1, PD1] = spectrogram(sigD1(:), hann(window_samples), overlap_samples, window_samples, Fs, 'power');

figure('Name','4) MHR estimate','Position',[120 120 950 470]);
DD1 = 10*log10(PD1 + eps);
imagesc(tD1/60, fD1*60, DD1); axis xy; ylim([40 160]);
colormap(gca, specCMap); clim([max(DD1(:))-40, max(DD1(:))]);
cb = colorbar; cb.Label.String = 'Power (dB)';
hold on;
plot(t_min, MHR_BPM, '-', 'Color', C.mhr, 'LineWidth', 2.0);
xlabel('Time (min)'); ylabel('Frequency (BPM)');
title('D1 maternal spectrogram with estimated MHR');
legend('MHR estimate','TextColor','w','Color',[0 0 0 0.4],'Location','northeast');

% Fig 5: processed spectrograms for the four fused detectors (D2-D5) 
figure('Name','5) Per-detector processed PSD','Position',[140 70 1050 780]);
detList = 2:nDet;
for di = 1:numel(detList)
    idxD = getIdx(detList(di), 1, nWL);
    subplot(2,2,di);
    Dd = 10*log10(cleaned_P{idxD} + eps);
    imagesc(t_min, f_BPM, Dd); axis xy; ylim([110 270]);
    colormap(gca, specCMap); clim([max(Dd(:))-35, max(Dd(:))]);
    cb = colorbar; cb.Label.String = 'Power (dB)';
    hold on;
    hRef = plot(t_ref, ref,     '--', 'Color', C.ref, 'LineWidth', 1.4);
    hMhr = plot(t_min, MHR_BPM, '--', 'Color', C.mhr, 'LineWidth', 1.0);
    xlabel('Time (min)'); ylabel('Frequency (BPM)');
    title(sprintf('D%d  (WL1)', detList(di)));
    if di == 1
        legend([hRef hMhr], {'Reference FHR','MHR'}, 'TextColor','w','Color',[0 0 0 0.4],'Location','northeast');
    end
end
sgtitle('Processed FHR-band PSD per detector (sensor-fusion inputs)');

% Fig 6: spectrogram overlay + error over time
figure('Name','6) KUBAI FHR tracking','Position',[100 60 1100 780]);

subplot(2,1,1);
Dsh = 10*log10(cleaned_P{showIdx} + eps);
imagesc(t_min, f_BPM, Dsh); axis xy; ylim([110 270]);
colormap(gca, specCMap); clim([max(Dsh(:))-35, max(Dsh(:))]);
cb = colorbar; cb.Label.String = 'Power (dB)';
xlabel('Time (min)'); ylabel('Frequency (BPM)');
title(sprintf('Processed PSD with FHR overlay -- %s', labels{showIdx}));
hold on;
plot(t_pf_min, fhr_estimates_BPM, '-',  'Color', C.kubai, 'LineWidth', 1.8);
plot(t_ref,    ref,               '--', 'Color', C.ref,   'LineWidth', 1.4);
plot(t_min,    MHR_BPM,           '-',  'Color', C.mhr,   'LineWidth', 1.2);
legend({'KUBAI','Reference FHR','MHR'}, 'Location','northeast','TextColor','w','Color',[0 0 0 0.4]);

subplot(2,1,2);
plot(t_pf_min, err_BPM, '-', 'Color', C.err, 'LineWidth', 1.2); hold on;
yline(0, '--', 'Color', C.zero);
grid on; ylim([-50 50]);
xlabel('Time (min)'); ylabel('Error (BPM)');
title(sprintf('KUBAI - Reference error   (RMSE = %.2f BPM,  MAE = %.2f BPM,  t >= 1 min)', ...
              RMSE_BPM, MAE_BPM));
sgtitle('TFO Fetal Heart Rate Tracking (KUBAI)');


% Fig 7: estimate vs reference scatter (paper Fig 15 style)
figure('Name','7) Estimate vs reference','Position',[200 180 480 460]);
lims = [100 280];
plot(ref_on_t(scoreMask), fhr_estimates_BPM(scoreMask), '.', 'Color', C.prior, 'MarkerSize', 9); hold on;
plot(lims, lims, '--', 'Color', C.zero, 'LineWidth', 1.2); 
axis square; xlim(lims); ylim(lims); grid on;
xlabel('Reference FHR (BPM)'); ylabel('Estimated FHR (BPM)');
title('KUBAI vs. Reference FHR');
text(lims(1)+8, lims(2)-10, ...
     sprintf('R^2 = %.3f\nRMSE = %.2f BPM\nMAE = %.2f BPM', R2, RMSE_BPM, MAE_BPM), ...
     'FontSize',10, 'FontWeight','bold', 'Color',C.ref, 'VerticalAlignment','top', ...
     'BackgroundColor','none', 'EdgeColor',C.zero);
    
    
function idx = getIdx(ch, wl, nWL)
    idx = (ch - 1) * nWL + wl;
end

function maternal = estimateMHR(signal, Fs, window_samples, overlap_samples)
    % Detector 1, Wavelength 1 (The Maternal Reference)
    
    [~, f, ~, P_D1] = spectrogram(signal(:), hann(window_samples), overlap_samples, window_samples, Fs, 'power');

    %Maternal Heart Rate band (60 to 120 BPM / 1 to 2 Hz)
    mhr_band_idx = find(f >= 1.0-0.1 & f <= 2.0+0.1);
    f_mhr_band = f(mhr_band_idx);

    num_windows = size(P_D1, 2);
    mhr_array_hz = zeros(1, num_windows);

    for t = 1:num_windows
        [~, locs] = findpeaks(P_D1(mhr_band_idx, t), f_mhr_band, 'SortStr', 'descend', 'NPeaks', 4, 'MinPeakDistance', 0.3); 
        if ~isempty(locs)
            mhr_array_hz(t) = min(locs); 
        else
            mhr_array_hz(t) = NaN; 
        end
    end

    maternal = mhr_array_hz;
end



function bpData = bp(signal, Fs, fpass)
    [z, p, k] = butter(4, fpass / (Fs/2), 'bandpass');
    sos = zp2sos(z, p, k);
    centered_signal = signal - mean(signal);
    bpData = sosfilt(sos, centered_signal);
end