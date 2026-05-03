clc
clear


T = 10;
fs = 1000;

   
t = 0:1/fs:(T-1/fs); 


F1 = 100;
A1 = 1;
theta1 = 0;
F2 = 75;
A2 = 10;
theta2 = pi/2;


s1 = A1*sin(2*pi*F1*t + theta1);
s2 = A2*sin(2*pi*F2*t + theta2);

s = s1 + s2;


figure;

subplot(2, 1, 1);

plot(t * 1000, s);
title('Time Domain Signal');
xlabel('Time (ms)');
ylabel('Amplitude');
xlim([0 50]);


subplot(2, 1, 2);

[p, f] = pspectrum(s, fs);
plot(f, 10*log10(p), '-r');

title('Power Spectrum');
xlabel('Frequency (Hz)');
ylabel('Power (dB)');
grid on;

xlim([0 200]);


variances = [0.1, 0.7, 1, 2];

figure('Position', [100, 100, 1200, 800]);
for i = 1:length(variances)

    var = variances(i);
    std_dev = sqrt(var);

    s_noisy = s + std_dev * randn(size(t));
    
    subplot(4, 2, 2*i - 1);

    plot(t * 1000, s_noisy);
    title(sprintf('Time Domain (Variance = %.1f)', var));
    xlabel('Time (ms)');
    ylabel('Amplitude');
    xlim([0 50]);
    grid on;
 
    subplot(4, 2, 2*i); 
    [p, f] = pspectrum(s_noisy, fs);
    plot(f, 10*log10(p), 'r-');

    title(sprintf('Power Spectrum (Variance = %.1f)', var));
    xlabel('Frequency (Hz)');
    ylabel('Power (dB)');
    xlim([0 200]);
    ylim([-70 25]); 
    grid on;
end

sgtitle('Gaussian Noise + Signal');


figure;

colors = ["r-", "b-", "g-"];
hold on;
for i = 1:3
    subplot(2, 1, 1);
    hold on;
    noise = randn(size(t));
    %[pxx, f] = periodogram(noise, rectwin(length(noise)), length(noise), fs, "onesided", "power");
    %pxx_dB = 10 * log10(pxx);
    [p, f] = pspectrum(noise, fs);
    plot(f, 10*log10(p), colors(i));

    subplot(2,1, 2)
    hold on;
    [pxx, f] = pwelch(noise, 100, [], 2048, fs);
    pxx_dB = 10 * log10(pxx);
    plot(f, pxx_dB, colors(i));
end


subplot(2, 1, 1);
title('Raw Power Spectrum of Gaussian Noise');
xlabel('Frequency (Hz)');
ylabel('Power (dB)');
legend('Signal 1', 'Signal 2', 'Signal 3');
grid on;
hold off;

subplot(2, 1, 2);
title('Estimated PSD using Welch''s Method (Window = 100)');
xlabel('Frequency (Hz)');
ylabel('dB/Hz');
legend('Signal 1', 'Signal 2', 'Signal 3');
grid on;
hold off;






