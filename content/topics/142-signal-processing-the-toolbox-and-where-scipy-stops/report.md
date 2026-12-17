# 142 — Signal Processing, the Toolbox, and Where SciPy Stops

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at
SciPy's signal toolbox is for one. Dimensionally regularly-sampled signals: filters (lfilter, butter, cheby1, sosfilt), sliding windows, FFT, STFT, resampling, peak finding, undoing aliasing. The FFT machinery itself lives in scipy.fft: the discrete Fourier transform (DFT), the sampling bound (Nyquist frequency fs/2), and rfft that computes the symmetric spectrum without the second half. On SciPy-lectures, scipy.signal, scipy.fftpack and scipy.ndimage are named in the SciPy landscape alongside scipy.integrate. Where SciPy stops: it handles regular 1-D sampling — it does not stream video, it does not accept wavelets, and it does not handle batch processing of irregularly-sampled data. The signal toolbox itself: butter (Butterworth IIR filter design), cheby1 (Chebyshev Type I IIR filter design), sosfilt (Filter data using second-order sections), resample (Resample data using anti-aliasing high-quality sinc interpolation), stft (Short-time Fourier transform), spectrogram (Produce a spectrogram of a signal), find_peaks (Find the peaks in a signal), and windows. The DFT is `X_l := sum_{k=0}^{n-1} x_k e^{-2πjkl/n}` — and the Nyquist frequency is exactly half the sampling rate: the sampling rate must be at least 2x the highest frequency in the signal.

## Deep reads

### Source 1: https://docs.scipy.org/doc/scipy/tutorial/signal.html — SciPy signal tutorial
**URL:** https://docs.scipy.org/doc/scipy/tutorial/signal.html
- "Scipy Signal is for 1D, regularly-sampled signals."
- "The subroutine filters() in scipy.signal: filter a signal using an FIR or IIR filter. The filter can be any type..."
- "butter: Butterworth IIR filter design... cheby1: Chebyshev Type I IIR filter design... sosfilt: Filter data using second-order sections..."
- "find_peaks: Find the peaks in a signal... resample: Resample data using anti-aliasing high-quality sinc interpolation..."
- "stft: Short-time Fourier transform... spectrogram: Produce a spectrogram of a signal."
- "Module scipy.signal has a useful function for creating windowed signals, windows."
- "discrete Fourier transform (DFT) and its inverse (as implemented using efficient FFT calculations in the scipy.fft module) is given by X_l := sum_{k=0}^{n-1} x_k e^{-2πjkl/n}."

### Source 2: https://realpython.com/python-scipy-fft — Real Python: Fourier Transforms With scipy.fft
**URL:** https://realpython.com/python-scipy-fft
- "The Fourier transform can be subdivided into different types of transform. The most basic subdivision is based on the kind of data the transform operates on: continuous functions or discrete functions. This tutorial will deal with only the discrete Fourier transform (DFT)."
- "You may have noticed that fft() returns a maximum frequency of just over 20 thousand Hertz, 22050Hz, to be exact. This value is exactly half of our sampling rate and is called the Nyquist frequency."
- "It's a fundamental concept in signal processing and means that your sampling rate has to be at least twice the highest frequency in your signal."
- "Making It Faster With rfft()"
- "The scipy.fft module may look intimidating at first since there are many functions... The good news is that you only need to understand a few core concepts to start using the module."

### Source 3: https://scipy-lectures.org/intro/scipy.html — SciPy intro
**URL:** https://scipy-lectures.org/intro/scipy.html
- "1.6.8. Fast Fourier transforms: scipy.fftpack"
- "1.6.9. Signal processing: scipy.signal"
- "1.6.10. Image manipulation: scipy.ndimage"
- "1.6.7. Numerical integration: scipy.integrate"
- "Solution: scipy.signal resample(): resample a signal to n points using FFT."
- ">>> t = np.linspace(0, 5, 100); x = np.sin(t); from scipy import signal; x_resampled = signal.resample(x, 25)"
- ">>> from scipy import fftpack; sig_fft = fftpack.fft(sig); freqs = fftpack.fftfreq(sig.size, d=time_step)"
- "As the signal comes from a real function, the Fourier transform is symmetric."

## The single fact
**SciPy's signal toolbox is the 1-D regular-sampling toolkit: scipy.signal for filters/FFT/STFT/resampling, scipy.fft for the DFT (with the Nyquist boundary fs/2), and where SciPy stops is anywhere the signal is irregular, non-stationary, or batch video.**

## Source list
1. `scipy-signal.md` — The scipy.signal toolbox: filters, resample, stft, spectrogram, find_peaks, windows, FFT
2. `realpython-fft.md` — DFT and Nyquist frequency: fs/2 is the sampling bound, rfft
3. `scipy-lectures-signal.md` — SciPy landscape: scipy.signal, scipy.fftpack, scipy.ndimage side by side
