# 064 — Signal Processing, the Toolbox, and Where SciPy Stops

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

SciPy's signal toolbox handles one kind of object: a regularly sampled array of numbers. `scipy.signal` holds the filters (`butter`, `cheby1`, `sosfilt`, `filtfilt`), the time-frequency views (`stft`, `spectrogram`, `welch`), resampling (`resample`, `resample_poly`, `decimate`) and detection (`find_peaks`). `scipy.fft` holds the transform itself (`rfft`, `irfft`, `rfftfreq`, `next_fast_len`). Everything rests on one promise: samples every T seconds of a signal whose highest frequency is below fs/2. Where that promise holds, the toolbox is close to complete. Where it breaks (irregular samples, wavelets, streaming, video), SciPy stops and another library starts.

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="A pipeline from sensor to decision: sensor, sampling, digital filtering, Fourier transform, decision. SciPy owns the middle three stages, drawn as accent boxes; the sensor and the final decision are outside it.">
<defs><marker id="d129a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="10" y="50" width="76" height="40" rx="6"/>
<text class="s" x="48" y="74" text-anchor="middle">sensor</text>
<rect class="bxa" x="106" y="50" width="76" height="40" rx="6"/>
<text class="s" x="144" y="74" text-anchor="middle">sample</text>
<rect class="bxa" x="202" y="50" width="76" height="40" rx="6"/>
<text class="s" x="240" y="74" text-anchor="middle">filter</text>
<rect class="bxa" x="298" y="50" width="76" height="40" rx="6"/>
<text class="s" x="336" y="74" text-anchor="middle">FFT / STFT</text>
<rect class="bx" x="394" y="50" width="76" height="40" rx="6"/>
<text class="s" x="432" y="74" text-anchor="middle">decide</text>
<path class="ln" d="M86,70 H104" marker-end="url(#d129a)"/>
<path class="ln" d="M182,70 H200" marker-end="url(#d129a)"/>
<path class="ln" d="M278,70 H296" marker-end="url(#d129a)"/>
<path class="ln" d="M374,70 H392" marker-end="url(#d129a)"/>
<text class="s m" x="144" y="110" text-anchor="middle">x[n], fs</text>
<text class="s m" x="240" y="110" text-anchor="middle">clean x[n]</text>
<text class="s m" x="336" y="110" text-anchor="middle">X[k] or Z[t,f]</text>
<path class="gr" d="M106,126 H374"/>
<text class="s" x="240" y="148" text-anchor="middle">regular 1-D samples: this is SciPy's home turf</text>
<text class="s m" x="240" y="174" text-anchor="middle">fs &gt; 2B before sampling, or the later stages cannot undo it</text>
</svg>
<figcaption>The toolbox sits between the sensor and the decision: SciPy owns sampling arithmetic, filtering and spectral views, not the physics or the final call.</figcaption>
</figure>

## How it works inside

### Sampling is the first filter

The sampling theorem says a signal with no content above B hertz is fully determined by samples spaced closer than 1/(2B) seconds. The boundary fs/2 is the **Nyquist frequency**. Above it, a component at f comes back folded to |f − k·fs| for the integer k that lands it in [0, fs/2]. That is aliasing, and it is irreversible: once two frequencies share the same samples, no later filter can tell them apart. So any reduction of the sample rate must be preceded by a low-pass filter. `decimate` and `resample_poly` do that for you; `x[::4]` does not.

<figure class="dg">
<svg viewBox="0 0 480 215" role="img" aria-label="A 8 hertz cosine and a 2 hertz cosine sampled 10 times per second. Both curves pass through the same ten sample dots, because 8 hertz folds to 2 hertz at a sampling rate of 10 hertz.">
<text class="h" x="20" y="22">8 Hz sampled at 10 Hz</text>
<polyline class="ln" points="30.0,60.0 32.1,61.4 34.2,65.6 36.3,72.2 38.4,80.9 40.5,91.1 42.6,102.2 44.7,113.4 46.8,124.2 48.9,133.7 51.0,141.4 53.1,146.8 55.2,149.6 57.3,149.6 59.4,146.8 61.5,141.4 63.6,133.7 65.7,124.2 67.8,113.4 69.9,102.2 72.0,91.1 74.1,80.9 76.2,72.2 78.3,65.6 80.4,61.4 82.5,60.0 84.6,61.4 86.7,65.6 88.8,72.2 90.9,80.9 93.0,91.1 95.1,102.2 97.2,113.4 99.3,124.2 101.4,133.7 103.5,141.4 105.6,146.8 107.7,149.6 109.8,149.6 111.9,146.8 114.0,141.4 116.1,133.7 118.2,124.2 120.3,113.4 122.4,102.2 124.5,91.1 126.6,80.9 128.7,72.2 130.8,65.6 132.9,61.4 135.0,60.0 137.1,61.4 139.2,65.6 141.3,72.2 143.4,80.9 145.5,91.1 147.6,102.2 149.7,113.4 151.8,124.2 153.9,133.7 156.0,141.4 158.1,146.8 160.2,149.6 162.3,149.6 164.4,146.8 166.5,141.4 168.6,133.7 170.7,124.2 172.8,113.4 174.9,102.2 177.0,91.1 179.1,80.9 181.2,72.2 183.3,65.6 185.4,61.4 187.5,60.0 189.6,61.4 191.7,65.6 193.8,72.2 195.9,80.9 198.0,91.1 200.1,102.2 202.2,113.4 204.3,124.2 206.4,133.7 208.5,141.4 210.6,146.8 212.7,149.6 214.8,149.6 216.9,146.8 219.0,141.4 221.1,133.7 223.2,124.2 225.3,113.4 227.4,102.2 229.5,91.1 231.6,80.9 233.7,72.2 235.8,65.6 237.9,61.4 240.0,60.0 242.1,61.4 244.2,65.6 246.3,72.2 248.4,80.9 250.5,91.1 252.6,102.2 254.7,113.4 256.8,124.2 258.9,133.7 261.0,141.4 263.1,146.8 265.2,149.6 267.3,149.6 269.4,146.8 271.5,141.4 273.6,133.7 275.7,124.2 277.8,113.4 279.9,102.2 282.0,91.1 284.1,80.9 286.2,72.2 288.3,65.6 290.4,61.4 292.5,60.0 294.6,61.4 296.7,65.6 298.8,72.2 300.9,80.9 303.0,91.1 305.1,102.2 307.2,113.4 309.3,124.2 311.4,133.7 313.5,141.4 315.6,146.8 317.7,149.6 319.8,149.6 321.9,146.8 324.0,141.4 326.1,133.7 328.2,124.2 330.3,113.4 332.4,102.2 334.5,91.1 336.6,80.9 338.7,72.2 340.8,65.6 342.9,61.4 345.0,60.0 347.1,61.4 349.2,65.6 351.3,72.2 353.4,80.9 355.5,91.1 357.6,102.2 359.7,113.4 361.8,124.2 363.9,133.7 366.0,141.4 368.1,146.8 370.2,149.6 372.3,149.6 374.4,146.8 376.5,141.4 378.6,133.7 380.7,124.2 382.8,113.4 384.9,102.2 387.0,91.1 389.1,80.9 391.2,72.2 393.3,65.6 395.4,61.4 397.5,60.0 399.6,61.4 401.7,65.6 403.8,72.2 405.9,80.9 408.0,91.1 410.1,102.2 412.2,113.4 414.3,124.2 416.4,133.7 418.5,141.4 420.6,146.8 422.7,149.6 424.8,149.6 426.9,146.8 429.0,141.4 431.1,133.7 433.2,124.2 435.3,113.4 437.4,102.2 439.5,91.1 441.6,80.9 443.7,72.2 445.8,65.6 447.9,61.4 450.0,60.0"/>
<polyline class="la" points="30.0,60.0 32.1,60.1 34.2,60.4 36.3,60.8 38.4,61.4 40.5,62.2 42.6,63.2 44.7,64.3 46.8,65.6 48.9,67.0 51.0,68.6 53.1,70.3 55.2,72.2 57.3,74.2 59.4,76.3 61.5,78.5 63.6,80.9 65.7,83.3 67.8,85.8 69.9,88.4 72.0,91.1 74.1,93.8 76.2,96.6 78.3,99.4 80.4,102.2 82.5,105.0 84.6,107.8 86.7,110.6 88.8,113.4 90.9,116.2 93.0,118.9 95.1,121.6 97.2,124.2 99.3,126.7 101.4,129.1 103.5,131.5 105.6,133.7 107.7,135.8 109.8,137.8 111.9,139.7 114.0,141.4 116.1,143.0 118.2,144.4 120.3,145.7 122.4,146.8 124.5,147.8 126.6,148.6 128.7,149.2 130.8,149.6 132.9,149.9 135.0,150.0 137.1,149.9 139.2,149.6 141.3,149.2 143.4,148.6 145.5,147.8 147.6,146.8 149.7,145.7 151.8,144.4 153.9,143.0 156.0,141.4 158.1,139.7 160.2,137.8 162.3,135.8 164.4,133.7 166.5,131.5 168.6,129.1 170.7,126.7 172.8,124.2 174.9,121.6 177.0,118.9 179.1,116.2 181.2,113.4 183.3,110.6 185.4,107.8 187.5,105.0 189.6,102.2 191.7,99.4 193.8,96.6 195.9,93.8 198.0,91.1 200.1,88.4 202.2,85.8 204.3,83.3 206.4,80.9 208.5,78.5 210.6,76.3 212.7,74.2 214.8,72.2 216.9,70.3 219.0,68.6 221.1,67.0 223.2,65.6 225.3,64.3 227.4,63.2 229.5,62.2 231.6,61.4 233.7,60.8 235.8,60.4 237.9,60.1 240.0,60.0 242.1,60.1 244.2,60.4 246.3,60.8 248.4,61.4 250.5,62.2 252.6,63.2 254.7,64.3 256.8,65.6 258.9,67.0 261.0,68.6 263.1,70.3 265.2,72.2 267.3,74.2 269.4,76.3 271.5,78.5 273.6,80.9 275.7,83.3 277.8,85.8 279.9,88.4 282.0,91.1 284.1,93.8 286.2,96.6 288.3,99.4 290.4,102.2 292.5,105.0 294.6,107.8 296.7,110.6 298.8,113.4 300.9,116.2 303.0,118.9 305.1,121.6 307.2,124.2 309.3,126.7 311.4,129.1 313.5,131.5 315.6,133.7 317.7,135.8 319.8,137.8 321.9,139.7 324.0,141.4 326.1,143.0 328.2,144.4 330.3,145.7 332.4,146.8 334.5,147.8 336.6,148.6 338.7,149.2 340.8,149.6 342.9,149.9 345.0,150.0 347.1,149.9 349.2,149.6 351.3,149.2 353.4,148.6 355.5,147.8 357.6,146.8 359.7,145.7 361.8,144.4 363.9,143.0 366.0,141.4 368.1,139.7 370.2,137.8 372.3,135.8 374.4,133.7 376.5,131.5 378.6,129.1 380.7,126.7 382.8,124.2 384.9,121.6 387.0,118.9 389.1,116.2 391.2,113.4 393.3,110.6 395.4,107.8 397.5,105.0 399.6,102.2 401.7,99.4 403.8,96.6 405.9,93.8 408.0,91.1 410.1,88.4 412.2,85.8 414.3,83.3 416.4,80.9 418.5,78.5 420.6,76.3 422.7,74.2 424.8,72.2 426.9,70.3 429.0,68.6 431.1,67.0 433.2,65.6 435.3,64.3 437.4,63.2 439.5,62.2 441.6,61.4 443.7,60.8 445.8,60.4 447.9,60.1 450.0,60.0"/>
<circle class="fw" cx="30" cy="60.0" r="4"/>
<circle class="fw" cx="72" cy="91.1" r="4"/>
<circle class="fw" cx="114" cy="141.4" r="4"/>
<circle class="fw" cx="156" cy="141.4" r="4"/>
<circle class="fw" cx="198" cy="91.1" r="4"/>
<circle class="fw" cx="240" cy="60.0" r="4"/>
<circle class="fw" cx="282" cy="91.1" r="4"/>
<circle class="fw" cx="324" cy="141.4" r="4"/>
<circle class="fw" cx="366" cy="141.4" r="4"/>
<circle class="fw" cx="408" cy="91.1" r="4"/>
<path class="gr" d="M20,170 H460"/>
<text class="s m" x="30" y="188">0 s</text>
<text class="s m" x="450" y="188" text-anchor="end">1 s</text>
<text class="s" x="20" y="208">thin: 8 Hz · thick: 2 Hz · dots: one sample every 0.1 s</text>
</svg>
<figcaption>8 Hz is above Nyquist (5 Hz), so it folds to |8 − 10| = 2 Hz: the dots fit both waves and the samples cannot say which one was there.</figcaption>
</figure>

### The FFT half: bins, leakage, and the one-sided trick

The DFT is `X[l] = Σ x[k]·e^(−2πi·kl/N)` for k, l = 0 … N−1. N samples give N bins spaced fs/N = 1/T apart, so the record length T, not the number of points, sets the true resolution (the Rayleigh frequency 1/T). `rfft` returns only the N/2+1 non-negative bins of a real signal; `irfft` needs the original n because an even-length spectrum is ambiguous about the last bin. A finite record is a rectangular window, and its sidelobes smear any tone that does not sit exactly on a bin (**leakage**); window functions trade a wider main lobe for lower sidelobes. Zero-padding gives more bins but no new resolution. And N with a large prime factor is slow, which is why `next_fast_len` exists. The default normalization is `"backward"`: the forward transform is not divided by N, so scale it yourself.

### The filter half: difference equations, and why SOS

A digital filter is the difference equation `Σ a[k]·y[n−k] = Σ b[k]·x[n−k]`. If a[k] is nonzero for k ≥ 1 the filter is **IIR** and feeds back; otherwise it is **FIR** and is a plain convolution. `lfilter` runs the recursion in direct-form II transposed, carrying state `zi` from sample to sample. The `(b, a)` form is a single high-order polynomial and it loses precision fast: poles drift, and a 13th-order filter can literally go unstable in floating point. The **SOS** form stores a cascade of second-order sections, each row `[b0, b1, b2, a0, a1, a2]`, and is the form to use. `filtfilt`/`sosfiltfilt` run the filter forward and then backward: zero phase, but twice the order and a padded edge. `lfilter_zi`/`sosfilt_zi` give the steady-state initial condition so a block of samples starts without a transient.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="A high-order filter is a cascade of second-order sections. x[n] enters biquad 1, its output enters biquad 2, then biquad 3, giving y[n]. Each biquad has six coefficients and a feedback path from its poles.">
<defs><marker id="d129c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s mono" x="10" y="60">x[n]</text>
<path class="ln" d="M48,55 H64" marker-end="url(#d129c)"/>
<rect class="bxa" x="64" y="34" width="104" height="42" rx="6"/>
<text class="s" x="116" y="52" text-anchor="middle">biquad 1</text>
<text class="s m mono" x="116" y="68" text-anchor="middle">b0 b1 b2 / a0 a1 a2</text>
<path class="lw dash" d="M154,78 V94 H78 V78" marker-end="url(#d129c)"/>
<path class="ln" d="M168,55 H192" marker-end="url(#d129c)"/>
<rect class="bxa" x="192" y="34" width="104" height="42" rx="6"/>
<text class="s" x="244" y="52" text-anchor="middle">biquad 2</text>
<text class="s m mono" x="244" y="68" text-anchor="middle">b0 b1 b2 / a0 a1 a2</text>
<path class="lw dash" d="M282,78 V94 H206 V78" marker-end="url(#d129c)"/>
<path class="ln" d="M296,55 H320" marker-end="url(#d129c)"/>
<rect class="bxa" x="320" y="34" width="104" height="42" rx="6"/>
<text class="s" x="372" y="52" text-anchor="middle">biquad 3</text>
<text class="s m mono" x="372" y="68" text-anchor="middle">b0 b1 b2 / a0 a1 a2</text>
<path class="lw dash" d="M410,78 V94 H334 V78" marker-end="url(#d129c)"/>
<path class="ln" d="M424,55 H448" marker-end="url(#d129c)"/>
<text class="s mono" x="470" y="60" text-anchor="end">y[n]</text>
<text class="s m" x="240" y="128" text-anchor="middle">sixth-order filter = three biquads, each numerically well behaved</text>
<text class="s" x="240" y="154" text-anchor="middle">dashed loop: the poles, i.e. the feedback in each section</text>
</svg>
<figcaption>An eighth-order filter becomes four second-order sections in series; keeping each section small is what keeps the poles inside the unit circle.</figcaption>
</figure>

### Time-frequency: STFT and the fixed-resolution bargain

The STFT cuts the signal into short windows, FFTs each one, and slides the window by a hop. The result is a 2-D array: frequency down one axis, time along the other. The catch is that the window size is fixed, so you must choose: a wide window separates close frequencies but blurs when they happened; a narrow window does the opposite. The product of the two resolutions cannot be made arbitrarily small (Gabor limit). The spectrogram is just |STFT|², and Welch's method is the same idea for the power spectrum: split, window, average, which lowers variance at the cost of frequency resolution. `ShortTimeFFT` is the modern object with the window and hop baked in; `stft` and `spectrogram` are the legacy functions.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Two time-frequency panels. A long window gives a wide box in time and a thin box in frequency. A short window gives a narrow box in time and a tall box in frequency. The two boxes have the same area.">
<text class="s m" x="20" y="38">time →</text>
<text class="s m" x="20" y="52">freq ↑</text>
<defs><marker id="d129d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="58" width="200" height="120"/>
<text class="s" x="120" y="76" text-anchor="middle">long window</text>
<ellipse class="la" cx="120" cy="122" rx="76" ry="13"/>
<path class="ln" d="M44,196 H196" marker-end="url(#d129d)"/>
<text class="s" x="120" y="214" text-anchor="middle">Δt large</text>
<path class="ln" d="M34,108 V136" marker-end="url(#d129d)"/>
<text class="s" x="44" y="104">Δf small</text>
<rect class="bx" x="260" y="58" width="200" height="120"/>
<text class="s" x="360" y="76" text-anchor="middle">short window</text>
<ellipse class="la" cx="360" cy="122" rx="16" ry="54"/>
<path class="ln" d="M284,196 H436" marker-end="url(#d129d)"/>
<text class="s" x="360" y="214" text-anchor="middle">Δt small</text>
<path class="ln" d="M274,72 V172" marker-end="url(#d129d)"/>
<text class="s" x="284" y="68">Δf large</text>
<text class="s ac" x="240" y="234" text-anchor="middle">same area: Δt · Δf is bounded below</text>
</svg>
<figcaption>The window trades time resolution for frequency resolution; you can move the box, not shrink it, so pick the side your question needs.</figcaption>
</figure>

### The rest of the box

`resample` is FFT-based and treats the input as periodic; `resample_poly` upsamples, runs a zero-phase FIR, and downsamples, which is usually the better choice. `find_peaks` finds local maxima and then filters them by height, threshold, distance, prominence, width or plateau size. `hilbert` builds the analytic signal (useful for envelopes), `savgol_filter` fits a local polynomial (useful for smooth derivatives), `medfilt` removes impulses while keeping edges, `detrend` removes a mean or line before an FFT, and `get_window` makes the same windows the spectral functions use.

## Code that runs

```python
import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq

fs, n = 1024.0, 1024
t = np.arange(n) / fs
x = np.sin(2 * np.pi * 64 * t) + 0.5 * np.sin(2 * np.pi * 128 * t)

X = rfft(x) / n            # default norm="backward": scale it yourself
f = rfftfreq(n, 1 / fs)    # 0 .. fs/2, one bin every 1 Hz
print(f[np.argmax(abs(X))], f[1])  # 64.0 1.0
```

```python
import numpy as np
from scipy import signal

fs = 1024.0
x = np.sin(2 * np.pi * 64 * np.arange(1024) / fs)
sos = signal.butter(8, 40, "lowpass", fs=fs, output="sos")  # (4, 6)
w, h = signal.sosfreqz(sos, fs=fs)                           # check before you use it
y = signal.sosfiltfilt(sos, x)                               # zero phase, order 16

zi = np.zeros((sos.shape[0], 2))    # keep state across blocks
out = []
for block in np.array_split(x, 8):
    yb, zi = signal.sosfilt(sos, block, zi=zi)
    out.append(yb)
print(np.allclose(np.concatenate(out), signal.sosfilt(sos, x)))  # True
```

```python
import numpy as np
from scipy import signal

fs = 1024.0
x = np.sin(2 * np.pi * 64 * np.arange(1024) / fs)
sft = signal.ShortTimeFFT(signal.windows.hann(256), hop=64, fs=fs)
Z = sft.stft(x)                     # (freq, time) = (129, 13)
peaks, props = signal.find_peaks(x, prominence=1.0, distance=50)

t_u = np.sort(np.random.default_rng(0).uniform(0, 10, 500))
y_u = np.sin(2 * np.pi * 1.3 * t_u)
f_u = np.linspace(0.5, 2.0, 2000)
p = signal.lombscargle(t_u, y_u, 2 * np.pi * f_u, precenter=True)  # radians/s
print(f_u[np.argmax(p)])            # 1.2999
```

## Pitfalls

- **Decimating without an anti-alias filter.** `x[::4]` folds everything above fs/8 back into the band. Use `decimate` or `resample_poly`.
- **Filtering after aliasing.** Once folded, a component is indistinguishable from a real one; no filter can remove it.
- **Designing high-order filters in `(b, a)`.** Poles drift and the filter can go unstable. Design with `output="sos"` and filter with `sosfilt`.
- **Forgetting `filtfilt`'s padding.** `padlen` defaults to `3 * max(len(a), len(b))` and must be less than `len(x) - 1`; short signals need an explicit smaller value.
- **Comparing cutoffs across families.** `firwin` cuts at half amplitude (−6 dB), `iirfilter` at half power (−3 dB).
- **Reading `rfft` as an amplitude spectrum.** Divide by n; for power, double the interior bins and leave DC and Nyquist alone.
- **Zero-padding to "increase resolution".** It interpolates the spectrum; the resolution is still 1/T.
- **Assuming `resample` is boundary-safe.** It assumes the signal is periodic and wraps the ends.
- **Running `find_peaks` on noisy data or NaNs.** Smooth first, and drop NaNs; the function warns that NaNs give unexpected results.
- **Passing hertz to `lombscargle`.** Its frequencies are angular, 2πf, in radians per second.
- **Ignoring the IIR phase shift.** Peak positions move; `filtfilt` fixes phase but cannot run in streaming.

## Where SciPy stops

The boundary is not a missing function here and there; it is where the assumptions stop being true. SciPy assumes **regularly sampled, finite, in-memory, real-or-complex 1-D arrays** (plus N-D arrays for convolution and `ndimage`). Leave that world and you need another tool:

- **Irregular samples.** The non-uniform DFT is well defined, and O(N log N) NUFFT algorithms exist, but SciPy only offers `lombscargle` (a periodogram, with no inverse) plus generic interpolation. Use `finufft` or `pynufft` for real NUFFT work.
- **Wavelets.** SciPy has no general DWT/CWT; PyWavelets provides 1-D/2-D/n-D transforms and over 100 filters.
- **Streaming and real time.** `sosfilt` carries state, but buffering, latency and scheduling are your loop's job; there is no streaming abstraction.
- **Scale and GPU.** Array API support is experimental (CuPy on GPU, PyTorch on CPU); for real batched or GPU work use CuPy, PyTorch or JAX.
- **Media I/O and codecs.** SciPy reads `.wav` through `scipy.io.wavfile`, but for compressed audio, video or metadata use `soundfile`, `librosa`, `imageio` or `ffmpeg`.
- **Learned and adaptive filters.** Wiener and median filters are there; anything trained belongs in PyTorch or scikit-learn.
- **Beyond the STFT.** Wavelet scalograms, reassignment, synchrosqueezing: `ssqueezepy`, `librosa`.
- **System identification and control.** `python-control`; SciPy has the LTI classes but not the design workflow.
- **Statistical inference on spectra.** `statsmodels` and `spectrum` for confidence bands, multitaper and model-based spectra.

<figure class="dg">
<svg viewBox="0 0 480 306" role="img" aria-label="A two-column map. The left column, SciPy covers, lists regular 1-D samples, IIR and FIR filters, FFT and STFT, resampling and peak finding, N-D filters, and convolution. The right column, SciPy stops, lists irregular samples needing NUFFT, wavelets needing PyWavelets, streaming needing your own state loop, GPU work needing CuPy or PyTorch, audio and video needing librosa or ffmpeg, and learned filters needing PyTorch.">
<rect class="bxo" x="10" y="10" width="220" height="30" rx="6"/>
<text class="s ok" x="120" y="30" text-anchor="middle">SciPy covers</text>
<rect class="bxw" x="250" y="10" width="220" height="30" rx="6"/>
<text class="s wa" x="360" y="30" text-anchor="middle">SciPy stops, and what to use</text>
<text class="s" x="20" y="66">regular 1-D samples</text>
<text class="s" x="260" y="66">irregular samples → NUFFT</text>
<text class="s" x="20" y="102">IIR / FIR filters, SOS</text>
<text class="s" x="260" y="102">wavelets → PyWavelets</text>
<text class="s" x="20" y="138">FFT, STFT, Welch</text>
<text class="s" x="260" y="138">streaming → your state loop</text>
<text class="s" x="20" y="174">resample, find_peaks</text>
<text class="s" x="260" y="174">GPU / batches → CuPy, torch</text>
<text class="s" x="20" y="210">N-D filters (ndimage)</text>
<text class="s" x="260" y="210">audio, video → librosa, ffmpeg</text>
<text class="s" x="20" y="246">convolution, B-splines</text>
<text class="s" x="260" y="246">learned filters → PyTorch</text>
<path class="gr" d="M240,50 V266"/>
<text class="s m" x="240" y="290" text-anchor="middle">the line is where the assumptions (regular, finite, in memory) stop</text>
</svg>
<figcaption>SciPy is the toolbox for regular in-memory arrays; irregular sampling, wavelets, streaming, GPUs and media I/O each hand off to a specialist library.</figcaption>
</figure>

## Deep reads

### Source 1: https://docs.scipy.org/doc/scipy/tutorial/signal.html — SciPy signal tutorial
**URL:** https://docs.scipy.org/doc/scipy/tutorial/signal.html
- "The signal processing toolbox currently contains some filtering functions, a limited set of filter design tools, and a few B-spline interpolation algorithms for 1- and 2-D data."
- "To understand this section, you will need to understand that a signal in SciPy is an array of real or complex numbers."
- "This representation suffers from numerical error at higher orders, so other formats are preferred when possible."
- "The sos format is a single 2-D array of shape (n_sections, 6) ... which, when cascaded in series, realize a higher-order filter with minimal numerical error."
- "It is important to note that the cutoffs for firwin and iirfilter are defined differently. For firwin, the cutoff-frequency is at half-amplitude (i.e. -6dB). For iirfilter, the cutoff is at half-power (i.e. -3dB)."

### Source 2: https://docs.scipy.org/doc/scipy/tutorial/fft.html — SciPy FFT tutorial
**URL:** https://docs.scipy.org/doc/scipy/tutorial/fft.html
- "The efficiency of the FFT algorithm depends on how well the number of input samples N can be factored into small prime factors. I.e. it is slowest if N is prime and fastest if N is a power of 2."
- "By convention, fftfreq places the Nyquist frequency ... on the negative side."
- "the number of signal samples N need to be passed to irfft to be able reconstruct the original signal"
- "Δf := 1/τ = 1/(nT)" (the frequency resolution of a record of length τ)
- "Note that detrending a signal does not necessarily improve its spectrum."

### Source 3: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html — scipy.signal.sosfilt
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfilt.html
- "The filter function is implemented as a series of second-order filters with direct-form II transposed structure. It is designed to minimize numerical precision errors for high-order filters."
- "Plot a 13th-order filter's impulse response using both lfilter and sosfilt, showing the instability that results from trying to do a 13th-order filter in a single stage (the numerical error pushes some poles outside of the unit circle)"

### Source 4: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.filtfilt.html — scipy.signal.filtfilt
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.filtfilt.html
- "This function applies a linear digital filter twice, once forward and once backwards. The combined filter has zero phase and a filter order twice that of the original."
- "The function sosfiltfilt (and filter design using output='sos') should be preferred over filtfilt for most filtering tasks, as second-order sections have fewer numerical problems."
- "This value must be less than x.shape[axis] - 1. padlen=0 implies no padding. The default value is 3 * max(len(a), len(b))."

### Source 5: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html — scipy.signal.resample_poly
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html
- "The signal x is upsampled by the factor up, a zero-phase low-pass FIR filter is applied, and then it is downsampled by the factor down."
- "This polyphase method will likely be faster than the Fourier method in scipy.signal.resample when the number of samples is large and prime, or when the number of samples is large and up and down share a large greatest common denominator."
- "By default, values beyond the boundary of the signal are assumed to be zero during the filtering step."

### Source 6: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html — scipy.signal.find_peaks
**URL:** https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html
- "In the context of this function, a peak or local maximum is defined as any sample whose two direct neighbours have a smaller amplitude."
- "For noisy signals the peak locations can be off because the noise might change the position of local maxima."
- "This function may return unexpected results for data containing NaNs."

### Source 7: https://en.wikipedia.org/wiki/Nyquist%E2%80%93Shannon_sampling_theorem — Nyquist–Shannon sampling theorem
**URL:** https://en.wikipedia.org/wiki/Nyquist%E2%80%93Shannon_sampling_theorem
- "If a function x(t) contains no frequencies higher than B hertz, then it can be completely determined from its sampled values at a sequence of points spaced less than 1/(2B) seconds apart."
- "When the bandlimit is too high (or there is no bandlimit), the reconstruction exhibits imperfections known as aliasing."

### Source 8: https://en.wikipedia.org/wiki/Aliasing — Aliasing
**URL:** https://en.wikipedia.org/wiki/Aliasing
- "aliasing is a phenomenon in which a reconstructed signal from samples of the original signal contains low frequency components that are not present in the original one."
- "Aliasing is generally avoided by applying low-pass filters or anti-aliasing filters (AAF) to the input signal before sampling and when converting a signal from a higher to a lower sampling rate."

### Source 9: https://en.wikipedia.org/wiki/Short-time_Fourier_transform — Short-time Fourier transform
**URL:** https://en.wikipedia.org/wiki/Short-time_Fourier_transform
- "One of the pitfalls of the STFT is that it has a fixed resolution."
- "A wide window gives better frequency resolution but poor time resolution. A narrower window gives good time resolution but poor frequency resolution."
- "Given a time window that is Τ seconds long, the minimum frequency that can be resolved is 1/Τ Hz." (the Rayleigh frequency)

### Source 10: https://en.wikipedia.org/wiki/Welch%27s_method — Welch's method
**URL:** https://en.wikipedia.org/wiki/Welch%27s_method
- "The signal is split up into overlapping segments"
- "The individual spectrum estimates are then averaged, which reduces the variance of the individual power measurements."

### Source 11: https://en.wikipedia.org/wiki/Least-squares_spectral_analysis — Least-squares spectral analysis (Lomb–Scargle)
**URL:** https://en.wikipedia.org/wiki/Least-squares_spectral_analysis
- "Unlike Fourier analysis, the most widely used spectral method in science, data need not be equally spaced to use LSSA."
- "In practice, it is always difficult to judge if a given Lomb peak is significant or not"

### Source 12: https://en.wikipedia.org/wiki/Non-uniform_discrete_Fourier_transform — Non-uniform discrete Fourier transform
**URL:** https://en.wikipedia.org/wiki/Non-uniform_discrete_Fourier_transform
- "While a naive application of (1) results in an O(N^2) algorithm for computing the NUDFT, O(N log N) algorithms based on the fast Fourier transform (FFT) do exist. Such algorithms are referred to as NUFFTs"

### Source 13: https://pywavelets.readthedocs.io/en/latest/ — PyWavelets
**URL:** https://pywavelets.readthedocs.io/en/latest/
- "1D, 2D and nD Forward and Inverse Discrete Wavelet Transform (DWT and IDWT)"
- "Over 100 built-in wavelet filters"

### Source 14: https://en.wikipedia.org/wiki/Butterworth_filter — Butterworth filter
**URL:** https://en.wikipedia.org/wiki/Butterworth_filter
- "The Butterworth filter is a type of signal processing filter designed to have a frequency response that is as flat as possible in the passband."
- "A second-order filter decreases at −12 dB per octave"
- "For higher orders, digital filters are sensitive to quantization errors, so they are often calculated as cascaded biquad sections"

## The single fact

**SciPy's signal toolbox is the 1-D, regularly-sampled toolkit: `scipy.signal` for filters, STFT, resampling and peaks, `scipy.fft` for the DFT with the Nyquist boundary fs/2, and it stops wherever the signal is irregular, non-stationary, streaming, batched or not an array — there you hand the data to NUFFT, PyWavelets, librosa, CuPy or PyTorch.**

## Source list

1. `scipy-signal-tutorial.md` — the scipy.signal toolbox, filter representations, SOS, cutoff conventions, B-splines
2. `scipy-fft-tutorial.md` — DFT, rfft/irfft, Nyquist bin convention, prime-length cost, resolution Δf = 1/τ
3. `scipy-sosfilt.md` — second-order sections, direct-form II transposed, the 13th-order instability example
4. `scipy-filtfilt.md` — forward-backward filtering, zero phase, doubled order, padlen rules
5. `scipy-resample-poly.md` — polyphase resampling with a zero-phase FIR, boundary assumptions
6. `scipy-find-peaks.md` — local maxima, peak properties, noise and NaN caveats
7. `nyquist-shannon.md` — the sampling theorem and the aliasing failure mode
8. `aliasing.md` — folding above fs/2, anti-alias filtering before sampling and rate changes
9. `stft.md` — fixed time-frequency resolution, window tradeoff, Rayleigh frequency
10. `welch.md` — segmented, windowed, averaged periodograms
11. `lssa.md` — least-squares spectra for unevenly spaced data, significance is hard
12. `nudft.md` — non-uniform DFT and O(N log N) NUFFT algorithms
13. `pywavelets.md` — DWT/IDWT in 1-D, 2-D and n-D, 100+ wavelet filters
14. `butterworth.md` — maximally flat magnitude, −3 dB cutoff, 6n dB/octave, biquad implementation
