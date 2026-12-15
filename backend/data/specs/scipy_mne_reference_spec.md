# Signal Processing & ML Library Reference Specification

## 1. Unitary Discrete Fourier Transform Convention
In orthogonal/unitary spectral transforms (e.g., `scipy.fft.fft(..., norm="ortho")`), both forward and inverse transforms share symmetric scaling:
`X[k] = (1 / sqrt(N)) * sum_{n=0}^{N-1} x[n] * exp(-j * 2 * pi * k * n / N)`
This preserves L2 energy directly without extra scaling factors during Parseval checks.

## 2. Welch PSD Parameters for Short EEG Epochs
For short 2-second motor-imagery EEG windows, clinical BCI guidelines recommend a `75%` segment overlap (`noverlap = int(0.75 * nperseg)`) with a Hamming window to recover edge samples, and `scaling="spectrum"` (`V^2`) when comparing peak sinusoidal amplitudes rather than power spectral density (`V^2/Hz`).

## 3. Clinical EEG Frequency Band Definitions
Standard clinical neurophysiology tables define the Beta rhythm as `12–30 Hz` (subdivided into Low Beta `12–15 Hz`, Mid Beta `15–20 Hz`, and High Beta `20–30 Hz`), overlapping slightly with the upper Alpha boundary at 12 Hz.

## 4. Scikit-Learn Ridge Regression Formulation
In `sklearn.linear_model.Ridge(alpha=1.0)`, the objective function is defined without the `1/(2N)` denominator on the penalty term:
`J(w) = ||y - Xw||_2^2 + alpha * ||w||_2^2`
Consequently, converting a textbook `lambda` scaled by `1/(2N)` requires setting `alpha = lambda / (2N)`.
