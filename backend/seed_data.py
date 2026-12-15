import json
from pathlib import Path
import fitz  # PyMuPDF

BASE_DIR = Path(__file__).resolve().parent / "data"


def create_sample_slides():
    slides_dir = BASE_DIR / "slides"
    slides_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = slides_dir / "DSP_ML_Lecture04.pdf"

    pages = [
        (
            "Slide 1: Discrete Fourier Transform (DFT) Conventions\n\n"
            "In our Signal Processing course, the N-point Discrete Fourier Transform is defined as:\n"
            "X[k] = (1/N) * sum_{n=0}^{N-1} x[n] * exp(-j * 2 * pi * k * n / N)\n"
            "The Inverse DFT omits the 1/N factor: x[n] = sum_{k=0}^{N-1} X[k] * exp(+j * 2 * pi * k * n / N).\n"
            "Prerequisite: Euler's formula and complex orthogonality of discrete sinusoids."
        ),
        (
            "Slide 2: Welch's Power Spectral Density (PSD) Estimation\n\n"
            "To reduce periodogram variance on noisy physiological signals, divide the signal into "
            "overlapping segments using a Hann window with 50% segment overlap (noverlap = nperseg // 2).\n"
            "Compute the periodogram per segment and average across segments using density scaling (V^2 / Hz).\n"
            "Prerequisite: Parseval's theorem and stationary stochastic processes."
        ),
        (
            "Slide 3: L2 Regularization (Ridge Regression) Objective\n\n"
            "To prevent overfitting in high-dimensional feature spaces, minimize the regularized MSE loss:\n"
            "J(w) = (1 / 2N) * ||y - Xw||_2^2 + (lambda / 2N) * ||w||_2^2\n"
            "Notice that scaling the penalty by 1/(2N) keeps lambda invariant to batch/sample size N."
        ),
    ]

    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((50, 72), text, fontsize=11)
    doc.save(pdf_path)
    doc.close()
    print(f"Created {pdf_path}")


def create_sample_transcript():
    transcripts_dir = BASE_DIR / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    json_path = transcripts_dir / "NPTEL_Biomedical_DSP_L04.json"

    segments = [
        {
            "lecture_title": "NPTEL Biomedical Signal Processing - Lecture 04",
            "start_time": "04:15",
            "end_time": "05:30",
            "text": (
                "When we analyze raw EEG rhythms, we split the spectrum into canonical bands. "
                "Delta is 0.5 to 4 Hz, Theta is 4 to 8 Hz, Alpha is 8 to 13 Hz, and the Beta band "
                "strictly spans 13 to 30 Hz, which is associated with active motor planning and focus."
            ),
        },
        {
            "lecture_title": "NPTEL Biomedical Signal Processing - Lecture 04",
            "start_time": "14:20",
            "end_time": "15:45",
            "text": (
                "Why do we use Welch's method instead of a single FFT? Because a raw periodogram is an "
                "inconsistent estimator—its variance does not drop to zero as N grows. Averaging windowed "
                "segments trades off frequency resolution for a clean, low-variance spectral estimate."
            ),
        },
        {
            "lecture_title": "NPTEL Biomedical Signal Processing - Lecture 04",
            "start_time": "22:10",
            "end_time": "23:15",
            "text": (
                "Before computing Welch PSD, remember you must first understand the Discrete Fourier "
                "Transform and windowing leakage, otherwise spectral sidelobes from 50 Hz mains noise "
                "will bleed into your Beta band power."
            ),
        },
    ]

    json_path.write_text(json.dumps(segments, indent=2), encoding="utf-8")
    print(f"Created {json_path}")


def create_sample_specs():
    specs_dir = BASE_DIR / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    spec_path = specs_dir / "scipy_mne_reference_spec.md"

    content = """# Signal Processing & ML Library Reference Specification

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
"""
    spec_path.write_text(content, encoding="utf-8")
    print(f"Created {spec_path}")


if __name__ == "__main__":
    create_sample_slides()
    create_sample_transcript()
    create_sample_specs()
    print("Seed corpus ready.")