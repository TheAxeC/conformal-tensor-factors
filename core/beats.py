"""The median beat of one 12-lead record: one 12-lead x 65-sample beat at 100 Hz.

The signal is high-pass filtered at 0.5 Hz (baseline wander), QRS complexes are detected on lead II and aligned on
their steepest slope, and the median of the beats in a -250 ms to +400 ms window is kept, so every time index means
the same point of the cardiac cycle in every record. Amplitudes stay in mV; there is no per-record normalisation.
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

FS = 100
WINDOW = (25, 40)  # samples before and after the R-peak at 100 Hz: -250 ms to +400 ms
LEAD_II = 1


def highpass(sig, cutoff=0.5, order=2):
    b, a = butter(order, cutoff / (0.5 * FS), btype="high")
    return filtfilt(b, a, sig, axis=0)


def rpeaks(x):
    """R-peak indices from the smoothed squared derivative of one lead."""
    e = np.diff(x, prepend=x[0]) ** 2
    w = max(1, int(0.150 * FS))
    integ = np.convolve(e, np.ones(w) / w, mode="same")
    thr = integ.mean() + 0.5 * integ.std()
    peaks, _ = find_peaks(integ, height=thr, distance=int(0.25 * FS))
    # The integrated envelope lags the QRS; move each peak to the steepest slope within 80 ms, a fiducial
    # point that does not depend on whether the QRS in lead II is mostly positive or mostly negative.
    half = int(0.08 * FS)
    return np.array([max(0, p - half) + int(np.argmax(e[max(0, p - half): p + half + 1]))
                     for p in peaks], dtype=int)


def median_beat(sig):
    """(beat (12, 65), number of beats) of a (samples, 12) signal at FS, or (None, number) below 3 beats."""
    a, b = WINDOW
    peaks = rpeaks(sig[:, LEAD_II])
    beats = [sig[p - a: p + b] for p in peaks if p - a >= 0 and p + b <= len(sig)]
    if len(beats) < 3:
        return None, len(beats)
    return np.median(np.stack(beats), axis=0).T, len(beats)
