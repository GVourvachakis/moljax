"""Periodic Fourier alignment for the Stage 0 reference adequacy check."""

import numpy as np
from scipy.optimize import least_squares

from benchmarks.pc_c1_problem import FIELDS
from benchmarks.pc_c1_reference import relative_inf


def phase_peak(target, candidate):
    spectrum = np.fft.fft2(target - target.mean()) * np.fft.fft2(candidate - candidate.mean()).conj()
    magnitude = np.abs(spectrum)
    supported = magnitude > np.finfo(float).eps * magnitude.max()
    phase = np.divide(spectrum, magnitude, out=np.zeros_like(spectrum), where=supported)
    peak = np.unravel_index(np.argmax(np.fft.ifft2(phase).real), target.shape)
    shape = np.asarray(target.shape)
    return (np.asarray(peak) + shape // 2) % shape - shape // 2


def alignment(target, candidate):
    """Align the candidate to the target using one shift for both fields."""
    x = np.stack([np.asarray(target[name], dtype=float) for name in FIELDS])
    y = np.stack([np.asarray(candidate[name], dtype=float) for name in FIELDS])
    if x.shape != y.shape or x.ndim != 3:
        raise ValueError("alignment requires matching two-dimensional fields")
    if np.array_equal(x, y):
        return np.zeros(2), dict(zip(FIELDS, y, strict=True))

    shape = np.asarray(x.shape[-2:])
    frequencies = -2j * np.pi * np.stack(np.meshgrid(
        np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1]), indexing="ij",
    ))
    spectrum = np.fft.fft2(y, axes=(-2, -1))

    def translated_spectrum(shift):
        return spectrum * np.exp(np.einsum("i,ijk->jk", shift, frequencies))

    def residual(shift):
        translated = np.fft.ifft2(translated_spectrum(shift), axes=(-2, -1)).real
        return (translated - x).ravel()

    def jacobian(shift):
        derivatives = frequencies[:, None] * translated_spectrum(shift)
        return np.fft.ifft2(derivatives, axes=(-2, -1)).real.reshape(2, -1).T

    start = phase_peak(x[0], y[0])
    result = least_squares(residual, start, jac=jacobian, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    if not result.success:
        raise RuntimeError(f"Fourier alignment failed: {result.message}")
    shift = (result.x + shape / 2) % shape - shape / 2
    translated = np.fft.ifft2(translated_spectrum(shift), axes=(-2, -1)).real
    return shift, dict(zip(FIELDS, translated, strict=True))


def compare(target, candidate):
    shift, translated = alignment(target, candidate)
    return {
        "raw": {name: relative_inf(candidate[name], target[name]) for name in FIELDS},
        "aligned": {name: relative_inf(translated[name], target[name]) for name in FIELDS},
        "shift": shift.tolist(),
        "shift_norm": float(np.linalg.norm(shift)),
    }
