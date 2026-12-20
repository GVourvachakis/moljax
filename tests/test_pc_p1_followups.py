import numpy as np

from benchmarks import pc_p1_followups as followups


def test_full_arnoldi_recovers_harmonic_ritz_values_of_diagonal():
    diagonal = np.array([-3.0, -0.5, 0.25, 2.0, 7.0])
    h = followups.arnoldi_projection(lambda v: diagonal * v, diagonal.size, diagonal.size)
    assert h.shape == (diagonal.size + 1, diagonal.size)
    ritz, harmonic = followups.projected_values(h)
    for values in (ritz, harmonic):
        np.testing.assert_allclose(np.sort(values), diagonal, rtol=1e-12, atol=1e-12)
        assert followups.spectrum_summary(values)["negative_real"] == 2
