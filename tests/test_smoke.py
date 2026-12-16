"""Smoke tests that need no raw data: metric and balancing correctness on tiny examples."""
import numpy as np
import pytest

from pravah.models.distribution import cpc, misallocated_share, furness_3d


def test_cpc_identical_is_one():
    x = np.array([[0, 5, 2], [3, 0, 1], [4, 6, 0]], float)
    assert cpc(x, x) == pytest.approx(1.0)


def test_cpc_disjoint_is_zero():
    a = np.array([[1, 0], [0, 0]], float)
    b = np.array([[0, 0], [0, 1]], float)
    assert cpc(a, b) == pytest.approx(0.0)


def test_cpc_hand_checked_3x3():
    est = np.array([[0, 4, 1], [2, 0, 3], [5, 1, 0]], float)   # total 16
    obs = np.array([[0, 2, 2], [2, 0, 4], [3, 3, 0]], float)   # total 16
    # sum of cell minima = 2+1+2+3+3+1 = 12 -> CPC = 2*12/(16+16) = 0.75
    assert cpc(est, obs) == pytest.approx(0.75)
    # misallocated share = 0.5*sum|e-o|/sum(o) = 0.5*8/16 = 0.25
    assert misallocated_share(est, obs) == pytest.approx(0.25)


def test_furness_3d_hits_all_three_margins():
    rng = np.random.default_rng(0)
    truth = rng.gamma(2.0, 3.0, size=(4, 4, 3))
    for k in range(3):
        np.fill_diagonal(truth[:, :, k], 0.0)
    T, O, I = truth.sum(2), truth.sum(1), truth.sum(0)
    seed = np.ones_like(truth)
    for k in range(3):
        np.fill_diagonal(seed[:, :, k], 0.0)
    X, info = furness_3d(seed, T, O, I)
    assert info["margin_error"] < 1e-5
    np.testing.assert_allclose(X.sum(2), T, rtol=1e-4)
    np.testing.assert_allclose(X.sum(1), O, rtol=1e-4)
    np.testing.assert_allclose(X.sum(0), I, rtol=1e-3)
    assert np.all(np.diagonal(X, axis1=0, axis2=1) == 0)
