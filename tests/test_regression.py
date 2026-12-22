"""Regression tests against reference estimator values."""
import numpy as np

from ru_shap.estimators import v4a, fc, V4A
from ru_shap.robust_utils import em_gaussian
from ru_shap.data_generation import make_cov, sample_gaussian
from ru_shap.contamination import contaminate
from ru_shap.missingness import apply_missing
from ru_shap.inference import FrozenFit, twostep_cov

REF = {
    "v4a": ([-0.04567342842334948, -0.04933113722822241, 0.08104659997311245, 0.017325396285590818],
            [1.0223307247675304, 0.9394281323914597, 1.0947334394746848, 1.1159973755963104], 0.3202459968560425),
    "fc": ([-0.023783083843593924, -0.03966742543764555, 0.07646490753793965, 0.0273840361971891],
           [0.9985102249618267, 0.9278240382037998, 1.0516693873130705, 1.1003769299413093], 0.3759558878132132),
    "ml": ([0.016631472343967193, 0.01846026250233787, 0.17071067859259603, 0.15079708136433895],
           [2.9016112643996603, 2.5518319257763666, 2.9765407508194928, 2.2540884912966095], 0.035447625661187046),
}
TWOSTEP_SE_MU = [0.07141607177027089, 0.07002935222313392, 0.07073369982854612, 0.07523651909902199]


def _data():
    p = 4
    X = sample_gaussian(np.random.default_rng(11), 250, np.zeros(p), make_cov(p, 0.5))
    X, _, _ = contaminate(np.random.default_rng(12), X, np.zeros(p), np.ones(p), 0.1, "cellwise", 4.0, "symmetric", 0.5)
    X, _ = apply_missing(np.random.default_rng(13), X, 0.1)
    return X


def test_estimators_match_frozen_reference():
    X = _data()
    for name, (m, S) in (("v4a", v4a(X)[0]), ("fc", fc(X)[0]), ("ml", em_gaussian(X))):
        mu_ref, diag_ref, s01_ref = REF[name]
        np.testing.assert_allclose(m, mu_ref, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(np.diag(S), diag_ref, rtol=1e-9)
        np.testing.assert_allclose(S[0, 1], s01_ref, rtol=1e-9)


def test_twostep_sandwich_matches_frozen_reference():
    fit = FrozenFit(_data(), "v3", V4A)
    np.testing.assert_allclose(np.sqrt(np.diag(twostep_cov(fit)))[:4], TWOSTEP_SE_MU, rtol=1e-7)
