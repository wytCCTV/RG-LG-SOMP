"""Package-level import smoke tests for the completed Step-2 surface."""


def test_estimators_package_exports_step2_baselines():
    import rglg.estimators as estimators

    assert callable(estimators.least_squares)
    assert callable(estimators.omp)
    assert callable(estimators.somp)
    assert callable(estimators.full_somp)
    assert callable(estimators.omp_precomputed)
    assert callable(estimators.omp_incremental_qr)
