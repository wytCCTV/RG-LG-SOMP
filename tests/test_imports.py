"""Package-level import smoke tests for the completed Step-1 surface."""


def test_estimators_package_imports_before_step2_exists():
    import rglg.estimators as estimators

    assert callable(estimators.least_squares)
    assert not hasattr(estimators, "somp")
