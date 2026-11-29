import slurmsage


def test_package_exposes_version() -> None:
    assert slurmsage.__version__ == "0.1.0"
