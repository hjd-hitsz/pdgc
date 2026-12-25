import pdgc


def test_package_import() -> None:
    assert pdgc.get_version() == "0.1.0"
