import vectro


def test_package_import() -> None:
    assert vectro.get_version() == "0.1.0"
