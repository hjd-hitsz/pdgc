from importlib.metadata import version


def get_version() -> str:
    return version("vectro")


__all__ = ["get_version"]
