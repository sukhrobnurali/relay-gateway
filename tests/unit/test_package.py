"""Sanity check the package imports and exposes a version string."""

from relay_gateway import __version__


def test_version_present() -> None:
    assert isinstance(__version__, str)
    assert __version__.count(".") == 2
