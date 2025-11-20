import re

import pytest

from xdsl.ir import Dialect
from xdsl.universe import Universe


def test_multiverse():
    """
    Checks that the universe can be discovered within the current environment, and that
    duplicate names are detected.
    """
    multiverse = Universe.get_multiverse()

    assert "plugin_dialect" in multiverse.all_dialects
    assert "plugin-pass" in multiverse.all_passes

    import xdsle

    xdsle.MY_UNIVERSE.all_dialects["scf"] = lambda: Dialect("scf")

    with pytest.raises(
        ValueError,
        match=re.escape("Duplicate definition of scf in ['xdsl', 'xdsle']."),
    ):
        Universe.get_multiverse()

    del xdsle.MY_UNIVERSE.all_dialects["scf"]

    xdsle.MY_UNIVERSE.all_passes["dce"] = lambda: xdsle.PluginPass

    with pytest.raises(
        ValueError,
        match=re.escape("Duplicate definition of dce in ['xdsl', 'xdsle']."),
    ):
        Universe.get_multiverse()

    del xdsle.MY_UNIVERSE.all_passes["dce"]
