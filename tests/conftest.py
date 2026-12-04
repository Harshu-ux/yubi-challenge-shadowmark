import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from shadowmark.engine.model import ShadowMark  # noqa: E402
from shadowmark.market.simulator import SimConfig, simulate  # noqa: E402


@pytest.fixture(scope="session")
def md():
    return simulate(SimConfig(seed=7))


@pytest.fixture(scope="session")
def sm(md):
    return ShadowMark(md)


@pytest.fixture(scope="session")
def fit(sm, md):
    return sm.fit(md.valuation_day)


@pytest.fixture(scope="session")
def state():
    from shadowmark.pipeline import run

    return run(SimConfig(seed=7), verbose=False)
