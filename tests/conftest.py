import sys

import pytest


@pytest.fixture(autouse=True)
def _fresh_app_modules():
    """The app reads NLDLAB_RUNS when its 'common' module is first imported; reset it for every test."""
    sys.modules.pop("common", None)
    yield
    sys.modules.pop("common", None)
