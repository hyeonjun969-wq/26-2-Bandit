import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.etl import clean  # noqa: E402


@pytest.fixture(scope="session")
def events():
    ev, _ = clean.load_events()
    return ev
