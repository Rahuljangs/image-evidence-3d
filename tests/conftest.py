import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def height_case():
    return json.loads((Path(__file__).parent / "fixtures/height.json").read_text())


@pytest.fixture
def stereo_case():
    return json.loads((Path(__file__).parent / "fixtures/stereo.json").read_text())


@pytest.fixture
def cameras():
    k = np.array([[800., 0., 320.], [0., 800., 240.], [0., 0., 1.]])
    return k @ np.column_stack([np.eye(3), np.zeros(3)]), k @ np.column_stack([np.eye(3), [-0.4, 0., 0.]])
