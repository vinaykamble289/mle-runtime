import os

import numpy as np
import pytest

import mle_runtime as mle
from mle_runtime import _native


def pytest_report_header(config):
    info = mle.get_system_info()
    return [f"mle-runtime {info['mle_runtime']} native={info['native_available']} "
            f"cpu={info.get('cpu_features', {})}"]


requires_native = pytest.mark.skipif(not _native.available(), reason="native extension not built")


@pytest.fixture
def tmp_mle(tmp_path):
    counter = iter(range(10**6))
    return lambda name="model": str(tmp_path / f"{name}_{next(counter)}.mle")


@pytest.fixture(params=["cpu", "reference"])
def provider(request):
    if request.param == "cpu" and not _native.available():
        pytest.skip("native extension not built")
    return request.param


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(12345)
