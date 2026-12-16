import os

import pytest

os.environ.setdefault("SPARK_MASTER", "local[2]")
os.environ.setdefault("SPARK_DRIVER_MEMORY", "2g")
os.environ.setdefault("SHUFFLE_PARTITIONS", "4")

from credit_risk.spark import get_spark  # noqa: E402


@pytest.fixture(scope="session")
def spark():
    session = get_spark("tests")
    yield session
    session.stop()
