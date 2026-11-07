import os
import time

import pytest

from flux3.filenames import filename_stem


@pytest.fixture
def pin_tz():
    previous = os.environ.get("TZ")

    def _pin(name: str):
        os.environ["TZ"] = name
        time.tzset()

    yield _pin
    if previous is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = previous
    time.tzset()


def test_filename_stem_utc_date_and_short_id(pin_tz):
    pin_tz("UTC")
    stem = filename_stem("job_ef0dab65187c44b0b78e494bd3724242", 1794009600)
    assert stem == "26Y11M07-job_ef0dab65"


def test_filename_stem_short_id_uses_whole_id(pin_tz):
    pin_tz("UTC")
    assert filename_stem("job_1", 1794009600) == "26Y11M07-job_1"


def test_filename_stem_uses_serve_host_local_date(pin_tz):
    pin_tz("America/Los_Angeles")
    # 2026-11-07 00:00:00 UTC == 2026-11-06 16:00:00 PST
    assert filename_stem("job_ef0dab65187c44b0b78e494bd3724242", 1794009600) == "26Y11M06-job_ef0dab65"
