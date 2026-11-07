import time

from flux3.filenames import filename_stem


def test_filename_stem_utc_date_and_short_id(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    stem = filename_stem("job_ef0dab65187c44b0b78e494bd3724242", 1794009600)
    assert stem == "26Y11M07-job_ef0dab65"


def test_filename_stem_short_id_uses_whole_id(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    assert filename_stem("job_1", 1794009600) == "26Y11M07-job_1"
