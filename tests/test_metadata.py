import io
from datetime import datetime, timezone

from PIL import Image

import metadata

NOW = datetime(2026, 6, 1, tzinfo=timezone.utc)


def jpeg(exif=None):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, "JPEG", exif=exif or b"")
    return buf.getvalue()


def test_read_file_metadata_basics():
    meta = metadata.read_file_metadata(jpeg())
    assert (meta["format"], meta["width"], meta["height"]) == ("JPEG", 8, 8)


def test_read_file_metadata_unreadable_bytes():
    assert metadata.read_file_metadata(b"not an image") == {"source": "file"}


def test_clean_location_rejects_bad_input():
    assert metadata.clean_location(None) is None
    assert metadata.clean_location({"lat": 91, "lon": 0}) is None
    assert metadata.clean_location({"lat": 0, "lon": 181}) is None
    assert metadata.clean_location({"lat": "x", "lon": 0}) is None


def test_clean_location_accepts_valid_fix():
    loc = metadata.clean_location({"lat": 10.1234567, "lon": 20, "accuracy_m": 12.4})
    assert (loc["lat"], loc["lon"], loc["accuracy_m"]) == (10.123457, 20.0, 12)


def test_clean_device_drops_unknown_fields_and_non_dicts():
    assert metadata.clean_device("x") is None
    assert metadata.clean_device({"evil": "y"}) is None


def codes(file_meta):
    return [s["code"] for s in metadata.signals(file_meta, NOW)]


def test_signal_editing_software():
    assert "EDITING_SOFTWARE" in codes({"software": "Adobe Photoshop 25"})


def test_signal_modified_after_capture():
    assert "MODIFIED_AFTER_CAPTURE" in codes(
        {"captured_at": "2026-01-01T10:00:00", "modified_at": "2026-01-02T10:00:00"}
    )


def test_signal_captured_in_future():
    assert "CAPTURED_IN_FUTURE" in codes({"captured_at": "2027-01-01T00:00:00"})


def test_no_signals_for_clean_file():
    assert codes({"captured_at": "2026-01-01T10:00:00"}) == []


def test_gps_is_not_stored_without_shared_location():
    record = metadata.build(jpeg(), None, NOW)
    assert "_gps" not in record["file"] and "gps" not in record["file"]


def test_for_custody_strips_coordinates_and_hashes_record():
    record = metadata.build(jpeg(), None, NOW)
    record["file"]["gps"] = {"lat": 1, "lon": 2}
    out = metadata.for_custody(record)
    assert "gps" not in out["file"]
    assert len(out["metadata_sha256"]) == 64
