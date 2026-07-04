"""Merge integrity: row counts are preserved, and the guard raises on fan-out."""
import pytest

from src.preprocessing import merge_datasets, _check_rows, preprocess_holidays


def test_merge_preserves_row_count(synthetic_frames):
    from src.preprocessing import convert_dates, handle_missing_oil
    f = synthetic_frames
    train, txn, hol, oil = convert_dates(
        [f["train"].copy(), f["transactions"].copy(), f["holidays"].copy(), f["oil"].copy()])
    oil = handle_missing_oil(oil)
    hol = preprocess_holidays(hol)
    expected = len(train)
    master = merge_datasets(train, f["stores"].copy(), txn, hol, oil)
    assert len(master) == expected


def test_check_rows_raises_on_mismatch():
    with pytest.raises(ValueError, match="Row count changed"):
        _check_rows(actual=100, expected=90, step="stores")


def test_check_rows_passes_when_equal():
    _check_rows(actual=90, expected=90, step="stores")   # should not raise


def test_holiday_dedup_one_row_per_date(synthetic_frames):
    hol = preprocess_holidays(synthetic_frames["holidays"].copy())
    assert hol["date"].is_unique
    assert "holiday_type" in hol.columns   # renamed to avoid collision with stores.type
