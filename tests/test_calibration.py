"""The calibration data, the fit, and the generated comparison table."""
from dataclasses import fields

import pytest

from inference_sizer import calibration as cal
from inference_sizer.formulas import Efficiency


def test_every_benchmark_has_a_source_and_a_prediction():
    eff = Efficiency()
    for b in cal.BENCHMARKS:
        assert b.source.startswith("https://")
        assert cal.predict(b, eff) is not None, b.label


def test_refit_reproduces_the_shipped_defaults():
    eff, _ = cal.fit()
    shipped = Efficiency()
    for f in ("bandwidth", "bandwidth_hbm2e", "bandwidth_gddr6", "compute",
              "step_overhead_s", "tp_sync_nvlink_s"):
        assert getattr(eff, f) == pytest.approx(getattr(shipped, f)), f


def test_fitted_rows_are_mostly_within_25_percent():
    stats = cal.summary_stats(cal.comparison_rows(Efficiency()))
    fit = stats["used in the fit"]
    assert fit["n"] >= 25
    assert fit["within_25pct"] >= 0.8
    assert fit["median_abs_error_pct"] <= 15


def test_markdown_table_lists_every_row():
    md = cal.render_markdown(Efficiency(), 0.0)
    assert md.count("\n| ") - 1 == len(cal.BENCHMARKS)  # minus the header row
    for b in cal.BENCHMARKS:
        assert b.source in md
