"""Runs the Streamlit app headless (skipped when streamlit is not installed)."""
import pathlib

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

APP = str(pathlib.Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


def test_app_runs_and_shows_a_result():
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Cheapest" in s.value for s in at.success)


def test_app_custom_model():
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.selectbox[0].set_value("custom").run()
    assert not at.exception
