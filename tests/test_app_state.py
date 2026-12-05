"""
Streamlit state regression tests for the Sea-Tac Tomorrow demo app.

Intent:
    Drive the real app.py with Streamlit's AppTest (no browser) and pin the refresh
    behaviours that broke before Demo Day: a stale What-If title after a mode switch,
    a preset title that survived hand edits, a hidden high temperature, a date list
    that left Reveal on, live forecasts outside a slider's range, a server-clock
    "tomorrow", and result text that called a tie a win.

Run:
    .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from src.live import seattle_tomorrow

APP = str(Path(__file__).resolve().parent.parent / "app.py")
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WI_SLIDERS = ["wi_sched", "wi_lag1", "wi_base28", "wi_gust", "wi_precip", "wi_snow", "wi_tmin", "wi_tmax"]


def _start(what_if: bool = False) -> AppTest:
    """Run the app fresh; it opens in the Backtest unless what_if is set."""
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    if what_if:
        _mode(at, 1)
    return at


def _mode(at: AppTest, index: int) -> None:
    """Pick a demo mode: 0 = Backtest, 1 = What-If."""
    radio = at.radio[0]
    radio.set_value(radio.options[index]).run()


def _click(at: AppTest, text: str) -> None:
    next(b for b in at.button if text in b.label).click().run()


def _brief(at: AppTest) -> str:
    """The executive brief, e.g. 'NORMAL alert for Custom Scenario (...) (~108 ...'."""
    return next(m.value for m in at.markdown if " alert for " in m.value)


def _snapshot(at: AppTest) -> list[str]:
    """Alert card and brief: tier, headcount, risk %, title, count and drivers."""
    return [m.value for m in at.markdown if "STAFFING ALERT" in m.value or " alert for " in m.value]


def _status(at: AppTest) -> list[str]:
    return [c.value for c in at.caption if c.value.startswith("ℹ️")]


class TestWhatIfState(unittest.TestCase):
    """The What-If page must always describe the inputs on screen, nothing older."""

    def test_mode_round_trip_resets_the_whole_scenario(self) -> None:
        at = _start(what_if=True)
        fresh = _snapshot(at)
        _click(at, "Winter Storm Shock")
        self.assertIn("Severe SEA Snow", _brief(at))

        _mode(at, 0)
        _mode(at, 1)
        self.assertEqual(_snapshot(at), fresh)
        self.assertEqual(_status(at), [])

    def test_same_visible_inputs_give_the_same_page_after_a_preset(self) -> None:
        at = _start(what_if=True)
        fresh = _snapshot(at)
        inputs = {k: at.session_state[k] for k in [*WI_SLIDERS, "wi_dow", "wi_month", "wi_hol"]}
        _click(at, "Busy Summer Fri")
        self.assertNotEqual(_snapshot(at), fresh)

        # Move every input back by hand; the title and hidden-state bugs both showed here.
        for key in WI_SLIDERS:
            at.slider(key=key).set_value(inputs[key])
        at.selectbox(key="wi_dow").set_value(inputs["wi_dow"])
        at.selectbox(key="wi_month").set_value(inputs["wi_month"])
        at.checkbox(key="wi_hol").set_value(inputs["wi_hol"])
        at.run()
        self.assertEqual(_snapshot(at), fresh)
        self.assertEqual(_status(at), [])

    def test_custom_title_follows_the_chosen_day(self) -> None:
        at = _start(what_if=True)
        tomorrow = seattle_tomorrow()
        other_day = (tomorrow.weekday() + 1) % 7
        at.selectbox(key="wi_dow").set_value(other_day).run()
        month = tomorrow.strftime("%b")
        self.assertIn(f"Custom Scenario (a {DAY_NAMES[other_day]} in {month})", _brief(at))

    def test_live_forecast_outside_the_slider_ranges_is_capped(self) -> None:
        wx = {
            "date_label": "Sat Dec 05, 2026",
            "day_of_week": 5,
            "month": 12,
            "temp_min_f": 4.0,
            "temp_max_f": 21.0,
            "precip_in": 0.13,
            "snow_in": 9.5,
            "wind_gust_mph": 70.4,
        }
        fake = mock.Mock(return_value=(True, wx, "Loaded test forecast."))
        with mock.patch("src.live.fetch_live_tomorrow_weather", fake):
            at = _start(what_if=True)
            _click(at, "Fetch Live")

        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.slider(key="wi_gust").value, 65)
        self.assertEqual(at.slider(key="wi_snow").value, 8.0)
        self.assertEqual(at.slider(key="wi_tmin").value, 10)
        self.assertEqual(at.slider(key="wi_tmax").value, 21)
        self.assertIn("Capped to the slider range", " ".join(_status(at)))
        self.assertIn("Live SEA Tomorrow (Sat Dec 05, 2026)", _brief(at))


class TestBacktestState(unittest.TestCase):
    """Backtest flows the demo script relies on."""

    def test_round_trip_reopens_on_march_14_with_reveal_off(self) -> None:
        at = _start()
        at.selectbox(key="selected_date").set_value("2026-05-01").run()
        at.toggle(key="reveal_actual").set_value(True).run()
        _mode(at, 1)
        _mode(at, 0)
        self.assertEqual(at.session_state["selected_date"], "2026-03-14")
        self.assertFalse(at.session_state["reveal_actual"])

    def test_picking_a_date_from_the_list_hides_the_outcome(self) -> None:
        at = _start()
        at.toggle(key="reveal_actual").set_value(True).run()
        at.selectbox(key="selected_date").set_value("2026-07-16").run()
        self.assertFalse(at.session_state["reveal_actual"])
        self.assertFalse(any("Actual Disrupted" in m.value for m in at.markdown if "reveal-grid\">" in m.value))

    def test_july_16_miss_reads_as_a_tie(self) -> None:
        at = _start()
        _click(at, "Miss: 2026-07-16")
        at.toggle(key="reveal_actual").set_value(True).run()
        result = next(m.value for m in at.markdown if "Benchmark Check" in m.value)
        self.assertIn("Tied with the 4-week baseline", result)
        self.assertNotIn("by 0 flights", result)

    def test_count_only_high_alert_does_not_blame_weather(self) -> None:
        at = _start()
        at.selectbox(key="selected_date").set_value("2026-07-23").run()
        card = next(m.value for m in at.markdown if "STAFFING ALERT" in m.value)
        self.assertIn("below the 72% cutoff", card)
        self.assertNotIn("out-of-range", card)


class TestSeattleTomorrow(unittest.TestCase):
    def test_uses_the_seattle_calendar_not_the_server_clock(self) -> None:
        # 00:30 UTC on Dec 5 is still 4:30 PM on Dec 4 in Seattle.
        self.assertEqual(seattle_tomorrow(datetime(2026, 12, 5, 0, 30, tzinfo=timezone.utc)), date(2026, 12, 5))
        # 06:59 UTC on Jul 17 is 11:59 PM on Jul 16 in Seattle (daylight time).
        self.assertEqual(seattle_tomorrow(datetime(2026, 7, 17, 6, 59, tzinfo=timezone.utc)), date(2026, 7, 17))


if __name__ == "__main__":
    unittest.main()
