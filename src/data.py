"""
Data loading, SEA daily weather caching, and zero-leakage feature engineering.

Intent:
    Build a clean daily modeling table for Seattle-Tacoma (SEA) departures using
    only information available at 6:00 PM the evening before each flight date.

Contract:
    - fetch_or_load_weather() returns a DataFrame indexed by Date covering the
      requested range; caches to data/sea_weather_daily.csv so reruns work offline.
    - build_daily_dataset() returns (daily_df, carrier_daily_df, feature_cols)
      with strict .shift(1) lags verified by assertion and zero NaNs post-warmup.
    - Raises RuntimeError if Open-Meteo is unreachable and no cached weather exists.

Limits:
    - Historical Open-Meteo Archive weather is observed daily weather; live 6 PM
      production relies on 24-hour forecasts (documented transparently in MODEL_CARD.md).
    - Keeps carrier mix to the top 6 SEA airlines plus Other to avoid sparse columns.
"""

from __future__ import annotations

from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FLIGHTS_CSV = PROJECT_ROOT / "sea_departures.csv"
WEATHER_CSV = PROJECT_ROOT / "data" / "sea_weather_daily.csv"

# Sea-Tac International Airport (KSEA) coordinates
SEA_LAT = 47.4502
SEA_LON = -122.3088
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "snowfall_sum",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "weather_code",
]

AIRLINE_NAMES = {
    "AS": "Alaska Airlines",
    "DL": "Delta Air Lines",
    "OO": "SkyWest",
    "UA": "United Airlines",
    "WN": "Southwest",
    "AA": "American Airlines",
    "QX": "Horizon Air",
    "F9": "Frontier",
    "HA": "Hawaiian",
    "B6": "JetBlue",
    "NK": "Spirit",
}
TOP_CARRIERS = ["AS", "DL", "OO", "UA", "WN", "AA"]

FEATURE_COLS = [
    # Tomorrow's known flight schedule
    "scheduled_flights",
    "flights_vs_28d_avg",
    "alaska_share",
    "delta_share",
    "skywest_share",
    # Calendar & holiday travel windows
    "day_of_week",
    "is_weekend",
    "month_sin",
    "month_cos",
    "is_us_holiday",
    "is_holiday_window",
    # Recent SEA disruption momentum (strictly .shift(1) — known by 6 PM prior evening)
    "lag_1_disrupted",
    "lag_2_disrupted",
    "lag_7_disrupted",
    "lag_1_rate",
    "roll_7d_mean",
    "roll_7d_max",
    "roll_7d_std",
    "roll_28d_mean",
    "same_dow_4wk_mean",
    # SEA daily weather
    "temp_max_f",
    "temp_min_f",
    "is_freezing",
    "precip_in",
    "snow_in",
    "wind_max_mph",
    "wind_gust_mph",
    "is_storm_code",
]

FEATURE_LABELS = {
    "scheduled_flights": "Scheduled SEA departures",
    "flights_vs_28d_avg": "Schedule load vs. 4-wk avg",
    "alaska_share": "Alaska Airlines schedule share",
    "delta_share": "Delta schedule share",
    "skywest_share": "SkyWest regional share",
    "day_of_week": "Day of week",
    "is_weekend": "Weekend flag",
    "month_sin": "Seasonal cycle (sin)",
    "month_cos": "Seasonal cycle (cos)",
    "is_us_holiday": "US federal holiday",
    "is_holiday_window": "Holiday travel window (±2d)",
    "lag_1_disrupted": "Yesterday's disrupted flights",
    "lag_2_disrupted": "Disrupted flights 2 days ago",
    "lag_7_disrupted": "Same weekday last week",
    "lag_1_rate": "Yesterday's disruption rate",
    "roll_7d_mean": "7-day avg disrupted flights",
    "roll_7d_max": "7-day peak disrupted flights",
    "roll_7d_std": "7-day disruption volatility",
    "roll_28d_mean": "4-week avg disrupted flights",
    "same_dow_4wk_mean": "4-week same-weekday avg",
    "temp_max_f": "Forecast high temp (°F)",
    "temp_min_f": "Forecast low temp (°F)",
    "is_freezing": "Freezing temp (≤32°F)",
    "precip_in": "Daily precipitation (in)",
    "snow_in": "Daily snowfall (in)",
    "wind_max_mph": "Max sustained wind (mph)",
    "wind_gust_mph": "Max wind gusts (mph)",
    "is_storm_code": "Wet/storm weather code",
}


def fetch_or_load_weather(
    start_date: str = "2023-01-01",
    end_date: str = "2026-08-31",
    cache_path: Path = WEATHER_CSV,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Load cached SEA daily weather or fetch once from Open-Meteo Archive API.

    Contract:
        - Returns DataFrame with Date column and standardized weather feature columns.
        - Writes CSV cache on fresh download so all future runs work 100% offline.
        - Raises RuntimeError if cache is absent and HTTP request fails.
    """
    # 1. Reuse local cache when present and refresh not forced
    if cache_path.exists() and not force_refresh:
        wdf = pd.read_csv(cache_path, parse_dates=["Date"])
        if len(wdf) > 0:
            return wdf

    # 2. Fetch keyless daily weather from Open-Meteo Archive API (Imperial units for US ops)
    params = {
        "latitude": SEA_LAT,
        "longitude": SEA_LON,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(WEATHER_DAILY_VARS),
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "timezone": "America/Los_Angeles",
    }
    try:
        resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()["daily"]
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch SEA weather from Open-Meteo: {exc}") from exc

    # 3. Normalize column names, derive clean binary operational flags, and cache
    wdf = pd.DataFrame({
        "Date": pd.to_datetime(payload["time"]),
        "temp_max_f": payload["temperature_2m_max"],
        "temp_min_f": payload["temperature_2m_min"],
        "precip_in": payload["precipitation_sum"],
        "snow_in": payload["snowfall_sum"],
        "wind_max_mph": payload["wind_speed_10m_max"],
        "wind_gust_mph": payload["wind_gusts_10m_max"],
        "weather_code": payload["weather_code"],
    })
    wdf["is_freezing"] = (wdf["temp_min_f"] <= 32.0).astype(int)
    wdf["is_storm_code"] = (wdf["weather_code"] >= 51).astype(int)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    wdf.to_csv(cache_path, index=False)
    return wdf


def load_daily_flights(flights_path: Path = FLIGHTS_CSV) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aggregate flight-level BTS departures into daily totals and carrier mix.

    Contract:
        - Returns (daily_flights_df, carrier_daily_df) indexed over a continuous daily date range.
        - Defines Disrupted = (DepDel15 == 1) | (Cancelled == 1), matching Team 20's proposal.
    """
    # 1. Load raw BTS CSV and compute additive flight-level disruption indicator
    df = pd.read_csv(flights_path)
    df["Date"] = pd.to_datetime(df["FlightDate"])
    df["Disrupted"] = ((df["DepDel15"] == 1) | (df["Cancelled"] == 1)).astype(int)
    df["CancelledInt"] = (df["Cancelled"] == 1).astype(int)

    # 2. Aggregate airport-wide daily totals over a continuous calendar index
    days = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
    daily = (
        df.groupby("Date")
        .agg(
            scheduled_flights=("Disrupted", "size"),
            disrupted=("Disrupted", "sum"),
            cancelled=("CancelledInt", "sum"),
        )
        .reindex(days, fill_value=0)
    )
    daily.index.name = "Date"
    daily["disruption_rate"] = np.where(
        daily["scheduled_flights"] > 0,
        daily["disrupted"] / daily["scheduled_flights"],
        0.0,
    )

    # 3. Compute tomorrow's known scheduled flights per carrier (evening-before safe)
    df["CarrierGroup"] = df["Reporting_Airline"].where(
        df["Reporting_Airline"].isin(TOP_CARRIERS), "OTHER"
    )
    carrier_daily = (
        df.pivot_table(
            index="Date",
            columns="CarrierGroup",
            values="Disrupted",
            aggfunc="size",
            fill_value=0,
        )
        .reindex(days, fill_value=0)
    )
    carrier_daily.index.name = "Date"

    return daily.reset_index(), carrier_daily.reset_index()


def build_daily_dataset(
    flights_path: Path = FLIGHTS_CSV,
    weather_cache_path: Path = WEATHER_CSV,
    high_threshold: int = 150,
    low_threshold: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Construct the complete leakage-free daily feature matrix for modeling and app inference.

    Contract:
        - Returns (model_df, carrier_daily_df, FEATURE_COLS) with initial 28-day warmup dropped.
        - Asserts strict zero-leakage on rolling baseline and zero missing values in FEATURE_COLS.
        - Adds target columns: `disrupted`, `is_high` (>= high_threshold), `actual_tier`.
    """
    # 1. Load daily flight totals, carrier schedule mix, and cached/fetched SEA weather
    daily, carrier_daily = load_daily_flights(flights_path)
    start_str = str(daily["Date"].min().date())
    end_str = str(daily["Date"].max().date())
    weather = fetch_or_load_weather(start_str, end_str, weather_cache_path)

    df = daily.merge(weather, on="Date", how="left")
    df = df.merge(
        carrier_daily[["Date", "AS", "DL", "OO", "UA", "WN", "AA", "OTHER"]],
        on="Date",
        how="left",
    )
    df = df.sort_values("Date").reset_index(drop=True)

    # 2. Schedule mix features (known the evening before from published flight schedules)
    total_f = df["scheduled_flights"].replace(0, np.nan)
    df["alaska_share"] = (df["AS"] / total_f).fillna(0.0)
    df["delta_share"] = (df["DL"] / total_f).fillna(0.0)
    df["skywest_share"] = (df["OO"] / total_f).fillna(0.0)

    # 3. Calendar & US holiday travel window features
    us_holidays = holidays.US(years=range(2023, 2027))
    holiday_dates = pd.to_datetime(list(us_holidays.keys()))
    df["day_of_week"] = df["Date"].dt.day_of_week
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["month"] = df["Date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
    df["is_us_holiday"] = df["Date"].isin(holiday_dates).astype(int)

    # Mark ±2 days around federal holidays to capture peak travel surges
    holiday_window = set()
    for hd in holiday_dates:
        for delta in (-2, -1, 0, 1, 2):
            holiday_window.add(hd + pd.Timedelta(days=delta))
    df["is_holiday_window"] = df["Date"].isin(holiday_window).astype(int)

    # 4. Strictly prior-evening (.shift(1)) disruption momentum & schedule baseline features
    prev_disrupted = df["disrupted"].shift(1)
    prev_rate = df["disruption_rate"].shift(1)
    prev_flights_28d = df["scheduled_flights"].shift(1).rolling(28).mean()

    df["flights_vs_28d_avg"] = df["scheduled_flights"] - prev_flights_28d
    df["lag_1_disrupted"] = prev_disrupted
    df["lag_2_disrupted"] = df["disrupted"].shift(2)
    df["lag_7_disrupted"] = df["disrupted"].shift(7)
    df["lag_1_rate"] = prev_rate
    df["roll_7d_mean"] = prev_disrupted.rolling(7).mean()
    df["roll_7d_max"] = prev_disrupted.rolling(7).max()
    df["roll_7d_std"] = prev_disrupted.rolling(7).std()
    df["roll_28d_mean"] = prev_disrupted.rolling(28).mean()
    df["same_dow_4wk_mean"] = (
        df["disrupted"].shift(7)
        + df["disrupted"].shift(14)
        + df["disrupted"].shift(21)
        + df["disrupted"].shift(28)
    ) / 4.0

    # 5. Leakage sanity invariant: verify roll_28d_mean excludes day t on an arbitrary post-warmup row
    check_idx = 60
    expected_28d = df["disrupted"].iloc[check_idx - 28 : check_idx].mean()
    assert np.isclose(df.loc[check_idx, "roll_28d_mean"], expected_28d), (
        "Leakage check failed: roll_28d_mean must use strictly prior 28 days"
    )

    # 6. Define targets & alert severity ground truth, then drop 28-day warmup rows
    df["is_high"] = (df["disrupted"] >= high_threshold).astype(int)
    df["actual_tier"] = np.where(
        df["disrupted"] >= high_threshold,
        "HIGH",
        np.where(df["disrupted"] < low_threshold, "LOW", "NORMAL"),
    )
    model_df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    assert not model_df[FEATURE_COLS].isna().any().any(), "Unexpected NaNs in feature matrix"
    return model_df, carrier_daily, FEATURE_COLS


if __name__ == "__main__":
    mdf, _, fcols = build_daily_dataset()
    print(f"Built daily dataset: {len(mdf)} rows ({mdf['Date'].min().date()} -> {mdf['Date'].max().date()})")
    print(f"Features ({len(fcols)}): {fcols}")
    print(mdf[["Date", "scheduled_flights", "disrupted", "roll_28d_mean", "wind_gust_mph", "precip_in"]].tail(5).to_string(index=False))
