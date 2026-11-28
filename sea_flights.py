"""
KPI Anomaly Explainer: Sea-Tac flight disruptions (BUS AN 517)

Pipeline:  real flight records -> daily disrupted departures from SEA
           -> flag unusual days -> break the change down by airline and destination
           -> Ollama writes the explanation

KPI: departures from SEA that left 15+ minutes late or were cancelled, per day.
     (A count, so it adds up exactly across airlines and destinations.)

Data: US Bureau of Transportation Statistics (BTS), "Reporting Carrier On-Time
      Performance (1987-present)". Public, free, no key needed.
      https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ

Setup: pip install pandas requests ollama
       Install Ollama from ollama.com, then run:  ollama pull llama3.2
Run:   python sea_flights.py --download --start 2023-01 --end 2026-08   (first time only)
       python sea_flights.py                      (finds and explains the most unusual day)
       python sea_flights.py --date 2024-12-20    (explain a specific day)
"""
import argparse
import io
import json
import zipfile

import numpy as np
import pandas as pd

AIRPORT = "SEA"
DATA_FILE = "sea_departures.csv"
WINDOW = 28          # days of history used to compute a "typical" day
Z_THRESHOLD = 3.5    # model: flag if robust z-score is above this
PCT_THRESHOLD = 0.50 # baseline rule: flag if day-over-day change is > 50%
TOP_N = 8            # smaller airlines / destinations are grouped into "Other"
OLLAMA_MODEL = "llama3.2"

URL = ("https://transtats.bts.gov/PREZIP/"
       "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{y}_{m}.zip")
COLS = ["FlightDate", "Reporting_Airline", "Origin", "Dest",
        "DepDel15", "DepDelayMinutes", "Cancelled"]
AIRLINES = {
    "AS": "Alaska Airlines", "QX": "Horizon Air", "DL": "Delta", "OO": "SkyWest",
    "WN": "Southwest", "UA": "United", "AA": "American", "B6": "JetBlue",
    "F9": "Frontier", "NK": "Spirit", "HA": "Hawaiian", "G4": "Allegiant",
    "SY": "Sun Country", "MQ": "Envoy", "YX": "Republic", "9E": "Endeavor",
    "OH": "PSA", "ZW": "Air Wisconsin",
}


# ---------- 0. Download (run once) ----------
def parse_month(zip_bytes):
    """Read one BTS monthly zip and keep only departures from SEA."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as f:
            month = pd.read_csv(f, usecols=COLS, low_memory=False)
    return month[month["Origin"] == AIRPORT]


def download(start, end, path=DATA_FILE):
    import requests
    frames = []
    for p in pd.period_range(start, end, freq="M"):
        url = URL.format(y=p.year, m=p.month)
        r = requests.get(url, timeout=300)
        if r.status_code != 200:
            print(f"{p}: not available yet (HTTP {r.status_code}), skipping")
            continue
        month = parse_month(r.content)
        frames.append(month)
        print(f"{p}: {len(month):,} SEA departures")
    pd.concat(frames).to_csv(path, index=False)
    print(f"saved to {path}")


# ---------- 1. Load and clean ----------
def load_flights(path):
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["FlightDate"])
    df["Disrupted"] = ((df["DepDel15"] == 1) | (df["Cancelled"] == 1)).astype(int)
    df["Flights"] = 1
    df["Airline"] = df["Reporting_Airline"].map(AIRLINES).fillna(df["Reporting_Airline"])
    top_air = df["Airline"].value_counts().nlargest(TOP_N).index
    df["Airline"] = df["Airline"].where(df["Airline"].isin(top_air), "Other airlines")
    top_dest = df["Dest"].value_counts().nlargest(TOP_N).index
    df["Destination"] = df["Dest"].where(df["Dest"].isin(top_dest), "Other airports")
    return df


def daily(df, column=None, value="Disrupted"):
    """Daily totals, with days that have no rows filled as 0."""
    days = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
    if column is None:
        return df.groupby("Date")[value].sum().reindex(days, fill_value=0)
    return (df.pivot_table(index="Date", columns=column, values=value, aggfunc="sum")
              .reindex(days).fillna(0))


# ---------- 2. Detect unusual days (model vs. baseline rule) ----------
def detect(total):
    # Robust z-score: the median and MAD aren't thrown off by past bad days,
    # unlike the mean and standard deviation.
    typical = total.shift(1).rolling(WINDOW).median()
    mad = (total.shift(1) - typical).abs().rolling(WINDOW).median()
    scale = (1.4826 * mad).replace(0, np.nan).fillna(total.std() * 0.1)
    out = pd.DataFrame({"actual": total, "typical": typical})
    out["z"] = (out["actual"] - out["typical"]) / scale
    out["model_flag"] = out["z"].abs() > Z_THRESHOLD
    prev = total.shift(1).replace(0, np.nan)
    out["baseline_flag"] = ((total - prev) / prev).abs() > PCT_THRESHOLD
    return out.dropna(subset=["typical"])


# ---------- 3. Break the change down by segment ----------
def contributions(df, day, dimension):
    seg = daily(df, dimension)
    typical = seg.shift(1).rolling(WINDOW).median().loc[day]
    actual = seg.loc[day]
    delta = actual - typical
    total_delta = delta.sum()
    rows = []
    for name in delta.abs().sort_values(ascending=False).index[:3]:
        rows.append({
            "dimension": dimension,
            "segment": str(name),
            "disrupted": int(actual[name]),
            "typical_day": round(float(typical[name]), 1),
            "change": round(float(delta[name]), 1),
            "share_of_total_change_pct": round(float(delta[name] / total_delta * 100), 1),
        })
    return rows, delta / total_delta * 100


def build_payload(df, flags, day):
    row = flags.loc[day]
    flights = int(daily(df, value="Flights").loc[day])
    payload = {
        "kpi": "Departures from Seattle-Tacoma (SEA) delayed 15+ min or cancelled",
        "date": str(day.date()),
        "weekday": day.strftime("%A"),
        "disrupted_departures": int(row["actual"]),
        "typical_day": round(float(row["typical"]), 1),
        "times_typical": round(float(row["actual"] / row["typical"]), 1) if row["typical"] else None,
        "total_departures": flights,
        "disruption_rate_pct": round(row["actual"] / flights * 100, 1) if flights else None,
        "robust_z_score": round(float(row["z"]), 1),
        "flagged_by_model": bool(row["model_flag"]),
        "flagged_by_baseline_rule": bool(row["baseline_flag"]),
        "top_segments": [],
    }
    for dim in ["Airline", "Destination"]:
        rows, shares = contributions(df, day, dim)
        # sanity check: within each breakdown, the shares must add up to 100%
        assert np.isclose(shares.sum(), 100), f"{dim} shares do not add up"
        payload["top_segments"] += rows
    return payload


# ---------- 4. Explain with Ollama ----------
SYSTEM_PROMPT = (
    "You are an airline operations analyst writing for an operations manager at "
    "Seattle-Tacoma airport. In 3 to 4 sentences, explain this unusual day using ONLY "
    "the numbers in the JSON. Do not calculate new numbers. Say which airlines and "
    "destinations contributed most to the change, but never claim why it happened (do "
    "not mention weather, storms, staffing, or any other cause): contribution is "
    "arithmetic, not a cause. End with one question the manager should investigate next."
)


def explain(payload):
    try:
        from ollama import chat
        response = chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": json.dumps(payload)}],
            options={"temperature": 0},
        )
        return response.message.content
    except Exception as e:  # Ollama not installed or not running: fall back to a template
        top = payload["top_segments"][0]
        return (f"[Template fallback, Ollama unavailable: {e}]\n"
                f"On {payload['weekday']} {payload['date']}, {payload['disrupted_departures']} "
                f"SEA departures were delayed or cancelled vs. about {payload['typical_day']} "
                f"on a typical day. The largest contributor was {top['segment']} "
                f"({top['share_of_total_change_pct']}% of the change).")


# ---------- Run end to end ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="download BTS data first")
    parser.add_argument("--start", default="2023-01", help="first month to download")
    parser.add_argument("--end", default="2026-08", help="last month to download")
    parser.add_argument("--data", default=DATA_FILE)
    parser.add_argument("--date", help="day to explain, e.g. 2024-12-20")
    args = parser.parse_args()

    if args.download:
        download(args.start, args.end, args.data)

    df = load_flights(args.data)
    flags = detect(daily(df))
    print(f"Days checked: {len(flags)} | model flags: {flags.model_flag.sum()} "
          f"| baseline flags: {flags.baseline_flag.sum()}")
    print(flags[flags.model_flag].round(1).to_string(), "\n")

    day = pd.Timestamp(args.date) if args.date else flags["z"].abs().idxmax()
    payload = build_payload(df, flags, day)
    with open("anomaly_payload.json", "w") as f:  # the hand-off file for the app
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2), "\n")
    print(explain(payload))
