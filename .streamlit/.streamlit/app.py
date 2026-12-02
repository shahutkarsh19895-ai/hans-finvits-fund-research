import os
import io
import json
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st

IST = timezone(timedelta(hours=5, minutes=30))
DATA_DIR = "data"
LOGO_PATH = "assets/hans_finvits_logo.png"
STATE_FILE = os.path.join(DATA_DIR, "refresh_state.json")

os.makedirs(DATA_DIR, exist_ok=True)

st.set_page_config(
    page_title="HANS FINVITS Fund Research",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CATEGORIES = [
    "Large Cap",
    "Large & Mid Cap",
    "Flexi Cap",
    "Multi Cap",
    "Mid Cap",
    "Small Cap",
    "Value",
    "Contra",
    "Focused",
    "ELSS",
    "Sector",
    "Thematic",
]

CORE_CATEGORIES = [
    "Large Cap",
    "Flexi Cap",
    "Mid Cap",
    "Small Cap",
]

METRIC_WEIGHTS = {
    "excess_return_3y": 6,
    "excess_return_5y": 8,
    "benchmark_beat_rate_3y": 3,
    "benchmark_beat_rate_5y": 3,
    "rolling_median_excess_3y": 6,
    "rolling_median_excess_5y": 8,
    "positive_rolling_rate_5y": 3,
    "sharpe_3y": 6,
    "sharpe_5y": 6,
    "sortino_3y": 3,
    "sortino_5y": 3,
    "information_ratio_3y": 4,
    "information_ratio_5y": 4,
    "max_drawdown_5y": 5,
    "downside_capture_5y": 4,
    "recovery_period_5y": 3,
    "top10_concentration": 3,
    "sector_concentration": 2,
    "valuation_score": 3,
    "earnings_growth": 3,
    "mandate_adherence": 2,
    "manager_continuity": 2,
    "strategy_consistency": 2,
    "turnover_discipline": 2,
    "ter_regular": 3,
    "expense_drag_10y": 2,
    "data_completeness": 2,
}

LOWER_IS_BETTER = {
    "max_drawdown_5y",
    "downside_capture_5y",
    "recovery_period_5y",
    "top10_concentration",
    "sector_concentration",
    "ter_regular",
    "expense_drag_10y",
}


def now_ist():
    return datetime.now(IST)


def read_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "last_refresh": None,
        "last_status": "Not refreshed",
        "last_error": None,
        "data_as_of": None,
    }


def write_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def fetch_amfi_nav_history(scheme_code, days=90):
    """
    Fetch AMFI historical NAV for one scheme.
    AMFI public history is fetched in maximum 90-day windows.
    """
    end_date = now_ist().date()
    start_date = end_date - timedelta(days=days)

    url = (
        "https://www.amfiindia.com/api/nav-history"
        f"?query_type=historical_period"
        f"&from_date={start_date:%Y-%m-%d}"
        f"&to_date={end_date:%Y-%m-%d}"
        f"&sd_id={scheme_code}"
    )

    response = requests.get(url, timeout=30)
    response.raise_for_status()
    payload = response.json()

    rows = []

    for nav_group in payload.get("data", {}).get("nav_groups", []):
        plan_name = nav_group.get("nav_name", "")

        if "Regular Plan" not in plan_name or "Growth" not in plan_name:
            continue

        for record in nav_group.get("historical_records", []):
            rows.append(
                {
                    "scheme_code": scheme_code,
                    "scheme_name": payload.get("data", {}).get("scheme_name"),
                    "amc": payload.get("data", {}).get("mf_name"),
                    "plan": "Regular Growth",
                    "nav_date": record.get("date"),
                    "nav": record.get("nav"),
                }
            )

    return pd.DataFrame(rows)


def refresh_data():
    """
    Version 1 refresh:
    1. Refresh AMFI NAV history for configured schemes.
    2. Validate and save NAV data.
    3. Recalculate research scores.
    """
    schemes = load_scheme_master()

    if schemes.empty:
        raise ValueError(
            "No schemes configured. Add scheme codes in data/scheme_master.csv."
        )

    all_nav = []

    for scheme_code in schemes["scheme_code"].astype(str):
        df = fetch_amfi_nav_history(scheme_code, days=90)

        if not df.empty:
            all_nav.append(df)

        time.sleep(0.5)

    if not all_nav:
        raise ValueError("AMFI returned no Regular Growth NAV data.")

    nav_df = pd.concat(all_nav, ignore_index=True)
    nav_df["nav_date"] = pd.to_datetime(nav_df["nav_date"], errors="coerce")
    nav_df["nav"] = pd.to_numeric(nav_df["nav"], errors="coerce")

    invalid = nav_df[
        nav_df["nav_date"].isna()
        | nav_df["nav"].isna()
        | (nav_df["nav"] <= 0)
    ]

    if not invalid.empty:
        raise ValueError(
            f"NAV validation failed for {len(invalid)} records."
        )

    nav_df = nav_df.drop_duplicates(
        subset=["scheme_code", "nav_date"], keep="last"
    )
    nav_df.to_csv(
        os.path.join(DATA_DIR, "nav_history.csv"),
        index=False,
    )

    scored = calculate_scores(nav_df, schemes)

    scored.to_csv(
        os.path.join(DATA_DIR, "fund_scores.csv"),
        index=False,
    )

    return nav_df["nav_date"].max(), scored


@st.cache_data(ttl=300, show_spinner=False)
def load_scheme_master():
    path = os.path.join(DATA_DIR, "scheme_master.csv")

    if not os.path.exists(path):
        return pd.DataFrame(
            columns=[
                "scheme_code",
                "fund_name",
                "category",
                "benchmark",
                "launch_date",
            ]
        )

    return pd.read_csv(path)


@st.cache_data(ttl=300, show_spinner=False)
def load_scores():
    path = os.path.join(DATA_DIR, "fund_scores.csv")

    if not os.path.exists(path):
        return pd.DataFrame()

    return pd.read_csv(path)


def annualised_return(nav_series, months):
    if len(nav_series) < months + 1:
        return np.nan

    start_nav = nav_series.iloc[-(months + 1)]
    end_nav = nav_series.iloc[-1]

    if start_nav <= 0:
        return np.nan

    return (end_nav / start_nav) ** (12 / months) - 1


def rolling_returns(nav_series, months):
    if len(nav_series) < months + 1:
        return pd.Series(dtype=float)

    return (
        nav_series
        / nav_series.shift(months)
    ) ** (12 / months) - 1


def maximum_drawdown(nav_series):
    if len(nav_series) < 2:
        return np.nan

    cumulative_max = nav_series.cummax()
    drawdown = nav_series / cumulative_max - 1

    return drawdown.min()


def calculate_scores(nav_df, scheme_master):
    nav_df = nav_df.copy()
    nav_df["nav_date"] = pd.to_datetime(nav_df["nav_date"])
    nav_df = nav_df.sort_values(["scheme_code", "nav_date"])

    results = []

    for _, scheme in scheme_master.iterrows():
        scheme_code = str(scheme["scheme_code"])
        fund_nav = nav_df[nav_df["scheme_code"] == scheme_code]

        if fund_nav.empty:
            continue

        fund_nav = fund_nav.drop_duplicates(
            subset=["nav_date"], keep="last"
        ).sort_values("nav_date")

        nav_series = fund_nav.set_index("nav_date")["nav"]
        monthly_nav = nav_series.resample("ME").last().dropna()

        returns = monthly_nav.pct_change().dropna()

        row = {
            "scheme_code": scheme_code,
            "fund_name": scheme["fund_name"],
            "category": scheme["category"],
            "benchmark": scheme.get("benchmark", ""),
            "data_completeness": min(
                1.0, len(monthly_nav) / 60
            ),
        }

        row["return_3y"] = annualised_return(monthly_nav, 36)
        row["return_5y"] = annualised_return(monthly_nav, 60)

        rolling_3y = rolling_returns(monthly_nav, 36)
        rolling_5y = rolling_returns(monthly_nav, 60)

        row["rolling_median_3y"] = rolling_3y.median()
        row["rolling_median_5y"] = rolling_5y.median()
        row["positive_rolling_rate_5y"] = (
            rolling_5y > 0
        ).mean() if len(rolling_5y) else np.nan

        row["max_drawdown_5y"] = maximum_drawdown(
            monthly_nav.iloc[-60:]
        ) if len(monthly_nav) >= 60 else np.nan

        # Version 1 placeholders.
        # Replace with benchmark TRI, portfolio, TER and manager data feeds.
        row["benchmark_return_3y"] = np.nan
        row["benchmark_return_5y"] = np.nan
        row["benchmark_rolling_median_3y"] = np.nan
        row["benchmark_rolling_median_5y"] = np.nan
        row["benchmark_beat_rate_3y"] = np.nan
        row["benchmark_beat_rate_5y"] = np.nan
        row["sharpe_3y"] = np.nan
        row["sharpe_5y"] = np.nan
        row["sortino_3y"] = np.nan
        row["sortino_5y"] = np.nan
        row["information_ratio_3y"] = np.nan
        row["information_ratio_5y"] = np.nan
        row["downside_capture_5y"] = np.nan
        row["recovery_period_5y"] = np.nan
        row["top10_concentration"] = np.nan
        row["sector_concentration"] = np.nan
        row["valuation_score"] = np.nan
        row["earnings_growth"] = np.nan
        row["mandate_adherence"] = np.nan
        row["manager_continuity"] = np.nan
        row["strategy_consistency"] = np.nan
        row["turnover_discipline"] = np.nan
        row["ter_regular"] = np.nan
        row["expense_drag_10y"] = np.nan

        row["excess_return_3y"] = (
            row["return_3y"] - row["benchmark_return_3y"]
            if pd.notna(row["return_3y"])
            and pd.notna(row["benchmark_return_3y"])
            else np.nan
        )

        row["excess_return_5y"] = (
            row["return_5y"] - row["benchmark_return_5y"]
            if pd.notna(row["return_5y"])
            and pd.notna(row["benchmark_return_5y"])
            else np.nan
        )

        row["rolling_median_excess_3y"] = (
            row["rolling_median_3y"]
            - row["benchmark_rolling_median_3y"]
            if pd.notna(row["rolling_median_3y"])
            and pd.notna(row["benchmark_rolling_median_3y"])
            else np.nan
        )

        row["rolling_median_excess_5y"] = (
            row["rolling_median_5y"]
            - row["benchmark_rolling_median_5y"]
            if pd.notna(row["rolling_median_5y"])
            and pd.notna(row["benchmark_rolling_median_5y"])
            else np.nan
        )

        results.append(row)

    df = pd.DataFrame(results)

    if df.empty:
        return df

    df = apply_category_scores(df)

    return df


def apply_category_scores(df):
    output = []

    for category, group in df.groupby("category"):
        group = group.copy()

        if len(group) < 5:
            group["research_score"] = np.nan
            group["category_percentile"] = np.nan
            group["research_confidence"] = "Insufficient category sample"
            output.append(group)
            continue

        for metric, weight in METRIC_WEIGHTS.items():
            if metric not in group.columns:
                continue

            values = group[metric]

            if values.notna().sum() < 3:
                group[f"{metric}_score"] = np.nan
                continue

            percentile = values.rank(method="average", pct=True)

            if metric in LOWER_IS_BETTER:
                group[f"{metric}_score"] = 100 * (1 - percentile)
            else:
                group[f"{metric}_score"] = 100 * percentile

        available_metrics = [
            metric
            for metric in METRIC_WEIGHTS
            if f"{metric}_score" in group.columns
            and group[f"{metric}_score"].notna().any()
        ]

        available_weight = sum(
            METRIC_WEIGHTS[metric] for metric in available_metrics
        )

        if available_weight > 0:
            weighted_score = sum(
                group[f"{metric}_score"].fillna(0)
                * METRIC_WEIGHTS[metric]
                for metric in available_metrics
            )

            group["research_score"] = weighted_score / available_weight
        else:
            group["research_score"] = np.nan

        group["category_percentile"] = group["research_score"].rank(
            pct=True
        )

        group["research_confidence"] = np.select(
            [
                group["data_completeness"] >= 0.85,
                group["data_completeness"] >= 0.65,
            ],
            ["High", "Medium"],
            default="Low",
        )

        output.append(group)

    return pd.concat(output, ignore_index=True)


def score_band(score):
    if pd.isna(score):
        return "Insufficient data"

    if score >= 85:
        return "Excellent research candidate"
    if score >= 75:
        return "Very good candidate"
    if score >= 65:
        return "Good candidate"
    if score >= 50:
        return "Average candidate"

    return "Weak candidate"


# UI

if os.path.exists(LOGO_PATH):
    st.image(LOGO_PATH, width=220)
else:
    st.markdown(
        """
        <div style="
            padding:14px 18px;
            background:#0B3D91;
            color:white;
            border-radius:12px;
            display:inline-block;
        ">
            <span style="font-size:26px;font-weight:700;">
                HANS FINVITS
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.title("Quantitative Mutual Fund Research")
st.caption(
    "Category-relative equity fund research based on Regular Growth plans. "
    "Research scores support analysis; they are not investment recommendations."
)

state = read_state()

with st.sidebar:
    st.header("Research controls")

    category = st.selectbox(
        "Research category",
        CATEGORIES,
        index=CATEGORIES.index("Flexi Cap"),
    )

    as_of_date = st.date_input(
        "Research as-of date",
        value=now_ist().date(),
    )

    min_history = st.slider(
        "Minimum NAV history, months",
        min_value=12,
        max_value=120,
        value=36,
    )

    st.divider()

    st.subheader("Data refresh")
    st.write(
        f"**Last refresh:** "
        f"{state['last_refresh'] or 'Not refreshed'}"
    )
    st.write(
        f"**Data as of:** "
        f"{state['data_as_of'] or 'Not available'}"
    )
    st.write(f"**Status:** {state['last_status']}")

    if state.get("last_error"):
        st.error(state["last_error"])

    refresh_clicked = st.button(
        "Refresh data",
        type="primary",
        use_container_width=True,
    )

if refresh_clicked:
    progress = st.progress(0, text="Starting refresh...")

    try:
        progress.progress(20, text="Fetching AMFI NAV history...")

        data_as_of, scored = refresh_data()

        progress.progress(80, text="Calculating research scores...")

        state.update(
            {
                "last_refresh": now_ist().strftime(
                    "%d-%b-%Y %I:%M:%S %p IST"
                ),
                "last_status": "Refresh successful",
                "last_error": None,
                "data_as_of": data_as_of.strftime("%d-%b-%Y"),
            }
        )

        write_state(state)

        progress.progress(100, text="Refresh completed successfully.")
        st.success(
            "Refresh completed successfully. "
            f"Latest NAV date: {data_as_of.strftime('%d-%b-%Y')}."
        )

    except Exception as error:
        state.update(
            {
                "last_refresh": now_ist().strftime(
                    "%d-%b-%Y %I:%M:%S %p IST"
                ),
                "last_status": "Refresh failed",
                "last_error": str(error),
            }
        )

        write_state(state)

        progress.empty()
        st.error(
            "Refresh failed. Previously saved data remains available. "
            f"Error: {error}"
        )

scores = load_scores()

if scores.empty:
    st.warning(
        "No research scores available yet. "
        "Add scheme codes to `data/scheme_master.csv`, then click **Refresh data**."
    )
    st.stop()

category_scores = scores[
    (scores["category"] == category)
    & scores["research_score"].notna()
].copy()

if category_scores.empty:
    st.warning(
        f"No eligible funds available in {category}. "
        "Refresh data or select another category."
    )
    st.stop()

category_scores["research_band"] = category_scores[
    "research_score"
].apply(score_band)

category_scores = category_scores.sort_values(
    "research_score", ascending=False
).reset_index(drop=True)

category_scores["Rank"] = category_scores.index + 1

display_columns = [
    "Rank",
    "fund_name",
    "research_score",
    "research_band",
    "return_3y",
    "return_5y",
    "rolling_median_3y",
    "rolling_median_5y",
    "max_drawdown_5y",
    "ter_regular",
    "research_confidence",
]

available_columns = [
    column
    for column in display_columns
    if column in category_scores.columns
]

st.subheader(f"{category} ranking")

st.dataframe(
    category_scores[available_columns],
    use_container_width=True,
    hide_index=True,
)

csv_buffer = io.StringIO()
category_scores.to_csv(csv_buffer, index=False)

st.download_button(
    label="Download category ranking",
    data=csv_buffer.getvalue().encode("utf-8"),
    file_name=f"{category.lower().replace(' ', '_')}_ranking.csv",
    mime="text/csv",
    use_container_width=True,
)

st.info(
    "A high research score identifies a strong research candidate, "
    "not an automatic recommendation. Suitability depends on investor "
    "risk capacity, investment horizon, tax situation, existing holdings, "
    "and portfolio overlap."
)

st.caption(
    "Version 1 uses Regular Growth NAV data. Benchmark TRI, portfolio, "
    "TER, manager, and full risk-adjusted metrics require connected data feeds."
)
