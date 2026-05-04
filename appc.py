# app.py
# Combined Streamlit app:
# - Tab 1: intraday-preferred fetch, explicit cutoff, colored bar chart + single interactive line graph (one point per ticker)
# - Tab 2: sector percent trends (kept)
# - Tab 3: robust pre/post + reconstruction (kept)
# - Sidebar: single-ticker checker (uses the robust Tab 3 logic)

import time
import json
import yfinance as yf
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

st.set_page_config(page_title="Stock Movement Tracker", layout="wide")

# ----------------------------
# Defaults (merged lists)
# ----------------------------
STOCKS = [
    "MU", "MRVL", "SNDK", "WDC", "TSLA", "NVDA", "MSFT", "GOOG", "HIMS", "ORCL", 
    "QBTS", "BMNR", "AEM", "AVGO", "INTC", "AMD", "NVTS", "ANET", "IREN", "META", 
    "POET", "JNJ", "LLY", "LAES", "IONQ", "HL", "PAAS", "UNH", "ONDS", 
    "SMCI", "INOD", "CRWD"
]

SECTOR_MAPPING = {
 "META": "Tech","TSLA": "Automotive","AMZN": "E-Commerce","MSFT": "Tech","NVDA": "Tech",
 "ORCL": "Tech","AVGO": "Tech","GFI": "Finance","GOOG": "Tech","GOOGL": "Tech",
 "AAPL": "Tech","AMD": "Tech","PANW": "Tech","VRT": "Industrial","QCOM": "Tech",
 "INOD": "Tech","SMCI": "Tech","RGTI": "Tech","QBTS": "Tech","QUBT": "Tech",
 "LAES": "Energy","BBAI": "Tech","LUMN": "Telecom","IREN": "Energy","ANET": "Tech",
 "HIMS": "Healthcare","OKTA": "Tech","MRVL": "Tech","INTC": "Tech","SOUN": "Tech",
 "AGI": "Mining","AEM": "Mining","HMY": "Mining","IAG": "Mining","NEM": "Mining",
 "LAC": "Mining","POET": "Tech","UNH": "Healthcare","JOBY": "Aerospace","IONQ": "Tech",
 "NFLX": "Media", "JNJ": "Healthcare", "LLY": "Healthcare", "GEI": "Energy"
}

# TIME windows for Tab 1 and elsewhere (hours)
TIME_WINDOWS = {
    "30 Minutes": 0.5,
    "5 Minutes": 5/60,
    "10 Minutes": 10/60,
    "15 Minutes": 15/60,
    "1 Hour": 1,
    "2 Hours": 2,
    "4 Hours": 4,
    "12 Hours": 12,
    "24 Hours": 24,
    "48 Hours": 48,
    "96 Hours": 96,
    "1 Week": 24 * 7
}

REQUEST_DELAY_SECONDS = 0.12  # polite delay

# ----------------------------
# Helpers used by all tabs
# ----------------------------
def percent_change_series(series: pd.Series):
    if series is None or series.empty:
        return None
    s = series.astype(float).dropna().sort_index()
    if s.shape[0] < 2:
        return None
    base = s.iloc[0]
    if base == 0 or pd.isna(base):
        return None
    return (s / base - 1.0) * 100.0

def map_hours_to_period_interval(hours: float):
    # aggressive short-window mapping (copied from earlier)
    if hours <= 0.5:
        return ("2d", "1m")
    if hours <= 1:
        return ("2d", "2m")
    if hours <= 2:
        return ("5d", "5m")
    if hours <= 4:
        return ("5d", "15m")
    if hours <= 6:
        return ("7d", "30m")
    if hours <= 12:
        return ("7d", "60m")
    if hours <= 24:
        return ("14d", "1h")
    if hours <= 36:
        return ("30d", "1h")
    if hours <= 48:
        return ("30d", "1h")
    if hours <= 72:
        return ("60d", "1d")
    if hours <= 96:
        return ("90d", "1d")
    if hours <= 24 * 21:
        return ("3mo", "1d")
    if hours <= 24 * 62:
        return ("6mo", "1d")
    if hours <= 24 * 200:
        return ("1y", "1d")
    return ("2y", "1d")

def get_dtick_and_format(hours_span):
    if hours_span <= 0.5:
        return 5*60*1000, "%H:%M"
    if hours_span <= 1:
        return 10*60*1000, "%H:%M"
    if hours_span <= 6:
        return 30*60*1000, "%H:%M"
    if hours_span <= 12:
        return 60*60*1000, "%H:%M"
    if hours_span <= 24:
        return 2*60*60*1000, "%H:%M"
    if hours_span <= 24*7:
        return "D1", "%b %d"
    return "D7", "%b %d"

def fetch_time_series_for_range(ticker: str, period: str, interval: str, cutoff: pd.Timestamp = None, prepost=False):
    """
    Low-level fetch wrapper: returns (filtered_series or None, raw_df or None).
    Used by Tab 2/3 and single-ticker. The function will localize tz-naive DatetimeIndex to UTC when possible.
    """
    try:
        tk = yf.Ticker(ticker)
        df = tk.history(period=period, interval=interval, auto_adjust=True, prepost=prepost)
        if df is None or df.empty:
            return None, None
        if isinstance(df.index, pd.DatetimeIndex):
            try:
                if df.index.tz is None:
                    df.index = df.index.tz_localize("UTC")
                else:
                    df.index = df.index.tz_convert("UTC")
            except Exception:
                pass
        raw_df = df.copy()
        filtered = df
        if cutoff is not None:
            try:
                filtered = df.loc[df.index >= cutoff]
            except Exception:
                filtered = df
        if "Close" not in filtered.columns or filtered["Close"].dropna().shape[0] < 2:
            return None, raw_df
        return filtered["Close"].sort_index(), raw_df
    except Exception:
        return None, None

# ----------------------------
# Tab 1 implementation (matches the standalone code you provided)
# ----------------------------
def _preferred_intervals_for_window(hours: float):
    if hours <= 2:
        return [
            ("2d", "1m"), ("2d", "2m"), ("5d", "5m"),
            ("5d", "15m"), ("7d", "30m"), ("7d", "60m"),
            ("14d", "1d")
        ]
    if hours <= 24:
        return [
            ("5d", "5m"), ("5d", "15m"), ("7d", "30m"),
            ("7d", "60m"), ("14d", "1d")
        ]
    if hours <= 96:
        return [("7d", "1h"), ("14d", "1h"), ("30d", "1d")]
    return [("30d", "1d"), ("60d", "1d"), ("90d", "1d")]

def fetch_ticker_window_simple(ticker: str, hours: float):
    """
    Matches your provided Tab 1 function:
    - compute cutoff = now UTC - hours
    - try a sequence of period/interval combos, slicing to cutoff
    - require at least 2 'Close' points
    - fallback to 60d daily if intraday not available
    Returns: (start_price, end_price, pct_change or error message)
    """
    cutoff = pd.Timestamp.utcnow() - pd.Timedelta(hours=hours)
    ticker = str(ticker).upper().strip()

    try:
        tk = yf.Ticker(ticker)
        tries = _preferred_intervals_for_window(hours)
        data = pd.DataFrame()

        for period, interval in tries:
            try:
                fetched = tk.history(period=period, interval=interval, auto_adjust=True, prepost=False)
            except Exception:
                fetched = pd.DataFrame()

            # localize tz-naive index to UTC if needed
            if isinstance(fetched.index, pd.DatetimeIndex) and fetched.index.tz is None:
                try:
                    fetched.index = fetched.index.tz_localize("UTC")
                except Exception:
                    pass

            # slice to cutoff if possible
            if not fetched.empty:
                try:
                    fetched = fetched.loc[fetched.index >= cutoff]
                except Exception:
                    pass

            # require at least 2 Close points
            if not fetched.empty and "Close" in fetched.columns and fetched["Close"].shape[0] >= 2:
                data = fetched
                break

            time.sleep(REQUEST_DELAY_SECONDS)

        # fallback to daily if no intraday found
        if data.empty or "Close" not in data.columns or data["Close"].shape[0] < 2:
            time.sleep(REQUEST_DELAY_SECONDS)
            data = tk.history(period="60d", interval="1d", auto_adjust=True, prepost=False)
            if isinstance(data.index, pd.DatetimeIndex) and data.index.tz is None:
                try:
                    data.index = data.index.tz_localize("UTC")
                except Exception:
                    pass
            try:
                data = data.loc[data.index >= cutoff]
            except Exception:
                pass

        # final checks
        if data.empty or "Close" not in data.columns or data["Close"].shape[0] < 2:
            return None, None, f"Not enough data for {ticker} in last {hours} hours"

        close_series = data["Close"]
        if not isinstance(close_series, pd.Series):
            close_series = pd.Series(close_series)

        try:
            start_price = float(close_series.iloc[0])
            end_price = float(close_series.iloc[-1])
        except Exception:
            return None, None, f"Invalid numeric price values for {ticker}"

        if start_price == 0 or pd.isna(start_price) or pd.isna(end_price):
            return None, None, f"Invalid start/end price for {ticker}"

        pct_change = ((end_price - start_price) / start_price) * 100.0
        return start_price, end_price, pct_change

    except Exception as exc:
        return None, None, f"Error fetching {ticker}: {exc}"

@st.cache_data(ttl=30)
def get_stock_movements_cached(tickers_tuple, hours: float):
    tickers = list(tickers_tuple)
    results = []
    warnings = []

    for t in tickers:
        start_price, end_price, info = fetch_ticker_window_simple(t, hours)
        time.sleep(REQUEST_DELAY_SECONDS)

        if start_price is None:
            warnings.append(info)
            continue

        try:
            pct = float(info)
        except Exception:
            warnings.append(f"Could not parse pct for {t}: {info}")
            continue

        results.append((t, round(pct, 4)))

    if not results:
        return pd.DataFrame(columns=["Stock", "Change %"]), warnings

    df = pd.DataFrame(results, columns=["Stock", "Change %"])
    df["Change %"] = pd.to_numeric(df["Change %"], errors="coerce")
    df = df.dropna(subset=["Change %"])
    df = df.sort_values("Change %", ascending=False).reset_index(drop=True)
    return df, warnings

# ----------------------------
# Robust fetch + reconstruction (Tab 3 & single-ticker) from earlier version
# ----------------------------
def to_utc_ts(ts_or_iso):
    if ts_or_iso is None:
        return None
    ts = pd.Timestamp(ts_or_iso)
    if ts.tz is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")

def is_regular_market(timestamp):
    try:
        ts_ny = timestamp.tz_convert("America/New_York")
    except Exception:
        ts_ny = timestamp.tz_localize("UTC").tz_convert("America/New_York")
    if ts_ny.weekday() >= 5:
        return "closed"
    t = ts_ny.time()
    if t >= pd.Timestamp("04:00").time() and t < pd.Timestamp("09:30").time():
        return "pre-market"
    if t >= pd.Timestamp("09:30").time() and t <= pd.Timestamp("16:00").time():
        return "regular"
    if t > pd.Timestamp("16:00").time() and t <= pd.Timestamp("20:00").time():
        return "post-market"
    return "off-hours"

@st.cache_data(ttl=30)
def fetch_percent_changes_for_tickers(tickers, period, interval, cutoff_iso: str, prepost=False, strict_cutoff_ny=True, allow_no_cutoff_fallback=True):
    results = []
    warnings = []
    series_dict = {}
    debug = {}
    cutoff = to_utc_ts(cutoff_iso) if cutoff_iso else None

    for t in tickers:
        ser = None
        raw_df_for_debug = None
        used_fallback = None
        failure_reasons = []

        # 1) primary with cutoff
        ser, raw = fetch_time_series_for_range(t, period, interval, cutoff=cutoff, prepost=prepost)
        raw_df_for_debug = raw if raw is not None else raw_df_for_debug
        time.sleep(REQUEST_DELAY_SECONDS)

        # 2) 1m fallback with cutoff
        if ser is None and interval != "1m":
            ser, raw = fetch_time_series_for_range(t, "2d", "1m", cutoff=cutoff, prepost=prepost)
            raw_df_for_debug = raw if raw is not None else raw_df_for_debug
            time.sleep(REQUEST_DELAY_SECONDS)
            if ser is not None:
                used_fallback = "forced_2d_1m"
            else:
                failure_reasons.append("forced_2d_1m failed")

        # 3) toggle prepost off if ser is None and prepost
        if ser is None and prepost:
            ser, raw = fetch_time_series_for_range(t, period, interval, cutoff=cutoff, prepost=False)
            raw_df_for_debug = raw if raw is not None else raw_df_for_debug
            time.sleep(REQUEST_DELAY_SECONDS)
            if ser is not None:
                used_fallback = "prepost_false"
            else:
                failure_reasons.append("prepost_false failed")

        # 4) broad fetch without cutoff (we'll reconstruct)
        if ser is None and cutoff is not None and allow_no_cutoff_fallback:
            ser, raw = fetch_time_series_for_range(t, period, interval, cutoff=None, prepost=prepost)
            raw_df_for_debug = raw if raw is not None else raw_df_for_debug
            time.sleep(REQUEST_DELAY_SECONDS)
            if ser is not None:
                used_fallback = "no_cutoff"
            else:
                failure_reasons.append("no_cutoff failed")

        # 5) last resort 2d/1m no cutoff
        if ser is None and allow_no_cutoff_fallback:
            ser, raw = fetch_time_series_for_range(t, "2d", "1m", cutoff=None, prepost=prepost)
            raw_df_for_debug = raw if raw is not None else raw_df_for_debug
            time.sleep(REQUEST_DELAY_SECONDS)
            if ser is not None:
                used_fallback = "2d_1m_no_cutoff"
            else:
                failure_reasons.append("2d_1m_no_cutoff_failed")

        debug_entry = {
            "ticker": t,
            "used_fallback": used_fallback,
            "failure_reasons": failure_reasons,
            "applied_cutoff_utc": cutoff.isoformat() if cutoff is not None else None,
            "first_time_utc": None,
            "first_price": None,
            "first_session": None,
            "last_time_utc": None,
            "last_price": None,
            "last_session": None,
            "raw_rows_sample": None
        }

        if raw_df_for_debug is not None:
            try:
                sample_head = raw_df_for_debug.head(5).to_dict(orient="index")
                sample_tail = raw_df_for_debug.tail(5).to_dict(orient="index")
                debug_entry["raw_rows_sample"] = {"head": sample_head, "tail": sample_tail}
            except Exception:
                debug_entry["raw_rows_sample"] = "unavailable"

        # Reconstruction attempts if filtered ser is None
        if ser is None and raw_df_for_debug is not None:
            try:
                s_raw = raw_df_for_debug["Close"].dropna().sort_index()
                if not s_raw.empty and cutoff is not None:
                    pos_arr = s_raw.index.get_indexer([cutoff], method="ffill")
                    pos = int(pos_arr[0])
                    if pos == -1:
                        if s_raw.shape[0] >= 2:
                            ser_candidate = s_raw
                            used_fallback = (used_fallback or "") + ("; raw_first_two" if used_fallback else "raw_first_two")
                        else:
                            ser_candidate = pd.Series(dtype=float)
                    else:
                        base_time = s_raw.index[pos]
                        ser_candidate = s_raw.loc[base_time:]
                        used_fallback = (used_fallback or "") + ("; raw_reconstructed" if used_fallback else "raw_reconstructed")
                else:
                    s_raw = raw_df_for_debug["Close"].dropna().sort_index()
                    if s_raw.shape[0] >= 2:
                        ser_candidate = s_raw
                        used_fallback = (used_fallback or "") + ("; raw_full" if used_fallback else "raw_full")
                    else:
                        ser_candidate = pd.Series(dtype=float)
            except Exception as e:
                debug_entry["failure_reasons"].append(f"reconstruction_exception:{e}")
                ser_candidate = pd.Series(dtype=float)

            if isinstance(ser_candidate, pd.Series) and ser_candidate.shape[0] >= 2:
                ser = ser_candidate

        if ser is None:
            results.append((t, np.nan))
            warnings.append(f"{t}: no usable series after fallbacks/reconstruction")
            debug[t] = debug_entry
            continue

        # If strict_cutoff_ny True, attempt to preserve a base at-or-before cutoff
        try:
            if strict_cutoff_ny and cutoff is not None:
                if ser.index[0] > cutoff and raw_df_for_debug is not None:
                    s_raw = raw_df_for_debug["Close"].dropna().sort_index()
                    pos_arr = s_raw.index.get_indexer([cutoff], method="ffill")
                    pos = int(pos_arr[0])
                    if pos != -1:
                        base_time = s_raw.index[pos]
                        ser = s_raw.loc[base_time:]
                        used_fallback = (used_fallback or "") + ("; enforced_base_ffill" if used_fallback else "enforced_base_ffill")
        except Exception:
            debug_entry["failure_reasons"].append("cutoff_re_filter_failed")

        ser_sorted = ser.dropna().sort_index() if ser is not None else pd.Series(dtype=float)
        if ser_sorted.empty or ser_sorted.shape[0] < 2:
            results.append((t, np.nan))
            warnings.append(f"{t}: insufficient points after applying cutoff (window too short or no intraday rows).")
            debug_entry["failure_reasons"].append("insufficient_points_after_cutoff")
            debug[t] = debug_entry
            continue

        # fill debug info
        first_ts = ser_sorted.index[0]
        last_ts = ser_sorted.index[-1]
        first_price = float(ser_sorted.iloc[0])
        last_price = float(ser_sorted.iloc[-1])
        debug_entry.update({
            "first_time_utc": first_ts.isoformat(),
            "first_price": round(first_price, 8),
            "first_session": is_regular_market(first_ts),
            "last_time_utc": last_ts.isoformat(),
            "last_price": round(last_price, 8),
            "last_session": is_regular_market(last_ts)
        })

        try:
            pct = (last_price / first_price - 1.0) * 100.0 if first_price != 0 else None
        except Exception:
            pct = None
        if pct is None:
            results.append((t, np.nan))
            warnings.append(f"{t}: could not compute percent (invalid base).")
            debug_entry["failure_reasons"].append("percent_compute_failed")
            debug[t] = debug_entry
            continue

        series_dict[t] = percent_change_series(ser_sorted)
        results.append((t, round(float(pct), 6)))
        if used_fallback:
            warnings.append(f"{t}: used fallback '{used_fallback}'")
        debug_entry["used_fallback"] = used_fallback

        # ensure raw_rows_sample JSON-serializable
        if debug_entry.get("raw_rows_sample") and isinstance(debug_entry["raw_rows_sample"], dict):
            try:
                debug_entry["raw_rows_sample"] = json.dumps(debug_entry["raw_rows_sample"], default=str)
            except Exception:
                debug_entry["raw_rows_sample"] = str(debug_entry["raw_rows_sample"])
        debug[t] = debug_entry

    df = pd.DataFrame(results, columns=["Stock", "Change %"]).sort_values("Change %", ascending=False, na_position="last").reset_index(drop=True)
    return df, warnings, series_dict, debug

# ----------------------------
# Sidebar (controls affecting Tab 3 & single ticker)
# ----------------------------
st.sidebar.header("Data options (affects Tab 3 & single-ticker)")
sidebar_include_prepost = st.sidebar.checkbox("Include pre/post market (Tab 3 & single)", value=True)
sidebar_strict_cutoff_ny = st.sidebar.checkbox("Strict cutoff computed in NY (Tab 3 & single)", value=True)
st.sidebar.markdown("Tab 1 follows the simple behavior (intraday-first, explicit cutoff).")

st.sidebar.markdown("---")
st.sidebar.subheader("Single ticker checker")
single_ticker_input = st.sidebar.text_input("Ticker (e.g. LUMN)", value="", max_chars=10)
single_range = st.sidebar.selectbox("Range (single ticker)", ["30 Minutes","1 Hour","2 Hours","4 Hours","12 Hours"], index=0)
single_check_btn = st.sidebar.button("Check single ticker")

# ----------------------------
# Tab 1 UI: uses get_stock_movements_cached / fetch_ticker_window_simple
# ----------------------------
def render_tab1():
    st.title("📊 Stock Movement Tracker — Simple Tab 1")
    st.write(
        "Tab 1: intraday-preferred fetch, explicit cutoff (UTC), falls back to daily if intraday missing. "
        "Colored bar chart + single interactive line graph (one point per ticker)."
    )

    col1, col2 = st.columns([3,1])
    with col1:
        time_window = st.selectbox("Select Time Window", list(TIME_WINDOWS.keys()), index=list(TIME_WINDOWS.keys()).index("30 Minutes"))
        tickers_text = st.text_area(
            "Optional: Edit tickers (comma separated) — leave blank to use default list:",
            value=", ".join(STOCKS),
            height=120
        )
        tickers_input = [s.strip().upper() for s in tickers_text.split(",") if s.strip()]
    with col2:
        st.write("")  # spacer
        st.write("Controls")
        refresh_btn = st.button("Show Results (Tab 1)")
        st.write("")  # spacer
        st.write("Advanced:")
        st.checkbox("Show warnings/errors", value=True, key="show_warn_tab1")

    if refresh_btn:
        hours = TIME_WINDOWS[time_window]
        tickers = tickers_input if tickers_input else STOCKS

        if len(tickers) > 120:
            st.error("Too many tickers (limit 120). Trim the list and try again.")
            return

        with st.spinner("Fetching data for Tab 1..."):
            df, warnings = get_stock_movements_cached(tuple(tickers), hours)

        if df.empty:
            st.warning("No valid stock data available for the selected window. Try a longer window or run during market hours.")
        else:
            # keep original gainers / losers tables unchanged
            st.subheader("📈 Top Gainers")
            st.dataframe(df.head(10))

            st.subheader("📉 Top Losers")
            st.dataframe(df.tail(10).sort_values("Change %"))

            # ----------------------------
            # Colored bar chart (green/red) with improved scales/gridlines
            # ----------------------------
            labels = df["Stock"].tolist()
            values = df["Change %"].tolist()
            colors = ["green" if v >= 0 else "red" for v in values]

            fig_width = max(10, len(labels) * 0.45)
            fig, ax = plt.subplots(figsize=(fig_width, 6))
            bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.3)
            ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

            if values:
                max_val = max(values + [0])
                min_val = min(values + [0])
                abs_max = max(abs(min_val), abs(max_val))
            else:
                abs_max = 1.0

            ylim = abs_max * 1.15 if abs_max > 0 else 1.0

            approx_major_count = 8
            span = (ylim * 2) if ylim > 0 else 2.0
            raw_step = span / approx_major_count if approx_major_count else 1.0

            def _nice_step(x):
                if x <= 0.5:
                    return 0.5
                mag = 10 ** (int(np.floor(np.log10(x)))) if x > 0 else 1.0
                norm = x / mag
                if norm <= 1.5:
                    nice_norm = 1.0
                elif norm <= 3.5:
                    nice_norm = 2.0
                elif norm <= 7.5:
                    nice_norm = 5.0
                else:
                    nice_norm = 10.0
                return float(nice_norm * mag)

            try:
                step = _nice_step(raw_step)
            except Exception:
                step = max(0.5, round(raw_step, 2))

            ax.yaxis.set_major_locator(MultipleLocator(step))
            ax.yaxis.set_minor_locator(MultipleLocator(step / 2.0))
            ax.grid(axis="y", which="major", linestyle="-", linewidth=0.8, alpha=0.7)
            ax.grid(axis="y", which="minor", linestyle=":", linewidth=0.5, alpha=0.5)
            ax.yaxis.set_major_formatter(lambda x, pos: f"{x:.2f}%")
            plt.xticks(rotation=45, ha="right")
            ax.set_xlabel("Ticker")
            ax.set_ylabel("Change %")
            ax.set_title(f"Stock % Change — last {time_window}")
            plt.tight_layout()
            st.subheader("📊 Full Stock Movement Chart")
            st.pyplot(fig)

            # ----------------------------
            # Single interactive line graph (one point per ticker)
            # ----------------------------
            # This replaces the previous Matplotlib "trend curve"
            # X axis: tickers (in the same order as labels)
            # Y axis: percent change values
            st.subheader("📈 Percent-change Series (interactive)")
            line_fig = go.Figure()
            # Add the connected line + markers
            line_fig.add_trace(go.Scatter(
                x=labels,
                y=values,
                mode="lines+markers",
                marker=dict(size=8),
                line=dict(width=2),
                hovertemplate="%{x}: %{y:.2f}%<extra></extra>",
                name="Percent change"
            ))
            # zero line
            line_fig.add_shape(type="line", x0=-0.5, x1=len(labels)-0.5, y0=0, y1=0,
                               line=dict(color="black", width=1, dash="dash"))
            # layout
            line_fig.update_layout(
                xaxis=dict(title="Ticker", tickangle=45),
                yaxis=dict(title="Change %", tickformat=".2f"),
                height=420,
                margin=dict(l=40, r=20, t=40, b=120)
            )
            st.plotly_chart(line_fig, use_container_width=True)

        if st.session_state.get("show_warn_tab1", True) and warnings:
            st.subheader("Warnings / Errors")
            for w in warnings:
                st.write("•", w)

        st.success("Done")

# ----------------------------
# Tab 2: Sector Percent Trends (kept behavior)
# ----------------------------
def render_tab2_sector():
    st.title("📈 Sector Percent Trends")
    sectors = sorted(set(SECTOR_MAPPING.values()))
    selected_sector = st.selectbox("Choose sector", sectors, key="sector_select")
    sector_tickers = [t for t,s in SECTOR_MAPPING.items() if s==selected_sector]
    sector_range_label = st.selectbox("Range", list(TIME_WINDOWS.keys()), index=list(TIME_WINDOWS.keys()).index("30 Minutes"), key="sector_range")
    show_btn = st.button("Show Sector Percent Chart", key="sector_show")
    if show_btn and sector_tickers:
        hours = TIME_WINDOWS[sector_range_label]
        period, interval = map_hours_to_period_interval(hours)
        now_ny = pd.Timestamp.now(tz="America/New_York")
        cutoff_ny = now_ny - pd.Timedelta(hours=hours)
        cutoff_utc = cutoff_ny.tz_convert("UTC")
        cutoff_iso = cutoff_utc.isoformat()
        st.info(f"Fetching {len(sector_tickers)} tickers for {sector_range_label} (period={period}, interval={interval}), cutoff {cutoff_iso} (UTC).")
        pct_series = {}
        warnings = []
        for t in sector_tickers:
            ser, _ = fetch_time_series_for_range(t, period, interval, cutoff=cutoff_utc, prepost=False)
            time.sleep(REQUEST_DELAY_SECONDS)
            p = percent_change_series(ser)
            if p is not None:
                pct_series[t] = p
            else:
                warnings.append(f"{t} skipped or insufficient data")

        fig = go.Figure()
        all_vals = []
        valid_series = {}
        for t,s in pct_series.items():
            if s is None or len(s) == 0:
                continue
            s = s.dropna().sort_index()
            try:
                s.index = s.index.tz_convert("America/New_York")
            except Exception:
                pass
            all_vals.append(s.values)
            valid_series[t] = s
            fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=t, hovertemplate="%{y:.2f}%<extra>%{fullData.name}</extra>"))

        if all_vals:
            combined_vals = np.concatenate(all_vals)
            pad = max(5.0, (combined_vals.max()-combined_vals.min())*0.12)
            fig.update_yaxes(range=[combined_vals.min()-pad, combined_vals.max()+pad])
        else:
            fig.update_yaxes(range=[-5,5])

        if valid_series:
            combined_index = next(iter(valid_series.values())).index
            total_seconds = (combined_index[-1] - combined_index[0]).total_seconds()
            total_hours = total_seconds / 3600 if total_seconds>0 else 1
            dtick, tickformat = get_dtick_and_format(total_hours)
            fig.update_xaxes(title="Time", dtick=dtick, tickformat=tickformat)
            fig.add_shape(type="line", x0=combined_index[0], x1=combined_index[-1], y0=0, y1=0, line=dict(color="gray", width=1, dash="dash"))

        fig.update_layout(title=f"{selected_sector} — Percent Change ({sector_range_label})", yaxis_title="Change %", hovermode="x unified", height=600, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
        st.plotly_chart(fig, use_container_width=True)
        if warnings:
            st.subheader("Warnings")
            for w in warnings:
                st.write("•", w)

# ----------------------------
# Tab 3: robust pre/post + reconstruction (kept behavior)
# ----------------------------
def render_tab3_using_robust():
    st.title("📊 Stock Movement Tracker (Pre/Post & robust fetch) — Tab 3")
    st.write("Tab 3 uses robust fetch/reconstruction and respects sidebar pre/post and strict cutoff settings.")
    col_left, col_right = st.columns([3,1])
    with col_left:
        preset_label = st.selectbox("Select Timeframe", list(TIME_WINDOWS.keys()), index=list(TIME_WINDOWS.keys()).index("30 Minutes"), key="t3_preset")
        hours = TIME_WINDOWS[preset_label]
        period, interval = map_hours_to_period_interval(hours)
        tickers_text = st.text_area("Tickers (comma separated) — leave blank to use defaults:", value=", ".join(STOCKS), height=120, key="t3_tickers")
        tickers = [t.strip().upper() for t in tickers_text.split(",") if t.strip()] or STOCKS
        LIST_HEIGHT = st.slider("Gainers/Losers box height (px)", 150, 800, 300, 50, key="t3_list_height")
    with col_right:
        view_mode = st.radio("View mode", ["Percent change (normalized)", "Raw price series"], key="t3_view")
        fetch_btn = st.button("Fetch & Show (Tab 3 robust)", key="t3_fetch")
        verify_btn = st.button("Verify calculations (show debug) (Tab 3)", key="t3_verify")

    if fetch_btn or verify_btn:
        now_ny = pd.Timestamp.now(tz="America/New_York")
        cutoff_ny = now_ny - pd.Timedelta(hours=hours)
        cutoff_utc = cutoff_ny.tz_convert("UTC")
        cutoff_iso = cutoff_utc.isoformat()
        st.info(f"Using period={period}, interval={interval}, prepost={sidebar_include_prepost}, cutoff={cutoff_iso} (UTC).")
        df, warnings, series_dict, debug = fetch_percent_changes_for_tickers(tickers, period, interval, cutoff_iso, prepost=sidebar_include_prepost, strict_cutoff_ny=sidebar_strict_cutoff_ny, allow_no_cutoff_fallback=True)

        if verify_btn:
            dbg_rows = []
            for t in tickers:
                d = debug.get(t, {})
                dbg_rows.append({
                    "Stock": t,
                    "Used fallback": d.get("used_fallback"),
                    "Failure reasons": "; ".join(d.get("failure_reasons", [])) or None,
                    "Applied cutoff (UTC)": d.get("applied_cutoff_utc"),
                    "First time (UTC)": d.get("first_time_utc"),
                    "First price": d.get("first_price"),
                    "First session": d.get("first_session"),
                    "Last time (UTC)": d.get("last_time_utc"),
                    "Last price": d.get("last_price"),
                    "Last session": d.get("last_session"),
                    "Raw sample (json)": d.get("raw_rows_sample")
                })
            st.subheader("🔍 Verification & Debug — per-ticker")
            st.dataframe(pd.DataFrame(dbg_rows), height=650)

        if df.empty and not series_dict:
            st.warning("No series data retrieved for that timeframe. Try a longer timeframe or fewer tickers.")
            return

        if warnings:
            st.subheader("Warnings")
            for w in warnings:
                st.write("•", w)

        df_display = df.copy()
        df_display["Change % display"] = df_display["Change %"].apply(lambda x: f"{x:.2f}%" if pd.notna(x) else "—")
        st.subheader(f"🏆 Gainers & 📉 Losers — {preset_label} {'(Pre/Post)' if sidebar_include_prepost else ''}")
        g_col, l_col = st.columns(2)
        g_col.dataframe(df_display.sort_values("Change %", ascending=False).reset_index(drop=True)[["Stock","Change % display"]], height=LIST_HEIGHT)
        l_col.dataframe(df_display.sort_values("Change %", ascending=True).reset_index(drop=True)[["Stock","Change % display"]], height=LIST_HEIGHT)

        # Interactive plot same as before
        if series_dict:
            st.subheader("📈 Interactive Chart")
            fig = go.Figure()
            all_vals = []
            valid_series = {}
            for t, s in series_dict.items():
                if s is None or s.empty:
                    continue
                s = s.dropna().sort_index()
                try:
                    s_disp = s.copy()
                    s_disp.index = s_disp.index.tz_convert("America/New_York")
                except Exception:
                    s_disp = s
                all_vals.append(s.values)
                valid_series[t] = s_disp
                fig.add_trace(go.Scatter(x=s_disp.index, y=s_disp.values, mode="lines", name=t, hovertemplate="%{y:.2f}%<extra>%{fullData.name}</extra>"))

            if all_vals:
                combined_vals = np.concatenate(all_vals)
                pad = max(5.0, (combined_vals.max()-combined_vals.min())*0.12)
                fig.update_yaxes(range=[combined_vals.min()-pad, combined_vals.max()+pad], tickformat=".2f", ticks="outside")
            else:
                fig.update_yaxes(range=[-5,5])

            if valid_series:
                combined_index = next(iter(valid_series.values())).index
                total_seconds = (combined_index[-1] - combined_index[0]).total_seconds()
                total_hours = total_seconds / 3600 if total_seconds>0 else 1
                dtick, tickformat = get_dtick_and_format(total_hours)
                fig.update_xaxes(title="Time", dtick=dtick, tickformat=tickformat)
                fig.add_shape(type="line", x0=combined_index[0], x1=combined_index[-1], y0=0, y1=0, line=dict(color="gray", width=1, dash="dash"))

            # add session shading when prepost is enabled
            if sidebar_include_prepost and valid_series:
                min_date = combined_index[0].normalize()
                max_date = combined_index[-1].normalize()
                current_date = min_date
                while current_date <= max_date:
                    pre_start = current_date + pd.Timedelta(hours=4)
                    pre_end = current_date + pd.Timedelta(hours=9, minutes=30)
                    reg_start = pre_end
                    reg_end = current_date + pd.Timedelta(hours=16)
                    post_start= reg_end
                    post_end = current_date + pd.Timedelta(hours=20)
                    fig.add_vrect(x0=pre_start, x1=pre_end, fillcolor="yellow", opacity=0.12, line_width=0)
                    fig.add_vrect(x0=reg_start, x1=reg_end, fillcolor="lightblue", opacity=0.08, line_width=0)
                    fig.add_vrect(x0=post_start, x1=post_end, fillcolor="lightgreen", opacity=0.12, line_width=0)
                    current_date += pd.Timedelta(days=1)

            fig.update_layout(title=f"Percent Change — {preset_label} {'(Pre/Post)' if sidebar_include_prepost else ''}", hovermode="x unified", height=600, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No series available to plot (all tickers had no usable data).")

# ----------------------------
# Build tabs
# ----------------------------
tab1, tab2, tab3 = st.tabs(["Stock Movements", "Sector Percent Trends", "Stock Movements (Pre/Post)"])

with tab1:
    render_tab1()

with tab2:
    render_tab2_sector()

with tab3:
    render_tab3_using_robust()

# ----------------------------
# Single-ticker sidebar checker (uses robust logic)
# ----------------------------
if single_check_btn and single_ticker_input.strip():
    ticker = single_ticker_input.strip().upper()
    range_label = single_range
    hours = TIME_WINDOWS.get(range_label, 0.5)
    period, interval = map_hours_to_period_interval(hours)
    now_ny = pd.Timestamp.now(tz="America/New_York")
    cutoff_ny = now_ny - pd.Timedelta(hours=hours)
    cutoff_utc = cutoff_ny.tz_convert("UTC")
    cutoff_iso = cutoff_utc.isoformat()
    st.sidebar.info(f"Checking {ticker} — {range_label} — prepost={sidebar_include_prepost} — cutoff {cutoff_iso} (UTC)")

    # Use robust flow so single-ticker behaves like Tab 3 checks
    df, warnings, series_dict, debug = fetch_percent_changes_for_tickers(
        [ticker], period, interval, cutoff_iso, prepost=sidebar_include_prepost, strict_cutoff_ny=sidebar_strict_cutoff_ny, allow_no_cutoff_fallback=True
    )

    # Present results in sidebar (compact)
    st.sidebar.markdown(f"**{ticker} — {range_label}**")
    if not df.empty and pd.notna(df.loc[0, "Change %"]):
        pct = df.loc[0, "Change %"]
        st.sidebar.markdown(f"Percent change: **{pct:.2f}%**")
    else:
        st.sidebar.markdown("Percent change: **— (no usable series)**")

    dbg = debug.get(ticker, {})
    st.sidebar.markdown("**Debug (short)**")
    st.sidebar.markdown(f"- Used fallback: {dbg.get('used_fallback')}")
    st.sidebar.markdown(f"- First time (UTC): {dbg.get('first_time_utc')}")
    st.sidebar.markdown(f"- First price: {dbg.get('first_price')}")
    st.sidebar.markdown(f"- Last time (UTC): {dbg.get('last_time_utc')}")
    st.sidebar.markdown(f"- Last price: {dbg.get('last_price')}")
    if dbg.get("raw_rows_sample"):
        st.sidebar.markdown("**Raw sample (head/tail)**")
        st.sidebar.code(dbg.get("raw_rows_sample"))

    # show small plot in main area for clarity
    st.subheader(f"Single-ticker: {ticker} — {range_label} (sidebar check)")
    if series_dict and ticker in series_dict and series_dict[ticker] is not None:
        s = series_dict[ticker].dropna().sort_index()
        try:
            s_disp = s.copy()
            s_disp.index = s_disp.index.tz_convert("America/New_York")
        except Exception:
            s_disp = s
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s_disp.index, y=s_disp.values, mode="lines+markers", name=ticker, hovertemplate="%{y:.2f}%<extra>%{fullData.name}</extra>"))
        fig.update_layout(title=f"{ticker} — Percent Change Series", height=350, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No series available to plot for that ticker (sidebar check).")
