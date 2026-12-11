from __future__ import annotations

import io
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yfinance as yf


NSE_EQUITY_CSV_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"


def load_nse_symbols(custom_file: Path = Path("symbols.csv")) -> list[str]:
    if custom_file.exists():
        df = pd.read_csv(custom_file)
        col = "symbol" if "symbol" in df.columns else df.columns[0]
        raw = df[col].dropna().astype(str).str.strip()
        return [s if s.endswith(".NS") else f"{s}.NS" for s in raw if s]

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,*/*;q=0.8",
    }
    resp = requests.get(NSE_EQUITY_CSV_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = [c.strip() for c in df.columns]
    if "SERIES" in df.columns:
        df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
    symbols = df["SYMBOL"].dropna().astype(str).str.strip().unique().tolist()
    return [f"{s}.NS" for s in symbols if s]


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    plus_di = (
        100.0
        * pd.Series(plus_dm, index=df.index)
        .ewm(alpha=1 / period, adjust=False, min_periods=period)
        .mean()
        / atr.replace(0, np.nan)
    )
    minus_di = (
        100.0
        * pd.Series(minus_dm, index=df.index)
        .ewm(alpha=1 / period, adjust=False, min_periods=period)
        .mean()
        / atr.replace(0, np.nan)
    )
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def to_weekly(daily_df: pd.DataFrame) -> pd.DataFrame:
    df = daily_df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
    if df.empty:
        return df
    df.index = pd.to_datetime(df.index).tz_localize(None)
    weekly = (
        df.resample("W-FRI")
        .agg(
            {
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum",
            }
        )
        .dropna(how="any")
    )
    return weekly[weekly["Volume"] > 0]


def evaluate_symbol(symbol: str, daily_df: pd.DataFrame) -> dict | None:
    w = to_weekly(daily_df)
    if len(w) < 60:
        return None

    vol_sma10 = w["Volume"].rolling(10).mean()
    turnover = w["Close"] * w["Volume"]
    rsi14 = compute_rsi(w["Close"], 14)
    adx14 = compute_adx(w, 14)
    ema30 = w["Close"].ewm(span=30, adjust=False).mean()
    high_52w = w["High"].rolling(52).max()
    high_10w = w["High"].rolling(10).max()
    low_10w = w["Low"].rolling(10).min()

    if (
        any(
            pd.isna(x)
            for x in [
                vol_sma10.iloc[-1],
                rsi14.iloc[-1],
                rsi14.iloc[-2],
                rsi14.iloc[-3],
                adx14.iloc[-1],
                adx14.iloc[-2],
                ema30.iloc[-1],
                ema30.iloc[-3],
                ema30.iloc[-5],
                high_52w.iloc[-1],
                high_10w.iloc[-1],
                low_10w.iloc[-1],
            ]
        )
        or low_10w.iloc[-1] <= 0
    ):
        return None

    checks = {
        "c01_green_candle": bool(w["Close"].iloc[-1] > w["Open"].iloc[-1]),
        "c02_vol_gt_1_5x_sma10": bool(w["Volume"].iloc[-1] > 1.5 * vol_sma10.iloc[-1]),
        "c03_vol_lt_5x_sma10": bool(w["Volume"].iloc[-1] < 5.0 * vol_sma10.iloc[-1]),
        "c04_turnover_gt_50cr": bool(turnover.iloc[-1] > 500_000_000),
        "c05_rsi_gt_60": bool(rsi14.iloc[-1] > 60.0),
        "c06_rsi_lt_70": bool(rsi14.iloc[-1] < 70.0),
        "c07_rsi_gt_1w": bool(rsi14.iloc[-1] > rsi14.iloc[-2]),
        "c08_rsi_1w_gt_2w": bool(rsi14.iloc[-2] > rsi14.iloc[-3]),
        "c09_adx_gt_25": bool(adx14.iloc[-1] > 25.0),
        "c10_adx_lt_35": bool(adx14.iloc[-1] < 35.0),
        "c11_adx_gt_1w": bool(adx14.iloc[-1] > adx14.iloc[-2]),
        "c12_close_gt_ema30": bool(w["Close"].iloc[-1] > ema30.iloc[-1]),
        "c13_ema30_gt_2w": bool(ema30.iloc[-1] > ema30.iloc[-3]),
        "c14_ema30_2w_gt_4w": bool(ema30.iloc[-3] > ema30.iloc[-5]),
        "c15_near_52w_high": bool(w["Close"].iloc[-1] > 0.95 * high_52w.iloc[-1]),
        "c16_range_10w_lt_1_30": bool((high_10w.iloc[-1] / low_10w.iloc[-1]) < 1.30),
    }

    clean_ticker = symbol.removesuffix(".NS")
    score = sum(checks.values())
    total = len(checks)

    return {
        "nse_symbol": clean_ticker,
        "google_finance_ticker": f"NSE:{clean_ticker}",
        "week_ending": w.index[-1].strftime("%Y-%m-%d"),
        "all_passed": score == total,
        "score": score,
        "score_label": f"{score}/{total}",
        "weekly_close": round(float(w["Close"].iloc[-1]), 2),
        "weekly_turnover_cr": round(float(turnover.iloc[-1]) / 1e7, 2),
        "vol_ratio_10w": round(float(w["Volume"].iloc[-1] / vol_sma10.iloc[-1]), 2),
        "weekly_rsi14": round(float(rsi14.iloc[-1]), 2),
        "weekly_adx14": round(float(adx14.iloc[-1]), 2),
        "pct_from_52w_high": round(
            float((w["Close"].iloc[-1] / high_52w.iloc[-1] - 1) * 100), 2
        ),
        "range_10w_ratio": round(float(high_10w.iloc[-1] / low_10w.iloc[-1]), 2),
        **checks,
    }


def chunked(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    symbols = load_nse_symbols()
    print(f"Loaded {len(symbols)} NSE symbols.")

    results: list[dict] = []
    for batch in chunked(symbols, 150):
        data = yf.download(
            tickers=batch,
            period="2y",
            interval="1d",
            group_by="ticker",
            threads=True,
            progress=False,
            auto_adjust=False,
        )
        if data.empty:
            continue

        for sym in batch:
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    if sym not in data.columns.get_level_values(0):
                        continue
                    sub_df = data[sym]
                else:
                    sub_df = data

                row = evaluate_symbol(sym, sub_df)
                if row is not None:
                    results.append(row)
            except Exception as exc:
                print(f"Skipping {sym}: {exc}")

    if not results:
        print("No symbols evaluated.")
        return

    all_df = pd.DataFrame(results).sort_values(
        by=["all_passed", "score", "weekly_turnover_cr"],
        ascending=[False, False, False],
    )
    matches_df = all_df[all_df["all_passed"]].copy()

    all_df.to_csv(out_dir / "all_evaluated.csv", index=False)
    matches_df.to_csv(out_dir / "latest_matches.csv", index=False)
    print(f"Evaluated: {len(all_df)} | Full Matches (16/16): {len(matches_df)}")


if __name__ == "__main__":
    main()
