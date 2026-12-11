"""
Weekly Auto Screener (technical on weekly TF + fundamentals via Screener.in)

Flow:
1. Fundamentals universe  -> your saved Screener.in screen (logged-in session cookie)
2. Weekly technicals       -> yfinance daily data, resampled to W-FRI candles
3. Passing stocks          -> Telegram message + CSV

Run on Saturday (after Friday close) so the weekly candle is complete.
"""
import os
import re
import sys
import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf

# ---------------- CONFIG ----------------
SCREENER_URL = os.getenv("SCREENER_URL", "")          # your saved screen URL
SCREENER_SESSION = os.getenv("SCREENER_SESSION", "")  # 'sessionid' cookie value
TG_TOKEN = os.getenv("TG_TOKEN", "")
TG_CHAT = os.getenv("TG_CHAT", "")
FALLBACK_CSV = "universe.csv"                         # one column: symbol (used if Screener fetch fails)

MIN_WEEKS = 60
TURNOVER_MIN = 500_000_000      # 50 Cr in rupees
VOL_SMA_INCLUDES_CURRENT = True  # Chartink/TradingView style; set False to use previous 10 weeks
BATCH = 40


# ---------------- INDICATORS ----------------
def rma(s, n):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0)
    dn = -d.clip(upper=0)
    rs = rma(up, n) / rma(dn, n).replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def adx(high, low, close, n=14):
    up = high.diff()
    dn = -low.diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = rma(tr, n)
    pdi = 100 * rma(pd.Series(plus_dm, index=high.index), n) / atr
    mdi = 100 * rma(pd.Series(minus_dm, index=high.index), n) / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return rma(dx, n)


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


# ---------------- WEEKLY RULES ----------------
def to_weekly(df):
    w = df.resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()
    return w


def check_weekly(w):
    """Returns (passed: bool, details: dict). w = weekly OHLCV DataFrame, last row = latest completed week."""
    if len(w) < MIN_WEEKS:
        return False, {}

    c, o, h, l, v = w["Close"], w["Open"], w["High"], w["Low"], w["Volume"]
    r = rsi(c)
    a = adx(h, l, c)
    e30 = ema(c, 30)
    vsma = v.rolling(10).mean() if VOL_SMA_INCLUDES_CURRENT else v.shift(1).rolling(10).mean()

    i = -1
    rules = {
        "green_candle": c.iloc[i] > o.iloc[i],
        "vol_expansion": 1.5 * vsma.iloc[i] < v.iloc[i] < 5 * vsma.iloc[i],
        "turnover": c.iloc[i] * v.iloc[i] > TURNOVER_MIN,
        "rsi_zone": 60 < r.iloc[i] < 70,
        "rsi_rising": r.iloc[i] > r.iloc[i - 1] > r.iloc[i - 2],
        "adx_zone": 25 < a.iloc[i] < 35,
        "adx_rising": a.iloc[i] > a.iloc[i - 1],
        "above_30ema": c.iloc[i] > e30.iloc[i],
        "ema30_rising": e30.iloc[i] > e30.iloc[i - 2] > e30.iloc[i - 4],
        "near_52w_high": c.iloc[i] > 0.95 * h.iloc[-52:].max(),
        "range10": (h.iloc[-10:].max() / l.iloc[-10:].min()) < 1.30,
    }
    ok = all(bool(x) for x in rules.values())
    details = {
        "close": round(float(c.iloc[i]), 2),
        "rsi": round(float(r.iloc[i]), 1),
        "adx": round(float(a.iloc[i]), 1),
        "vol_x": round(float(v.iloc[i] / vsma.iloc[i]), 2),
        "turnover_cr": round(float(c.iloc[i] * v.iloc[i] / 1e7), 1),
        "fails": [k for k, x in rules.items() if not x],
    }
    return ok, details


# ---------------- UNIVERSE (FUNDAMENTALS) ----------------
def screener_symbols(url, session_id, max_pages=40):
    s = requests.Session()
    s.cookies.set("sessionid", session_id, domain="www.screener.in")
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    out, seen = [], set()
    for p in range(1, max_pages + 1):
        resp = s.get(url, params={"page": p}, timeout=30)
        if resp.status_code != 200:
            break
        syms = re.findall(r'href="/company/([A-Za-z0-9&\-]+)/', resp.text)
        new = [x for x in dict.fromkeys(syms) if x not in seen]
        if not new:
            break
        seen.update(new)
        out += new
        time.sleep(1.5)
    return out


def load_universe():
    if SCREENER_URL and SCREENER_SESSION:
        try:
            syms = screener_symbols(SCREENER_URL, SCREENER_SESSION)
            if syms:
                print(f"Screener.in universe: {len(syms)} stocks")
                return syms
        except Exception as e:
            print("Screener fetch failed:", e)
    if os.path.exists(FALLBACK_CSV):
        syms = pd.read_csv(FALLBACK_CSV).iloc[:, 0].dropna().astype(str).str.strip().tolist()
        print(f"Fallback CSV universe: {len(syms)} stocks")
        return syms
    sys.exit("No universe: set SCREENER_URL + SCREENER_SESSION or add universe.csv")


# ---------------- DATA + RUN ----------------
def fetch_daily(batch):
    tickers = [f"{s}.NS" for s in batch]
    data = yf.download(tickers, period="3y", interval="1d", group_by="ticker",
                       auto_adjust=True, threads=True, progress=False)
    res = {}
    for s, t in zip(batch, tickers):
        try:
            df = data[t].dropna(how="all") if len(tickers) > 1 else data.dropna(how="all")
            if len(df):
                res[s] = df
        except Exception:
            pass
    return res


def run():
    universe = load_universe()
    hits = []
    for k in range(0, len(universe), BATCH):
        batch = universe[k:k + BATCH]
        for sym, df in fetch_daily(batch).items():
            try:
                ok, d = check_weekly(to_weekly(df))
                if ok:
                    hits.append({"symbol": sym, **d})
            except Exception as e:
                print(sym, "error:", e)
    out = pd.DataFrame(hits)
    if len(out):
        out = out.drop(columns=["fails"]).sort_values("vol_x", ascending=False)
        out.to_csv("hits.csv", index=False)
    return out


def telegram(text):
    if not (TG_TOKEN and TG_CHAT):
        print(text)
        return
    for i in range(0, len(text), 3800):
        requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                      data={"chat_id": TG_CHAT, "text": text[i:i + 3800]}, timeout=30)


if __name__ == "__main__":
    df = run()
    if df.empty:
        telegram("Weekly screener: koi stock saare filters pass nahi kar paya.")
    else:
        lines = [f"Weekly screener hits: {len(df)}"]
        for _, r in df.iterrows():
            lines.append(f"{r.symbol} | C {r.close} | RSI {r.rsi} | ADX {r.adx} | Vol {r.vol_x}x | TO {r.turnover_cr}Cr")
        telegram("\n".join(lines))
