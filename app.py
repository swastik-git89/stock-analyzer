import json
import urllib.request

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stock Analyzer", layout="wide")


@st.cache_data(ttl=900, show_spinner=False)
def get_prices(symbol):
    # Errors are not cached, so a failed download is retried next time
    data = yf.Ticker(symbol).history(period="5y")
    close = data["Close"].dropna() if "Close" in data else pd.Series(dtype=float)
    if close.empty:
        raise ValueError("No price data")
    return close


@st.cache_data(ttl=21600, show_spinner=False)
def get_info(symbol):
    ticker = yf.Ticker(symbol)
    try:
        info = dict(ticker.info or {})
    except Exception:
        info = {}
    if info.get("returnOnEquity") is not None and info.get("trailingPE") is not None:
        return info

    # Backup: work out the figures from the yearly financial statements
    income, balance = ticker.income_stmt, ticker.balance_sheet

    def value(table, row, col=0):
        try:
            v = table.loc[row].iloc[col]
            return None if pd.isna(v) else float(v)
        except (KeyError, IndexError):
            return None

    def fill(key, v):
        if info.get(key) is None and v is not None:
            info[key] = v

    for key, row in (("revenueGrowth", "Total Revenue"), ("earningsGrowth", "Net Income")):
        new, old = value(income, row), value(income, row, 1)
        if new is not None and old and old > 0:
            fill(key, new / old - 1)
    profit = value(income, "Net Income")
    equity = value(balance, "Stockholders Equity")
    debt = value(balance, "Total Debt")
    if equity and equity > 0:
        if profit is not None:
            fill("returnOnEquity", profit / equity)
        if debt is not None:
            fill("debtToEquity", debt / equity * 100)
    eps = value(income, "Diluted EPS")
    if eps and eps > 0:
        pe = get_prices(symbol).iloc[-1] / eps
        if pe < 200:  # very high values usually mean the accounts are in US dollars
            fill("trailingPE", pe)
    if "Net Interest Income" in income.index and "Gross Profit" not in income.index:
        fill("sector", "Financial Services")
    if not info:
        raise ValueError("No company data")
    return info


def rsi(close, days=14):
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / days, min_periods=days).mean()
    loss = -change.clip(upper=0).ewm(alpha=1 / days, min_periods=days).mean()
    return 100 - 100 / (1 + gain / loss)


def analyse(symbol):
    close = get_prices(symbol)
    try:
        info = get_info(symbol)
    except Exception:
        info = {}

    price = close.iloc[-1]
    checks = []  # (name, passed or None, explanation)

    def add(name, value, test, text):
        if value is None:
            checks.append((name, None, "Data not available"))
        else:
            checks.append((name, bool(test(value)), text.format(value)))

    avg200 = close.rolling(200).mean().iloc[-1]
    gap = None if pd.isna(avg200) else (price / avg200 - 1) * 100
    add("Price trend", gap, lambda v: v > 0, "{:+.1f}% from the 200 day average")
    add("Sales growth", info.get("revenueGrowth"), lambda v: v > 0.10, "{:.1%} (pass: above 10%)")
    add("Profit growth", info.get("earningsGrowth"), lambda v: v > 0.10, "{:.1%} (pass: above 10%)")
    add("Return on equity", info.get("returnOnEquity"), lambda v: v > 0.15, "{:.1%} (pass: above 15%)")
    if info.get("sector") == "Financial Services":
        checks.append(("Debt", None, "Not judged for banks and finance companies"))
    else:
        add("Debt", info.get("debtToEquity"), lambda v: v < 100, "{:.0f}% of equity (pass: below 100%)")
    add("Valuation", info.get("trailingPE"), lambda v: 0 < v < 30, "P/E {:.1f} (pass: below 30)")

    year = close.tail(252)
    return {
        "symbol": symbol,
        "name": info.get("longName", symbol),
        "close": close,
        "price": price,
        "date": close.index[-1].strftime("%d %b %Y"),
        "rsi": rsi(close).iloc[-1],
        "drop": (price / year.max() - 1) * 100,
        "checks": checks,
        "passed": sum(c[1] is True for c in checks),
        "known": sum(c[1] is not None for c in checks),
    }


@st.cache_data(ttl=1800, show_spinner=False)
def get_news(symbol):
    items = []
    for n in (yf.Ticker(symbol).news or [])[:8]:
        c = n.get("content") or n
        url = (c.get("canonicalUrl") or {}).get("url") or c.get("link")
        if c.get("title") and url:
            items.append((c["title"], url, str(c.get("pubDate", ""))[:10]))
    return items


def nse(s):
    s = s.strip().upper()
    return s if "." in s or s.startswith("^") else s + ".NS"


def one_year(close):
    year = close.tail(252)
    return (year.iloc[-1] / year.iloc[0] - 1) * 100


def verdict(r):
    if r["known"] < 3:
        return "Not enough data"
    share = r["passed"] / r["known"]
    return "Strong" if share >= 0.7 else "Mixed" if share >= 0.4 else "Weak"


@st.fragment(run_every=60)
def live_price(symbol):
    try:
        day = yf.Ticker(symbol).history(period="1d", interval="1m")["Close"].dropna()
        st.metric("Latest price (may be delayed)", f"₹{day.iloc[-1]:,.2f}")
        st.caption(f"Last trade shown: {day.index[-1]:%d %b, %H:%M} IST. Checks every 60 seconds.")
        st.line_chart(day)
    except Exception:
        st.info("Live price is not available right now.")


@st.cache_data(ttl=3600, show_spinner=False)
def ai_summary(prompt, _key):
    req = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
        data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": _key},
    )
    with urllib.request.urlopen(req, timeout=40) as res:
        parts = json.load(res)["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


st.markdown("""<style>
.hero{padding:28px;border-radius:18px;margin-bottom:14px;color:#fff;
 background:linear-gradient(120deg,#06251f,#0b5d4a,#0a3552,#06251f);background-size:300% 300%;
 animation:flow 14s ease infinite}
.hero h1{color:#fff;margin:0;padding:0;font-size:2.4rem}
.hero p{margin:6px 0 0;opacity:.85}
.tape{overflow:hidden;white-space:nowrap;padding:10px 0;margin-bottom:12px;border-block:1px solid #8884}
.tape div{display:inline-block;padding-left:100%;animation:slide 25s linear infinite}
.tape span{margin-right:36px;font-weight:600}
[data-testid="stMetric"]{background:#10b98114;border:1px solid #10b98155;border-radius:14px;padding:14px;
 transition:transform .2s}
[data-testid="stMetric"]:hover{transform:translateY(-4px)}
@keyframes flow{0%,100%{background-position:0% 50%}50%{background-position:100% 50%}}
@keyframes slide{to{transform:translateX(-100%)}}
@media (prefers-reduced-motion:reduce){.hero,.tape div{animation:none}.tape div{padding-left:0}}
</style>
<div class="hero"><h1>Stock Analyzer v6</h1><p>See the reasons before you decide.</p></div>""",
    unsafe_allow_html=True)
st.caption("Research tool, not investment advice. Free Yahoo Finance data can be late or wrong.")

with st.sidebar:
    default = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ITC"]
    try:
        stocks = pd.read_csv("EQUITY_L.csv")
        names = dict(zip(stocks["SYMBOL"].astype(str).str.strip(), stocks["NAME OF COMPANY"]))
    except (FileNotFoundError, KeyError):
        names = {}
    if names:
        picked = st.multiselect(
            "Choose stocks (type a company name)", list(names),
            default=[d for d in default if d in names],
            format_func=lambda x: f"{x} - {names[x]}", max_selections=10,
        )
        text = ",".join(picked)
    else:
        text = st.text_area("Watchlist (NSE symbols)", ", ".join(default))
    if st.button("Refresh data"):
        st.cache_data.clear()

symbols = list(dict.fromkeys(nse(p) for p in text.replace("\n", ",").split(",") if p.strip()))
results = []
with st.spinner("Getting latest data..."):
    for s in symbols:
        try:
            results.append(analyse(s))
        except Exception:
            st.warning(f"Could not load {s}. Check the symbol or try again later.")
if not results:
    st.info("Enter at least one valid symbol in the sidebar.")
    st.stop()
results.sort(key=lambda r: r["passed"] / r["known"] if r["known"] else 0, reverse=True)

try:
    nifty = get_prices("^NSEI")
except Exception:
    nifty = None

tape = ""
for item in results:
    day = item["close"].pct_change().iloc[-1]
    color, arrow = ("#10b981", "▲") if day >= 0 else ("#ef4444", "▼")
    tape += (f'<span>{item["symbol"].replace(".NS", "").replace("&", "&amp;")} ₹{item["price"]:,.2f} '
             f'<b style="color:{color}">{arrow} {abs(day):.2%}</b></span>')
st.markdown(f'<div class="tape"><div>{tape}</div></div>', unsafe_allow_html=True)

overview, detail, compare, portfolio = st.tabs(["Ranking", "Stock report", "Compare", "My portfolio"])

with overview:
    st.dataframe(pd.DataFrame([{
        "Stock": r["symbol"],
        "Rating on checks": verdict(r),
        "Checks passed": f'{r["passed"]} of {r["known"]}',
        "Price (₹)": round(r["price"], 2),
        "1 year %": round(one_year(r["close"]), 1),
        "vs Nifty (points)": None if nifty is None else round(one_year(r["close"]) - one_year(nifty), 1),
        "RSI": round(r["rsi"]),
        "Data date": r["date"],
    } for r in results]), hide_index=True, width="stretch")

with detail:
    choice = st.selectbox("Stock", [r["symbol"] for r in results])
    r = next(x for x in results if x["symbol"] == choice)
    close = r["close"]
    st.subheader(f'{r["name"]}: {verdict(r)}')
    live_price(choice)
    a, b, c = st.columns(3)
    a.metric("Price", f'₹{r["price"]:,.2f}', f'{close.pct_change().iloc[-1]:.2%}')
    b.metric("Below 1 year high", f'{r["drop"]:.1f}%')
    c.metric("RSI", f'{r["rsi"]:.0f}')

    left, right = st.columns(2)
    for column, title, want in ((left, "✅ In its favour", True), (right, "⚠️ Concerns", False)):
        with column:
            st.markdown(f"**{title}**")
            found = [x for x in r["checks"] if x[1] is want]
            for name, _, why in found:
                st.write(f"{name}: {why}")
            if not found:
                st.write("None found")
    for name, ok, why in r["checks"]:
        if ok is None:
            st.caption(f"{name}: {why}")

    st.line_chart(pd.DataFrame({
        "Price": close,
        "50 day average": close.rolling(50).mean(),
        "200 day average": close.rolling(200).mean(),
    }).tail(500))

    st.markdown("**Outlook for the next month**")
    daily = np.log(close / close.shift()).tail(252).std()
    move = daily * np.sqrt(21)
    st.write(f'Typical range: ₹{r["price"] * np.exp(-move):,.0f} to ₹{r["price"] * np.exp(move):,.0f}')
    st.caption("Based on past price swings. It does not say which direction, and the price can leave this range.")

    st.markdown("**Has the trend rule worked on this stock?**")
    fast, slow = close.rolling(50).mean(), close.rolling(200).mean()
    hold = (fast > slow).shift(1, fill_value=False).astype(bool)
    change = close.pct_change().fillna(0)
    past = change.iloc[200:]
    if len(past) > 100:
        x, y = st.columns(2)
        x.metric("Held only in uptrends", f'{((1 + past * hold.iloc[200:]).prod() - 1):.0%}')
        y.metric("Bought and held", f'{((1 + past).prod() - 1):.0%}')
        st.caption("Ignores tax and brokerage. Past results do not predict future ones.")
    else:
        st.write("Not enough history.")

    st.markdown("**Latest news**")
    try:
        news = get_news(choice)
    except Exception:
        news = []
    for title, url, date in news:
        st.markdown(f"- [{title}]({url}) {date}")
    if not news:
        st.write("No news available right now.")

    st.markdown("**AI summary**")
    if st.button("Summarise this stock"):
        try:
            key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            key = None
        if not key:
            st.info("Add GEMINI_API_KEY in your app's Secrets to use this.")
        else:
            prompt = (
                "Explain in simple English, under 150 words, the strengths, risks and news for this stock. "
                "Use only the data below, say what is missing, and give no buy or sell advice. "
                f"Stock: {r['name']}. Checks (name, passed, detail): {r['checks']}. "
                f"News headlines: {[n[0] for n in news]}"
            )
            try:
                st.write(ai_summary(prompt, key))
                st.caption("Written by AI from the checks and headlines only. Verify before relying on it.")
            except Exception as e:
                st.error(f"AI summary failed: {e}")

with compare:
    prices = {r["symbol"]: r["close"].tail(252) for r in results}
    if nifty is not None:
        prices["Nifty 50"] = nifty.tail(252)
    table = pd.DataFrame(prices).ffill().dropna()
    st.write("Growth of ₹100 over the past year")
    if not table.empty:
        st.line_chart(table / table.iloc[0] * 100)

with portfolio:
    st.write("One holding per line: symbol, quantity, buy price. It is not saved after you close the page.")
    held = st.text_area("Holdings", placeholder="TCS, 10, 3500")
    rows = []
    for line in held.splitlines():
        if not line.strip():
            continue
        try:
            sym, qty, buy = [p.strip() for p in line.split(",")]
            qty, buy = float(qty), float(buy)
            now = get_prices(nse(sym)).iloc[-1]
            rows.append({"Stock": nse(sym), "Invested": qty * buy, "Value now": qty * now,
                         "Profit or loss": qty * (now - buy)})
        except Exception:
            st.warning(f"Could not read this line: {line}")
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df.round(2), hide_index=True, width="stretch")
        st.metric("Total profit or loss", f'₹{df["Profit or loss"].sum():,.0f}')
        share = df["Value now"] / df["Value now"].sum()
        if share.max() > 0.4:
            st.warning(f'{df["Stock"][share.idxmax()]} is {share.max():.0%} of your money. That is a concentrated risk.')
