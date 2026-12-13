import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stock Analyzer", layout="wide")


@st.cache_data(ttl=900, show_spinner=False)
def get_prices(symbol):
    # Errors are not cached, so a failed download is retried next time
    data = yf.Ticker(symbol).history(period="2y")
    close = data["Close"].dropna() if "Close" in data else pd.Series(dtype=float)
    if close.empty:
        raise ValueError("No price data")
    return close


@st.cache_data(ttl=3600, show_spinner=False)
def get_info(symbol):
    info = yf.Ticker(symbol).info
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


st.title("Stock Analyzer")
st.caption("A research tool, not investment advice. Data from Yahoo Finance can be late or wrong.")

text = st.text_input("Your NSE symbols, separated by commas", "RELIANCE, TCS, INFY, HDFCBANK, ITC")
if st.button("Refresh data"):
    st.cache_data.clear()

symbols = []
for part in text.upper().split(","):
    s = part.strip()
    if s:
        symbols.append(s if "." in s or s.startswith("^") else s + ".NS")
symbols = list(dict.fromkeys(symbols))

results = []
with st.spinner("Getting latest data..."):
    for s in symbols:
        try:
            results.append(analyse(s))
        except Exception:
            st.warning(f"Could not load {s}. Check the symbol or try again later.")

if not results:
    st.info("Enter at least one valid symbol.")
    st.stop()

results.sort(key=lambda r: r["passed"] / r["known"] if r["known"] else 0, reverse=True)

st.subheader("Watchlist")
st.dataframe(
    pd.DataFrame(
        [
            {
                "Stock": r["symbol"],
                "Price (₹)": round(r["price"], 2),
                "Checks passed": f'{r["passed"]} of {r["known"]}',
                "RSI": round(r["rsi"]),
                "Below 1 year high": f'{r["drop"]:.1f}%',
                "Data date": r["date"],
            }
            for r in results
        ]
    ),
    hide_index=True,
    width="stretch",
)

choice = st.selectbox("See the reasons for", [r["symbol"] for r in results])
r = next(x for x in results if x["symbol"] == choice)
st.subheader(r["name"])

good = [c for c in r["checks"] if c[1] is True]
bad = [c for c in r["checks"] if c[1] is False]
missing = [c for c in r["checks"] if c[1] is None]

left, right = st.columns(2)
for column, title, items in ((left, "In its favour", good), (right, "Concerns", bad)):
    with column:
        st.markdown(f"**{title}**")
        for name, _, why in items:
            st.write(f"{name}: {why}")
        if not items:
            st.write("None found")

for name, _, why in missing:
    st.caption(f"{name}: {why}")

if r["rsi"] > 70:
    st.warning("RSI is above 70: the price has risen sharply recently.")
elif r["rsi"] < 30:
    st.warning("RSI is below 30: the price has fallen sharply recently.")

close = r["close"]
st.line_chart(
    pd.DataFrame(
        {
            "Price": close,
            "50 day average": close.rolling(50).mean(),
            "200 day average": close.rolling(200).mean(),
        }
    )
)
st.caption("These limits are simple rules of thumb. Compare companies within the same industry and verify figures on NSE or Screener.")
