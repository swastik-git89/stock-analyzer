import json
import numbers
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf

st.set_page_config(page_title="Stock Analyzer", layout="wide")


def now_ist():
    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %H:%M IST")


@st.cache_data(ttl=900, show_spinner=False)
def get_prices(symbol):
    # Errors are not cached, so a failed download is retried next time
    data = yf.Ticker(symbol).history(period="5y")
    close = data["Close"].dropna() if "Close" in data else pd.Series(dtype=float)
    if close.empty:
        raise ValueError("No price data")
    close.attrs["fetched"] = now_ist()
    return close


@st.cache_data(ttl=21600, show_spinner=False)
def get_info(symbol):
    ticker = yf.Ticker(symbol)
    try:
        info = dict(ticker.info or {})
    except Exception:
        info = {}
    if info.get("returnOnEquity") is not None and info.get("trailingPE") is not None:
        info["_fetched"] = now_ist()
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
    info["_fetched"] = now_ist()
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
        if not isinstance(value, numbers.Real) or not np.isfinite(value):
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
        "updated": close.attrs.get("fetched", "Unknown"),
        "info_updated": info.get("_fetched", "Not available"),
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


def score(r):
    return round(100 * r["passed"] / r["known"]) if r["known"] >= 3 else None


def verdict(r):
    value = score(r)
    if value is None:
        return "Not enough data"
    return "Strong" if value >= 70 else "Mixed" if value >= 40 else "Weak"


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
""",
    unsafe_allow_html=True)
HERO = r"""
<body style="margin:0;overflow:hidden;border-radius:18px;background:radial-gradient(circle at 90% 10%,#0aff7f33,transparent 45%),radial-gradient(circle at 5% 95%,#aef0c022,transparent 40%),#02160c">
<canvas id="c" style="position:fixed;inset:0;width:100%;height:100%;mix-blend-mode:screen"></canvas>
<div style="position:fixed;left:24px;top:20px;font-family:sans-serif;color:#fff;pointer-events:none">
<div style="font-size:2rem;font-weight:700">Stock Analyzer v12</div><div style="opacity:.8">See the reasons before you decide.</div></div>
<script type="importmap">{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.143.0/build/three.module.js","three/addons/":"https://cdn.jsdelivr.net/npm/three@0.143.0/examples/jsm/"}}</script>
<script type="module">
import * as THREE from 'three';
import {EffectComposer} from 'three/addons/postprocessing/EffectComposer.js';
import {RenderPass} from 'three/addons/postprocessing/RenderPass.js';
import {UnrealBloomPass} from 'three/addons/postprocessing/UnrealBloomPass.js';
const noise=`
vec4 permute(vec4 x){return mod(((x*34.0)+1.0)*x,289.0);}
float snoise(vec3 v){const vec2 C=vec2(1./6.,1./3.);
vec3 i=floor(v+dot(v,C.yyy)),x0=v-i+dot(i,C.xxx),g=step(x0.yzx,x0.xyz),l=1.-g,i1=min(g,l.zxy),i2=max(g,l.zxy);
vec3 x1=x0-i1+C.xxx,x2=x0-i2+2.*C.xxx,x3=x0-1.+3.*C.xxx;i=mod(i,289.0);
vec4 p=permute(permute(permute(i.z+vec4(0,i1.z,i2.z,1))+i.y+vec4(0,i1.y,i2.y,1))+i.x+vec4(0,i1.x,i2.x,1));
vec3 ns=(1./7.)*vec3(2,.5,1)-vec3(0,1,0);vec4 j=p-49.*floor(p*ns.z*ns.z),x_=floor(j*ns.z),y_=floor(j-7.*x_);
vec4 x=x_*ns.x+ns.yyyy,y=y_*ns.x+ns.yyyy,h=1.-abs(x)-abs(y),b0=vec4(x.xy,y.xy),b1=vec4(x.zw,y.zw);
vec4 s0=floor(b0)*2.+1.,s1=floor(b1)*2.+1.,sh=-step(h,vec4(0)),a0=b0.xzyw+s0.xzyw*sh.xxyy,a1=b1.xzyw+s1.xzyw*sh.zzww;
vec3 p0=vec3(a0.xy,h.x),p1=vec3(a0.zw,h.y),p2=vec3(a1.xy,h.z),p3=vec3(a1.zw,h.w);
vec4 n=1.79284291400159-.85373472095314*vec4(dot(p0,p0),dot(p1,p1),dot(p2,p2),dot(p3,p3));
p0*=n.x;p1*=n.y;p2*=n.z;p3*=n.w;
vec4 m=max(.5-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.);m*=m;
return 42.*dot(m*m,vec4(dot(p0,x0),dot(p1,x1),dot(p2,x2),dot(p3,x3)));}`;
const vs=noise+`
uniform float uTime,uStream;uniform vec3 uCursor;uniform float uActivity;varying vec3 vColor;
void main(){vec3 wp=vec3(position.x*13.,0.,position.z*25.);wp.x+=position.y*6.;float zc=wp.z+uStream;
float wn=snoise(vec3(wp.x*.08,zc*.08,uTime*.15))*2.+snoise(vec3(wp.x*.16,zc*.16,uTime*.3))*.8;wp.y+=wn*3.;
vec4 m=modelMatrix*vec4(wp*.275,1.);vec3 d=m.xyz-uCursor;
m.xyz+=normalize(d+vec3(.0001))*smoothstep(7.,0.,length(d))*.9*uActivity;
vec4 mv=viewMatrix*m;
vColor=mix(vec3(.008,.086,.047),vec3(.204,.91,.604),smoothstep(-3.,3.,position.y+position.x*.5));
gl_PointSize=max(5.5*(10./-mv.z),1.5);gl_Position=projectionMatrix*mv;}`;
const fs=`varying vec3 vColor;void main(){float l=length(gl_PointCoord-.5);if(l>.5)discard;
gl_FragColor=vec4(vColor*.45,smoothstep(.5,.1,l)*.26);}`;
const renderer=new THREE.WebGLRenderer({canvas:document.getElementById('c'),antialias:true});
const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(45,2,.1,400);
const u={uTime:{value:0},uStream:{value:0},uCursor:{value:new THREE.Vector3()},uActivity:{value:0}};
const pts=new THREE.Points(new THREE.SphereGeometry(4.2,200,600),new THREE.ShaderMaterial({uniforms:u,vertexShader:vs,fragmentShader:fs,transparent:true,depthWrite:false,blending:THREE.AdditiveBlending}));
pts.frustumCulled=false;scene.add(pts);
const composer=new EffectComposer(renderer);composer.addPass(new RenderPass(scene,camera));
composer.addPass(new UnrealBloomPass(new THREE.Vector2(innerWidth,innerHeight),.4,.55,0));
function resize(){renderer.setSize(innerWidth,innerHeight,false);composer.setSize(innerWidth,innerHeight);camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();}
addEventListener('resize',resize);resize();
let tx=0,ty=0,x=0,y=0,on=0,act=0;const ray=new THREE.Raycaster(),plane=new THREE.Plane(new THREE.Vector3(0,0,1),0),hit=new THREE.Vector3();
addEventListener('pointermove',e=>{tx=e.clientX/innerWidth*2-1;ty=1-e.clientY/innerHeight*2;on=1;});
document.addEventListener('pointerleave',()=>{on=0;tx=ty=0;});
const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
function frame(ms){const t=ms/1000;x+=(tx-x)*.06;y+=(ty-y)*.06;act+=(on-act)*.06;
const e=.25*(1-Math.cos(t*.2));
camera.position.set(x*1.2,7-6.2*e+y*.36,16-18*e);camera.lookAt(x*.6,.6*e,2-18*e);camera.updateMatrixWorld();
ray.setFromCamera(new THREE.Vector2(x,y),camera);if(ray.ray.intersectPlane(plane,hit))u.uCursor.value.lerp(hit,.12);
u.uTime.value=t;u.uStream.value=t*8;u.uActivity.value=act;composer.render();if(!still)requestAnimationFrame(frame);}
requestAnimationFrame(frame);
</script></body>
"""
if hasattr(st, "iframe"):
    st.iframe(HERO, height=320)
else:
    components.html(HERO, height=320)

st.caption("Research tool, not investment advice. Free Yahoo Finance data can be late or wrong.")

DEFAULT = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ITC"]
try:
    stocks = pd.read_csv("EQUITY_L.csv")
    names = dict(zip(stocks["SYMBOL"].astype(str).str.strip(), stocks["NAME OF COMPANY"]))
except (FileNotFoundError, KeyError):
    names = {}

if "picked" not in st.session_state:
    saved = st.query_params.get("stocks", ",".join(DEFAULT))
    st.session_state.picked = list(dict.fromkeys(x for x in saved.split(",") if x))[:10]


def reset_stocks():
    st.session_state.picked = list(DEFAULT)


def clear_stocks():
    st.session_state.picked = []


with st.container(border=True):
    st.multiselect(
        "Your stocks: search or type an NSE symbol, then press Enter (up to 10)",
        list(dict.fromkeys(list(names) + DEFAULT + st.session_state.picked)),
        key="picked", accept_new_options=True, max_selections=10,
        format_func=lambda x: f"{x} - {names[x]}" if x in names else x,
    )
    one, two, three = st.columns(3)
    one.button("Reset to default", on_click=reset_stocks, width="stretch")
    two.button("Clear all", on_click=clear_stocks, width="stretch")
    if three.button("Refresh data", width="stretch"):
        st.cache_data.clear()

with st.expander("How to use this app"):
    st.markdown(
        "1. Add stocks above, or remove one with its ×.\n"
        "2. **Ranking** shows each score and why.\n"
        "3. **Stock report** and **Technicals** look at one stock in detail.\n"
        "4. **Compare** and **Risk** show your stocks side by side.\n"
        "5. Bookmark the page to keep your list."
    )
text = ",".join(st.session_state.picked)

symbols = list(dict.fromkeys(nse(p) for p in text.replace("\n", ",").split(",") if p.strip()))
st.query_params["stocks"] = ",".join(x.removesuffix(".NS") for x in symbols)
results = []
with st.spinner("Getting latest data..."):
    for s in symbols:
        try:
            results.append(analyse(s))
        except Exception:
            st.warning(f"Could not load {s}. Check the symbol or try again later.")
if not results:
    st.info("Add at least one valid NSE symbol above.")
    st.stop()
results.sort(key=lambda r: -1 if score(r) is None else score(r), reverse=True)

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

for column, (label, code) in zip(st.columns(3), (("Nifty 50", "^NSEI"), ("Sensex", "^BSESN"), ("Nasdaq", "^IXIC"))):
    try:
        idx = get_prices(code)
        column.metric(label, f"{idx.iloc[-1]:,.0f}", f"{idx.pct_change().iloc[-1]:.2%}")
    except Exception:
        column.metric(label, "Not available")
moves = {r["symbol"]: r["close"].pct_change().iloc[-1] for r in results}
top, low = max(moves, key=moves.get), min(moves, key=moves.get)
st.caption(f"Your watchlist: best {top} {moves[top]:+.2%}, weakest {low} {moves[low]:+.2%}")

def bars(data, x, y, title):
    st.markdown(f"**{title}**")
    st.altair_chart(alt.Chart(data).mark_bar(cornerRadius=5).encode(
        x=alt.X(f"{x}:N", sort=None, title=None), y=alt.Y(f"{y}:Q", title=None),
        color=alt.condition(alt.datum[y] >= 0, alt.value("#10b981"), alt.value("#ef4444")),
        tooltip=[x, y]), width="stretch")


live = st.toggle("Live auto-update (every 60 seconds)")


def board():
    blocks = ""
    for r in results:
        price, prev = r["price"], r["close"].iloc[-2] if len(r["close"]) > 1 else r["price"]
        if live:
            try:
                day = yf.Ticker(r["symbol"]).history(period="5d", interval="1m")["Close"].dropna()
                price = day.iloc[-1]
                prev = r["close"][r["close"].index.date < day.index[-1].date()].iloc[-1]
            except Exception:
                pass
        change = price / prev - 1
        shade = "#047857,#10b981" if change >= 0 else "#b91c1c,#ef4444"
        label = r["symbol"].replace(".NS", "").replace("&", "&amp;")
        blocks += (f'<div style="background:linear-gradient(135deg,{shade});color:#fff;padding:14px;border-radius:14px">'
                   f'<b>{label}</b><div style="font-size:1.35rem">₹{price:,.2f}</div>'
                   f'<div>{"▲" if change >= 0 else "▼"} {abs(change):.2%}</div></div>')
    st.markdown('<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:10px">'
                f'{blocks}</div>', unsafe_allow_html=True)
    st.caption(f"Board updated {now_ist()}. Free prices may be delayed.")


st.fragment(board, run_every=60 if live else None)()

charts, overview, detail, tech, risk, compare, portfolio, calc = st.tabs(
    ["Charts", "Ranking", "Stock report", "Technicals", "Risk", "Compare", "My portfolio", "Calculators"])

with overview:
    st.caption("The score summarises the checks below. It is not a prediction or a buy recommendation.")
    table_rows = [{
        "Stock": r["symbol"],
        "Score (0-100)": score(r),
        "Rating on checks": verdict(r),
        "Checks passed": f'{r["passed"]} of {r["known"]}',
        "Price (₹)": round(r["price"], 2),
        "1 year %": round(one_year(r["close"]), 1),
        "vs Nifty (points)": None if nifty is None else round(one_year(r["close"]) - one_year(nifty), 1),
        "RSI": None if pd.isna(r["rsi"]) else round(r["rsi"]),
        "Last trading date": r["date"],
        "Price data fetched": r["updated"],
    } for r in results]
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    with st.expander("How is the score calculated?"):
        st.markdown(
            "**Score = checks passed ÷ checks with data × 100**, rounded. Each check counts equally.\n\n"
            "- Price is above its 200 day average\n"
            "- Sales growth is above 10%\n"
            "- Profit growth is above 10%\n"
            "- Return on equity is above 15%\n"
            "- Debt is below 100% of equity (skipped for banks and finance companies)\n"
            "- P/E is above 0 and below 30\n\n"
            "Missing figures are left out, not counted as failed. With fewer than 3 checks, no score is shown. "
            "70 or more is Strong, 40 to 69 is Mixed, below 40 is Weak. "
            "Compare scores with care when stocks have different numbers of checks."
        )

    st.markdown("**Why each stock got its score**")
    for r in results:
        value = score(r)
        label = "not scored" if value is None else f"{value}/100"
        with st.expander(f'{r["symbol"]}: {label}, passed {r["passed"]} of {r["known"]} checks'):
            for title, want in (("✅ Passed", True), ("❌ Failed", False), ("➖ Not checked", None)):
                found = [c for c in r["checks"] if c[1] is want]
                if found:
                    st.markdown(f"**{title}**\n" + "".join(f"\n- {name}: {why}" for name, _, why in found))
            st.caption(f'Price data fetched: {r["updated"]}. Company figures fetched: {r["info_updated"]}.')

    st.download_button(
        "Download ranking (CSV)",
        pd.DataFrame(table_rows).to_csv(index=False),
        "ranking.csv",
    )
    st.markdown("**Price alerts**")
    st.caption("One per line: symbol, low price, high price. Checked only while this page is open.")
    for line in st.text_area("Alerts", placeholder="TCS, 3000, 4000").splitlines():
        if not line.strip():
            continue
        try:
            sym, low, high = [p.strip() for p in line.split(",")]
            low, high = float(low), float(high)
            now = get_prices(nse(sym)).iloc[-1]
            if now <= low:
                st.error(f"{sym.upper()} is at ₹{now:,.2f}, at or below ₹{low:,.2f}")
            elif now >= high:
                st.success(f"{sym.upper()} is at ₹{now:,.2f}, at or above ₹{high:,.2f}")
            else:
                st.write(f"{sym.upper()}: ₹{now:,.2f}, inside your range")
        except Exception:
            st.warning(f"Could not read this line: {line}")

with detail:
    choice = st.selectbox("Stock", [r["symbol"] for r in results])
    r = next(x for x in results if x["symbol"] == choice)
    close = r["close"]
    st.subheader(f'{r["name"]}: {verdict(r)}')
    live_price(choice)
    a, b, c = st.columns(3)
    a.metric("Price", f'₹{r["price"]:,.2f}', f'{close.pct_change().iloc[-1]:.2%}')
    b.metric("Below 1 year high", f'{r["drop"]:.1f}%')
    c.metric("RSI", "Not available" if pd.isna(r["rsi"]) else f'{r["rsi"]:.0f}')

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
    st.write("Type in the table. Use the empty bottom row to add a holding. It is not saved after you close the page.")
    edited = st.data_editor(
        pd.DataFrame({"Symbol": ["TCS"], "Quantity": [0.0], "Buy price": [0.0]}),
        num_rows="dynamic", hide_index=True, width="stretch", key="holdings",
    )
    rows = []
    for _, h in edited.dropna().iterrows():
        if not str(h["Symbol"]).strip() or h["Quantity"] <= 0 or h["Buy price"] <= 0:
            continue
        try:
            now = get_prices(nse(str(h["Symbol"]))).iloc[-1]
            rows.append({"Stock": nse(str(h["Symbol"])), "Invested": h["Quantity"] * h["Buy price"],
                         "Value now": h["Quantity"] * now, "Profit or loss": h["Quantity"] * (now - h["Buy price"])})
        except Exception:
            st.warning(f'Could not load {h["Symbol"]}.')
    if rows:
        df = pd.DataFrame(rows).groupby("Stock", as_index=False).sum()
        total = df["Profit or loss"].sum()
        st.metric("Total value", f'₹{df["Value now"].sum():,.0f}', f'{total / df["Invested"].sum():.2%}')
        bars(df, "Stock", "Profit or loss", "Profit or loss (₹)")
        st.altair_chart(alt.Chart(df).mark_arc(innerRadius=60).encode(
            theta="Value now:Q", color="Stock:N", tooltip=["Stock", "Value now"]), width="stretch")
        share = df["Value now"] / df["Value now"].sum()
        if share.max() > 0.4:
            st.warning(f'{df["Stock"][share.idxmax()]} is {share.max():.0%} of your money. That is a concentrated risk.')

with tech:
    pick = st.selectbox("Stock", [r["symbol"] for r in results], key="tech")
    span = st.radio("Period", ["3mo", "6mo", "1y", "2y"], index=1, horizontal=True)
    try:
        d = yf.Ticker(pick).history(period="5y").dropna(subset=["Close"])
        c = d["Close"]
        d["SMA 50"] = c.rolling(50).mean()
        d["EMA 20"] = c.ewm(span=20).mean()
        mid, dev = c.rolling(20).mean(), c.rolling(20).std()
        d["Upper band"], d["Lower band"] = mid + 2 * dev, mid - 2 * dev
        d["MACD"] = c.ewm(span=12).mean() - c.ewm(span=26).mean()
        d["Signal"] = d["MACD"].ewm(span=9).mean()
        d["RSI"] = rsi(c)
        support, resistance = d["Low"].iloc[-21:-1].min(), d["High"].iloc[-21:-1].max()
        d = d.tail({"3mo": 63, "6mo": 126, "1y": 252, "2y": 504}[span]).reset_index()
        base = alt.Chart(d).encode(x=alt.X("Date:T", title=None))
        color = alt.condition("datum.Close >= datum.Open", alt.value("#10b981"), alt.value("#ef4444"))
        price = alt.Y("Low:Q", scale=alt.Scale(zero=False), title="Price")
        chart = base.mark_rule().encode(y=price, y2="High:Q", color=color)
        chart += base.mark_bar().encode(y="Open:Q", y2="Close:Q", color=color)
        for col, shade in (("SMA 50", "#f59e0b"), ("EMA 20", "#3b82f6"), ("Upper band", "#888"), ("Lower band", "#888")):
            chart += base.mark_line(color=shade).encode(y=f"{col}:Q")
        st.altair_chart(chart.interactive(), width="stretch")
        st.caption("Orange: SMA 50. Blue: EMA 20. Grey: Bollinger bands.")
        st.write(f"20 day support: ₹{support:,.2f}. Resistance: ₹{resistance:,.2f}.")
        if d["Close"].iloc[-1] > resistance:
            st.success("Breakout: price is above its recent resistance.")
        elif d["Close"].iloc[-1] < support:
            st.error("Breakdown: price is below its recent support.")
        if d["Volume"].iloc[-1] > 2 * d["Volume"].tail(20).mean():
            st.warning("Volume spike: more than twice the 20 day average.")
        for title, cols in (("Volume", ["Volume"]), ("MACD", ["MACD", "Signal"]), ("RSI", ["RSI"])):
            st.markdown(f"**{title}**")
            st.line_chart(d.set_index("Date")[cols], height=180)
    except Exception:
        st.info("Chart data is not available right now.")

with risk:
    rows = []
    market = None if nifty is None else nifty.pct_change()
    for r in results:
        change = r["close"].pct_change().tail(252).dropna()
        year = r["close"].tail(252)
        beta = None
        if market is not None:
            both = pd.concat([change, market], axis=1, join="inner").dropna()
            if len(both) > 100:
                beta = round(both.cov().iloc[0, 1] / both.iloc[:, 1].var(), 2)
        rows.append({
            "Stock": r["symbol"],
            "Volatility % a year": round(change.std() * np.sqrt(252) * 100, 1),
            "Worst fall in 1 year %": round((year / year.cummax() - 1).min() * 100, 1),
            "Bad day loss % (95% VaR)": round(-change.quantile(0.05) * 100, 2),
            "Beta vs Nifty": beta,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("From past prices only. Beta above 1 means bigger swings than the market.")

with calc:
    tool = st.selectbox("Calculator", ["SIP", "CAGR", "Position size"])
    if tool == "SIP":
        amount = st.number_input("Monthly amount (₹)", 100, value=1000)
        rate = st.number_input("Assumed yearly return %", 0.0, 30.0, 10.0)
        years = st.number_input("Years", 1, 40, 5)
        m, n = rate / 1200, int(years * 12)
        total = amount * n if m == 0 else amount * ((1 + m) ** n - 1) / m * (1 + m)
        st.metric("Estimated value", f"₹{total:,.0f}", f"invested ₹{amount * n:,.0f}", delta_color="off")
    elif tool == "CAGR":
        start = st.number_input("Start value (₹)", 1.0, value=10000.0)
        end = st.number_input("End value (₹)", 0.0, value=15000.0)
        years = st.number_input("Years", 0.5, 50.0, 3.0)
        st.metric("CAGR", f"{(end / start) ** (1 / years) - 1:.2%}")
    else:
        money = st.number_input("Capital (₹)", 1000.0, value=50000.0)
        pct = st.number_input("Risk per trade %", 0.1, 10.0, 1.0)
        entry = st.number_input("Buy price (₹)", 1.0, value=500.0)
        stop = st.number_input("Stop-loss price (₹)", 0.0, value=470.0)
        if stop < entry:
            qty = int(min(money * pct / 100 / (entry - stop), money / entry))
            st.metric("Shares to buy", qty)
        else:
            st.warning("Stop-loss must be below the buy price.")

with charts:
    summary = pd.DataFrame([{"Stock": r["symbol"], "Return": round(one_year(r["close"]), 1),
                             "Score": score(r)} for r in results])
    bars(summary, "Stock", "Return", "1 year return %")
    scored = summary.dropna(subset=["Score"])
    if not scored.empty:
        bars(scored, "Stock", "Score", "Score on checks (not a recommendation)")

    pick = st.selectbox("Stock", [r["symbol"] for r in results], key="charts")
    close = next(r["close"] for r in results if r["symbol"] == pick)
    monthly = (close.resample("ME").last().pct_change().dropna().tail(12) * 100).round(1)
    bars(pd.DataFrame({"Month": monthly.index.strftime("%b %y"), "Change": monthly.values}),
         "Month", "Change", "Monthly change %")

    st.markdown("**How often each size of daily move happened (1 year)**")
    daily = pd.DataFrame({"Move": close.pct_change().tail(252).dropna().values * 100})
    st.altair_chart(alt.Chart(daily).mark_bar().encode(
        x=alt.X("Move:Q", bin=alt.Bin(maxbins=30), title="Daily move %"), y=alt.Y("count()", title="Days"),
        color=alt.condition("datum.bin_maxbins_30_Move >= 0",
                            alt.value("#10b981"), alt.value("#ef4444"))), width="stretch")

    if len(results) > 1:
        st.markdown("**Which stocks move together?**")
        corr = pd.DataFrame({r["symbol"]: r["close"].pct_change().tail(252) for r in results}).corr()
        long = corr.rename_axis("A").reset_index().melt("A", var_name="B", value_name="Link")
        base = alt.Chart(long).encode(x=alt.X("A:N", title=None), y=alt.Y("B:N", title=None))
        heat = base.mark_rect().encode(color=alt.Color("Link:Q", scale=alt.Scale(scheme="tealblues")))
        st.altair_chart(heat + base.mark_text().encode(text=alt.Text("Link:Q", format=".2f")), width="stretch")
        st.caption("Near 1 means they usually move together, so holding both spreads risk less.")
