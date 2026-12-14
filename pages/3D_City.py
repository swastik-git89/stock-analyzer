import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

st.title("3D Stock City")
text = st.text_input("Symbols (.NS for NSE)",
                     "RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, ITC.NS, SBIN.NS")

@st.cache_data(ttl=900)
def change(symbol):
    close = yf.Ticker(symbol).history(period="1mo")["Close"].dropna()
    if len(close) < 2:
        return None
    return (close.iloc[-1] / close.iloc[0] - 1) * 100

fig = go.Figure()
symbols = [s.strip().upper() for s in text.split(",") if s.strip()]
n = 0
for s in symbols:
    c = change(s)
    if c is None:
        st.warning(f"No data for {s}")
        continue
    x, y, h = (n % 3) * 2, (n // 3) * 2, max(abs(c), 0.2)
    fig.add_trace(go.Mesh3d(
        x=[x, x+1, x+1, x] * 2,
        y=[y, y, y+1, y+1] * 2,
        z=[0] * 4 + [h] * 4,
        alphahull=0, flatshading=True,
        color="green" if c >= 0 else "red",
        name=s, hovertext=f"{s}: {c:+.1f}%", hoverinfo="text"))
    fig.add_trace(go.Scatter3d(
        x=[x+0.5], y=[y+0.5], z=[h], mode="text",
        text=[f"{s.split('.')[0]} {c:+.1f}%"], hoverinfo="skip"))
    n += 1

fig.update_layout(
    showlegend=False, height=600, margin=dict(l=0, r=0, t=0, b=0),
    scene=dict(xaxis_visible=False, yaxis_visible=False,
               zaxis_title="% move"))
st.plotly_chart(fig, use_container_width=True)
