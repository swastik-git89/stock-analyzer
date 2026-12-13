# 📈 Stock Analyzer

A web app for researching NSE stocks, built with Python and Streamlit using AI-assisted (vibe) coding.

**Live app:** https://stock-analyzer-tthztvavnmjzbtpkn9356n.streamlit.app/

## Features

- Pick up to 10 stocks, with the list saved in the page link
- Green and red price blocks with optional 60 second refresh
- Ranking with a score and the checks passed, failed or missing
- Stock report with news and an optional AI summary
- Candlestick chart, moving averages, Bollinger Bands, MACD and RSI
- Risk measures: volatility, drawdown, VaR and beta
- Charts for returns, daily moves and correlation
- Editable portfolio table with profit and loss
- SIP, CAGR and position size calculators

## How the score works

Score = checks passed ÷ checks with data × 100. The checks cover price trend, sales growth, profit growth, return on equity, debt and P/E. Missing data is not counted as a failure, and no score is shown with fewer than 3 checks.

## Built with

Python, Streamlit, yfinance, pandas, NumPy and Altair.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Optional setup

- **AI summary:** add `GEMINI_API_KEY = "your-key"` to Streamlit secrets. Never commit your key.
- **Company name search:** add NSE's `EQUITY_L.csv` to the repository.

## Limitations

- Data comes from Yahoo Finance through yfinance. It can be delayed, incomplete or blocked.
- Company figures may differ from other sites because reporting periods vary.
- Alerts work only while the page is open, and the portfolio is not saved.

## Disclaimer

This project is for learning and research. It is not investment advice, and its scores are not buy or sell recommendations.
