# 🛡️ StockVision AI: Premium Forecasting Terminal

An end-to-end, multi-source stock analysis and prediction platform powered by Deep Learning (PyTorch) and Professional Technical Indicators.

## 🚀 The 4 Pillars of StockVision
StockVision AI is built on four core technological pillars designed for institutional-grade reliability:

### 1. 🔗 Multi-Source Data Grid
A unified ingestion layer capable of fetching data from:
- **Yahoo Finance**: Reliable historical analysis.
- **Alpha Vantage**: Real-time intraday data.
- **Massive (Polygon.io)**: High-performance institutional aggregates.

### 2. 🧠 Neural Intelligence Engine
A custom-built **PyTorch LSTM** (Long Short-Term Memory) network trained on:
- **12 Mathematical Indicators**: RSI, MACD, Bollinger Bands, Moving Averages (SMA/EMA), and OBV.
- **Time-Series Sequences**: Analyzes the last 60 trading days to predict the next 30 days.

### 3. ⚡ High-Performance Inference API
A **FastAPI** backend that handles:
- Expert-level feature engineering on-the-fly.
- Secure model loading and multi-threaded predictions.
- Seamless synchronization between data sources and the UI.

### 4. 💎 Premium Trading Terminal
A state-of-the-art **Streamlit Dashboard** featuring:
- **Triple-Pane Analytics**: Synchronized charts for Price, RSI, and MACD.
- **Market Intel Cards**: Volatility, Daily Change, and AI Target metrics.
- **Company Dossiers**: Automated business intelligence reports.

---

## 🛠️ How to Launch the Demo
To show this to anyone, just follow these three simple commands:

1. **Train**: `py train_cli.py AAPL`
2. **Backend**: `uvicorn api.main:app`
3. **Frontend**: `streamlit run frontend/app.py`

---

## 📊 Performance Verification
The system includes a dedicated evaluation engine (`evaluate_model.py`) that generates high-resolution accuracy reports comparing **Actual Market Prices** vs **AI Predictions**.

*Built with ❤️ and PyTorch for Professional Stock Analysis.*
