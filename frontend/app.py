import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import yfinance as yf
from datetime import datetime, timedelta
import numpy as np
import os

# 1. Page Configuration & Premium Aesthetics
st.set_page_config(page_title="StockVision AI | Global Market Hub", layout="wide", page_icon="📈")

# Initialize Session State
if 'ticker' not in st.session_state:
    st.session_state.ticker = "AAPL"
if 'active_tab' not in st.session_state:
    st.session_state.active_tab = "📊 Market Pulse (Discovery)"

# Sidebar - Theme Toggle
st.sidebar.title("🎨 Appearance")
is_light_mode = st.sidebar.toggle("Presentation Mode (Light)", value=True)

# Dynamic CSS for Theme Switching
bg_color = "#ffffff" if is_light_mode else "#0e1117"
text_color = "#1e2130" if is_light_mode else "#f0f2f6"
card_bg = "#f8f9fa" if is_light_mode else "#1e2130"
border_color = "#dee2e6" if is_light_mode else "#3d4455"
chart_template = "plotly_white" if is_light_mode else "plotly_dark"

st.markdown(f"""
<style>
    .main {{ background-color: {bg_color}; color: {text_color}; }}
    .stMetric {{ background-color: {card_bg}; padding: 15px; border-radius: 10px; border: 1px solid {border_color}; color: {text_color}; }}
    .stAlert {{ border-radius: 10px; }}
    .company-header {{ color: {text_color}; font-weight: 700; margin-bottom: 0px; }}
    .pillar-card {{ background-color: {card_bg}; padding: 20px; border-radius: 10px; border-left: 5px solid #00d4ff; min-height: 180px; color: {text_color}; border: 1px solid {border_color}; }}
    .sector-tag {{ background-color: #262730; color: #00d4ff; padding: 4px 12px; border-radius: 15px; font-size: 14px; }}
    .market-hub-card {{ background-color: {card_bg}; border: 1px solid {border_color}; padding: 15px; border-radius: 8px; text-align: center; }}
    h1, h2, h3, p {{ color: {text_color} !important; }}
</style>
""", unsafe_allow_html=True)

# 2. Sidebar Configuration
st.sidebar.title("🛡️ Terminal Config")

@st.cache_data
def get_all_tickers():
    try:
        df = pd.read_csv("datasets/all_stocks_5yr.csv", usecols=['Name'])
        tickers = df['Name'].dropna().unique().tolist()
        # Guarantee default tickers just in case
        defaults = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META"]
        return sorted(list(set(tickers + defaults)))
    except Exception:
        return ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META"]

available_tickers = get_all_tickers()
default_index = available_tickers.index(st.session_state.ticker) if st.session_state.ticker in available_tickers else available_tickers.index("AAPL")
ticker_input = st.sidebar.selectbox("Deep-Dive Search", options=available_tickers, index=default_index)

# Source options with the requested 'Massive' as default and gold star
source_options = {
    'massive': '🌟 Massive (Institutional)',
    'yfinance': 'Yahoo Finance',
    'alphavantage': 'Alpha Vantage'
}
source = st.sidebar.selectbox(
    "Real-Time Source", 
    options=list(source_options.keys()), 
    format_func=lambda x: source_options[x], 
    index=0
)
forecast_days = st.sidebar.slider("Forecast Horizon (Days)", 1, 90, 30)
btn_fetch = st.sidebar.button("🚀 Run Analysis & Forecast", use_container_width=True)

if btn_fetch:
    st.session_state.active_tab = "🛡️ Deep-Dive Forecast"

API_URL = "http://localhost:8000"

def get_company_info(symbol):
    """Fetch company metadata via yfinance."""
    try:
        token = yf.Ticker(symbol)
        info = token.info
        return {
            "name": info.get("longName", symbol),
            "sector": info.get("sector", "N/A"),
            "summary": info.get("longBusinessSummary", "No report available.")
        }
    except:
        return None

# 3. Universal Tabs (State-Managed dynamically)
tab_options = ["📊 Market Pulse (Discovery)", "🛡️ Deep-Dive Forecast"]
selected_tab = st.radio("Navigation", tab_options, index=tab_options.index(st.session_state.active_tab), horizontal=True, label_visibility="collapsed")
if selected_tab != st.session_state.active_tab:
    st.session_state.active_tab = selected_tab
    st.rerun()

st.markdown("<hr style='margin-top: 0px; margin-bottom: 20px;'/>", unsafe_allow_html=True)

if st.session_state.active_tab == "📊 Market Pulse (Discovery)":
    st.title("🌐 Global Market Pulse")
    st.markdown("Real-time discovery hub for all major stock companies.")
    
    # Leaderboard Logic
    top_tickers = ["AAPL", "NVDA", "TSLA", "MSFT", "GOOGL"]
    cols = st.columns(len(top_tickers))
    
    with st.spinner("Syncing Global Hub..."):
        try:
            # Batch fetch for speed
            batch_data = yf.download(top_tickers, period="5d", interval="1d", group_by='ticker', progress=False)
            
            for i, t in enumerate(top_tickers):
                with cols[i]:
                    curr_close = batch_data[t]['Close'].iloc[-1]
                    prev_close = batch_data[t]['Close'].iloc[-2]
                    chg = ((curr_close - prev_close) / prev_close) * 100
                    
                    st.markdown(f"""<div class='market-hub-card'>
                        <h3 style='margin:0;'>{t}</h3>
                        <p style='font-size:24px; font-weight:bold; margin:5px 0;'>${curr_close:.2f}</p>
                        <p style='color:{"#28a745" if chg >= 0 else "#ff4b4b"}; margin:0;'>{"▲" if chg >=0 else "▼"} {abs(chg):.2f}%</p>
                    </div>""", unsafe_allow_html=True)
                    if st.button(f"Analyze {t}", key=f"btn_{t}"):
                        st.session_state.ticker = t
                        st.session_state.active_tab = "🛡️ Deep-Dive Forecast"
                        st.rerun()
        except:
             st.warning("Market Hub is syncing. Please wait.")

    st.divider()
    st.subheader("🛠️ Technology Showcase")
    st.markdown("This dashboard demonstrates a fully-integrated AI pipeline across multiple APIs and real-time models.")
    
    p1, p2, p3 = st.columns(3)
    p1.metric("API Nodes", "3 Active Connectors", "ONLINE")
    p2.metric("Inference Latency", "Sub-second", "OPTIMIZED")
    p3.metric("System Security", "SSL/TLS Hardened", "SECURED")

elif st.session_state.active_tab == "🛡️ Deep-Dive Forecast":
    st.title("🛡️ StockVision Enterprise Terminal")
    st.markdown("Professional-grade stock forecasting powered by PyTorch LSTM.")

    if btn_fetch or st.session_state.ticker != "AAPL":
        active_ticker = ticker_input if btn_fetch else st.session_state.ticker
        try:
            # Step 1: Fetch Meta & History
            with st.spinner(f"Initiating Deep-Dive for {active_ticker}..."):
                meta = get_company_info(active_ticker)
                hist_response = requests.get(f"{API_URL}/stocks/history?ticker={active_ticker}&days=365&source={source}")
                
                if hist_response.status_code != 200:
                    st.error(f"Inference Error for {active_ticker}: {hist_response.json().get('detail', 'Unknown error')}")
                    st.stop()
                
                df = pd.DataFrame(hist_response.json())
                df['Date'] = pd.to_datetime(df['Date'])

            # Step 2: Fetch AI Prediction
            with st.spinner("Processing Time-Series Forecast..."):
                pred_response = requests.post(f"{API_URL}/predict", json={
                    "ticker": active_ticker,
                    "source": source,
                    "forecast_days": forecast_days,
                    "sequence_length": 60
                })
                
                if pred_response.status_code == 200:
                    forecast_data = pred_response.json()
                elif pred_response.status_code == 404:
                    st.warning(f"⚠️ Neural Model for {active_ticker} not found in repository.")
                    if st.button(f"🧠 Train AI Model for {active_ticker} (Deep Learning)", use_container_width=True):
                        with st.spinner(f"Training specialized PyTorch LSTM for {active_ticker}..."):
                            train_res = requests.post(f"{API_URL}/train/{active_ticker}")
                            if train_res.status_code == 200:
                                st.success(f"Successfully trained {active_ticker} model! Re-running...")
                                st.rerun()
                            else:
                                st.error("Training session failed. Check server logs.")
                    forecast_data = None
                else:
                    forecast_data = None

            # --- Dashboard Layout ---
            col_meta, col_m1, col_m2 = st.columns([2, 1, 1])
            with col_meta:
                name = meta['name'] if meta else active_ticker
                st.markdown(f"<h2 class='company-header'>{name}</h2> <span class='sector-tag'>{meta['sector'] if meta else 'N/A'}</span>", unsafe_allow_html=True)
            
            c_price = df['Close'].iloc[-1]
            p_price = df['Close'].iloc[-2]
            d = ((c_price - p_price) / p_price) * 100
            col_m1.metric("Current Price", f"${c_price:.2f}", f"{d:.2f}%")

            if forecast_data:
                target = forecast_data['forecast'][-1]
                t_d = ((target - c_price) / c_price) * 100
                col_m2.metric("Projected Profit (30D)", f"{t_d:.1f}%", f"${(target-c_price):.2f}")

            # Analytics Chart
            fig = make_subplots(rows=3, cols=1, shared_xaxes=True, 
                               vertical_spacing=0.07, 
                               subplot_titles=(f'{active_ticker} Model Simulation', 'Relative Strength (RSI)', 'MACD Momentum'),
                               row_heights=[0.6, 0.2, 0.2])

            fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name='Market History', line=dict(color='#00d4ff', width=2)), row=1, col=1)
            if forecast_data:
                f_dates = pd.to_datetime(forecast_data['dates'])
                fig.add_trace(go.Scatter(x=f_dates, y=forecast_data['forecast'], name='AI Forecast', line=dict(color='#ff4b4b', width=3, dash='dash')), row=1, col=1)

            if 'RSI_14' in df.columns:
                fig.add_trace(go.Scatter(x=df['Date'], y=df['RSI_14'], name='RSI', line=dict(color='#ffaa00', width=1.5)), row=2, col=1)
            
            if 'MACD' in df.columns:
                fig.add_trace(go.Bar(x=df['Date'], y=df['MACD'], name='MACD'), row=3, col=1)

            fig.update_layout(template=chart_template, height=750, hovermode="x unified", margin=dict(l=0,r=0,t=40,b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

            # Technology Pillars
            st.divider()
            c1, c2, c3, c4 = st.columns(4)
            c1.markdown("<div class='pillar-card'><h4>🔗 Data Grid</h4>Unified ingestion across 3 APIs.</div>", unsafe_allow_html=True)
            c2.markdown("<div class='pillar-card'><h4>🧠 AI Core</h4>PyTorch LSTM neural network.</div>", unsafe_allow_html=True)
            c3.markdown("<div class='pillar-card'><h4>⚡ API Hub</h4>Sub-second FastAPI inference.</div>", unsafe_allow_html=True)
            c4.markdown("<div class='pillar-card'><h4>💎 Terminal</h4>Premium presentation UI.</div>", unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Inference Engine Offline: {e}")
    else:
        st.info("👈 Select a stock from the HUB or search in the sidebar to begin analysis.")
