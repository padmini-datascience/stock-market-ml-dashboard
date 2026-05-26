import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
import matplotlib.pyplot as plt
import joblib
import pandas as pd

from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.trend import MACD
from ta.volatility import BollingerBands
from textblob import TextBlob

# ML traied model
model = joblib.load('rf_model.pkl')

#Page settings

st.set_page_config(
    page_title="Stock ML Dashboard",
    layout="wide"
)
st.markdown("""
    <style>

    .main {
        background-color: #0E1117;
        color: white;
    }

    h1, h2, h3 {
        color: #00FFAA;
    }

    </style>
""", unsafe_allow_html=True)

# Title
st.title("Stock Market ML Dashboard")

# Stock input
st.sidebar.header("Stock Selection")
stock = st.sidebar.text_input(
    "Enter Stock Symbol",
    "COALINDIA.NS"
)

period = st.sidebar.selectbox(
    "Select Time Period",
    ["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y"],
    index=4
)

# Download data

with st.spinner("Loading stock data..."):

    if period == "1d":

        data = yf.download(
            stock,
            period="1d",
            interval="5m"
        )

    else:

        data = yf.download(
            stock,
            period=period
        )

    data = data.dropna()
# Fix multi-index columns
if isinstance(data.columns, pd.MultiIndex):

    data.columns = data.columns.get_level_values(0)

# Error handling
if data.empty:

    st.error("No stock data found.")

    st.stop()

#Fetch News
ticker = yf.Ticker(stock)

news = ticker.news

#EMA calculations

ema20 = EMAIndicator(
    close=data['Close'].squeeze(),
    window=20
)
ema50 = EMAIndicator(
    close=data['Close'].squeeze(),
    window=50
)
data['EMA20'] = ema20.ema_indicator()
data['EMA50'] = ema50.ema_indicator()

# RSI Calculation

rsi = RSIIndicator(
    close=data['Close'].squeeze(),
    window=14
)
data['RSI'] = rsi.rsi()

# MACD Calculation

macd = MACD(
    close=data['Close'].squeeze()
)

data['MACD'] = macd.macd()

data['Signal'] = macd.macd_signal()

data['Histogram'] = macd.macd_diff()

# Latest row for prediction
latest_data = data.iloc[-1]

# Metric section
latest_close = float(data['Close'].iloc[-1])
previous_close = float(data['Close'].iloc[-2])

# calculate indicators
change = latest_close - previous_close

percent_change = (change / previous_close) * 100

# Recent data
st.subheader(f"📄 Recent Data: {stock}")
st.write(data.tail())

# Features for ML model
features = [[
    float(latest_data['Close']),
    float(latest_data['Volume']),
    float(latest_data['RSI']),
    float(latest_data['EMA20']),
    float(latest_data['EMA50']),
    float(latest_data['MACD']),
    float(latest_data['Histogram'])
]]

# ML Prediction

prediction = model.predict(features)
probability = model.predict_proba(features)
confidence = max(probability[0]*100)

#market summary
st.markdown("## 📌 Market Summary")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        label="💰 Current Price",
        value=f"₹ {latest_close:.2f}",
        delta=f"{percent_change:.2f}%"
    )

with col2:

    st.metric(
        label="🔥 RSI",
        value=f"{latest_data['RSI']:.2f}"
    )
    if latest_data['RSI'] > 70:

        st.warning("⚠️ Overbought")

    elif latest_data['RSI'] < 30:

        st.success("✅ Oversold")

    else:

        st.info("📊 Neutral RSI")

with col3:

    if prediction[0] == 1:

        st.metric(
            label="🤖 Prediction",
            value="UP"
        )

    else:

        st.metric(
            label="🤖 Prediction",
            value="DOWN"
        )

    if latest_data['EMA20'] > latest_data['EMA50']:

        st.success("📈 Bullish Trend")

    else:

        st.error("📉 Bearish Trend")

with col4:

    st.metric(
        label="🎯 Confidence",
        value=f"{confidence:.2f}%"
    )

# Bollinger bands
bollinger = BollingerBands(
    close=data['Close'].squeeze(),
    window=20,
    window_dev=2
)

data['Upper_Band'] = bollinger.bollinger_hband()

data['Lower_Band'] = bollinger.bollinger_lband()

data['Middle_Band'] = bollinger.bollinger_mavg()


# tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Technical Analysis",
    "🤖 ML Prediction",
    "🕯️ Candlestick Chart",
    "📰 Stock News",
    "⚖️ Stock Comparison"

])

with tab1:
# Closing Price Chart
# Create columns
    col1, col2 = st.columns(2)

# Closing Price Chart
    with col1:

        st.markdown("## 📈 Price + EMA Analysis")

        fig = plt.figure(figsize=(10,6))

        plt.plot(
        data['Close'].squeeze(),
        label='Close Price'
        )

        plt.plot(
        data['EMA20'],
        label='EMA20'
        )

        plt.plot(
        data['EMA50'],
        label='EMA50'
        )

        plt.title(f"{stock} Price with EMA")

        plt.xlabel("Date")

        plt.ylabel("Price")

        plt.legend()

        st.pyplot(fig)

# RSI Chart
    with col2:

        st.markdown(f"## 🔥 {stock} RSI Indicator")

        fig2 = plt.figure(figsize=(10,6))

        plt.plot(data['RSI'])

        plt.axhline(70, color='red', linestyle='--')

        plt.axhline(30, color='green', linestyle='--')

        plt.title("RSI Indicator")

        plt.xlabel("Date")

        plt.ylabel("RSI")

        st.pyplot(fig2)

# MACD Plot
    st.markdown("---")

    st.markdown(f"## 🚀 {stock} MACD Analysis")

    fig3 = plt.figure(figsize=(14,5))

    plt.plot(
        data['MACD'],
        label='MACD')

    plt.plot(
    data['Signal'],
    label='Signal')

    plt.bar(
        data.index,
        data['Histogram'],
        label='Histogram')

    plt.title("MACD Indicator")

    plt.xlabel("Date")

    plt.ylabel("MACD")

    plt.legend()

    st.pyplot(fig3)

    st.markdown("---")

    st.markdown(f"## 📊 {stock} Bollinger Bands Analysis")

    fig4 = plt.figure(figsize=(14,6))

    plt.plot(
        data['Close'],
        label='Close Price')

    plt.plot(
        data['Upper_Band'],
        label='Upper Band')

    plt.plot(
        data['Lower_Band'],
        label='Lower Band')

    plt.plot(
        data['Middle_Band'],
        label='Middle Band')

    plt.title("Bollinger Bands")

    plt.xlabel("Date")

    plt.ylabel("Price")

    plt.legend()

    st.pyplot(fig4)

# Display Prediction


with tab2:
    st.markdown("---")
    st.markdown("## 🤖 ML Prediction")

    if prediction[0] == 1:

        st.success("📈 Tomorrow Prediction: UP")
        st.info(f"Prediction Confidence :{confidence: .2f}%")

    else:

        st.error("📉 Tomorrow Prediction: DOWN")
        st.info(f"Prediction Confidence :{confidence: .2f}%")

    st.markdown("## 💡 Trading Recommendation")

    if prediction[0] == 1 and confidence > 60:

        st.success("✅ Recommendation: BUY")

    elif prediction[0] == 0 and confidence > 60:

        st.error("❌ Recommendation: SELL")

    else:

        st.warning("⚠️ Recommendation: HOLD")


with tab3:
    st.markdown("---")

    st.markdown("## 🕯️ Candlestick Chart")

    fig5 = go.Figure(data=[go.Candlestick(
        x=data.index,
        open=data['Open'],
        high=data['High'],
        low=data['Low'],
        close=data['Close'])
     ])

    fig5.update_layout(
        title=f"{stock} Candlestick Chart",
        xaxis_title="Date",
        yaxis_title="Price",
        height=600,
        template="plotly_dark"
    )
    st.plotly_chart(fig5)

with tab4:

    st.markdown("## 📰 Latest Stock News")

    if news:

        for article in news[:5]:

            title = article.get('title', 'No Title')

            publisher = article.get('publisher', 'Unknown Publisher')

            link = article.get('link', '')

            analysis = TextBlob(title)

            sentiment = analysis.sentiment.polarity

            st.subheader(title)

            st.write(f"📰 Publisher: {publisher}")

            if sentiment > 0:

                st.success("📈 Positive Sentiment")

            elif sentiment < 0:

                st.error("📉 Negative Sentiment")

            else:

                st.warning("⚖️ Neutral Sentiment")

            st.markdown(f"[Read Full Article]({link})")

            st.markdown("---")

    else:

        st.warning("No news available.")

with tab5:

    # Comparison stock
    compare_stock = st.text_input(
    "Compare With",
    "RELIANCE.NS"
    )

    # Data comparing
    compare_data = yf.download(
    compare_stock,
    period=period
    )

    # compare data
    compare_data = compare_data.dropna()
    
    if compare_data.empty:

        st.error("No comparison stock data found.")

        st.stop()

    if isinstance(compare_data.columns, pd.MultiIndex):
        compare_data.columns = compare_data.columns.get_level_values(0)


    # Normalize prices for comparison
    normalized_main = (
    data['Close'] / data['Close'].iloc[0]
    ) * 100

    normalized_compare = (
    compare_data['Close'] / compare_data['Close'].iloc[0]
    ) * 100

    st.markdown("## ⚖️ Stock Performance Comparison")

    fig6 = plt.figure(figsize=(14,6))

    plt.plot(
        normalized_main,
        label=stock
    )

    plt.plot(
        normalized_compare,
        label=compare_stock
    )

    plt.title("Normalized Stock Comparison")

    plt.xlabel("Date")

    plt.ylabel("Normalized Price")

    plt.legend()

    st.pyplot(fig6)

st.markdown("---")

st.caption(
    "Built with Streamlit, Machine Learning, and Financial Analytics"
)