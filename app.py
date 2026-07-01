import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
from market_data import get_mock_prices, find_arbitrage_opportunities
from normal_agent import run_agent_loop
from deep_agent import run_deep_agent
from data_loader import load_and_index
from config import SYMBOLS, ARBITRAGE_THRESHOLD

st.set_page_config(page_title="Arbitrage Bot", page_icon="📈", layout="wide")

st.title("📈 Crypto Arbitrage Trading Bot")
st.caption("Powered by LangChain · LangGraph · DeepAgents")


# Auto-index knowledge base PDFs on first run
@st.cache_resource(show_spinner="Indexing knowledge base...")
def index_knowledge_base():
    kb_dir = os.path.join(os.path.dirname(__file__), "knowledge_base")
    indexed = 0
    for fname in os.listdir(kb_dir):
        if fname.endswith((".pdf", ".txt", ".csv")):
            fpath = os.path.join(kb_dir, fname)
            try:
                count = load_and_index(fpath)
                indexed += count
            except Exception as e:
                st.warning(f"Could not index {fname}: {e}")
    return indexed

total_chunks = index_knowledge_base()

tabs = st.tabs(["🔍 Market Scanner", "🤖 Normal Agent", "🧠 Deep Agent"])


with tabs[0]:
    st.header("Live Arbitrage Scanner")
    threshold = st.slider("Minimum spread threshold (%)", 0.1, 2.0, ARBITRAGE_THRESHOLD * 100, 0.05) / 100

    if st.button("Scan Markets"):
        with st.spinner("Scanning prices..."):
            prices = get_mock_prices(SYMBOLS)
            opps = find_arbitrage_opportunities(prices, threshold)

        st.subheader("Current Prices")
        for symbol, exchange_prices in prices.items():
            with st.expander(symbol):
                cols = st.columns(len(exchange_prices))
                for col, (ex, price) in zip(cols, exchange_prices.items()):
                    col.metric(ex.capitalize(), f"${price:,.2f}")

        st.subheader("Arbitrage Opportunities")
        if opps:
            for opp in opps:
                st.success(
                    f"**{opp['symbol']}** — Buy on **{opp['buy_exchange']}** @ ${opp['buy_price']:,.2f} "
                    f"→ Sell on **{opp['sell_exchange']}** @ ${opp['sell_price']:,.2f} | "
                    f"Spread: **{opp['spread_pct']}%**"
                )
        else:
            st.info("No opportunities above the threshold.")


with tabs[1]:
    st.header("Normal Agent")
    st.caption("ReAct-style agent with tools: scan markets, search web, calculate profit")

    if "normal_history" not in st.session_state:
        st.session_state.normal_history = []

    for msg in st.session_state.normal_history:
        role = "user" if msg.__class__.__name__ == "HumanMessage" else "assistant"
        st.chat_message(role).write(msg.content)

    user_input = st.chat_input("Ask the agent anything about arbitrage...")
    if user_input:
        st.chat_message("user").write(user_input)
        with st.spinner("Agent thinking..."):
            reply, st.session_state.normal_history = run_agent_loop(
                user_input, st.session_state.normal_history
            )
        st.chat_message("assistant").write(reply)

    if st.button("Clear Normal Agent History"):
        st.session_state.normal_history = []
        st.rerun()


with tabs[2]:
    st.header("Deep Research Agent")
    st.caption("Multi-step deep agent using Gemini — best for complex analysis and research tasks")

    deep_input = st.text_area("Enter your research query", height=120,
                               placeholder="e.g. Analyze current BTC/USDT arbitrage across exchanges and recommend a strategy")

    if st.button("Run Deep Agent"):
        with st.spinner("Deep agent researching... this may take a moment"):
            result = run_deep_agent(deep_input)
        st.markdown("### Result")
        st.write(result)
