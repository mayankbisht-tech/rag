from langchain.tools import tool
from tavily import TavilyClient
import os
from market_data import get_mock_prices, find_arbitrage_opportunities, format_opportunities
from vector_store import similarity_search
from config import SYMBOLS, ARBITRAGE_THRESHOLD


tavily_client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY", ""))


@tool
def web_search(query: str, max_results: int = 3) -> str:
    """Search the web for crypto news and market information."""
    results = tavily_client.search(query=query, max_results=max_results)
    return str(results)


@tool
def scan_arbitrage(threshold: float = ARBITRAGE_THRESHOLD) -> str:
    """Scan current market prices for arbitrage opportunities across exchanges."""
    prices = get_mock_prices(SYMBOLS)
    opps = find_arbitrage_opportunities(prices, threshold)
    return format_opportunities(opps)


@tool
def get_market_prices(symbol: str = "BTC/USDT") -> str:
    """Get current prices for a symbol across all tracked exchanges."""
    prices = get_mock_prices([symbol])
    if symbol not in prices:
        return f"Symbol {symbol} not found."
    return "\n".join([f"{ex}: {price}" for ex, price in prices[symbol].items()])


@tool
def query_knowledge_base(query: str) -> str:
    """Query the indexed knowledge base for trading strategies, concepts, or uploaded documents."""
    docs = similarity_search(query, k=3)
    if not docs:
        return "No relevant information found in knowledge base."
    return "\n\n".join([d.page_content for d in docs])


@tool
def calculate_profit(buy_price: float, sell_price: float, amount: float = 1.0, fee_pct: float = 0.1) -> str:
    """Calculate estimated profit for an arbitrage trade after fees."""
    gross = (sell_price - buy_price) * amount
    fees = (buy_price * amount * fee_pct / 100) + (sell_price * amount * fee_pct / 100)
    net = gross - fees
    return (
        f"Gross profit: ${gross:.2f} | Fees: ${fees:.2f} | Net profit: ${net:.2f} | "
        f"ROI: {(net / (buy_price * amount)) * 100:.4f}%"
    )


ALL_TOOLS = [web_search, scan_arbitrage, get_market_prices, query_knowledge_base, calculate_profit]
