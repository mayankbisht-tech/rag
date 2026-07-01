import random
from typing import Dict, List
from config import SYMBOLS


def get_mock_prices(symbols: List[str] = SYMBOLS) -> Dict[str, Dict[str, float]]:
    base_prices = {
        "BTC/USDT": 65000,
        "ETH/USDT": 3500,
        "BNB/USDT": 600,
    }
    exchanges = ["binance", "kraken", "coinbase"]
    result = {}
    for symbol in symbols:
        base = base_prices.get(symbol, 100)
        result[symbol] = {
            ex: round(base * (1 + random.uniform(-0.01, 0.01)), 2)
            for ex in exchanges
        }
    return result


def find_arbitrage_opportunities(prices: Dict[str, Dict[str, float]], threshold: float = 0.005) -> List[Dict]:
    opportunities = []
    for symbol, exchange_prices in prices.items():
        exchanges = list(exchange_prices.keys())
        for i in range(len(exchanges)):
            for j in range(len(exchanges)):
                if i == j:
                    continue
                buy_ex = exchanges[i]
                sell_ex = exchanges[j]
                buy_price = exchange_prices[buy_ex]
                sell_price = exchange_prices[sell_ex]
                spread = (sell_price - buy_price) / buy_price
                if spread > threshold:
                    opportunities.append({
                        "symbol": symbol,
                        "buy_exchange": buy_ex,
                        "sell_exchange": sell_ex,
                        "buy_price": buy_price,
                        "sell_price": sell_price,
                        "spread_pct": round(spread * 100, 4),
                    })
    return sorted(opportunities, key=lambda x: x["spread_pct"], reverse=True)


def format_opportunities(opportunities: List[Dict]) -> str:
    if not opportunities:
        return "No arbitrage opportunities found above the threshold."
    lines = []
    for opp in opportunities:
        lines.append(
            f"{opp['symbol']}: Buy on {opp['buy_exchange']} @ {opp['buy_price']} "
            f"-> Sell on {opp['sell_exchange']} @ {opp['sell_price']} "
            f"| Spread: {opp['spread_pct']}%"
        )
    return "\n".join(lines)
