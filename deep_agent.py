from langchain.chat_models import init_chat_model
from deepagents import create_deep_agent
from tools import ALL_TOOLS
from config import GEMINI_MODEL

SYSTEM_PROMPT = """You are a deep research arbitrage trading agent backed by a knowledge base of trading books and research papers. Your job is to:
- Conduct multi-step research on crypto arbitrage opportunities
- Analyze price discrepancies across multiple exchanges with thorough reasoning
- Research market news and correlate it with price movements
- Provide detailed trade plans with risk-adjusted profit calculations
- Reference and cite the knowledge base whenever discussing trading concepts, strategies, or theory

You have a query_knowledge_base tool that searches indexed books including:
- Risk-free Arbitrage strategies
- High-Frequency Trading techniques
- Successful Algorithmic Trading methods
- Technical and quantitative trading models

ALWAYS call query_knowledge_base at the start of your research to ground your analysis in the indexed literature.
Then use web_search for current market conditions, and scan_arbitrage for live price data.
Think step by step. Combine knowledge base insights with real-time data for a complete, well-cited response."""


def build_deep_agent():
    llm = init_chat_model(GEMINI_MODEL)
    return create_deep_agent(
        model=llm,
        tools=ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT
    )


def run_deep_agent(user_input: str) -> str:
    agent = build_deep_agent()
    result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
    messages = result.get("messages", [])
    for msg in reversed(messages):
        content = getattr(msg, "content", None)
        if content and isinstance(content, str) and content.strip():
            return content
    return "No response from deep agent."
