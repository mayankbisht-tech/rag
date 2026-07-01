from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from tools import ALL_TOOLS
from config import GROQ_MODEL

SYSTEM_PROMPT = """You are an expert crypto arbitrage trading assistant backed by a knowledge base of trading books and research papers. You help users:
- Identify arbitrage opportunities across exchanges
- Analyze market conditions and price spreads
- Calculate potential profits after fees
- Explain trading strategies and concepts
- Search for relevant market news

You have access to a knowledge base containing books on algorithmic trading, high-frequency trading, arbitrage strategies, and market analysis. 
ALWAYS use the query_knowledge_base tool first when answering questions about trading concepts, strategies, or theory — the knowledge base contains detailed, authoritative information.
Use web_search for current news and real-time market events.
Be precise with numbers and always warn about risks."""


def build_agent():
    llm = init_chat_model(GROQ_MODEL)
    return llm.bind_tools(ALL_TOOLS)


def run_agent_loop(user_input: str, history: list) -> tuple[str, list]:
    agent = build_agent()
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + history + [HumanMessage(content=user_input)]

    try:
        response = agent.invoke(messages)
    except Exception as e:
        err_msg = f"Agent error: {str(e)}"
        updated_history = history + [HumanMessage(content=user_input), AIMessage(content=err_msg)]
        return err_msg, updated_history

    messages.append(response)

    max_iterations = 5
    iteration = 0
    while response.tool_calls and iteration < max_iterations:
        iteration += 1
        for tool_call in response.tool_calls:
            tool_fn = next((t for t in ALL_TOOLS if t.name == tool_call["name"]), None)
            if tool_fn:
                try:
                    result = tool_fn.invoke(tool_call)
                    messages.append(result)
                except Exception as e:
                    # Append a ToolMessage with the error so the model can recover
                    messages.append(ToolMessage(
                        content=f"Tool error: {str(e)}",
                        tool_call_id=tool_call["id"]
                    ))
            else:
                messages.append(ToolMessage(
                    content=f"Tool '{tool_call['name']}' not found.",
                    tool_call_id=tool_call["id"]
                ))
        try:
            response = agent.invoke(messages)
        except Exception as e:
            err_msg = f"Agent error during tool loop: {str(e)}"
            updated_history = history + [HumanMessage(content=user_input), AIMessage(content=err_msg)]
            return err_msg, updated_history
        messages.append(response)

    updated_history = history + [HumanMessage(content=user_input), response]
    return response.content, updated_history
