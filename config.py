import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

# Only set if value exists — avoids crashing on missing keys
for key in ["GROQ_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY",
            "EXCHANGE_API_KEY", "EXCHANGE_SECRET", "LANGSMITH_API_KEY"]:
    val = os.getenv(key)
    if val:
        os.environ[key] = val
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "arbitrage-bot"

GROQ_MODEL = "groq:qwen/qwen3-32b"
GEMINI_MODEL = "google_genai:gemini-2.5-flash"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "models/embedding-001"

CHROMA_PATH = "./data/chroma_db"

ARBITRAGE_THRESHOLD = 0.005
MAX_POSITION_SIZE = 1000
SYMBOLS = ["BTC/USDT", "ETH/USDT", "BNB/USDT"]
