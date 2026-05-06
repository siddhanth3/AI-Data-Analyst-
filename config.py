"""
config.py - Centralized Configuration Management
=================================================
Loads all settings from environment variables with sensible defaults.
Uses pydantic-settings for type safety and validation.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file if it exists
load_dotenv()


class Config:
    """Central configuration object for the AI Data Analyst system."""

    # ── LLM Provider (groq = free | openai = paid | gemini = free) ──────────
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq")

    # ── Groq Settings (FREE - https://console.groq.com) ──────────────────────
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama3-70b-8192")

    # ── Gemini Settings (FREE - https://aistudio.google.com) ─────────────────
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    # ── OpenAI Settings (optional paid alternative) ──────────────────────────
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-120b:free")

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o")

    # ── Shared LLM config ────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))

    @property
    def LLM_MODEL(self) -> str:
        """Return the active model name based on selected provider."""
        if self.LLM_PROVIDER == "openai":
            return self.OPENAI_MODEL
        elif self.LLM_PROVIDER == "openrouter":
            return self.OPENROUTER_MODEL
        elif self.LLM_PROVIDER == "gemini":
            return self.GEMINI_MODEL
        return self.GROQ_MODEL

    @property
    def ACTIVE_API_KEY(self) -> str:
        """Return the active API key based on selected provider."""
        if self.LLM_PROVIDER == "openai":
            return self.OPENAI_API_KEY
        elif self.LLM_PROVIDER == "openrouter":
            return self.OPENROUTER_API_KEY
        elif self.LLM_PROVIDER == "gemini":
            return self.GEMINI_API_KEY
        return self.GROQ_API_KEY

    # ── Backend ──────────────────────────────────────────────────────────────
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))

    # ── Paths ────────────────────────────────────────────────────────────────
    BASE_DIR: Path = Path(__file__).parent
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOAD_DIR: Path = DATA_DIR / "uploads"
    VECTOR_STORE_PATH: Path = BASE_DIR / "vector_store"
    REPORTS_DIR: Path = BASE_DIR / "reports"
    SQLITE_DB_PATH: Path = DATA_DIR / "analyst.db"

    # ── Vector Store ─────────────────────────────────────────────────────────
    VECTOR_STORE_TYPE: str = os.getenv("VECTOR_STORE_TYPE", "faiss")

    # ── Memory / Session ─────────────────────────────────────────────────────
    MAX_MEMORY_TURNS: int = int(os.getenv("MAX_MEMORY_TURNS", "20"))
    MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "3"))

    # ── Feature Flags ────────────────────────────────────────────────────────
    ENABLE_ANOMALY_DETECTION: bool = os.getenv("ENABLE_ANOMALY_DETECTION", "true").lower() == "true"
    ENABLE_PDF_EXPORT: bool = os.getenv("ENABLE_PDF_EXPORT", "true").lower() == "true"
    ENABLE_MULTI_DATASET: bool = os.getenv("ENABLE_MULTI_DATASET", "true").lower() == "true"

    # ── Few-Shot Examples for Vector Store ───────────────────────────────────
    FEW_SHOT_EXAMPLES = [
        {
            "question": "What are the top 5 products by revenue?",
            "sql": "SELECT product_name, SUM(revenue) as total_revenue FROM sales GROUP BY product_name ORDER BY total_revenue DESC LIMIT 5;"
        },
        {
            "question": "Which region has the worst performance?",
            "sql": "SELECT region, SUM(revenue) as total_revenue FROM sales GROUP BY region ORDER BY total_revenue ASC LIMIT 1;"
        },
        {
            "question": "Show monthly sales trend for last year",
            "sql": "SELECT strftime('%Y-%m', date) as month, SUM(revenue) as monthly_revenue FROM sales WHERE strftime('%Y', date) = strftime('%Y', 'now', '-1 year') GROUP BY month ORDER BY month;"
        },
        {
            "question": "What is the average order value by customer segment?",
            "sql": "SELECT customer_segment, AVG(order_value) as avg_order_value FROM orders GROUP BY customer_segment ORDER BY avg_order_value DESC;"
        },
        {
            "question": "Find customers who haven't purchased in 90 days",
            "sql": "SELECT customer_id, customer_name, MAX(purchase_date) as last_purchase FROM orders GROUP BY customer_id, customer_name HAVING julianday('now') - julianday(MAX(purchase_date)) > 90;"
        },
        {
            "question": "Which products have declining sales month over month?",
            "sql": "SELECT product_name, strftime('%Y-%m', date) as month, SUM(revenue) as revenue FROM sales GROUP BY product_name, month ORDER BY product_name, month;"
        },
        {
            "question": "Show distribution of sales across categories",
            "sql": "SELECT category, COUNT(*) as count, SUM(revenue) as total_revenue, ROUND(SUM(revenue) * 100.0 / (SELECT SUM(revenue) FROM sales), 2) as pct FROM sales GROUP BY category ORDER BY total_revenue DESC;"
        },
        {
            "question": "What are the anomalies in daily transactions?",
            "sql": "SELECT date, COUNT(*) as transactions, SUM(amount) as daily_total FROM transactions GROUP BY date ORDER BY daily_total DESC LIMIT 10;"
        },
    ]

    def ensure_directories(self):
        """Create all required directories if they don't exist."""
        for path in [self.DATA_DIR, self.UPLOAD_DIR, self.VECTOR_STORE_PATH, self.REPORTS_DIR]:
            path.mkdir(parents=True, exist_ok=True)

    def validate(self):
        """Validate critical configuration values."""
        if self.LLM_PROVIDER == "groq" and not self.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not set.\n"
                "Get a FREE key at: https://console.groq.com\n"
                "Then add it in the sidebar or create a .env file."
            )
        if self.LLM_PROVIDER == "gemini" and not self.GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is not set.\n"
                "Get a FREE key at: https://aistudio.google.com\n"
                "Then add it in the sidebar or create a .env file."
            )
        if self.LLM_PROVIDER == "openai" and not self.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is not set.\n"
                "Get a key at: https://platform.openai.com/api-keys"
            )
        if self.LLM_PROVIDER == "openrouter" and not self.OPENROUTER_API_KEY:
            raise ValueError(
                "OPENROUTER_API_KEY is not set.\n"
                "Get a key at: https://openrouter.ai/keys"
            )
        return True


# Singleton config instance
config = Config()
