"""
agents.py - Multi-Step AI Agent Pipeline
==========================================
Implements the 7-step analyst agent workflow:

  1. IntentAgent      → Classify query intent
  2. PlannerAgent     → Build execution plan
  3. SQLAgent         → Generate SQL / Pandas code
  4. ExecutorAgent    → Execute & validate results
  5. VizAgent         → Select + build chart
  6. InsightAgent     → Generate deep data insights
  7. SuggestionAgent  → Propose follow-up questions

All agents share a common LLM client and use schema-aware prompting.
"""

import json
import re
from typing import Any, Optional

import pandas as pd
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_not_exception_type

from config import config
from memory import ConversationMemory


# ── Base Agent ────────────────────────────────────────────────────────────────

class BaseAgent:
    """Shared LLM client and retry-wrapped completion method."""

    def __init__(self, client: OpenAI, model: str = None):
        self.client = client
        self.model = model or config.LLM_MODEL

    @retry(
        stop=stop_after_attempt(3), 
        wait=wait_exponential(min=1, max=10),
        retry=retry_if_not_exception_type(ValueError)
    )
    def _complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = None,
        response_format: str = "text",
        max_tokens: int = None,
    ) -> str:
        """
        Call LLM with retry. Does NOT send response_format to the API
        because Groq Llama-3 doesn't support json_object mode reliably.
        JSON is extracted from raw text via _extract_json() instead.
        """
        temp = temperature if temperature is not None else config.LLM_TEMPERATURE
        if temp == 0.0:
            temp = 0.01  # Groq throws 400 BadRequest if temperature is exactly 0

        kwargs = dict(
            model=self.model,
            temperature=temp,
            max_tokens=max_tokens or config.LLM_MAX_TOKENS,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
        )
        try:
            if config.LLM_PROVIDER == "gemini":
                # Bypass OpenAI compatibility layer for Gemini (it causes 404s for some keys/models)
                import requests
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={config.GEMINI_API_KEY}"
                payload = {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {
                        "temperature": temp,
                        "maxOutputTokens": max_tokens or config.LLM_MAX_TOKENS
                    }
                }
                response = requests.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
                try:
                    return data["candidates"][0]["content"]["parts"][0]["text"].strip()
                except (KeyError, IndexError):
                    raise ValueError(f"Unexpected response structure from Gemini: {data}")
            else:
                # Use OpenAI SDK for Groq and OpenAI
                resp = self.client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content.strip()
        except Exception as e:
            # Handle Gemini transient errors to allow @retry to work
            if config.LLM_PROVIDER == "gemini" and hasattr(e, 'response') and e.response is not None:
                status_code = e.response.status_code
                
                # Transient errors that SHOULD be retried: 429, 500, 502, 503, 504
                if status_code in [429, 500, 502, 503, 504]:
                    print(f"Transient Gemini API Error ({status_code}). Retrying...")
                    raise e # Let tenacity handle the retry
                
                # Permanent errors: 400, 401, 403, 404
                try:
                    err_data = e.response.json()
                    err_msg = err_data.get("error", {}).get("message", e.response.text)
                    raise ValueError(f"Gemini API Error: {err_msg}")
                except Exception:
                    if not isinstance(e, ValueError):
                        raise ValueError(f"Gemini API Error: {e.response.text}")
                    raise e
            
            if hasattr(e, 'response') and hasattr(e.response, 'text'):
                print(f"LLM API Error: {e}")
                print(f"Response Body: {e.response.text}")
            else:
                print(f"LLM API Error: {e}")
            raise e

    @staticmethod
    def _extract_json(text: str) -> dict:
        """
        Robustly extract a JSON object from LLM output.
        Handles: raw JSON, ```json fences, JSON embedded in prose.
        """
        # 1. Try direct parse
        try:
            return json.loads(text)
        except Exception:
            pass

        # 2. Strip markdown code fences
        fenced = re.sub(r"```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        fenced = re.sub(r"```", "", fenced).strip()
        try:
            return json.loads(fenced)
        except Exception:
            pass

        # 3. Find first {...} block in the text
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass

        return {}


# ── 1. Intent Agent ───────────────────────────────────────────────────────────

class IntentAgent(BaseAgent):
    """
    Classifies the user's query into a structured intent:
    - aggregation, trend, distribution, comparison, anomaly,
      top_n, correlation, drill_down, general, unknown
    """

    SYSTEM = """You are an expert data analyst query classifier.
Your job is to identify the intent of a natural language question about data.

Classify into one of:
- aggregation: sum, count, average of a metric
- trend: change over time, growth, decline
- distribution: spread, histogram, range of values
- comparison: comparing groups, categories, regions
- top_n: finding best/worst/top/bottom N items
- correlation: relationship between two variables
- anomaly: outliers, unexpected values, unusual patterns
- drill_down: deeper look into a specific subset
- general: broad overview or summary
- unknown: cannot determine

Return JSON with keys: intent, confidence (0-1), reasoning, ambiguous_terms (list)"""

    def classify(self, question: str, schema_context: str, history_context: str) -> dict:
        prompt = f"""Schema:
{schema_context}

Recent conversation:
{history_context}

User question: "{question}"

Classify the intent and identify any ambiguous terms that need interpretation."""

        try:
            resp = self._complete(self.SYSTEM, prompt, response_format="json", temperature=0.0)
            result = self._extract_json(resp)
            if not result:
                return {"intent": "general", "confidence": 0.5, "reasoning": "Fallback", "ambiguous_terms": []}
            return result
        except Exception:
            return {"intent": "general", "confidence": 0.5, "reasoning": "Fallback", "ambiguous_terms": []}


# ── 2. Planner Agent ──────────────────────────────────────────────────────────

class PlannerAgent(BaseAgent):
    """
    Creates a detailed execution plan for answering a query.
    Decides whether to use SQL, Pandas, or hybrid approach.
    Resolves ambiguous terms in context of the schema.
    """

    SYSTEM = """You are a data analysis planning expert.
Given a query intent and schema, create a precise execution plan.

Determine:
1. Approach: "sql" or "pandas" (prefer SQL for aggregations/filters, pandas for complex transforms)
2. Resolve ambiguities: e.g., "bad performance" → lowest revenue, "recent" → last 30 days
3. List the analytical steps needed
4. Identify which columns are needed

Return JSON with:
{
  "approach": "sql" | "pandas",
  "resolved_query": "precise, unambiguous version of the query",
  "steps": ["step1", "step2", ...],
  "columns_needed": ["col1", "col2"],
  "filters": {"column": "condition"},
  "groupby": ["col1"],
  "metrics": ["SUM(revenue)", "COUNT(*)"],
  "order_by": "column DESC",
  "limit": null
}"""

    def plan(self, question: str, intent: dict, schema_context: str, few_shots: str, history_context: str) -> dict:
        prompt = f"""Schema:
{schema_context}

Intent Classification:
{json.dumps(intent, indent=2)}

{few_shots}

Recent conversation:
{history_context}

User question: "{question}"

Create a detailed execution plan."""

        try:
            resp = self._complete(self.SYSTEM, prompt, response_format="json", temperature=0.0)
            result = self._extract_json(resp)
            if result:
                return result
            # fallback plan
            raise ValueError("Empty JSON")
        except Exception as e:
            return {
                "approach": "sql",
                "resolved_query": question,
                "steps": ["Execute query directly"],
                "columns_needed": [],
                "filters": {},
                "groupby": [],
                "metrics": ["*"],
                "order_by": None,
                "limit": 100,
            }


# ── 3. SQL Agent ──────────────────────────────────────────────────────────────

class SQLAgent(BaseAgent):
    """
    Generates accurate, schema-aware SQL queries.
    Supports self-correction on syntax errors.
    """

    SYSTEM = """You are an expert SQL engineer specializing in SQLite.
Generate precise, correct SQL queries based on the schema and plan provided.

Rules:
1. ONLY generate SELECT statements - never INSERT, UPDATE, DELETE, DROP
2. Always qualify column names if joining tables
3. Use SQLite-compatible functions: strftime(), julianday(), etc.
4. Add appropriate LIMIT if result could be very large (> 1000 rows)
5. Add meaningful aliases to all computed columns
6. Handle NULL values with COALESCE or IS NOT NULL filters where relevant
7. Return ONLY the SQL query, no explanation, no markdown fences"""

    CORRECTION_SYSTEM = """You are a SQL debugging expert.
A SQL query failed with an error. Fix the query to resolve the error.

Return ONLY the corrected SQL query, nothing else."""

    def generate(
        self,
        question: str,
        plan: dict,
        schema_context: str,
        few_shots: str,
        table_name: str,
        sample_rows: list[dict],
    ) -> str:
        """Generate SQL from the execution plan."""
        sample_str = json.dumps(sample_rows, default=str, indent=2) if sample_rows else "N/A"
        prompt = f"""Schema:
{schema_context}

Main table: {table_name}

Sample rows (for reference):
{sample_str}

{few_shots}

Execution Plan:
{json.dumps(plan, indent=2)}

Original question: "{question}"
Resolved question: "{plan.get('resolved_query', question)}"

Generate the SQLite SELECT query:"""

        return self._complete(self.SYSTEM, prompt, temperature=0.0)

    def correct(self, sql: str, error: str, schema_context: str) -> str:
        """Self-correct a failing SQL query."""
        prompt = f"""Schema:
{schema_context}

Failed SQL:
{sql}

Error message:
{error}

Generate the corrected SQL query:"""

        return self._complete(self.CORRECTION_SYSTEM, prompt, temperature=0.0)

    @staticmethod
    def clean_sql(raw: str) -> str:
        """Strip markdown fences and extra whitespace from LLM SQL output."""
        # Remove ```sql ... ``` fences
        cleaned = re.sub(r"```(?:sql)?\s*", "", raw, flags=re.IGNORECASE)
        cleaned = re.sub(r"```", "", cleaned)
        return cleaned.strip().rstrip(";")


# ── 4. Executor Agent ─────────────────────────────────────────────────────────

class ExecutorAgent:
    """
    Executes SQL/Pandas code with automatic retry and self-correction.
    Tracks execution errors and reports them clearly.
    """

    def __init__(self, db, sql_agent: SQLAgent, max_retries: int = 3):
        self.db = db
        self.sql_agent = sql_agent
        self.max_retries = max_retries

    def execute(
        self,
        sql: str,
        plan: dict,
        schema_context: str,
        question: str,
    ) -> tuple[pd.DataFrame, str, list[str]]:
        """
        Execute SQL with automatic error recovery.

        Returns:
            (result_df, final_sql, error_log)
        """
        current_sql = SQLAgent.clean_sql(sql)
        errors = []

        for attempt in range(1, self.max_retries + 1):
            try:
                result_df = self.db.execute_sql(current_sql)
                return result_df, current_sql, errors
            except Exception as e:
                error_msg = str(e)
                errors.append(f"Attempt {attempt}: {error_msg}")

                if attempt < self.max_retries:
                    # Self-correct using the SQL agent
                    corrected = self.sql_agent.correct(current_sql, error_msg, schema_context)
                    current_sql = SQLAgent.clean_sql(corrected)

        # All retries failed — return empty DataFrame with error info
        return pd.DataFrame(), current_sql, errors


# ── 5. Visualization Agent ────────────────────────────────────────────────────

class VizAgent(BaseAgent):
    """
    Intelligently selects the best chart type based on:
    - Query intent
    - Data shape (rows, columns, dtypes)
    - Column semantics
    """

    CHART_RULES = {
        "trend": "line",
        "distribution": "histogram",
        "comparison": "bar",
        "top_n": "bar",
        "correlation": "scatter",
        "aggregation": "bar",
        "drill_down": "bar",
        "anomaly": "scatter",
        "general": "table",
    }

    def select_chart_type(
        self,
        intent: str,
        df: pd.DataFrame,
        plan: dict,
    ) -> dict:
        """
        Determine chart type and axis mappings from data.

        Returns:
            {type, x_col, y_col, color_col, title, description}
        """
        if df is None or df.empty:
            return {"type": "table", "x_col": None, "y_col": None}

        cols = df.columns.tolist()
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        datetime_cols = df.select_dtypes(include=["datetime"]).columns.tolist()

        # Rule-based chart selection
        chart_type = self.CHART_RULES.get(intent, "bar")

        # Override based on data shape
        if len(datetime_cols) > 0 and len(numeric_cols) > 0:
            chart_type = "line"
        elif df.shape[0] == 1:
            chart_type = "table"
        elif len(numeric_cols) >= 2 and intent == "correlation":
            chart_type = "scatter"
        elif intent == "distribution" and len(numeric_cols) > 0:
            chart_type = "histogram"

        # Determine axis assignments
        x_col = None
        y_col = None
        color_col = None

        if chart_type == "line":
            x_col = datetime_cols[0] if datetime_cols else (categorical_cols[0] if categorical_cols else cols[0])
            y_col = numeric_cols[0] if numeric_cols else cols[-1]
        elif chart_type in ["bar", "top_n"]:
            x_col = categorical_cols[0] if categorical_cols else cols[0]
            y_col = numeric_cols[0] if numeric_cols else cols[-1]
            if len(categorical_cols) > 1:
                color_col = categorical_cols[1]
        elif chart_type == "scatter":
            x_col = numeric_cols[0] if len(numeric_cols) > 0 else cols[0]
            y_col = numeric_cols[1] if len(numeric_cols) > 1 else cols[-1]
            if categorical_cols:
                color_col = categorical_cols[0]
        elif chart_type == "histogram":
            x_col = numeric_cols[0] if numeric_cols else cols[0]

        return {
            "type": chart_type,
            "x_col": x_col,
            "y_col": y_col,
            "color_col": color_col,
            "columns": cols,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
        }


# ── 6. Insight Agent ──────────────────────────────────────────────────────────

class InsightAgent(BaseAgent):
    """
    Generates deep, quantitative, analyst-quality insights.
    Avoids generic outputs — every insight must include specific numbers,
    trends, and causal reasoning.
    """

    SYSTEM = """You are a senior data analyst at a top consulting firm.
Your job is to generate concise, precise, quantitative insights from query results.

STRICT RULES:
1. Always include specific numbers: percentages, absolute values, comparisons
2. Explain the business meaning briefly, not as long theory
3. Highlight anomalies and outliers with exact values only when relevant
4. Compare against averages, benchmarks, or previous periods where possible
5. Use confident, professional language — avoid hedging
6. Do not use markdown symbols such as #, ##, **, *, or bullet-only fragments
7. Write in clean business prose with numbered insight labels: Insight 1, Insight 2, Insight 3
8. Keep the full answer under 130 words

BAD (never do this):
❌ "Sales increased significantly"
❌ "There are some outliers in the data"

GOOD (always do this):
✅ "Revenue surged 34.2% in Q4 ($2.1M vs $1.57M in Q3), driven by a spike in Electronics category (+67%)"
✅ "Customer segment 'Enterprise' has a 3.4x higher order value ($8,200) vs 'SMB' ($2,400), yet represents only 12% of transaction volume"

Generate 2-3 insights. Each insight must include:
- A short plain-text headline without markdown
- Supporting numbers with totals, percentages, averages, or ratios
- One short explanation or implication in complete sentences"""

    def generate(
        self,
        question: str,
        sql: str,
        df: pd.DataFrame,
        intent: str,
        history_context: str,
    ) -> str:
        """Generate insights from query results."""
        if df is None or df.empty:
            return "⚠️ No data returned for this query. Please try a different question."

        # Prepare data summary for LLM
        data_summary = self._summarize_data(df)

        prompt = f"""Question asked: "{question}"
Intent: {intent}

SQL executed:
{sql or 'N/A'}

Query results ({df.shape[0]} rows × {df.shape[1]} columns):
{data_summary}

Recent conversation context:
{history_context}

Generate concise, quantitative analyst insights about these results.
Use plain text only. Do not use markdown headings, bold markers, or star symbols.
Limit the response to 2-3 numbered insights and under 130 words total."""

        return self._complete(self.SYSTEM, prompt, temperature=0.25, max_tokens=420)

    def _summarize_data(self, df: pd.DataFrame) -> str:
        """Create a compact data summary for the LLM context window."""
        lines = []
        lines.append(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
        lines.append(f"Columns: {list(df.columns)}")

        # Show first 15 rows
        lines.append("\nData (first 15 rows):")
        lines.append(df.head(15).to_string(index=False))

        # Add numeric summary
        numeric_cols = df.select_dtypes(include=["number"]).columns
        if len(numeric_cols) > 0:
            lines.append("\nNumeric summary:")
            lines.append(df[numeric_cols].describe().round(2).to_string())

        return "\n".join(lines)


# ── 7. Suggestion Agent ───────────────────────────────────────────────────────

class SuggestionAgent(BaseAgent):
    """
    Proposes 3 intelligent follow-up questions that:
    - Dig deeper into the current results
    - Explore related dimensions
    - Challenge assumptions or find exceptions
    """

    SYSTEM = """You are a data analysis mentor guiding a junior analyst.
After reviewing a query result, suggest 3 follow-up questions that:

1. Go DEEPER into the current finding (drill down)
2. Compare with a different dimension or time period
3. Find an EXCEPTION or ANOMALY to investigate

Rules:
- Questions must be specific, not generic
- Reference actual column names and values from the schema
- Each question should unlock a new insight
- Questions should be natural language, conversational

Return JSON: {"suggestions": ["question1", "question2", "question3"]}"""

    def suggest(
        self,
        question: str,
        intent: str,
        df: pd.DataFrame,
        schema_context: str,
        insights: str,
    ) -> list[str]:
        """Generate 3 follow-up question suggestions."""
        data_preview = df.head(5).to_string(index=False) if df is not None and not df.empty else "No data"

        prompt = f"""Schema:
{schema_context}

Original question: "{question}"
Intent: {intent}

Result preview:
{data_preview}

Insights generated:
{insights[:500]}

Suggest 3 specific follow-up questions."""

        try:
            resp = self._complete(self.SYSTEM, prompt, response_format="json", temperature=0.7)
            result = self._extract_json(resp)
            suggestions = result.get("suggestions", [])
            if suggestions:
                return suggestions[:3]
            return self._fallback_suggestions(intent, schema_context)
        except Exception:
            return self._fallback_suggestions(intent, schema_context)

    def _fallback_suggestions(self, intent: str, schema_context: str) -> list[str]:
        fallbacks = {
            "aggregation": [
                "How does this break down by month?",
                "Which category contributes the most?",
                "How has this changed compared to last period?",
            ],
            "trend": [
                "What drove the biggest spike in this trend?",
                "Which segment is growing fastest?",
                "Is this trend consistent across all regions?",
            ],
            "top_n": [
                "What do the bottom performers have in common?",
                "How does the #1 compare to the average?",
                "Has this ranking changed over time?",
            ],
        }
        return fallbacks.get(intent, [
            "Can you break this down by another dimension?",
            "What's the trend over the last 6 months?",
            "Are there any outliers in this data?",
        ])
