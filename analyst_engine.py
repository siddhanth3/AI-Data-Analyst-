"""
analyst_engine.py - Master Orchestrator
========================================
Coordinates all agents into a single, cohesive analyst pipeline.
This is the single entry point for query processing.

Pipeline:
  query → IntentAgent → PlannerAgent → SQLAgent → ExecutorAgent
        → VizAgent → InsightAgent → SuggestionAgent → response
"""

import traceback
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
from openai import OpenAI  # Groq also uses OpenAI-compatible client

from agents import (
    IntentAgent, PlannerAgent, SQLAgent,
    ExecutorAgent, VizAgent, InsightAgent, SuggestionAgent,
)
from chart_engine import ChartEngine
from config import config
from database import DatasetDatabase
from memory import ConversationMemory
from vector_store import VectorStore

import plotly.graph_objects as go


@dataclass
class AnalystResponse:
    """Structured response from the analyst pipeline."""
    question: str
    intent: str
    resolved_query: str
    sql: Optional[str]
    pandas_code: Optional[str]
    result_df: Optional[pd.DataFrame]
    chart: Optional[go.Figure]
    chart_type: str
    insights: str
    suggestions: list[str]
    execution_errors: list[str]
    success: bool
    row_count: int = 0
    col_count: int = 0

    def __post_init__(self):
        if self.result_df is not None and not self.result_df.empty:
            self.row_count = len(self.result_df)
            self.col_count = len(self.result_df.columns)


class AnalystEngine:
    """
    Master orchestrator that coordinates all AI agents into a
    complete data analyst pipeline with memory and self-correction.
    """

    def __init__(self):
        # Validate config (raises if API key is missing)
        config.validate()
        config.ensure_directories()

        # Build LLM client (Groq = free, OpenAI = paid)
        self.client = self._build_client()

        # Initialize all agents
        self.intent_agent = IntentAgent(self.client)
        self.planner_agent = PlannerAgent(self.client)
        self.sql_agent = SQLAgent(self.client)
        self.viz_agent = VizAgent(self.client)
        self.insight_agent = InsightAgent(self.client)
        self.suggestion_agent = SuggestionAgent(self.client)

        # Initialize infrastructure
        self.db = DatasetDatabase()
        self.memory = ConversationMemory(max_turns=config.MAX_MEMORY_TURNS)
        self.vector_store = VectorStore()
        self.chart_engine = ChartEngine()

        # Try loading persisted vector store; build from examples if missing
        if not self.vector_store.load():
            self.vector_store.build_from_examples(config.FEW_SHOT_EXAMPLES)

        # Executor uses sql_agent for self-correction
        self.executor = ExecutorAgent(self.db, self.sql_agent, max_retries=config.MAX_RETRIES)

        self._active_profile = None  # DataProfiler output
        self._active_df: Optional[pd.DataFrame] = None  # raw DataFrame

    # ── Client Factory ────────────────────────────────────────────────────────

    @staticmethod
    def _build_client() -> OpenAI:
        """
        Build an OpenAI-compatible client.
        - Groq: free, uses base_url = https://api.groq.com/openai/v1
        - Gemini: free, uses base_url = https://generativelanguage.googleapis.com/v1beta/openai/
        - OpenAI: paid, default base_url
        """
        if config.LLM_PROVIDER == "groq":
            return OpenAI(
                api_key=config.GROQ_API_KEY,
                base_url="https://api.groq.com/openai/v1",
            )
        elif config.LLM_PROVIDER == "gemini":
            return OpenAI(
                api_key=config.GEMINI_API_KEY,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            )
        elif config.LLM_PROVIDER == "openrouter":
            return OpenAI(
                api_key=config.OPENROUTER_API_KEY,
                base_url="https://openrouter.ai/api/v1",
                default_headers={
                    "HTTP-Referer": "http://127.0.0.1:8501",
                    "X-Title": "AI Data Analyst",
                },
            )
        # Default: OpenAI
        return OpenAI(api_key=config.OPENAI_API_KEY)

    # ── Dataset Loading ───────────────────────────────────────────────────────

    def load_dataset(self, df: pd.DataFrame, name: str) -> dict:
        """
        Ingest a DataFrame into the system:
          1. Load into SQLite
          2. Profile the dataset
          3. Update memory context
          4. Rebuild schema context

        Returns the full data profile dict.
        """
        from data_profiler import DataProfiler

        # Load into SQLite
        meta = self.db.load_dataframe(df, name)
        self._active_df = df
        self.memory.set_active_dataset(name, meta["table_name"])

        # Profile
        profiler = DataProfiler(df, dataset_name=meta["table_name"])
        self._active_profile = profiler.full_profile()
        self._active_profile["_schema_description"] = profiler.schema_description()

        return self._active_profile

    # ── Main Query Pipeline ───────────────────────────────────────────────────

    def query(self, question: str) -> AnalystResponse:
        """
        Full 7-step analyst pipeline for a natural language question.

        Args:
            question: The user's natural language query.

        Returns:
            AnalystResponse with all pipeline outputs.
        """
        if not self.memory.active_table:
            return AnalystResponse(
                question=question,
                intent="error",
                resolved_query=question,
                sql=None,
                pandas_code=None,
                result_df=None,
                chart=None,
                chart_type="none",
                insights="⚠️ Please upload a dataset first before asking questions.",
                suggestions=["Upload a CSV file to get started"],
                execution_errors=["No dataset loaded"],
                success=False,
            )

        table_name = self.memory.active_table
        schema_context = self._get_schema_context()
        history_context = self.memory.get_recent_context(n=5)

        # ── Step 1: Intent Classification ────────────────────────────────────
        intent_result = self.intent_agent.classify(question, schema_context, history_context)
        intent = intent_result.get("intent", "general")

        # ── Step 2: Follow-up Detection ──────────────────────────────────────
        followup = self.memory.detect_followup_references(question)

        # ── Step 3: Few-Shot Retrieval ────────────────────────────────────────
        few_shots = self.vector_store.retrieve_few_shots(question, k=3)

        # ── Step 4: Planning ─────────────────────────────────────────────────
        plan = self.planner_agent.plan(
            question=question,
            intent=intent_result,
            schema_context=schema_context,
            few_shots=few_shots,
            history_context=history_context,
        )

        # ── Step 5: SQL Generation ────────────────────────────────────────────
        sample_rows = self.db.get_sample_rows(table_name, n=3)
        raw_sql = self.sql_agent.generate(
            question=question,
            plan=plan,
            schema_context=schema_context,
            few_shots=few_shots,
            table_name=table_name,
            sample_rows=sample_rows,
        )

        # Enrich SQL with follow-up context if applicable
        if followup["references_previous"] and followup["previous_sql"]:
            raw_sql = self._enrich_with_context(raw_sql, followup, plan)

        # ── Step 6: Execution with Self-Correction ────────────────────────────
        result_df, final_sql, errors = self.executor.execute(
            sql=raw_sql,
            plan=plan,
            schema_context=schema_context,
            question=question,
        )

        success = result_df is not None and not result_df.empty and not errors

        # ── Step 7: Visualization ─────────────────────────────────────────────
        chart_config = self.viz_agent.select_chart_type(intent, result_df, plan)
        chart = None
        if success:
            chart = self.chart_engine.build(result_df, chart_config, title=plan.get("resolved_query", question))

        # ── Step 8: Insight Generation ────────────────────────────────────────
        insights = self.insight_agent.generate(
            question=question,
            sql=final_sql,
            df=result_df,
            intent=intent,
            history_context=history_context,
        )

        # ── Step 9: Follow-up Suggestions ────────────────────────────────────
        suggestions = self.suggestion_agent.suggest(
            question=question,
            intent=intent,
            df=result_df,
            schema_context=schema_context,
            insights=insights,
        )

        # ── Memory Recording ──────────────────────────────────────────────────
        result_summary = self._build_result_summary(result_df, intent)
        self.memory.add_turn(
            question=question,
            intent=intent,
            sql=final_sql,
            result_summary=result_summary,
            result_shape=(len(result_df), len(result_df.columns)) if result_df is not None and not result_df.empty else None,
            chart_type=chart_config.get("type"),
            insights=insights,
            suggestions=suggestions,
            error=str(errors) if errors else None,
        )

        # ── Store Successful Query in Vector Store ────────────────────────────
        if success and final_sql:
            self.vector_store.record_successful_query(question, final_sql)

        return AnalystResponse(
            question=question,
            intent=intent,
            resolved_query=plan.get("resolved_query", question),
            sql=final_sql,
            pandas_code=None,
            result_df=result_df,
            chart=chart,
            chart_type=chart_config.get("type", "bar"),
            insights=insights,
            suggestions=suggestions,
            execution_errors=errors,
            success=success,
        )

    # ── Helper Methods ────────────────────────────────────────────────────────

    def _get_schema_context(self) -> str:
        """Build combined schema context string for LLM prompts."""
        sql_schema = self.db.get_all_schemas()
        if self._active_profile:
            return self._active_profile.get("_schema_description", sql_schema) + "\n\n" + sql_schema
        return sql_schema

    def _build_result_summary(self, df: Optional[pd.DataFrame], intent: str) -> str:
        """Build a compact summary of query results for memory."""
        if df is None or df.empty:
            return "No results returned"
        numeric_cols = df.select_dtypes(include=["number"]).columns
        summary_parts = [f"{len(df)} rows × {len(df.columns)} cols"]
        for col in numeric_cols[:3]:
            total = df[col].sum()
            avg = df[col].mean()
            summary_parts.append(f"{col}: total={total:.2f}, avg={avg:.2f}")
        return " | ".join(summary_parts)

    def _enrich_with_context(self, sql: str, followup: dict, plan: dict) -> str:
        """
        When a follow-up references previous results, optionally
        inject the previous SQL as a CTE or subquery.
        (Simple implementation — the SQL agent handles complex cases.)
        """
        return sql  # SQL agent already sees history_context in prompt

    def record_feedback(self, turn_id: int, feedback: str):
        """Record user feedback on a response."""
        self.memory.record_feedback(turn_id, feedback)

    def get_session_export(self) -> dict:
        """Export the full session for download."""
        return self.memory.export_session()

    @property
    def active_profile(self) -> Optional[dict]:
        return self._active_profile

    @property
    def is_ready(self) -> bool:
        """True if a dataset has been loaded."""
        return self.memory.active_table is not None

    def reset_session(self):
        """Clear conversation memory (but keep loaded dataset)."""
        self.memory.clear()
