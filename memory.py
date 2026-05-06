"""
memory.py - Conversational Memory Manager
==========================================
Maintains session-level conversation history and result memory
to support context-aware follow-up queries like:
  "Compare with previous result"
  "Drill down into Q4"
  "Show the same for another region"
"""

import json
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


@dataclass
class Turn:
    """A single conversation turn (user question + analyst response)."""
    turn_id: int
    timestamp: str
    question: str
    intent: str
    sql: Optional[str]
    pandas_code: Optional[str]
    result_summary: str          # short textual summary for follow-up context
    result_shape: Optional[tuple]  # (rows, cols) of result DataFrame
    chart_type: Optional[str]
    insights: str
    suggestions: list[str]
    error: Optional[str] = None
    feedback: Optional[str] = None  # user feedback: "thumbs_up" | "thumbs_down"

    def to_context_str(self) -> str:
        """Format turn as a compact LLM context string."""
        lines = [
            f"[Turn {self.turn_id}] Q: {self.question}",
            f"  Intent: {self.intent}",
        ]
        if self.sql:
            lines.append(f"  SQL: {self.sql[:200]}{'...' if len(self.sql) > 200 else ''}")
        lines.append(f"  Result: {self.result_summary}")
        return "\n".join(lines)


class ConversationMemory:
    """
    Ring-buffer conversation history with result diffing and
    semantic context formatting for LLM prompts.
    """

    def __init__(self, max_turns: int = 20):
        self.max_turns = max_turns
        self._turns: deque[Turn] = deque(maxlen=max_turns)
        self._turn_counter = 0
        self._active_dataset: Optional[str] = None
        self._active_table: Optional[str] = None

    # ── Turn Management ───────────────────────────────────────────────────────

    def add_turn(
        self,
        question: str,
        intent: str = "unknown",
        sql: Optional[str] = None,
        pandas_code: Optional[str] = None,
        result_summary: str = "",
        result_shape: Optional[tuple] = None,
        chart_type: Optional[str] = None,
        insights: str = "",
        suggestions: Optional[list] = None,
        error: Optional[str] = None,
    ) -> Turn:
        """Record a new conversation turn and return the Turn object."""
        self._turn_counter += 1
        turn = Turn(
            turn_id=self._turn_counter,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            question=question,
            intent=intent,
            sql=sql,
            pandas_code=pandas_code,
            result_summary=result_summary,
            result_shape=result_shape,
            chart_type=chart_type,
            insights=insights,
            suggestions=suggestions or [],
            error=error,
        )
        self._turns.append(turn)
        return turn

    def record_feedback(self, turn_id: int, feedback: str):
        """Attach user feedback to a turn."""
        for turn in self._turns:
            if turn.turn_id == turn_id:
                turn.feedback = feedback
                break

    # ── Context Retrieval ─────────────────────────────────────────────────────

    def get_recent_context(self, n: int = 5) -> str:
        """Return the last n turns as a formatted context string for LLM."""
        recent = list(self._turns)[-n:]
        if not recent:
            return "No previous conversation history."
        return "\n\n".join(t.to_context_str() for t in recent)

    def get_last_turn(self) -> Optional[Turn]:
        """Return the most recent turn."""
        return self._turns[-1] if self._turns else None

    def get_last_sql(self) -> Optional[str]:
        """Return the SQL from the most recent turn that had one."""
        for turn in reversed(list(self._turns)):
            if turn.sql:
                return turn.sql
        return None

    def detect_followup_references(self, question: str) -> dict:
        """
        Detect when a question references a previous result.
        Returns a dict with flags and relevant context.
        """
        q_lower = question.lower()
        flags = {
            "references_previous": False,
            "is_drill_down": False,
            "is_comparison": False,
            "previous_sql": None,
            "previous_summary": None,
        }

        comparison_phrases = ["compare", "vs", "versus", "difference", "contrast", "same as before"]
        drill_phrases = ["drill down", "break down", "more detail", "dig into", "zoom in", "focus on"]
        prev_phrases = ["previous", "last", "that", "those", "the result", "above", "earlier"]

        if any(p in q_lower for p in prev_phrases + comparison_phrases + drill_phrases):
            flags["references_previous"] = True
            last = self.get_last_turn()
            if last:
                flags["previous_sql"] = last.sql
                flags["previous_summary"] = last.result_summary

        if any(p in q_lower for p in comparison_phrases):
            flags["is_comparison"] = True

        if any(p in q_lower for p in drill_phrases):
            flags["is_drill_down"] = True

        return flags

    # ── Dataset Tracking ──────────────────────────────────────────────────────

    def set_active_dataset(self, dataset_name: str, table_name: str):
        self._active_dataset = dataset_name
        self._active_table = table_name

    @property
    def active_table(self) -> Optional[str]:
        return self._active_table

    @property
    def active_dataset(self) -> Optional[str]:
        return self._active_dataset

    # ── Session Export ────────────────────────────────────────────────────────

    def export_session(self) -> dict:
        """Export full session as JSON-serializable dict."""
        return {
            "total_turns": self._turn_counter,
            "active_dataset": self._active_dataset,
            "turns": [
                {
                    "turn_id": t.turn_id,
                    "timestamp": t.timestamp,
                    "question": t.question,
                    "intent": t.intent,
                    "sql": t.sql,
                    "insights": t.insights,
                    "suggestions": t.suggestions,
                    "chart_type": t.chart_type,
                    "feedback": t.feedback,
                    "error": t.error,
                }
                for t in self._turns
            ],
        }

    def clear(self):
        """Reset the conversation history."""
        self._turns.clear()
        self._turn_counter = 0

    def __len__(self) -> int:
        return len(self._turns)
