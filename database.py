"""
database.py - SQLite Data Layer
================================
Handles ingestion of CSV data into SQLite for structured SQL querying.
Supports multiple datasets / tables in the same database session.
"""

import re
import sqlite3
import threading
from pathlib import Path
from typing import Optional

import pandas as pd
import sqlalchemy
from sqlalchemy import create_engine, inspect, text

from config import config


class DatasetDatabase:
    """
    Manages CSV-to-SQLite ingestion and SQL execution.
    Thread-safe using per-connection locking.
    """

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or config.SQLITE_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._engine = create_engine(f"sqlite:///{self.db_path}", echo=False)
        self._lock = threading.Lock()
        self._loaded_tables: dict[str, dict] = {}  # table_name → metadata

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def load_dataframe(self, df: pd.DataFrame, table_name: str, if_exists: str = "replace") -> dict:
        """
        Load a pandas DataFrame into SQLite as a table.

        Args:
            df:          The DataFrame to load.
            table_name:  Name for the SQLite table (sanitised automatically).
            if_exists:   'replace' | 'append' | 'fail'

        Returns:
            Metadata dict describing the loaded table.
        """
        table_name = self._sanitize_name(table_name)

        with self._lock:
            df.to_sql(table_name, con=self._engine, if_exists=if_exists, index=False)

        schema = self._get_table_schema(table_name)
        meta = {
            "table_name": table_name,
            "rows": len(df),
            "columns": list(df.columns),
            "schema": schema,
        }
        self._loaded_tables[table_name] = meta
        return meta

    def _sanitize_name(self, name: str) -> str:
        """Convert arbitrary filenames to valid SQLite table names."""
        name = Path(name).stem  # strip extension
        name = re.sub(r"[^\w]", "_", name)  # replace non-word chars
        name = re.sub(r"_+", "_", name)      # collapse repeats
        name = name.strip("_").lower()
        if name[0].isdigit():
            name = "t_" + name
        return name or "dataset"

    # ── Schema Introspection ─────────────────────────────────────────────────

    def _get_table_schema(self, table_name: str) -> list[dict]:
        """Return column definitions for a table."""
        inspector = inspect(self._engine)
        cols = inspector.get_columns(table_name)
        return [{"name": c["name"], "type": str(c["type"])} for c in cols]

    def list_tables(self) -> list[str]:
        """Return all tables currently in the database."""
        inspector = inspect(self._engine)
        return inspector.get_table_names()

    def get_all_schemas(self) -> str:
        """
        Return a combined CREATE TABLE-style schema string
        for all loaded tables, used in LLM prompt construction.
        """
        lines = []
        for table in self.list_tables():
            schema = self._get_table_schema(table)
            col_defs = ", ".join(f"{c['name']} {c['type']}" for c in schema)
            lines.append(f"CREATE TABLE {table} ({col_defs});")
        return "\n".join(lines)

    def get_sample_rows(self, table_name: str, n: int = 3) -> list[dict]:
        """Return n sample rows for a table (for few-shot prompting)."""
        with self._lock:
            with self._engine.connect() as conn:
                result = conn.execute(text(f"SELECT * FROM {table_name} LIMIT {n}"))
                rows = [dict(row._mapping) for row in result]
        return rows

    # ── SQL Execution ─────────────────────────────────────────────────────────

    def execute_sql(self, sql: str, timeout: int = 30) -> pd.DataFrame:
        """
        Execute a SQL query and return the results as a DataFrame.

        Raises:
            ValueError:    For unsafe or invalid queries.
            RuntimeError:  On SQLite execution errors.
        """
        sql = sql.strip().rstrip(";")
        self._validate_sql(sql)

        try:
            with self._lock:
                with self._engine.connect() as conn:
                    conn.execute(text("PRAGMA query_only = ON"))
                    df = pd.read_sql_query(sql, conn)
            return df
        except Exception as e:
            raise RuntimeError(f"SQL execution failed: {str(e)}\n\nQuery: {sql}") from e

    def _validate_sql(self, sql: str):
        """Reject mutating SQL statements for safety."""
        upper = sql.upper().strip()
        forbidden = ["INSERT ", "UPDATE ", "DELETE ", "DROP ", "CREATE ", "ALTER ", "TRUNCATE "]
        for kw in forbidden:
            if upper.startswith(kw) or f" {kw}" in upper:
                raise ValueError(
                    f"Mutating SQL statement detected ({kw.strip()}). "
                    "Only SELECT queries are allowed."
                )

    # ── Pandas Execution ──────────────────────────────────────────────────────

    def execute_pandas(self, df: pd.DataFrame, code: str) -> pd.DataFrame:
        """
        Execute pandas code on a DataFrame in a sandboxed namespace.

        Args:
            df:    The input DataFrame (available as `df` in the code).
            code:  Python code string using `df` that sets `result`.

        Returns:
            The `result` DataFrame.
        """
        allowed_builtins = {
            "len": len, "range": range, "list": list,
            "dict": dict, "str": str, "int": int,
            "float": float, "round": round, "print": print,
            "zip": zip, "enumerate": enumerate, "sorted": sorted,
            "min": min, "max": max, "sum": sum, "abs": abs,
        }
        import pandas as _pd
        import numpy as _np
        namespace = {
            "df": df.copy(),
            "pd": _pd,
            "np": _np,
            "__builtins__": allowed_builtins,
        }
        exec(code, namespace)  # noqa: S102
        result = namespace.get("result")
        if result is None:
            raise ValueError("Pandas code must assign output to variable `result`.")
        if not isinstance(result, (_pd.DataFrame, _pd.Series)):
            result = _pd.DataFrame({"result": [result]})
        return result if isinstance(result, _pd.DataFrame) else result.to_frame()

    # ── Getters ───────────────────────────────────────────────────────────────

    @property
    def loaded_tables(self) -> dict:
        return self._loaded_tables

    def get_dataframe(self, table_name: str) -> pd.DataFrame:
        """Read full table back as a DataFrame."""
        with self._lock:
            with self._engine.connect() as conn:
                return pd.read_sql_table(table_name, conn)
