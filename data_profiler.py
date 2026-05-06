"""
data_profiler.py - Automated Dataset Profiling Engine
======================================================
Performs deep statistical analysis on uploaded datasets:
- Column type inference
- Missing value analysis
- Distribution statistics
- Correlation analysis
- Anomaly / outlier detection
- Data quality scoring
"""

import json
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore")


class DataProfiler:
    """
    Comprehensive data profiling engine that produces a rich
    statistical profile of any pandas DataFrame.
    """

    def __init__(self, df: pd.DataFrame, dataset_name: str = "dataset"):
        self.df = df.copy()
        self.dataset_name = dataset_name
        self._infer_column_types()

    def _infer_column_types(self):
        """Categorize columns into semantic types."""
        self.numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = self.df.select_dtypes(include=["object", "category"]).columns.tolist()
        self.datetime_cols = []

        # Try to parse object columns as datetimes
        for col in self.categorical_cols[:]:
            try:
                parsed = pd.to_datetime(self.df[col], infer_datetime_format=True, errors="coerce")
                if parsed.notna().sum() / len(self.df) > 0.8:
                    self.df[col] = parsed
                    self.datetime_cols.append(col)
                    self.categorical_cols.remove(col)
            except Exception:
                pass

    # ── Row / Column Summary ─────────────────────────────────────────────────

    def basic_info(self) -> dict:
        """Return basic shape and memory info."""
        return {
            "rows": int(self.df.shape[0]),
            "columns": int(self.df.shape[1]),
            "total_cells": int(self.df.shape[0] * self.df.shape[1]),
            "memory_mb": round(self.df.memory_usage(deep=True).sum() / 1024 ** 2, 3),
            "numeric_columns": len(self.numeric_cols),
            "categorical_columns": len(self.categorical_cols),
            "datetime_columns": len(self.datetime_cols),
        }

    # ── Missing Values ───────────────────────────────────────────────────────

    def missing_analysis(self) -> dict:
        """Detailed per-column missing value analysis."""
        total = len(self.df)
        missing = self.df.isnull().sum()
        result = {}
        for col in self.df.columns:
            m = int(missing[col])
            result[col] = {
                "missing_count": m,
                "missing_pct": round(m / total * 100, 2),
                "present_count": int(total - m),
            }
        return {
            "per_column": result,
            "total_missing": int(missing.sum()),
            "total_missing_pct": round(missing.sum() / (total * len(self.df.columns)) * 100, 2),
            "columns_with_missing": int((missing > 0).sum()),
        }

    # ── Numeric Statistics ───────────────────────────────────────────────────

    def numeric_stats(self) -> dict:
        """Extended descriptive statistics for numeric columns."""
        result = {}
        for col in self.numeric_cols:
            series = self.df[col].dropna()
            if len(series) == 0:
                continue
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            skewness = float(series.skew())
            kurtosis = float(series.kurtosis())

            result[col] = {
                "count": int(series.count()),
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
                "std": round(float(series.std()), 4),
                "min": round(float(series.min()), 4),
                "max": round(float(series.max()), 4),
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "skewness": round(skewness, 4),
                "kurtosis": round(kurtosis, 4),
                "outlier_count": int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum()),
                "distribution": self._classify_distribution(skewness, kurtosis),
            }
        return result

    def _classify_distribution(self, skew: float, kurt: float) -> str:
        """Human-readable distribution label based on skewness and kurtosis."""
        if abs(skew) < 0.5:
            return "approximately normal"
        elif skew > 1:
            return "right-skewed (long right tail)"
        elif skew < -1:
            return "left-skewed (long left tail)"
        elif kurt > 3:
            return "leptokurtic (heavy tails)"
        else:
            return "platykurtic (light tails)"

    # ── Categorical Statistics ───────────────────────────────────────────────

    def categorical_stats(self) -> dict:
        """Value counts and cardinality for categorical columns."""
        result = {}
        for col in self.categorical_cols:
            series = self.df[col].dropna()
            vc = series.value_counts()
            result[col] = {
                "unique_count": int(series.nunique()),
                "cardinality": "high" if series.nunique() > 50 else "medium" if series.nunique() > 10 else "low",
                "top_values": vc.head(10).to_dict(),
                "top_value": str(vc.index[0]) if len(vc) > 0 else None,
                "top_value_pct": round(vc.iloc[0] / len(series) * 100, 2) if len(vc) > 0 else 0,
            }
        return result

    # ── Correlation Analysis ─────────────────────────────────────────────────

    def correlation_analysis(self) -> dict:
        """Pearson correlation matrix + top correlated pairs."""
        if len(self.numeric_cols) < 2:
            return {"message": "Not enough numeric columns for correlation analysis"}

        corr_matrix = self.df[self.numeric_cols].corr().round(4)

        # Find strongest correlations (excluding self-correlations)
        pairs = []
        cols = self.numeric_cols
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                r = corr_matrix.loc[cols[i], cols[j]]
                if not np.isnan(r):
                    pairs.append({
                        "col_a": cols[i],
                        "col_b": cols[j],
                        "correlation": round(float(r), 4),
                        "strength": self._correlation_label(abs(r)),
                        "direction": "positive" if r > 0 else "negative",
                    })

        pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)

        return {
            "matrix": corr_matrix.to_dict(),
            "top_pairs": pairs[:10],
            "strong_correlations": [p for p in pairs if abs(p["correlation"]) > 0.7],
        }

    def _correlation_label(self, r: float) -> str:
        if r > 0.9:
            return "very strong"
        elif r > 0.7:
            return "strong"
        elif r > 0.5:
            return "moderate"
        elif r > 0.3:
            return "weak"
        else:
            return "negligible"

    # ── Anomaly Detection ────────────────────────────────────────────────────

    def anomaly_detection(self) -> dict:
        """Isolation Forest based anomaly detection on numeric columns."""
        if len(self.numeric_cols) == 0:
            return {"message": "No numeric columns for anomaly detection"}

        try:
            numeric_data = self.df[self.numeric_cols].dropna()
            if len(numeric_data) < 10:
                return {"message": "Insufficient data for anomaly detection (need ≥ 10 rows)"}

            clf = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
            preds = clf.fit_predict(numeric_data)
            anomaly_indices = numeric_data.index[preds == -1].tolist()

            return {
                "anomaly_count": len(anomaly_indices),
                "anomaly_pct": round(len(anomaly_indices) / len(numeric_data) * 100, 2),
                "anomaly_row_indices": anomaly_indices[:20],  # cap at 20 for display
                "method": "Isolation Forest (contamination=5%)",
            }
        except Exception as e:
            return {"message": f"Anomaly detection failed: {str(e)}"}

    # ── Data Quality Score ───────────────────────────────────────────────────

    def data_quality_score(self) -> dict:
        """
        Composite data quality score (0-100) based on:
        - Completeness (missing values)
        - Uniqueness (duplicate rows)
        - Consistency (type uniformity)
        """
        total = len(self.df)
        if total == 0:
            return {"score": 0, "grade": "F", "details": {}}

        # Completeness: % of non-missing cells
        completeness = 1 - (self.df.isnull().sum().sum() / (total * len(self.df.columns)))

        # Uniqueness: % of non-duplicate rows
        uniqueness = 1 - (self.df.duplicated().sum() / total)

        # Consistency: columns that successfully converted to expected types
        consistency = 1.0  # simplified — penalize high-cardinality numeric-looking strings
        for col in self.categorical_cols:
            try:
                converted = pd.to_numeric(self.df[col], errors="coerce")
                if converted.notna().mean() > 0.5:
                    consistency -= 0.1
            except Exception:
                pass
        consistency = max(0.0, consistency)

        score = round((completeness * 0.5 + uniqueness * 0.3 + consistency * 0.2) * 100, 1)
        grade = "A" if score >= 90 else "B" if score >= 75 else "C" if score >= 60 else "D" if score >= 40 else "F"

        return {
            "score": score,
            "grade": grade,
            "completeness": round(completeness * 100, 1),
            "uniqueness": round(uniqueness * 100, 1),
            "consistency": round(consistency * 100, 1),
            "duplicate_rows": int(self.df.duplicated().sum()),
        }

    # ── Full Profile ─────────────────────────────────────────────────────────

    def full_profile(self) -> dict:
        """Run all profiling steps and return a unified profile dict."""
        return {
            "dataset_name": self.dataset_name,
            "basic_info": self.basic_info(),
            "missing_analysis": self.missing_analysis(),
            "numeric_stats": self.numeric_stats(),
            "categorical_stats": self.categorical_stats(),
            "correlation_analysis": self.correlation_analysis(),
            "anomaly_detection": self.anomaly_detection(),
            "data_quality": self.data_quality_score(),
            "column_types": {
                "numeric": self.numeric_cols,
                "categorical": self.categorical_cols,
                "datetime": self.datetime_cols,
            },
            "sample_data": self.df.head(5).to_dict(orient="records"),
        }

    def schema_description(self) -> str:
        """
        Generate a concise natural-language schema description
        for use in LLM prompts (schema-aware prompting).
        """
        lines = [f"Table: {self.dataset_name}"]
        lines.append(f"Rows: {len(self.df):,} | Columns: {len(self.df.columns)}")
        lines.append("\nColumn Definitions:")
        for col in self.df.columns:
            dtype = str(self.df[col].dtype)
            null_pct = round(self.df[col].isnull().mean() * 100, 1)
            nunique = self.df[col].nunique()
            if col in self.numeric_cols:
                mean = round(float(self.df[col].mean()), 2) if self.df[col].notna().any() else "N/A"
                lines.append(f"  - {col} [NUMERIC, dtype={dtype}, mean={mean}, nulls={null_pct}%]")
            elif col in self.datetime_cols:
                lines.append(f"  - {col} [DATETIME, dtype={dtype}, nulls={null_pct}%]")
            else:
                top = self.df[col].value_counts().index[0] if self.df[col].notna().any() else "N/A"
                lines.append(f"  - {col} [CATEGORICAL, unique={nunique}, top='{top}', nulls={null_pct}%]")
        return "\n".join(lines)
