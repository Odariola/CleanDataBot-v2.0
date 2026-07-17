"""
CleanData Pipeline Bot
=======================

A production-ready Python ETL utility for ingesting messy CSV/JSON datasets
and producing clean, analysis-ready, ML-ready pandas DataFrames.

Core pillars (always run):
    Gate 1: Header & String Sanitization Engine
    Gate 2: Numerical Anomaly Defense & Currency Stripper
    Gate 3: Adaptive Empty Cell / Null Logic System

Optional gates (run only if you ask for them):
    Gate 4: Duplicate Row Removal
    Gate 5: Outlier Detection (IQR or z-score; flag or remove)
    Gate 6: Categorical Encoding (one-hot or label, for ML-readiness)
    Gate 7: Data Quality Reporting (before/after snapshot, client-facing)

Every gate logs its own metrics via Python's `logging` module.

Author: CleanData Pipeline Bot
License: MIT

Usage
-----
    from clean_data_bot import CleanDataBot

    bot = CleanDataBot(missing_strategy="impute")
    df = bot.load_csv("messy_data.csv")
    bot.print_quality_report(df, title="BEFORE")

    clean_df = bot.run_pipeline(
        df,
        numeric_columns=["price", "quantity"],
        remove_duplicates=True,
        outlier_action="flag",           # or "remove", or None to skip
        encode_columns=["category"],     # optional, for ML-ready output
    )

    bot.print_quality_report(clean_df, title="AFTER")
    bot.export(clean_df, "clean_output.csv")
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import pandas as pd


# --------------------------------------------------------------------------- #
# Pillar 4: Logging configuration
# --------------------------------------------------------------------------- #

logger = logging.getLogger("CleanDataBot")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class CleanDataBot:
    """
    A configurable ETL utility that ingests messy tabular data (CSV/JSON)
    and produces a cleaned, validated pandas DataFrame.

    The pipeline runs in three ordered gates:
        Gate 1: Header & string sanitization
        Gate 2: Numerical anomaly defense (currency/format stripping + cast)
        Gate 3: Adaptive null handling (impute or drop)

    Every gate logs its own before/after metrics to the console.

    Args:
        missing_strategy: Either "impute" or "drop". Controls how missing
            values are handled across the dataset.
                - "impute": numeric columns are filled with that column's
                  median; string/categorical columns are filled with
                  "Unknown".
                - "drop": any row containing at least one missing cell is
                  removed.
        encoding: Default file encoding used when reading CSV/JSON files.
    """

    # Matches leftover currency symbols and stray characters once digits,
    # decimal points, and minus signs have been carved out
    _CURRENCY_SYMBOLS = r"[$₦€£¥,]"
    # Matches trailing/embedded emoji and pictographic unicode fragments
    _EMOJI_PATTERN = re.compile(
        "["
        "\U0001F300-\U0001FAFF"
        "\U00002600-\U000027BF"
        "\U0001F1E6-\U0001F1FF"
        "\U00002190-\U000021FF"
        "\U00002B00-\U00002BFF"
        "]+",
        flags=re.UNICODE,
    )
    # Matches garbage punctuation/symbol fragments not typically valid in
    # clean text data (keeps common punctuation like . , ; : ! ? ' " - / @ #)
    _GARBAGE_PATTERN = re.compile(r"[^\w\s.,;:!?'\"()\-/@#&%]")
    # Collapses repeated whitespace into a single space
    _WHITESPACE_PATTERN = re.compile(r"\s+")
    # Placeholder strings that represent "empty-like" values
    _NULL_LIKE_VALUES = {
        "", "na", "n/a", "null", "none", "nan", "nil", "-", "--", "?",
        "unknown", "undefined", "#n/a",
    }

    def __init__(
        self,
        missing_strategy: str = "impute",
        encoding: str = "utf-8",
    ) -> None:
        if missing_strategy not in ("impute", "drop"):
            raise ValueError("missing_strategy must be 'impute' or 'drop'")

        self.missing_strategy = missing_strategy
        self.encoding = encoding

        logger.info(
            "CleanDataBot initialized (missing_strategy='%s')", missing_strategy
        )

    # ------------------------------------------------------------------ #
    # I/O methods
    # ------------------------------------------------------------------ #

    def load_csv(self, filepath: Union[str, Path], **kwargs: Any) -> pd.DataFrame:
        """
        Load a CSV file into a DataFrame with defensive error handling.

        Args:
            filepath: Path to the CSV file.
            **kwargs: Additional keyword arguments forwarded to
                `pandas.read_csv`.

        Returns:
            The raw, unprocessed DataFrame.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file cannot be parsed as CSV.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            logger.error("CSV file not found: %s", filepath)
            raise FileNotFoundError(f"No such file: {filepath}")

        try:
            df = pd.read_csv(filepath, encoding=self.encoding, **kwargs)
            logger.info("Loaded CSV '%s' | shape=%s", filepath, df.shape)
            return df
        except Exception as exc:
            logger.error("Failed to parse CSV '%s': %s", filepath, exc)
            raise ValueError(f"Could not parse CSV file '{filepath}': {exc}") from exc

    def load_json(self, filepath: Union[str, Path], **kwargs: Any) -> pd.DataFrame:
        """
        Load a JSON file (array of records or line-delimited) into a
        DataFrame with defensive error handling.

        Args:
            filepath: Path to the JSON file.
            **kwargs: Additional keyword arguments forwarded to
                `pandas.read_json`.

        Returns:
            The raw, unprocessed DataFrame.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file cannot be parsed as JSON.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            logger.error("JSON file not found: %s", filepath)
            raise FileNotFoundError(f"No such file: {filepath}")

        try:
            with open(filepath, "r", encoding=self.encoding) as fh:
                raw_text = fh.read().strip()
            try:
                data = json.loads(raw_text)
                df = pd.json_normalize(data)
            except json.JSONDecodeError:
                df = pd.read_json(filepath, lines=True, encoding=self.encoding, **kwargs)
            logger.info("Loaded JSON '%s' | shape=%s", filepath, df.shape)
            return df
        except Exception as exc:
            logger.error("Failed to parse JSON '%s': %s", filepath, exc)
            raise ValueError(f"Could not parse JSON file '{filepath}': {exc}") from exc

    def export(self, df: pd.DataFrame, filepath: Union[str, Path]) -> None:
        """
        Export a DataFrame to CSV or JSON, inferred from the file extension.

        Args:
            df: The DataFrame to export.
            filepath: Destination path; must end in '.csv' or '.json'.

        Raises:
            ValueError: If the file extension is unsupported.
        """
        filepath = Path(filepath)
        try:
            if filepath.suffix.lower() == ".csv":
                df.to_csv(filepath, index=False)
            elif filepath.suffix.lower() == ".json":
                df.to_json(filepath, orient="records", indent=2)
            else:
                raise ValueError(
                    f"Unsupported export extension '{filepath.suffix}'. "
                    "Use '.csv' or '.json'."
                )
            logger.info("Exported cleaned data to '%s' | shape=%s", filepath, df.shape)
        except Exception as exc:
            logger.error("Failed to export to '%s': %s", filepath, exc)
            raise

    # ------------------------------------------------------------------ #
    # PILLAR 1: Header & String Sanitization Engine
    # ------------------------------------------------------------------ #

    def sanitize_headers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Strip, lowercase, and convert all column headers into clean
        snake_case (e.g. "Price Per Unit " -> "price_per_unit").

        Args:
            df: Input DataFrame.

        Returns:
            A copy of the DataFrame with sanitized column headers.
        """
        df = df.copy()
        rename_map = {}

        for col in df.columns:
            try:
                new_col = str(col).strip().lower()
                new_col = re.sub(r"[^\w]+", "_", new_col)
                new_col = re.sub(r"_+", "_", new_col).strip("_")
                if not new_col:
                    new_col = "unnamed_column"
                if new_col != col:
                    rename_map[col] = new_col
            except Exception as exc:
                logger.warning("Header sanitization failed for '%s': %s", col, exc)

        df = df.rename(columns=rename_map)
        logger.info(
            "[Gate 1] Header sanitization complete | %d column(s) converted to snake_case",
            len(rename_map),
        )
        if rename_map:
            for old, new in rename_map.items():
                logger.info("[Gate 1]   '%s' -> '%s'", old, new)
        return df

    def _sanitize_cell_text(self, value: str) -> str:
        """
        Apply row-level regex sanitization to a single string cell: strips
        trailing emoji fragments, garbage punctuation, and collapses
        whitespace.

        Args:
            value: Raw string cell value.

        Returns:
            The sanitized string.
        """
        text = self._EMOJI_PATTERN.sub("", value)
        text = self._GARBAGE_PATTERN.sub("", text)
        text = self._WHITESPACE_PATTERN.sub(" ", text)
        return text.strip()

    def sanitize_rows(
        self, df: pd.DataFrame, columns: Optional[Iterable[str]] = None
    ) -> pd.DataFrame:
        """
        Scan string/object columns and strip corrupted trailing emojis,
        unexpected punctuation fragments, and garbage text from each cell.

        Args:
            df: Input DataFrame.
            columns: Specific columns to sanitize. If None, all
                object-dtype (string) columns are processed automatically.

        Returns:
            A copy of the DataFrame with sanitized row-level string data.
        """
        df = df.copy()
        target_columns = list(columns) if columns else [
            c for c in df.columns
            if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])
        ]

        cells_modified = 0
        for col in target_columns:
            if col not in df.columns:
                logger.warning("[Gate 1] Column '%s' not found; skipping row sanitization", col)
                continue

            def _apply(val: Any) -> Any:
                nonlocal cells_modified
                if not isinstance(val, str):
                    return val
                try:
                    cleaned = self._sanitize_cell_text(val)
                    if cleaned != val:
                        cells_modified += 1
                    return cleaned
                except Exception as exc:
                    logger.warning(
                        "[Gate 1] Row sanitization failed for value %r in '%s': %s",
                        val, col, exc,
                    )
                    return val

            df[col] = df[col].apply(_apply)

        logger.info(
            "[Gate 1] Row-level string sanitization complete | "
            "%d column(s) scanned, %d cell(s) modified",
            len(target_columns), cells_modified,
        )
        return df

    # ------------------------------------------------------------------ #
    # PILLAR 2: Numerical Anomaly Defense & Currency Stripper
    # ------------------------------------------------------------------ #

    def _parse_numeric(self, value: Any) -> Optional[float]:
        """
        Attempt to parse a single value into a clean float, stripping
        currency symbols ($, ₦, €, £, ¥) and thousands-separator commas.

        Args:
            value: Raw cell value (str, int, float, or NaN).

        Returns:
            The parsed float, or None if the value could not be parsed.
        """
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value) if not pd.isna(value) else None
        if not isinstance(value, str):
            return None

        stripped = value.strip()
        if stripped.lower() in self._NULL_LIKE_VALUES:
            return None

        # Handle accounting-style negatives, e.g. "(1,500.50)"
        is_negative = stripped.startswith("(") and stripped.endswith(")")
        if is_negative:
            stripped = stripped[1:-1]

        # Strip currency symbols and thousands-separator commas
        cleaned = re.sub(self._CURRENCY_SYMBOLS, "", stripped)
        # Remove any remaining non-numeric noise except digits, '.', '-'
        cleaned = re.sub(r"[^\d.\-]", "", cleaned)

        if cleaned in ("", "-", "."):
            return None

        try:
            result = float(cleaned)
            return -result if is_negative else result
        except ValueError:
            return None

    def clean_numeric_columns(
        self, df: pd.DataFrame, numeric_columns: Iterable[str]
    ) -> pd.DataFrame:
        """
        Strip embedded currency symbols ($, ₦, €, £, ¥) and thousands
        separators from designated numeric columns, then coerce the
        results into clean floats. Non-parsable strings are safely
        converted to NaN rather than crashing the pipeline.

        Args:
            df: Input DataFrame.
            numeric_columns: Column names expected to hold numeric data.

        Returns:
            A copy of the DataFrame with the specified columns coerced to
            float64.
        """
        df = df.copy()
        total_coerced = 0
        total_failed = 0

        for col in numeric_columns:
            if col not in df.columns:
                logger.warning("[Gate 2] Numeric column '%s' not found; skipping", col)
                continue

            parsed_values = []
            col_coerced = 0
            col_failed = 0

            for raw_val in df[col]:
                try:
                    parsed = self._parse_numeric(raw_val)
                except Exception as exc:
                    logger.warning(
                        "[Gate 2] Unexpected parse error for %r in '%s': %s",
                        raw_val, col, exc,
                    )
                    parsed = None

                is_missing_already = raw_val is None or (
                    isinstance(raw_val, float) and pd.isna(raw_val)
                )

                if parsed is None:
                    if not is_missing_already:
                        col_failed += 1
                        logger.warning(
                            "[Gate 2] Could not coerce value %r in column '%s'; set to NaN",
                            raw_val, col,
                        )
                elif isinstance(raw_val, str):
                    col_coerced += 1

                parsed_values.append(parsed)

            df[col] = pd.Series(parsed_values, index=df.index, dtype="float64")
            total_coerced += col_coerced
            total_failed += col_failed

        logger.info(
            "[Gate 2] Numeric anomaly defense complete | "
            "%d value(s) coerced cleanly, %d value(s) failed and set to NaN",
            total_coerced, total_failed,
        )
        return df

    # ------------------------------------------------------------------ #
    # PILLAR 3: Adaptive Empty Cell / Null Logic System
    # ------------------------------------------------------------------ #

    def _normalize_null_like(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert null-like string placeholders (e.g. 'n/a', 'null', '-')
        into proper NaN values so downstream logic treats them uniformly.

        Args:
            df: Input DataFrame.

        Returns:
            A copy of the DataFrame with null-like strings replaced by NaN.
        """
        df = df.copy()

        def _normalize(val: Any) -> Any:
            if isinstance(val, str) and val.strip().lower() in self._NULL_LIKE_VALUES:
                return pd.NA
            return val

        for col in df.columns:
            df[col] = df[col].apply(_normalize)
        return df

    def handle_missing_values(
        self,
        df: pd.DataFrame,
        numeric_columns: Optional[Iterable[str]] = None,
    ) -> pd.DataFrame:
        """
        Resolve missing/null values according to the configured
        `missing_strategy`:
            - "impute": numeric columns are filled with that column's
              median; string/categorical columns are filled with
              "Unknown".
            - "drop": any row containing at least one missing cell is
              removed entirely.

        Args:
            df: Input DataFrame.
            numeric_columns: Columns to treat as numeric for imputation
                purposes. If None, inferred from dtype.

        Returns:
            A cleaned copy of the DataFrame with missing values resolved.
        """
        df = self._normalize_null_like(df)
        numeric_columns = set(numeric_columns) if numeric_columns else set(
            df.select_dtypes(include=["number"]).columns
        )

        rows_before = len(df)

        if self.missing_strategy == "drop":
            df = df.dropna(axis=0, how="any").reset_index(drop=True)
            rows_dropped = rows_before - len(df)
            logger.info(
                "[Gate 3] Null-drop strategy applied | %d row(s) removed | shape=%s",
                rows_dropped, df.shape,
            )
            return df

        # --- Impute strategy ---
        cells_imputed = 0
        for col in df.columns:
            try:
                missing_mask = df[col].isna()
                missing_count = int(missing_mask.sum())
                if missing_count == 0:
                    continue

                if col in numeric_columns:
                    median = df[col].median()
                    fill_value = median if not pd.isna(median) else 0.0
                    df[col] = df[col].fillna(fill_value)
                    logger.info(
                        "[Gate 3] Column '%s': %d missing value(s) imputed with median (%.4f)",
                        col, missing_count, fill_value,
                    )
                else:
                    df[col] = df[col].fillna("Unknown")
                    logger.info(
                        "[Gate 3] Column '%s': %d missing value(s) imputed with 'Unknown'",
                        col, missing_count,
                    )

                cells_imputed += missing_count
            except Exception as exc:
                logger.warning("[Gate 3] Failed to impute column '%s': %s", col, exc)

        logger.info(
            "[Gate 3] Null-impute strategy applied | %d cell(s) imputed | shape=%s",
            cells_imputed, df.shape,
        )
        return df

    # ------------------------------------------------------------------ #
    # OPTIONAL GATE 4: Duplicate Row Handler
    # ------------------------------------------------------------------ #

    def remove_duplicates(
        self,
        df: pd.DataFrame,
        subset: Optional[Iterable[str]] = None,
        keep: str = "first",
    ) -> pd.DataFrame:
        """
        Detect and remove duplicate rows.

        Args:
            df: Input DataFrame.
            subset: Columns to consider when identifying duplicates. If
                None, all columns are used (an exact full-row match).
            keep: Which duplicate copy to keep: "first", "last", or False
                (drop all copies of a duplicated row).

        Returns:
            A copy of the DataFrame with duplicate rows removed.
        """
        df = df.copy()
        try:
            rows_before = len(df)
            df = df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
            removed = rows_before - len(df)
            logger.info(
                "[Gate 4] Duplicate removal complete | %d row(s) removed | shape=%s",
                removed, df.shape,
            )
        except Exception as exc:
            logger.warning("[Gate 4] Duplicate removal failed: %s", exc)
        return df

    # ------------------------------------------------------------------ #
    # OPTIONAL GATE 5: Outlier Detector
    # ------------------------------------------------------------------ #

    def detect_outliers(
        self,
        df: pd.DataFrame,
        numeric_columns: Iterable[str],
        method: str = "iqr",
        iqr_multiplier: float = 1.5,
        zscore_threshold: float = 3.0,
        action: str = "flag",
    ) -> pd.DataFrame:
        """
        Detect statistical outliers in numeric columns using either the IQR
        (interquartile range) method or a z-score threshold. Outliers can
        be flagged (a boolean column is added per numeric column) or
        removed entirely.

        Args:
            df: Input DataFrame.
            numeric_columns: Columns to scan for outliers.
            method: Either "iqr" or "zscore".
            iqr_multiplier: Multiplier applied to the IQR to set outlier
                bounds (1.5 = standard, 3.0 = extreme values only).
            zscore_threshold: Absolute z-score above which a value counts
                as an outlier (used only when method="zscore").
            action: Either "flag" (adds a boolean `<col>_is_outlier` column)
                or "remove" (drops rows containing any outlier).

        Returns:
            A copy of the DataFrame, either annotated with outlier flags
            or with outlier rows removed.

        Raises:
            ValueError: If method or action is not a recognized option.
        """
        if method not in ("iqr", "zscore"):
            raise ValueError("method must be 'iqr' or 'zscore'")
        if action not in ("flag", "remove"):
            raise ValueError("action must be 'flag' or 'remove'")

        df = df.copy()
        outlier_mask_total = pd.Series(False, index=df.index)
        total_flagged = 0

        for col in numeric_columns:
            if col not in df.columns:
                logger.warning("[Gate 5] Outlier column '%s' not found; skipping", col)
                continue
            if not pd.api.types.is_numeric_dtype(df[col]):
                logger.warning(
                    "[Gate 5] Column '%s' is not numeric; skipping outlier check", col
                )
                continue

            try:
                series = df[col]
                if method == "iqr":
                    q1 = series.quantile(0.25)
                    q3 = series.quantile(0.75)
                    iqr = q3 - q1
                    lower_bound = q1 - iqr_multiplier * iqr
                    upper_bound = q3 + iqr_multiplier * iqr
                    col_mask = (series < lower_bound) | (series > upper_bound)
                else:  # zscore
                    mean = series.mean()
                    std = series.std()
                    if std == 0 or pd.isna(std):
                        col_mask = pd.Series(False, index=df.index)
                    else:
                        z_scores = (series - mean) / std
                        col_mask = z_scores.abs() > zscore_threshold

                col_mask = col_mask.fillna(False)
                outlier_count = int(col_mask.sum())
                total_flagged += outlier_count
                outlier_mask_total |= col_mask

                logger.info(
                    "[Gate 5] Column '%s': %d outlier value(s) detected (%s method)",
                    col, outlier_count, method,
                )

                if action == "flag":
                    df[f"{col}_is_outlier"] = col_mask

            except Exception as exc:
                logger.warning("[Gate 5] Outlier detection failed for '%s': %s", col, exc)

        if action == "remove":
            rows_before = len(df)
            df = df[~outlier_mask_total].reset_index(drop=True)
            removed = rows_before - len(df)
            logger.info(
                "[Gate 5] Outlier removal complete | %d row(s) removed | shape=%s",
                removed, df.shape,
            )
        else:
            logger.info(
                "[Gate 5] Outlier flagging complete | %d value(s) flagged total", total_flagged
            )

        return df

    # ------------------------------------------------------------------ #
    # OPTIONAL GATE 6: Categorical Encoder (ML Readiness)
    # ------------------------------------------------------------------ #

    def encode_categorical(
        self,
        df: pd.DataFrame,
        columns: Iterable[str],
        method: str = "onehot",
        max_categories: int = 20,
    ) -> pd.DataFrame:
        """
        Encode categorical (text/object) columns into numeric form suitable
        for machine learning models.

        Args:
            df: Input DataFrame.
            columns: Categorical columns to encode.
            method: Either "onehot" (one boolean column per category) or
                "label" (assigns each unique category an integer code).
            max_categories: Safety cap. Columns with more unique values than
                this are skipped (with a warning) to avoid a dimensionality
                explosion from encoding a near-unique column like a name.

        Returns:
            A copy of the DataFrame with specified columns encoded.

        Raises:
            ValueError: If method is not "onehot" or "label".
        """
        if method not in ("onehot", "label"):
            raise ValueError("method must be 'onehot' or 'label'")

        df = df.copy()
        encoded_count = 0

        for col in columns:
            if col not in df.columns:
                logger.warning("[Gate 6] Encoding column '%s' not found; skipping", col)
                continue

            try:
                unique_count = df[col].nunique(dropna=True)
                if unique_count > max_categories:
                    logger.warning(
                        "[Gate 6] Column '%s' has %d unique values (> max_categories=%d); "
                        "skipping to avoid dimensionality explosion",
                        col, unique_count, max_categories,
                    )
                    continue

                if method == "onehot":
                    dummies = pd.get_dummies(df[col], prefix=col, dummy_na=False)
                    df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
                else:  # label
                    categories = sorted(df[col].dropna().unique().tolist())
                    mapping = {cat: idx for idx, cat in enumerate(categories)}
                    df[col] = df[col].map(mapping)

                encoded_count += 1
                logger.info("[Gate 6] Column '%s' encoded (%s)", col, method)
            except Exception as exc:
                logger.warning("[Gate 6] Encoding failed for '%s': %s", col, exc)

        logger.info(
            "[Gate 6] Categorical encoding complete | %d column(s) encoded", encoded_count
        )
        return df

    # ------------------------------------------------------------------ #
    # OPTIONAL GATE 7: Data Quality Report
    # ------------------------------------------------------------------ #

    def quality_report(self, df: pd.DataFrame) -> dict:
        """
        Generate a snapshot data-quality report for a DataFrame: shape,
        duplicate row count, and per-column dtype/null/unique stats.
        Useful for client-facing proof of cleanliness or before/after
        comparison.

        Args:
            df: DataFrame to inspect (raw or cleaned).

        Returns:
            A dictionary summarizing shape, duplicate count, and
            per-column dtype/null/unique statistics.
        """
        try:
            report = {
                "shape": df.shape,
                "duplicate_rows": int(df.duplicated().sum()),
                "columns": {},
            }
            for col in df.columns:
                null_count = int(df[col].isna().sum())
                report["columns"][col] = {
                    "dtype": str(df[col].dtype),
                    "null_count": null_count,
                    "null_pct": round(100 * null_count / len(df), 2) if len(df) else 0.0,
                    "unique_values": int(df[col].nunique(dropna=True)),
                }
            return report
        except Exception as exc:
            logger.warning("[Gate 7] Failed to generate quality report: %s", exc)
            return {}

    def print_quality_report(self, df: pd.DataFrame, title: str = "Data Quality Report") -> None:
        """
        Print a formatted, human-readable data quality report to the
        console — a quick client-facing sanity check.

        Args:
            df: DataFrame to inspect.
            title: Header title for the printed report.
        """
        report = self.quality_report(df)
        if not report:
            print("Could not generate quality report.")
            return

        print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
        print(f"Shape: {report['shape'][0]} rows x {report['shape'][1]} columns")
        print(f"Duplicate rows: {report['duplicate_rows']}")
        print(f"\n{'Column':<25}{'Dtype':<12}{'Nulls':<10}{'Null %':<10}{'Unique':<10}")
        print("-" * 67)
        for col, stats in report["columns"].items():
            print(
                f"{col:<25}{stats['dtype']:<12}{stats['null_count']:<10}"
                f"{stats['null_pct']:<10}{stats['unique_values']:<10}"
            )
        print("=" * 60 + "\n")

    # ------------------------------------------------------------------ #
    # Orchestration
    # ------------------------------------------------------------------ #

    def run_pipeline(
        self,
        df: pd.DataFrame,
        numeric_columns: Optional[Iterable[str]] = None,
        text_columns: Optional[Iterable[str]] = None,
        remove_duplicates: bool = False,
        duplicate_subset: Optional[Iterable[str]] = None,
        outlier_action: Optional[str] = None,
        outlier_method: str = "iqr",
        encode_columns: Optional[Iterable[str]] = None,
        encode_method: str = "onehot",
    ) -> pd.DataFrame:
        """
        Run the full cleaning pipeline in order:
            Gate 1: Header & row-level string sanitization
            Gate 2: Numerical anomaly defense & currency stripping
            Gate 3: Adaptive null handling (impute or drop)
            Gate 4 (optional): Duplicate row removal
            Gate 5 (optional): Outlier detection (flag or remove)
            Gate 6 (optional): Categorical encoding for ML-readiness

        Gates 4-6 only run if you explicitly request them via arguments;
        by default the pipeline only runs Gates 1-3.

        Logs initial vs. final `df.shape` for full auditability.

        Args:
            df: Raw input DataFrame.
            numeric_columns: Columns to clean/coerce as numeric. Names may
                refer to original or already-standardized headers.
            text_columns: Specific columns to sanitize as text. If None,
                all object-dtype columns are processed.
            remove_duplicates: If True, drops duplicate rows after null
                handling.
            duplicate_subset: Columns to consider for duplicate detection.
                If None, all columns are used.
            outlier_action: "flag" or "remove" to enable outlier detection
                on `numeric_columns`. None (default) skips this gate.
            outlier_method: Either "iqr" or "zscore"; used only if
                `outlier_action` is set.
            encode_columns: Categorical columns to encode for ML-readiness.
                If None, this gate is skipped.
            encode_method: Either "onehot" or "label"; used only if
                `encode_columns` is set.

        Returns:
            The fully cleaned, production-ready DataFrame.

        Raises:
            ValueError: If the input DataFrame is empty or None.
        """
        if df is None or df.empty:
            logger.error("run_pipeline received an empty or None DataFrame")
            raise ValueError("Input DataFrame is empty or None")

        initial_shape = df.shape
        logger.info("=" * 60)
        logger.info("PIPELINE START | initial shape=%s", initial_shape)
        logger.info("=" * 60)

        # --- Gate 1 ---
        df = self.sanitize_headers(df)

        def _remap(cols: Optional[Iterable[str]]) -> list:
            if not cols:
                return []
            remapped = []
            for c in cols:
                normalized = re.sub(r"[^\w]+", "_", str(c).strip().lower())
                normalized = re.sub(r"_+", "_", normalized).strip("_")
                remapped.append(normalized if normalized in df.columns else c)
            return remapped

        numeric_cols_final = _remap(numeric_columns)
        text_cols_final = _remap(text_columns) if text_columns else None
        encode_cols_final = _remap(encode_columns) if encode_columns else None
        dup_subset_final = _remap(duplicate_subset) if duplicate_subset else None

        df = self.sanitize_rows(df, columns=text_cols_final)

        # --- Gate 2 ---
        if numeric_cols_final:
            df = self.clean_numeric_columns(df, numeric_cols_final)

        # --- Gate 3 ---
        df = self.handle_missing_values(df, numeric_columns=numeric_cols_final)

        # --- Gate 4 (optional) ---
        if remove_duplicates:
            df = self.remove_duplicates(df, subset=dup_subset_final)

        # --- Gate 5 (optional) ---
        if outlier_action and numeric_cols_final:
            df = self.detect_outliers(
                df, numeric_cols_final, method=outlier_method, action=outlier_action
            )

        # --- Gate 6 (optional) ---
        if encode_cols_final:
            df = self.encode_categorical(df, encode_cols_final, method=encode_method)

        final_shape = df.shape
        logger.info("=" * 60)
        logger.info(
            "PIPELINE COMPLETE | shape %s -> %s", initial_shape, final_shape
        )
        logger.info("=" * 60)
        return df


# --------------------------------------------------------------------------- #
# Example / smoke test (safe to remove in production)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    sample_data = pd.DataFrame({
        " Full Name ": ["  Jane Doe!! ", "john SMITH ✨", None, "M@ry-Anne ", "jane doe!!"],
        "Email Address": ["jane@x.com", "N/A", "mary@x.com", "unknown", "jane@x.com"],
        "Price ($)": ["$1,200.50", "980", "N/A", "₦15,000", "$1,200.50"],
        "Quantity#": ["3", "n/a", "7", "two", "3"],
        "Category": ["retail", "wholesale", "retail", "online", "retail"],
    })

    bot = CleanDataBot(missing_strategy="impute")

    bot.print_quality_report(sample_data, title="BEFORE Cleaning")

    result = bot.run_pipeline(
        sample_data,
        numeric_columns=["Price ($)", "Quantity#"],
        remove_duplicates=True,
        outlier_action="flag",
        encode_columns=["category"],
    )

    print("\n--- Cleaned Output ---")
    print(result)

    bot.print_quality_report(result, title="AFTER Cleaning")