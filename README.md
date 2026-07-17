# CleanDataBot

**An enterprise-scale Python ETL utility that transforms messy, unstructured data into clean, validated, ML-ready DataFrames.** Built around a 7-gate pipeline architecture with full observability, CleanDataBot automates data sanitization, numerical anomaly defense, outlier handling, and categorical encoding in a single, configurable class.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy&logoColor=white)
![Data Engineering](https://img.shields.io/badge/Data%20Engineering-ETL-orange)
![ETL Pipeline](https://img.shields.io/badge/ETL-Pipeline-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## Architecture: The 7 Pipeline Gates

CleanDataBot processes data through seven distinct, independently callable gates. Each gate is modular, defensively coded, and logs its own metrics for full pipeline auditability.

### Gate 1 — Header & String Sanitization
- Strips leading/trailing whitespace from column headers
- Converts headers to clean, lowercase **snake_case**
- Collapses repeated underscores and trims stray separators
- Applies regex-based row-level string filtering to strip corrupted emojis, garbage symbols, and non-standard character fragments from cell data

### Gate 2 — Numerical Anomaly Defense
- Strips embedded currency symbols: `$`, `₦`, `€`, `£`, `¥`
- Removes thousands-separator commas and formatting noise
- Parses accounting-style negative notation, e.g. `(1,500.00)` → `-1500.00`
- Coerces unparseable strings safely to `NaN` via wrapped try-except logic — malformed values never crash the pipeline

### Gate 3 — Adaptive Null Handling
- Configurable `missing_strategy` parameter: `"impute"` or `"drop"`
- **Impute protocol**: numeric columns filled with the column median; string/categorical columns filled with `"Unknown"`
- **Drop protocol**: purges any row containing missing cell values
- Treats null-like string placeholders (`"n/a"`, `"null"`, `"none"`, `"-"`, etc.) as true missing values

### Gate 4 — Duplicate Row Removal
- Deduplicates on exact full-row matches by default
- Supports targeted `subset` columns for scoped duplicate detection
- Configurable `keep` policy: `"first"`, `"last"`, or drop all copies

### Gate 5 — Outlier Detection
- Two detection engines: **IQR** (interquartile range) or **Z-score**
- Two response modes: **flag** (adds a boolean `<column>_is_outlier` indicator) or **remove** (drops the offending row)
- Configurable thresholds (`iqr_multiplier`, `zscore_threshold`) for sensitivity tuning

### Gate 6 — Categorical Encoding
- **One-Hot Encoding**: expands categories into boolean indicator columns
- **Label Encoding**: maps categories to integer codes
- Built-in `max_categories` safety cap to prevent dimensionality explosion on high-cardinality columns

### Gate 7 — Data Quality Reporting
- `quality_report()`: returns a structured metadata dictionary — shape, duplicate count, per-column dtype, null percentage, and unique value count
- `print_quality_report()`: renders a formatted, human-readable summary table to the console — ideal for before/after audit trails and client-facing deliverables

---

## Quick Start

```python
from clean_data_bot import CleanDataBot

# Initialize with your preferred null-handling strategy
bot = CleanDataBot(missing_strategy="impute")

# Load raw, messy data
df = bot.load_csv("messy_data.csv")

# Snapshot data quality before cleaning
bot.print_quality_report(df, title="BEFORE Cleaning")

# Fire the full pipeline with targeted parameters
clean_df = bot.run_pipeline(
    df,
    numeric_columns=["price", "quantity"],
    remove_duplicates=True,
    duplicate_subset=["email"],
    outlier_action="flag",          # or "remove"
    outlier_method="iqr",           # or "zscore"
    encode_columns=["category"],
    encode_method="onehot",         # or "label"
)

# Snapshot data quality after cleaning
bot.print_quality_report(clean_df, title="AFTER Cleaning")

# Export production-ready output
bot.export(clean_df, "clean_output.csv")
```

---

## Developer Meta Logs

CleanDataBot integrates Python's native `logging` library directly into every gate, delivering enterprise-grade terminal observability across the full pipeline lifecycle. Each gate emits timestamped, leveled log output — tracking column renames, coercion failures, imputation counts, duplicate removals, outlier flags, and encoding operations — alongside a `df.shape` snapshot at pipeline start and completion. Every method is wrapped in defensive try-except handling, ensuring a single malformed row or column never halts the pipeline.