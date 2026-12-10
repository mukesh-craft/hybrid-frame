"""Package entry point: python -m hybrid_frame runs the demo pipeline."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .core import HybridFrame

if __name__ == "__main__":
    import tempfile

    _SEED = 42
    _N_ROWS = 50_000

    np.random.seed(_SEED)

    print("=" * 60)
    print("HybridFrame Demo — End-to-End ML Pipeline")
    print("=" * 60)

    print("\n[1] Generating synthetic customer dataset (%s rows) ..." % _N_ROWS)
    demo_df = pd.DataFrame(
        {
            "customer_id": range(_N_ROWS),
            "age": np.random.randint(18, 75, _N_ROWS),
            "income": np.random.lognormal(mean=10.5, sigma=0.8, size=_N_ROWS).astype(
                np.float32
            ),
            "education": np.random.choice(
                ["High School", "Bachelor", "Master", "PhD"], _N_ROWS,
                p=[0.3, 0.4, 0.2, 0.1],
            ),
            "city": np.random.choice(
                ["New York", "London", "Tokyo", "Berlin", "Bangalore"], _N_ROWS,
                p=[0.3, 0.25, 0.2, 0.15, 0.1],
            ),
            "purchase_amount": np.random.gamma(shape=5, scale=20, size=_N_ROWS).astype(
                np.float32
            ),
            "purchase_date": pd.date_range(
                "2023-01-01", periods=_N_ROWS, freq="h"
            ) + pd.to_timedelta(np.random.randint(0, 3600, _N_ROWS), unit="s"),
            "category": np.random.choice(
                ["Electronics", "Clothing", "Food", "Books", "Sports"], _N_ROWS,
                p=[0.25, 0.3, 0.2, 0.15, 0.1],
            ),
            "rating": np.random.randint(1, 6, _N_ROWS).astype(np.int8),
        }
    )

    demo_df.loc[::7, "purchase_amount"] = np.nan

    csv_path = Path(tempfile.gettempdir()) / "hybridframe_demo.csv"
    demo_df.to_csv(csv_path, index=False)
    print(f"    Saved to {csv_path}")

    print("\n[2] Loading CSV lazily via DuckDB ...")
    hf_core = HybridFrame.from_csv(csv_path)
    print(f"    {hf_core}")

    print("\n[3] Out-of-core filtering & projection (50K -> 29.7K) ...")
    hf_core = hf_core.filter("income > 30000")
    hf_core = hf_core.select(["customer_id", "age", "income", "education", "city",
                              "purchase_amount", "purchase_date", "category", "rating"])
    print(f"    After filter  → {hf_core}")

    hf_core_df = hf_core.to_pandas(copy=False)

    print("[4a] Group-by aggregation (DuckDB SQL) ...")
    hf_agg = HybridFrame.from_pandas(hf_core_df, copy=False).groupby_agg(
        by=["category", "city"],
        agg_dict={"purchase_amount": "sum", "income": "avg"},
    )
    print(f"    Aggregated    → {hf_agg}")

    print("\n[5a] Reshape: pivot (auto → Pandas) ...")
    hf_pivot = hf_agg.reshape(
        "pivot_table",
        index="category",
        columns="city",
        values="purchase_amount_sum",
        aggfunc="first",
    )
    print(f"    Pivoted shape → {hf_pivot.shape}")

    print("\n[6b] Join two HybridFrames ...")
    hf_left = HybridFrame.from_pandas(
        pd.DataFrame({"city": ["New York", "London", "Tokyo"],
                       "avg_temp": [22, 15, 18]})
    )
    hf_joined = HybridFrame.from_pandas(hf_core_df, copy=False).groupby_agg(
        by=["city"], agg_dict={"purchase_amount": "sum"}
    ).join(hf_left, on="city", how="left")
    print(f"    Joined        → {hf_joined}")

    print("\n[7c] Impute missing purchase_amount (ffill by date, bfill fallback) ...")
    hf_impute = HybridFrame.from_pandas(hf_core_df, copy=False)
    hf_impute.time_series_impute(method="ffill", datetime_col="purchase_date")
    if hf_impute["purchase_amount"].isna().sum():
        hf_impute.time_series_impute(method="bfill", datetime_col="purchase_date")
    remaining_na = hf_impute["purchase_amount"].isna().sum()
    assert remaining_na == 0, "All NaN values should be imputed"
    print(f"    Remaining NaN → {remaining_na}")

    print("\n[8c] One-hot encoding for ML ...")
    hf_encoded = hf_impute.one_hot_encode(
        columns=["education", "city", "category"],
        drop_first=True,
    )
    print(f"    Encoded shape → {hf_encoded.shape}")

    print("\n[9c] Row-level feature engineering (using public .rename()) ...")
    hf_encoded = (
        hf_encoded
        .apply_row_logic(lambda row: "high" if row["income"] > 50000 else "standard")
        .rename({"apply_result": "income_tier"})
        .apply_row_logic(
            lambda row: row["purchase_amount"] / row["age"]
            if row["age"] > 0 else 0.0
        )
        .rename({"apply_result": "spend_per_year"})
    )
    print("    New columns: 'income_tier', 'spend_per_year'")

    print("\n[10c] Summary statistics ...")
    desc = hf_encoded.describe()
    print(f"    Describe output → shape {desc.shape}")

    print("\n[11c] Export to ML framework ...")
    X, y = hf_encoded.to_ml_ready(target_column="purchase_amount")
    print(f"    X: {X.shape}  |  y: {y.shape}")
    print(f"    Feature columns ({len(X.columns)}):")
    for col in X.columns[:10]:
        print(f"      • {col}")
    if len(X.columns) > 10:
        print(f"      … and {len(X.columns) - 10} more")

    print("\n[12c] Quick-fit Random Forest (proving ML readiness) ...")
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.metrics import r2_score
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test = train_test_split(
            X.select_dtypes(include=[np.number]), y, test_size=0.2,
            random_state=_SEED,
        )
        X_train = X_train.fillna(0)
        X_test = X_test.fillna(0)
        y_train = y_train.fillna(y_train.median())
        y_test = y_test.fillna(y_test.median())

        model = RandomForestRegressor(
            n_estimators=50, max_depth=8, n_jobs=-1, random_state=_SEED
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        print(f"    R² score      → {r2:.4f}")
    except ImportError:
        print("    scikit-learn not installed – skipping fit.")

    print("\n[13] New API methods demo ...")
    hf_sample = HybridFrame.from_pandas(hf_core_df, copy=False)
    print(f"    .columns      → {hf_sample.columns[:5]}...")
    print(f"    .shape        → {hf_sample.shape}")
    print(f"    .head(2)      → {hf_sample.head(2).shape}")
    print(f"    .tail(2)      → {hf_sample.tail(2).shape}")
    hf_sorted = hf_sample.sort_values("purchase_amount", ascending=False).limit(3)
    print(f"    sort+limit    → {hf_sorted.to_pandas()[['customer_id', 'purchase_amount']].values}")
    hf_sample.write_csv(Path(tempfile.gettempdir()) / "hf_export.csv")
    print("    write_csv     → exported")
    out = hf_sample.nunique()
    print(f"    .nunique()    → {dict(list(out.items())[:5])}")

    print("\n[14] fetch_chunked streaming demo ...")
    hf_big = HybridFrame.from_pandas(pd.DataFrame({"x": range(1000)}))
    total = 0
    for i, chunk in enumerate(hf_big.fetch_chunked(batch_size=300)):
        total += chunk.shape[0]
        if i < 3:
            print(f"    chunk {i}: shape={chunk.shape}")
    print(f"    streamed {total} rows across {i+1} chunks")

    for h in [hf_core, hf_agg, hf_pivot, hf_joined, hf_impute,
              hf_encoded, hf_left, hf_sample]:
        h.close()
    print("\n" + "=" * 60)
    print("Pipeline complete – HybridFrame demonstrated end-to-end.")
    print("=" * 60)
