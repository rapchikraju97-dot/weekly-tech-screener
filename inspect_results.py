from pathlib import Path
import pandas as pd


def main() -> None:
    csv_path = Path("results/all_evaluated.csv")
    if not csv_path.exists():
        print("results/all_evaluated.csv not found. Run screener.py first.")
        return

    df = pd.read_csv(csv_path)
    total_stocks = len(df)
    print(f"Total evaluated stocks: {total_stocks}")
    print(f"Max technical score achieved: {df['score'].max()}/16\n")

    # 1. Top 15 near-misses by score and turnover
    cols_to_show = [
        "nse_symbol",
        "score_label",
        "weekly_close",
        "weekly_turnover_cr",
        "vol_ratio_10w",
        "weekly_rsi14",
        "weekly_adx14",
        "pct_from_52w_high",
        "range_10w_ratio",
    ]
    available_cols = [c for c in cols_to_show if c in df.columns]
    print("=== Top 15 Near-Misses ===")
    print(
        df.sort_values(by=["score", "weekly_turnover_cr"], ascending=[False, False])[
            available_cols
        ]
        .head(15)
        .to_string(index=False)
    )

    # 2. Failure count and % fail rate per condition (c01..c16)
    check_cols = sorted([c for c in df.columns if c.startswith("c") and "_" in c])
    fail_rows = []
    for col in check_cols:
        # Convert boolean/string safely to bool
        passed = df[col].astype(str).str.lower().eq("true")
        failed_count = int((~passed).sum())
        fail_pct = round((failed_count / total_stocks) * 100, 1) if total_stocks else 0.0
        fail_rows.append(
            {
                "condition": col,
                "failed_stocks": failed_count,
                "fail_pct": fail_pct,
            }
        )

    fail_df = pd.DataFrame(fail_rows).sort_values(
        by="failed_stocks", ascending=False
    )
    print("\n=== Rule Failure Breakdown (Most Restrictive First) ===")
    print(fail_df.to_string(index=False))

    # 3. Optional: save top near-misses (score >= 13) for quick review
    near_misses = df[df["score"] >= 13].copy()
    near_misses.to_csv("results/near_misses_13plus.csv", index=False)
    print(f"\nSaved {len(near_misses)} stocks with score >= 13 to results/near_misses_13plus.csv")


if __name__ == "__main__":
    main()
