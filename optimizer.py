import argparse
import pandas as pd # type: ignore
import math
import matplotlib.pyplot as plt # type: ignore
from typing import List, Tuple

# ---------- Helpers ----------

def read_assets(csv_path: str) -> pd.DataFrame:
    """
    Reads CSV and standardizes column names and types.
    Expected columns (case-sensitive):
      Ticker, ExpectedReturn(%), RiskScore, Price
    """
    df = pd.read_csv(csv_path)

    # Allow flexible column naming for RiskScore (some specs show RiskScore(0-100))
    risk_col = "RiskScore"
    if "RiskScore" not in df.columns:
        if "RiskScore(0-100)" in df.columns:
            risk_col = "RiskScore(0-100)"
        else:
            raise ValueError("CSV must have 'RiskScore' or 'RiskScore(0-100)' column.")

    # Validate remaining columns
    for col in ["Ticker", "ExpectedReturn(%)", "Price"]:
        if col not in df.columns:
            raise ValueError(f"CSV missing required column: {col}")

    # Clean / convert
    df = df[["Ticker", "ExpectedReturn(%)", risk_col, "Price"]].copy()
    df.rename(columns={risk_col: "RiskScore"}, inplace=True)

    df["ExpectedReturn(%)"] = pd.to_numeric(df["ExpectedReturn(%)"], errors="coerce")
    df["RiskScore"] = pd.to_numeric(df["RiskScore"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    if df[["ExpectedReturn(%)", "RiskScore", "Price"]].isna().any().any():
        raise ValueError("Some numeric values in CSV are invalid (NaN). Please fix the file.")

    # Extra safety: cast to Python int/float types
    df["Price"] = df["Price"].astype(int)
    df["RiskScore"] = df["RiskScore"].astype(int)
    df["ExpectedReturn"] = df["ExpectedReturn(%)"] / 100.0  # 12.5% -> 0.125

    return df


def knapsack_max_return_under_capital(df: pd.DataFrame, capital: int) -> List[int]:
    """
    Classic 0/1 knapsack on 'Price' (weight) with 'ExpectedReturn' (value).
    Returns list of chosen row indices (ints) that maximize total expected return <= capital.
    Uses 2D DP for clarity (fast enough for typical classroom inputs).
    """
    n = len(df)
    C = int(capital)
    # dp[i][c] = best return using first i items with capital c
    dp = [[0.0] * (C + 1) for _ in range(n + 1)]
    keep = [[0] * (C + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        price = int(df.iloc[i - 1]["Price"])
        value = float(df.iloc[i - 1]["ExpectedReturn"])
        for c in range(C + 1):
            best_without = dp[i - 1][c]
            best_with = -1.0
            if price <= c:
                best_with = dp[i - 1][c - price] + value
            if best_with > best_without:
                dp[i][c] = best_with
                keep[i][c] = 1
            else:
                dp[i][c] = best_without
                keep[i][c] = 0

    # Backtrack to get chosen items
    chosen = []
    c = C
    for i in range(n, 0, -1):
        if keep[i][c] == 1:
            idx = i - 1
            chosen.append(idx)
            c -= int(df.iloc[idx]["Price"])
    chosen.reverse()
    return chosen


def apply_risk_filter(df: pd.DataFrame, chosen_idx: List[int], risk_tolerance: int) -> Tuple[pd.DataFrame, bool]:
    """
    After knapsack, sum risk. If total risk > tolerance, remove the lowest-return asset
    and repeat until risk <= tolerance (simple rule from spec).
    Returns (filtered_df, changed_flag).
    """
    selected = df.iloc[chosen_idx].copy()
    changed = False
    while not selected.empty and int(selected["RiskScore"].sum()) > int(risk_tolerance):
        # Remove asset with lowest ExpectedReturn first
        to_drop = selected["ExpectedReturn"].idxmin()
        selected = selected.drop(index=to_drop)
        changed = True
    return selected, changed


def sweep_frontier(df: pd.DataFrame, capital: int, step: int = 5) -> pd.DataFrame:
    """
    For risk tolerance from 0 to 100 in given step, run optimization and collect (risk, return).
    """
    points = []
    for tol in range(0, 101, step):
        chosen = knapsack_max_return_under_capital(df, capital)
        filtered, _ = apply_risk_filter(df, chosen, tol)
        if filtered.empty:
            continue
        total_risk = int(filtered["RiskScore"].sum())
        total_ret_pct = float(filtered["ExpectedReturn"].sum() * 100.0)
        points.append({"Risk": total_risk, "Return(%)": total_ret_pct, "Tolerance": tol})
    return pd.DataFrame(points)


def print_summary(selected: pd.DataFrame):
    if selected.empty:
        print("No assets selected under given capital/risk. Try increasing capital or risk tolerance.")
        return
    print("Selected assets:")
    print(" ", " ".join(selected["Ticker"].tolist()))
    print(f"Total Cost : {int(selected['Price'].sum())}")
    print(f"Exp Return : {selected['ExpectedReturn'].sum() * 100:.1f} %")
    print(f"Risk Score : {int(selected['RiskScore'].sum())}")


def plot_frontier(frontier_df: pd.DataFrame, all_df: pd.DataFrame, chosen_df: pd.DataFrame):
    # Scatter: x = risk, y = expected return (%)
    plt.figure()
    # All single assets (risk vs return)
    plt.scatter(all_df["RiskScore"], all_df["ExpectedReturn"] * 100, label="All assets")
    # Chosen portfolio point
    if not chosen_df.empty:
        plt.scatter([int(chosen_df["RiskScore"].sum())],
                    [float(chosen_df["ExpectedReturn"].sum() * 100)],
                    marker="x", s=100, label="Chosen portfolio")
    # Frontier sweep points
    if not frontier_df.empty:
        plt.scatter(frontier_df["Risk"], frontier_df["Return(%)"], label="Frontier sweep")
    plt.xlabel("Risk")
    plt.ylabel("Expected Return (%)")
    plt.title("Efficient Frontier (simplified)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("frontier.png")
    print("Frontier plot saved to frontier.png")


# ---------- Main ----------

def main():
    parser = argparse.ArgumentParser(description="Portfolio Optimizer (0/1 Knapsack + Risk Filter)")
    parser.add_argument("--capital", type=int, required=True, help="Total capital available (e.g., 75000)")
    parser.add_argument("--risk", type=int, required=True, help="Risk tolerance (0-100)")
    parser.add_argument("--csv", type=str, required=True, help="Path to assets.csv")
    parser.add_argument("--plot", action="store_true", help="Generate frontier.png")
    parser.add_argument("--sweep", action="store_true", help="Also sweep risk tolerance (0..100 step 5) for frontier")
    args = parser.parse_args()

    df = read_assets(args.csv)
    # Step 1: DP on Price (single constraint)
    chosen_idx = knapsack_max_return_under_capital(df, args.capital)
    # Step 2: Risk filter
    selected, changed = apply_risk_filter(df, chosen_idx, args.risk)

    print_summary(selected)

    if args.plot or args.sweep:
        frontier = sweep_frontier(df, args.capital, step=5) if args.sweep else pd.DataFrame()
        plot_frontier(frontier, df, selected)


if __name__ == "__main__":
    main()
