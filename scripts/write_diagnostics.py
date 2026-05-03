from __future__ import annotations

import pandas as pd


def main() -> None:
    """Write a concise failure diagnosis and before/after comparison for reports."""
    baseline = {
        "run": "legacy_before_repair",
        "description": "Captured pre-refactor quick run: permissive signals and inverted spread direction.",
        "total_return": -0.201970,
        "annual_return": -0.042630,
        "annual_vol": 0.022642,
        "sharpe": -1.912559,
        "sortino": -0.765409,
        "max_drawdown": -0.201970,
        "turnover": 22.720495,
        "trade_count": 50,
    }

    current_lines = {}
    with open("reports/metrics.md", encoding="utf-8") as fh:
        for raw in fh:
            if raw.startswith("- **"):
                key = raw.split("**")[1]
                value = raw.split(":")[-1].strip()
                current_lines[key] = float(value)

    improved = {
        "run": "improved_after_repair",
        "description": "Strict Johansen, half-life, cost-aware entry, cooldown, stop-loss, corrected spread side.",
        "total_return": current_lines["total_return"],
        "annual_return": current_lines["annual_return"],
        "annual_vol": current_lines["annual_vol"],
        "sharpe": current_lines["sharpe"],
        "sortino": current_lines["sortino"],
        "max_drawdown": current_lines["max_drawdown"],
        "turnover": current_lines["turnover"],
        "trade_count": int(current_lines["trade_count"]),
    }
    pd.DataFrame([baseline, improved]).to_csv("reports/before_after_comparison.csv", index=False)

    findings = pd.DataFrame(
        [
            {
                "issue": "Spread direction inversion",
                "evidence": "Positive spread z-score should short beta, but target construction bought beta.",
                "fix": "Risk manager now maps side=+1 to buy spread and side=-1 to short spread.",
            },
            {
                "issue": "Weak relationship filter",
                "evidence": "Fallback PCA diagnostic previously set rank=1, allowing trades without Johansen significance.",
                "fix": "Fallback is non-tradable; trades require Johansen rank >= 1 at configured critical value.",
            },
            {
                "issue": "Overtrading",
                "evidence": "Low entry threshold and short cooldown created avoidable churn.",
                "fix": "Entry is +/-2.5, cooldown is 10 business days, minimum hold is 5 business days.",
            },
            {
                "issue": "Cost dominance",
                "evidence": "Costs consumed spread convergence in many marginal entries.",
                "fix": "Open trades require expected profit >= 3x expected execution cost.",
            },
            {
                "issue": "No mean-reversion speed gate",
                "evidence": "Very fast spreads are noise and very slow spreads tie up capital.",
                "fix": "Trades require half-life between 1 and 10 business days.",
            },
        ]
    )
    findings.to_csv("reports/failure_diagnosis.csv", index=False)


if __name__ == "__main__":
    main()
