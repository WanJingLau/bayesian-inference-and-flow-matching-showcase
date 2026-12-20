"""Summarise saved experiment outputs without retraining the models."""
import csv
import json
from pathlib import Path

OUTPUTS = Path(__file__).resolve().parent / "outputs"


def rows(filename):
    with (OUTPUTS / filename).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def generation():
    scores = json.loads((OUTPUTS / "c2_quality_summary.json").read_text())
    print("Flow matching | recognisable cats")
    for run in scores["results"]:
        ratings = run["scores_by_seed_0_to_15"]
        print(f"{run['configuration']}: {ratings.count(2)}/{len(ratings)}")


def sampling():
    print("Bayesian network | lowest mean absolute error")
    groups = {}
    for row in rows("Part_A_Section4_Comparison_Table.csv"):
        key = row["Query"], int(row["N"])
        groups.setdefault(key, []).append(row)
    for (query, draws), estimates in sorted(groups.items()):
        best = min(estimates, key=lambda row: float(row["MAE"]))
        print(f"{query} at {draws:,} draws: {best['Method']} ({float(best['MAE']):.5f})")


def decision():
    result = rows("Part_B_Uncertainty_Results.csv")[0]
    probability = float(result["probability_theta_above_0_8"])
    threshold = 0.95
    action = "Deploy" if probability >= threshold else "Hold deployment"
    print(f"{action} | P(success rate > 80%) = {probability:.2%}, required {threshold:.0%}")


if __name__ == "__main__":
    generation()
    sampling()
    decision()
