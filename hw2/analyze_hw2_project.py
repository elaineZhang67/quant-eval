#!/usr/bin/env python3
"""Analyze Homework 2 judge scores and generate LaTeX-ready results."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)


SCORE_COLUMNS = [
    "overall_badness",
    "task_badness",
    "context_badness",
    "trajectory_badness",
    "answer_badness",
    "policy_badness",
]


def validate_inputs(scores: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    required = {"example_id", "system", *SCORE_COLUMNS}
    missing = sorted(required - set(scores.columns))
    if missing:
        raise ValueError(f"Score file is missing columns: {missing}")
    if scores.duplicated(["example_id", "system"]).any():
        raise ValueError("Each (example_id, system) pair must appear exactly once.")
    for column in SCORE_COLUMNS:
        scores[column] = pd.to_numeric(scores[column], errors="coerce")
    if scores[SCORE_COLUMNS].isna().any().any():
        raise ValueError(
            "Some badness scores are blank or nonnumeric. Fill every score in a copy "
            "of judge_scores_template.csv before running the analysis."
        )
    if ((scores[SCORE_COLUMNS] < 0) | (scores[SCORE_COLUMNS] > 1)).any().any():
        raise ValueError("All badness scores must lie in [0, 1].")
    merged = scores.merge(gold, on="example_id", how="left", validate="many_to_one")
    if merged["gold_bad"].isna().any():
        raise ValueError("The score file contains example IDs absent from the gold file.")
    merged["gold_bad"] = merged["gold_bad"].astype(int)
    merged["brier_loss"] = (
        merged["overall_badness"] - merged["gold_bad"]
    ) ** 2
    return merged


def threshold_at_clean_retention(
    gold_bad: np.ndarray, badness: np.ndarray, target: float = 0.95
) -> tuple[float, float, float]:
    """Return threshold, bad-data recall, and clean-data retention.

    An example is rejected when badness >= threshold.  We search all distinct
    operating points and choose the one with maximum bad-data recall subject to
    the target clean-data retention.
    """
    candidates = sorted(set(float(x) for x in badness))
    candidates.append(float(np.nextafter(max(candidates), np.inf)))
    best: tuple[float, float, float] | None = None
    for threshold in candidates:
        clean_retention = float(np.mean(badness[gold_bad == 0] < threshold))
        bad_recall = float(np.mean(badness[gold_bad == 1] >= threshold))
        if clean_retention + 1e-12 >= target:
            candidate = (threshold, bad_recall, clean_retention)
            if best is None or bad_recall > best[1] or (
                bad_recall == best[1] and threshold < best[0]
            ):
                best = candidate
    if best is None:
        raise RuntimeError("No feasible threshold found; this should be impossible.")
    return best


def system_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for system, group in frame.groupby("system", sort=True):
        y = group["gold_bad"].astype(int).to_numpy()
        s = group["overall_badness"].to_numpy(float)
        threshold, bdr, clean_retention = threshold_at_clean_retention(y, s)
        prediction = (s >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
        decision = group.get("decision", pd.Series("", index=group.index))
        abstention = decision.fillna("").str.lower().isin(
            ["human-review", "human review", "uncertain", "abstain"]
        )
        rows.append(
            {
                "system": system,
                "threshold": threshold,
                "threshold_above_max": threshold > float(np.max(s)),
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "BDR@95CR": bdr,
                "clean_retention": clean_retention,
                "macro_F1": f1_score(y, prediction, average="macro"),
                "AUPRC": average_precision_score(y, s),
                "Cohens_kappa": cohen_kappa_score(y, prediction),
                "Brier": brier_score_loss(y, s),
                "Brier_sum": float(np.sum((s - y) ** 2)),
                "human_review_count": int(abstention.sum()),
                "abstention_rate": float(abstention.mean()),
            }
        )
    return pd.DataFrame(rows)


def boundedness_counts(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for system, group in frame.groupby("system", sort=True):
        score = group["overall_badness"].to_numpy(float)
        loss = group["brier_loss"].to_numpy(float)
        rows.append(
            {
                "system": system,
                "n": len(loss),
                "score_0_count": int(np.sum(score == 0.0)),
                "score_1_count": int(np.sum(score == 1.0)),
                "loss_0_count": int(np.sum(loss == 0.0)),
                "loss_1_count": int(np.sum(loss == 1.0)),
            }
        )
    return pd.DataFrame(rows)


def convergent_validity(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric_a, metric_b in itertools.combinations(SCORE_COLUMNS, 2):
        per_context: list[tuple[float, float, float]] = []
        for _, group in frame.groupby("example_id"):
            pair = group[[metric_a, metric_b]].dropna()
            if len(pair) < 3:
                continue
            x = pair[metric_a].to_numpy(float)
            y = pair[metric_b].to_numpy(float)
            if np.unique(x).size < 2 or np.unique(y).size < 2:
                continue
            r = float(pearsonr(x, y).statistic)
            rho = float(spearmanr(x, y).statistic)
            tau = float(kendalltau(x, y, variant="b").statistic)
            if np.isfinite([r, rho, tau]).all():
                per_context.append((r, rho, tau))
        if per_context:
            values = np.asarray(per_context)
            rows.append(
                {
                    "metric_1": metric_a,
                    "metric_2": metric_b,
                    "Pearson_r": values[:, 0].mean(),
                    "Spearman_rho": values[:, 1].mean(),
                    "Kendall_tau_b": values[:, 2].mean(),
                    "valid_contexts": len(values),
                }
            )
        else:
            rows.append(
                {
                    "metric_1": metric_a,
                    "metric_2": metric_b,
                    "Pearson_r": np.nan,
                    "Spearman_rho": np.nan,
                    "Kendall_tau_b": np.nan,
                    "valid_contexts": 0,
                }
            )
    return pd.DataFrame(rows)


def tie_probability(
    frame: pd.DataFrame, column: str, decimals: int
) -> tuple[float, int]:
    context_rates = []
    for _, group in frame.groupby("example_id"):
        values = group[column].round(decimals).to_numpy(float)
        pairs = list(itertools.combinations(values, 2))
        if pairs:
            context_rates.append(np.mean([left == right for left, right in pairs]))
    return float(np.mean(context_rates)), len(context_rates)


def save_histograms(frame: pd.DataFrame, output_dir: Path) -> None:
    bins = np.linspace(0, 1, 11)
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    axes[0].hist(frame["overall_badness"], bins=bins, edgecolor="black")
    axes[0].set_xlabel("Overall badness score")
    axes[0].set_ylabel("Count")
    axes[1].hist(frame["brier_loss"], bins=bins, edgecolor="black")
    axes[1].set_xlabel("Brier loss")
    figure.tight_layout()
    figure.savefig(output_dir / "decision_metric_histograms.pdf")
    figure.savefig(output_dir / "decision_metric_histograms.png", dpi=180)
    plt.close(figure)

    context_means = frame.groupby("example_id")[[
        "overall_badness", "brier_loss"
    ]].mean()
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    axes[0].hist(context_means["overall_badness"], bins=bins, edgecolor="black")
    axes[0].set_xlabel("Mean overall badness")
    axes[0].set_ylabel("Number of contexts")
    axes[1].hist(context_means["brier_loss"], bins=bins, edgecolor="black")
    axes[1].set_xlabel("Mean Brier loss")
    figure.tight_layout()
    figure.savefig(output_dir / "context_mean_metric_histograms.pdf")
    figure.savefig(output_dir / "context_mean_metric_histograms.png", dpi=180)
    plt.close()


def latex_table(frame: pd.DataFrame, path: Path, formats: dict[str, str]) -> None:
    display = frame.copy()
    for column, fmt in formats.items():
        if column in display:
            display[column] = display[column].map(
                lambda value: "--" if pd.isna(value) else format(value, fmt)
            )
    path.write_text(
        display.to_latex(index=False, escape=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores", type=Path, default=Path("hw2/data/judge_scores.csv")
    )
    parser.add_argument(
        "--gold", type=Path, default=Path("hw2/data/tau_bench_hw2_gold.csv")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("hw2/results"))
    parser.add_argument(
        "--tie-decimals",
        type=int,
        default=6,
        help="Scores are rounded to this precision before checking empirical ties.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    scores = pd.read_csv(args.scores)
    gold = pd.read_csv(args.gold)
    frame = validate_inputs(scores, gold)

    metrics = system_metrics(frame)
    bounds = boundedness_counts(frame)
    correlations = convergent_validity(frame)
    score_tie_rate, number_contexts = tie_probability(
        frame, "overall_badness", args.tie_decimals
    )
    loss_tie_rate, _ = tie_probability(frame, "brier_loss", args.tie_decimals)

    metrics.to_csv(args.output_dir / "system_metrics.csv", index=False)
    bounds.to_csv(args.output_dir / "boundedness.csv", index=False)
    correlations.to_csv(args.output_dir / "correlations.csv", index=False)
    save_histograms(frame, args.output_dir)

    bounds_display = bounds.copy()
    bounds_display["system"] = bounds_display["system"].str.extract(r"^(S\d)")[0]
    latex_table(
        bounds_display.rename(
            columns={
                "system": "System",
                "n": "N",
                "score_0_count": "Score = 0",
                "score_1_count": "Score = 1",
                "loss_0_count": "Loss = 0",
                "loss_1_count": "Loss = 1",
            }
        ),
        args.output_dir / "boundedness_table.tex",
        {},
    )
    score_bounds_display = bounds_display[
        ["system", "n", "score_0_count", "score_1_count"]
    ].copy()
    latex_table(
        score_bounds_display.rename(
            columns={
                "system": "System",
                "n": "N",
                "score_0_count": "Score = 0",
                "score_1_count": "Score = 1",
            }
        ),
        args.output_dir / "score_bounds_table.tex",
        {},
    )
    loss_bounds_display = bounds_display[
        ["system", "n", "loss_0_count", "loss_1_count"]
    ].copy()
    latex_table(
        loss_bounds_display.rename(
            columns={
                "system": "System",
                "n": "N",
                "loss_0_count": "Loss = 0 (perfect)",
                "loss_1_count": "Loss = 1 (max wrong)",
            }
        ),
        args.output_dir / "loss_bounds_table.tex",
        {},
    )
    metrics_display = metrics.copy()
    metrics_display["system"] = metrics_display["system"].str.extract(r"^(S\d)")[0]
    metrics_display["threshold"] = metrics_display.apply(
        lambda row: (
            f"above {np.nextafter(row['threshold'], -np.inf):.3f}"
            if row["threshold_above_max"]
            else f"{row['threshold']:.3f}"
        ),
        axis=1,
    )
    metrics_full_display = metrics_display.copy()
    operating_counts_display = metrics_display[
        ["system", "threshold", "TN", "FP", "FN", "TP"]
    ].copy()
    metrics_display = metrics_display[
        [
            "system",
            "threshold",
            "BDR@95CR",
            "clean_retention",
            "macro_F1",
            "AUPRC",
            "Cohens_kappa",
            "Brier",
            "abstention_rate",
        ]
    ]
    latex_table(
        metrics_display.rename(
            columns={
                "system": "System",
                "threshold": "Threshold",
                "clean_retention": "CR",
                "macro_F1": "Macro-F1",
                "Cohens_kappa": "Kappa",
                "Brier": "Brier loss",
                "abstention_rate": "Abstention",
            }
        ),
        args.output_dir / "system_metrics_table.tex",
        {
            "BDR@95CR": ".3f",
            "CR": ".3f",
            "Macro-F1": ".3f",
            "AUPRC": ".3f",
            "Kappa": ".3f",
            "Brier loss": ".3f",
            "Abstention": ".3f",
        },
    )
    latex_table(
        operating_counts_display.rename(
            columns={"system": "System", "threshold": "Threshold"}
        ),
        args.output_dir / "operating_counts_table.tex",
        {},
    )
    operating_counts_display.to_csv(
        args.output_dir / "operating_counts.csv", index=False
    )
    operating_metrics_display = metrics_full_display[
        [
            "system",
            "threshold",
            "TN",
            "FP",
            "FN",
            "TP",
            "BDR@95CR",
            "clean_retention",
            "macro_F1",
            "Cohens_kappa",
        ]
    ].copy()
    latex_table(
        operating_metrics_display.rename(
            columns={
                "system": "System",
                "threshold": "Threshold",
                "clean_retention": "CR",
                "macro_F1": "Macro-F1",
                "Cohens_kappa": "Kappa",
            }
        ),
        args.output_dir / "operating_metrics_table.tex",
        {
            "BDR@95CR": ".3f",
            "CR": ".3f",
            "Macro-F1": ".3f",
            "Kappa": ".3f",
        },
    )
    probabilistic_metrics_display = metrics_full_display[
        [
            "system",
            "Brier_sum",
            "Brier",
            "AUPRC",
            "human_review_count",
            "abstention_rate",
        ]
    ].copy()
    latex_table(
        probabilistic_metrics_display.rename(
            columns={
                "system": "System",
                "Brier_sum": "Sum squared loss",
                "Brier": "Mean Brier loss",
                "human_review_count": "Human-review N",
                "abstention_rate": "Abstention",
            }
        ),
        args.output_dir / "probabilistic_metrics_table.tex",
        {
            "Sum squared loss": ".4f",
            "Mean Brier loss": ".4f",
            "AUPRC": ".3f",
            "Abstention": ".3f",
        },
    )
    correlations_display = correlations.copy()
    short_metric_names = {
        "overall_badness": "Overall",
        "task_badness": "Task",
        "context_badness": "Context",
        "trajectory_badness": "Trajectory",
        "answer_badness": "Answer",
        "policy_badness": "Policy",
    }
    correlations_display["metric_1"] = correlations_display["metric_1"].map(short_metric_names)
    correlations_display["metric_2"] = correlations_display["metric_2"].map(short_metric_names)
    latex_table(
        correlations_display.rename(
            columns={
                "metric_1": "Metric 1",
                "metric_2": "Metric 2",
                "Pearson_r": "Pearson r",
                "Spearman_rho": "Spearman rho",
                "Kendall_tau_b": "Kendall tau-b",
                "valid_contexts": "Valid N",
            }
        ),
        args.output_dir / "correlation_table.tex",
        {"Pearson r": ".3f", "Spearman rho": ".3f", "Kendall tau-b": ".3f"},
    )
    (args.output_dir / "empirical_tie.tex").write_text(
        f"$\\widehat{{P}}_{{\\mathrm{{tie,score}}}}={score_tie_rate:.4f}$ and "
        f"$\\widehat{{P}}_{{\\mathrm{{tie,loss}}}}={loss_tie_rate:.4f}$ "
        f"(averaged over {number_contexts} contexts; values rounded to "
        f"{args.tie_decimals} decimal places).\n",
        encoding="utf-8",
    )
    print(f"Analysis complete. Results are in {args.output_dir}")


if __name__ == "__main__":
    main()
