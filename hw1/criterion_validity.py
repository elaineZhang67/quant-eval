#!/usr/bin/env python3
"""Compute criterion validity for the two automatic preferences.

Each TSV row contains a context followed by a strict descending ranking of
categories 1,...,20.  Criterion validity is the proportion of unordered
decision pairs for which an automatic preference agrees with the target:

    validity = concordant pairs / (concordant pairs + discordant pairs)

Because the rankings are strict (there are no ties), the corresponding
Kendall rank correlation is tau = 2 * validity - 1.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence


Ranking = tuple[int, ...]
Rankings = dict[str, Ranking]


@dataclass(frozen=True)
class Result:
    scenario: str
    measure: str
    contexts: int
    pairs: int
    concordant: int
    discordant: int

    @property
    def validity(self) -> float:
        return self.concordant / self.pairs

    @property
    def kendall_tau(self) -> float:
        return (self.concordant - self.discordant) / self.pairs


def load_rankings(path: Path, categories: int = 20) -> Rankings:
    """Load and validate one headerless TSV file.

    Parsing is deliberately based on tabs rather than CSV quote handling:
    phrases may contain ordinary quote characters, but tabs separate fields.
    """
    rankings: Rankings = {}
    expected = set(range(1, categories + 1))

    with path.open("r", encoding="utf-8", newline="") as file:
        for line_number, line in enumerate(file, start=1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != categories + 1:
                raise ValueError(
                    f"{path}:{line_number}: expected {categories + 1} fields, "
                    f"found {len(fields)}"
                )

            context = fields[0]
            if context in rankings:
                raise ValueError(f"{path}:{line_number}: duplicate context {context!r}")

            try:
                ranking = tuple(int(value) for value in fields[1:])
            except ValueError as error:
                raise ValueError(
                    f"{path}:{line_number}: category labels must be integers"
                ) from error

            if set(ranking) != expected or len(ranking) != categories:
                raise ValueError(
                    f"{path}:{line_number}: ranking must be a permutation of "
                    f"1,...,{categories}"
                )
            rankings[context] = ranking

    return rankings


def validate_contexts(target: Rankings, **measures: Rankings) -> None:
    """Require every file to contain exactly the same context keys."""
    target_contexts = set(target)
    for name, rankings in measures.items():
        missing = target_contexts - set(rankings)
        extra = set(rankings) - target_contexts
        if missing or extra:
            raise ValueError(
                f"Context mismatch for {name}: {len(missing)} missing and "
                f"{len(extra)} extra"
            )


def pair_counts(
    target_order: Sequence[int],
    measured_order: Sequence[int],
    eligible_categories: Sequence[int],
) -> tuple[int, int]:
    """Return (concordant, discordant) over all eligible unordered pairs."""
    target_position = {category: rank for rank, category in enumerate(target_order)}
    measured_position = {
        category: rank for rank, category in enumerate(measured_order)
    }

    concordant = 0
    discordant = 0
    for left_index, left in enumerate(eligible_categories):
        for right in eligible_categories[left_index + 1 :]:
            target_difference = target_position[left] - target_position[right]
            measured_difference = measured_position[left] - measured_position[right]
            if target_difference * measured_difference > 0:
                concordant += 1
            else:
                discordant += 1
    return concordant, discordant


def evaluate(
    scenario: str,
    measure_name: str,
    target: Mapping[str, Ranking],
    measured: Mapping[str, Ranking],
    contexts: Iterable[str],
    eligible: Callable[[Ranking], Sequence[int]],
) -> Result:
    """Aggregate pairwise agreement with the target over one use scenario."""
    context_list = list(contexts)
    concordant = 0
    discordant = 0

    for context in context_list:
        target_order = target[context]
        current_concordant, current_discordant = pair_counts(
            target_order,
            measured[context],
            eligible(target_order),
        )
        concordant += current_concordant
        discordant += current_discordant

    pairs = concordant + discordant
    if not context_list or pairs == 0:
        raise ValueError(f"Scenario {scenario!r} contains no comparisons")

    return Result(
        scenario=scenario,
        measure=measure_name,
        contexts=len(context_list),
        pairs=pairs,
        concordant=concordant,
        discordant=discordant,
    )


def compute_all(data_dir: Path) -> list[Result]:
    target = load_rankings(data_dir / "target.tsv")
    preference_a = load_rankings(data_dir / "preference_a.tsv")
    preference_b = load_rankings(data_dir / "preference_b.tsv")
    validate_contexts(target, preference_a=preference_a, preference_b=preference_b)

    all_contexts = list(target)
    the_contexts = [
        context
        for context in all_contexts
        if context.split() and context.split()[0].casefold() == "the"
    ]
    measures = (("delta_a", preference_a), ("delta_b", preference_b))
    scenarios = (
        ("all_contexts_all_categories", all_contexts, lambda order: order),
        ("starts_with_the_all_categories", the_contexts, lambda order: order),
        ("all_contexts_target_top_3", all_contexts, lambda order: order[:3]),
    )

    return [
        evaluate(scenario, measure_name, target, measured, contexts, eligible)
        for scenario, contexts, eligible in scenarios
        for measure_name, measured in measures
    ]


def print_results(results: Sequence[Result]) -> None:
    header = (
        f"{'scenario':36} {'measure':8} {'contexts':>8} {'pairs':>9} "
        f"{'agree':>9} {'disagree':>9} {'validity':>10} {'tau':>10}"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        print(
            f"{result.scenario:36} {result.measure:8} "
            f"{result.contexts:8d} {result.pairs:9d} "
            f"{result.concordant:9d} {result.discordant:9d} "
            f"{result.validity:10.6f} {result.kendall_tau:10.6f}"
        )


def write_results(path: Path, results: Sequence[Result]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "scenario\tmeasure\tcontexts\tpairs\tconcordant\tdiscordant"
        "\tcriterion_validity\tkendall_tau\n"
    )
    rows = [columns]
    for result in results:
        rows.append(
            f"{result.scenario}\t{result.measure}\t{result.contexts}\t{result.pairs}"
            f"\t{result.concordant}\t{result.discordant}"
            f"\t{result.validity:.9f}\t{result.kendall_tau:.9f}\n"
        )
    path.write_text("".join(rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Directory containing target.tsv, preference_a.tsv, and preference_b.tsv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent
        / "results"
        / "criterion_validity_results.tsv",
        help="TSV file to write",
    )
    args = parser.parse_args()

    results = compute_all(args.data_dir)
    print_results(results)
    write_results(args.output, results)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
