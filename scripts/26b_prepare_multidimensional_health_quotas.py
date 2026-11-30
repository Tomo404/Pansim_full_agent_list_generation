
from pathlib import Path
from collections import defaultdict
import math
import pandas as pd

# ============================================================
# PANSIM 26b - MULTIDIMENSIONAL HEALTH QUOTAS
#
# Only aggregate CSV inputs.
# Does not modify or generate any agent file.
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

OUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "health_status_assignment"
)

HEALTH_LONG = OUT / "121_health_status_hier_long.csv"
AGE_TARGETS = OUT / "137_generated_scaled_age_based_health_targets.csv"
AGENT_COUNTS = OUT / "149_health_dimension_preflight.csv"

QUOTAS_CSV = OUT / "151_health_multidimensional_quotas.csv"
SUMMARY_CSV = OUT / "152_health_multidimensional_quota_summary.csv"

DIMENSIONS = ["sex", "education", "economic_activity"]

QUESTIONS = [
    "disability_or_severe_limitation",
    "chronic_disease",
    "limitation_level",
]

GEO = ["county_name", "settlement_type"]
DEMO = GEO + ["dimension_group", "dimension_category"]

POSITIVE_DISABILITY = (
    "Fogyatékossága van vagy súlyosan korlátozott"
)
SEVERE_LIMITATION = "Súlyosan korlátozott"


def allocate_largest_remainder(weights, total):
    source_total = sum(weights.values())

    if total < 0 or source_total <= 0:
        raise ValueError(
            f"Invalid quota source: total={total}, "
            f"source_total={source_total}"
        )

    raw = {
        category: value * total / source_total
        for category, value in weights.items()
    }

    result = {
        category: math.floor(value)
        for category, value in raw.items()
    }

    missing = total - sum(result.values())

    order = sorted(
        raw,
        key=lambda category: (
            -(raw[category] - result[category]),
            category,
        )
    )

    for category in order[:missing]:
        result[category] += 1

    if sum(result.values()) != total:
        raise RuntimeError("Quota allocation mismatch")

    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(
        HEALTH_LONG, keep_default_na=False
    )
    ages = pd.read_csv(
        AGE_TARGETS, keep_default_na=False
    )
    agents = pd.read_csv(
        AGENT_COUNTS, keep_default_na=False
    )

    if not agents[
        "category_exists_in_source"
    ].astype(str).str.lower().eq("true").all():
        raise ValueError(
            "Unmapped demographic categories detected"
        )

    if agents.duplicated(DEMO).any():
        raise ValueError(
            "Duplicate agent demographic groups"
        )

    if (agents["agent_count"] < 0).any():
        raise ValueError("Negative agent count")

    if set(ages["health_question"]) != set(QUESTIONS):
        raise ValueError("Unexpected age target questions")

    source = source[
        source["dimension_group"].isin(DIMENSIONS)
    ].copy()

    weights = defaultdict(lambda: defaultdict(int))

    for row in source.itertuples(index=False):
        demo_key = (
            row.county_name,
            row.settlement_type,
            row.dimension_group,
            row.dimension_category,
        )

        key = demo_key + (row.health_question,)

        weights[key][row.health_response_category] += (
            int(row.health_count)
        )

    rows = []
    missing_source_groups = []

    for row in agents.itertuples(index=False):
        demo_key = (
            row.county_name,
            row.settlement_type,
            row.dimension_group,
            row.dimension_category,
        )

        agent_count = int(row.agent_count)

        for question in QUESTIONS:
            key = demo_key + (question,)
            response_weights = dict(weights.get(key, {}))

            if not response_weights:
                missing_source_groups.append(key)
                continue

            allocation = allocate_largest_remainder(
                response_weights,
                agent_count,
            )

            for response, quota in allocation.items():
                rows.append({
                    "county_name": demo_key[0],
                    "settlement_type": demo_key[1],
                    "dimension_group": demo_key[2],
                    "dimension_category": demo_key[3],
                    "health_question": question,
                    "health_response_category": response,
                    "scaled_target_count": quota,
                    "generated_group_count": agent_count,
                })

    if missing_source_groups:
        raise ValueError(
            "Missing source distributions: "
            f"{missing_source_groups[:10]}"
        )

    quotas = pd.DataFrame(rows)

    if quotas.empty:
        raise ValueError("No quotas generated")

    # --------------------------------------------------------
    # Validate that dimension groups contain the same agents
    # as the age-based targets, separately by geography.
    # --------------------------------------------------------

    age_totals = (
        ages.groupby(
            GEO + ["health_question"]
        )["target_count"]
        .sum()
    )

    quota_totals = (
        quotas.groupby(
            GEO + ["dimension_group", "health_question"]
        )["scaled_target_count"]
        .sum()
    )

    mismatches = []

    for key, value in quota_totals.items():
        county, settlement_type, dimension, question = key

        expected = age_totals.get(
            (county, settlement_type, question),
            None,
        )

        if expected is None or value != expected:
            mismatches.append({
                "key": key,
                "expected": expected,
                "actual": value,
            })

    if mismatches:
        raise ValueError(
            f"Dimension/age total mismatches: "
            f"{mismatches[:10]}"
        )

    # --------------------------------------------------------
    # Necessary consistency test:
    # severe limitation implies disability or severe
    # limitation in the combined question.
    # --------------------------------------------------------

    contradictions = []

    for demo_key, group in quotas.groupby(DEMO):
        severe = int(
            group.loc[
                (group["health_question"] == "limitation_level")
                & (
                    group["health_response_category"]
                    == SEVERE_LIMITATION
                ),
                "scaled_target_count",
            ].sum()
        )

        positive = int(
            group.loc[
                (
                    group["health_question"]
                    == "disability_or_severe_limitation"
                )
                & (
                    group["health_response_category"]
                    == POSITIVE_DISABILITY
                ),
                "scaled_target_count",
            ].sum()
        )

        if severe > positive:
            contradictions.append({
                "demographic_group": demo_key,
                "severe": severe,
                "positive_disability": positive,
            })

    # --------------------------------------------------------
    # Save only if aggregate checks passed.
    # --------------------------------------------------------

    quotas = quotas.sort_values(
        DEMO + [
            "health_question",
            "health_response_category",
        ]
    )

    quotas.to_csv(
        QUOTAS_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    summary = [
        ("agent_groups", len(agents)),
        ("health_quota_rows", len(quotas)),
        ("missing_source_groups", len(missing_source_groups)),
        ("dimension_age_total_mismatches", len(mismatches)),
        ("severe_disability_necessary_conflicts",
         len(contradictions)),
    ]

    for dimension in DIMENSIONS:
        subset = quotas.loc[
            quotas["dimension_group"] == dimension
        ]

        for question in QUESTIONS:
            question_subset = subset.loc[
                subset["health_question"] == question
            ]

            summary.append((
                f"total__{dimension}__{question}",
                int(
                    question_subset[
                        "scaled_target_count"
                    ].sum()
                )
            ))

    pd.DataFrame(
        summary,
        columns=["metric", "value"],
    ).to_csv(
        SUMMARY_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 65)
    print("PANSIM 26b - MULTIDIMENSIONAL HEALTH QUOTAS")
    print("=" * 65)
    print("Agent demographic groups:", len(agents))
    print("Quota rows:", len(quotas))
    print("Missing source groups:", len(missing_source_groups))
    print("Dimension/age total mismatches:", len(mismatches))
    print("Severe/disability necessary conflicts:", len(contradictions))

    print("\nScaled target totals:")
    for dimension in DIMENSIONS:
        for question in QUESTIONS:
            total = int(
                quotas.loc[
                    (quotas["dimension_group"] == dimension)
                    & (quotas["health_question"] == question),
                    "scaled_target_count",
                ].sum()
            )
            print(f"  {dimension} / {question}: {total:,}")

    print("\nOutput:")
    print(QUOTAS_CSV)
    print(SUMMARY_CSV)

    if contradictions:
        print("\nExamples of necessary-condition conflicts:")
        for item in contradictions[:10]:
            print(item)

    print("\nAggregate quota preparation complete.")


if __name__ == "__main__":
    main()
