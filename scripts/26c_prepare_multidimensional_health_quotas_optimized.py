
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import csv
import math

import pandas as pd


# ============================================================
# 26c - MULTIDIMENSIONAL HEALTH QUOTA OPTIMIZATION
# No full agent CSV is written.
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

OUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "health_status_assignment"
)

AGENTS = ROOT / (
    "outputs/agent_attribute_generation/"
    "school_attendance_assignment/"
    "116_agents_with_school_attendance.csv"
)

AGE_TARGETS = OUT / (
    "137_generated_scaled_age_based_health_targets.csv"
)

MARGINAL_TARGETS = OUT / (
    "151_health_multidimensional_quotas.csv"
)

JOINT_OUT = OUT / "153_health_joint_demographic_counts.csv"
QUOTAS_OUT = OUT / "154_health_optimized_joint_quotas.csv"
VALIDATION_OUT = OUT / "155_health_multidimensional_validation.csv"
SUMMARY_OUT = OUT / "156_health_optimization_summary.csv"

EXPECTED_TOTAL = 9_597_574
EXPECTED_5PLUS = 9_134_408

QUESTIONS = [
    "limitation_level",
    "disability_or_severe_limitation",
    "chronic_disease",
]

SEVERE = "Súlyosan korlátozott"
DISABILITY_POSITIVE = (
    "Fogyatékossága van vagy súlyosan korlátozott"
)

# One geographic-age cell at a time.
MAX_SWAPS_PER_CELL = 10
OPTIMIZATION_ROUNDS = 1

# Joint key:
# county, settlement type, age, sex, education, activity
GEO_COLUMNS = ["county_name", "settlement_type"]

JOINT_COLUMNS = [
    "county_name",
    "settlement_type",
    "health_age_group",
    "sex",
    "education",
    "economic_activity",
]

DIMENSION_NAMES = (
    "sex",
    "education",
    "economic_activity",
)


def age_group(age):
    if age < 5:
        return None
    if age <= 14:
        return "5–14 éves"
    if age <= 24:
        return "15–24 éves"
    if age <= 34:
        return "25–34 éves"
    if age <= 44:
        return "35–44 éves"
    if age <= 54:
        return "45–54 éves"
    if age <= 64:
        return "55–64 éves"
    if age <= 74:
        return "65–74 éves"
    if age <= 84:
        return "75–84 éves"
    return "85 éves és idősebb"


def normalize_county(value):
    value = str(value).strip()

    if value.endswith(" vármegye"):
        value = value[:-len(" vármegye")]

    return {
        "Gyor-Moson-Sopron": "Győr-Moson-Sopron",
        "Főváros": "Budapest",
        "Fováros": "Budapest",
    }.get(value, value)


def normalize_sex(value):
    value = str(value).strip()

    return {
        "male": "Férfi",
        "female": "Nő",
        "férfi": "Férfi",
        "nő": "Nő",
    }.get(value.lower(), value)


def make_joint_key(row):
    age = int(row["exact_age"])

    if age < 5:
        return None

    if age < 15:
        education = "15 évesnél fiatalabb személy"
        activity = "15 évesnél fiatalabb személy"
    else:
        education = row["education_level_calibrated"].strip()
        activity = row[
            "economic_activity_status_calibrated"
        ].strip()

    return (
        normalize_county(row["county_name"]),
        row["settlement_type"].strip(),
        age_group(age),
        normalize_sex(row["sex"]),
        education,
        activity,
    )


def dimension_keys(joint_key, question, response):
    county, settlement, _, sex, education, activity = joint_key

    for dimension, category in (
        ("sex", sex),
        ("education", education),
        ("economic_activity", activity),
    ):
        yield (
            county,
            settlement,
            dimension,
            category,
            question,
            response,
        )


def allocate_proportionally(capacities, amount):
    """
    Integer Hamilton allocation within remaining capacities.
    Sum of allocated quotas equals amount exactly.
    """
    total = sum(capacities.values())

    if amount < 0 or amount > total:
        raise ValueError(
            f"Invalid allocation: {amount} of {total}"
        )

    if amount == 0:
        return {key: 0 for key in capacities}

    if amount == total:
        return dict(capacities)

    result = {
        key: capacity * amount // total
        for key, capacity in capacities.items()
    }

    remainder = amount - sum(result.values())

    order = sorted(
        capacities,
        key=lambda key: (
            -((capacities[key] * amount) % total),
            key,
        ),
    )

    for key in order[:remainder]:
        result[key] += 1

    if sum(result.values()) != amount:
        raise AssertionError("Integer allocation failed")

    if any(result[k] > capacities[k] for k in capacities):
        raise AssertionError("Capacity exceeded")

    return result


def count_joint_groups():
    joint_counts = Counter()
    employment_counts = Counter()
    total = 0
    under_5 = 0

    with AGENTS.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        required = {
            "county_name",
            "settlement_type",
            "exact_age",
            "sex",
            "education_level_calibrated",
            "economic_activity_status_calibrated",
            "employment_layer_status",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        for row in reader:
            total += 1

            employment_counts[
                row["employment_layer_status"].strip()
            ] += 1

            key = make_joint_key(row)

            if key is None:
                under_5 += 1
            else:
                joint_counts[key] += 1

            if total % 1_000_000 == 0:
                print(f"Counting agents: {total:,}")

    if total != EXPECTED_TOTAL:
        raise ValueError(
            f"Population mismatch: {total:,}"
        )

    if sum(joint_counts.values()) != EXPECTED_5PLUS:
        raise ValueError("5+ population mismatch")

    if total != under_5 + sum(joint_counts.values()):
        raise ValueError("Population conservation failed")

    return joint_counts, employment_counts, total, under_5


def load_targets():
    ages = pd.read_csv(
        AGE_TARGETS, keep_default_na=False
    )
    margins = pd.read_csv(
        MARGINAL_TARGETS, keep_default_na=False
    )

    age_targets = defaultdict(dict)
    margin_targets = {}

    for row in ages.itertuples(index=False):
        key = (
            row.county_name,
            row.settlement_type,
            row.health_age_group,
            row.health_question,
        )

        response = row.health_response_category

        if response in age_targets[key]:
            raise ValueError(f"Duplicate age target: {key}")

        age_targets[key][response] = int(row.target_count)

    for row in margins.itertuples(index=False):
        key = (
            row.county_name,
            row.settlement_type,
            row.dimension_group,
            row.dimension_category,
            row.health_question,
            row.health_response_category,
        )

        if key in margin_targets:
            raise ValueError(f"Duplicate marginal target: {key}")

        margin_targets[key] = int(row.scaled_target_count)

    if any(value < 0 for value in margin_targets.values()):
        raise ValueError("Negative marginal quota")

    return age_targets, margin_targets


def initialize_question(
    question,
    joint_counts,
    by_age,
    age_targets,
    allocations,
):
    """
    Allocate exact age-response targets.

    For disability, all previously allocated severe-limitation
    agents are reserved inside the positive disability category.
    """
    for age_key, groups in by_age.items():
        county, settlement, age = age_key
        target_key = age_key + (question,)

        targets = age_targets.get(target_key)

        if targets is None:
            raise ValueError(f"Missing age target: {target_key}")

        population = sum(joint_counts[g] for g in groups)

        if sum(targets.values()) != population:
            raise ValueError(
                f"Age target mismatch: {target_key}"
            )

        capacities = {
            g: joint_counts[g]
            for g in groups
        }

        reserved = {g: 0 for g in groups}
        current = {g: Counter() for g in groups}

        if question == "disability_or_severe_limitation":
            reserved = {
                g: allocations["limitation_level"][g].get(
                    SEVERE, 0
                )
                for g in groups
            }

            positive_target = targets.get(
                DISABILITY_POSITIVE, 0
            )

            reserved_total = sum(reserved.values())

            if reserved_total > positive_target:
                raise ValueError(
                    f"Disability/severe conflict: {age_key}"
                )

            for g in groups:
                current[g][DISABILITY_POSITIVE] = reserved[g]
                capacities[g] -= reserved[g]

            remaining_positive = (
                positive_target - reserved_total
            )

            extra = allocate_proportionally(
                capacities, remaining_positive
            )

            for g in groups:
                current[g][DISABILITY_POSITIVE] += extra[g]
                capacities[g] -= extra[g]

            response_order = [
                r for r in targets
                if r != DISABILITY_POSITIVE
            ]

        else:
            response_order = list(targets)

            if question == "limitation_level":
                response_order.sort(
                    key=lambda r: (
                        r != SEVERE,
                        -targets[r],
                        r,
                    )
                )
            else:
                response_order.sort(
                    key=lambda r: (-targets[r], r)
                )

        for response in response_order:
            amount = int(targets[response])

            assigned = allocate_proportionally(
                capacities, amount
            )

            for g in groups:
                current[g][response] += assigned[g]
                capacities[g] -= assigned[g]

        if any(capacities.values()):
            raise AssertionError(
                f"Unassigned capacity: {target_key}"
            )

        for g in groups:
            if sum(current[g].values()) != joint_counts[g]:
                raise AssertionError("Joint group capacity mismatch")

            allocations[question][g] = current[g]


def build_actual_margins(allocations):
    actual = Counter()

    for question, question_allocations in allocations.items():
        for group, responses in question_allocations.items():
            for response, count in responses.items():
                if count:
                    for key in dimension_keys(
                        group, question, response
                    ):
                        actual[key] += count

    return actual


def total_l1(actual, targets, question=None, dimension=None):
    total = 0

    keys = set(targets) | set(actual)

    for key in keys:
        if question is not None and key[4] != question:
            continue
        if dimension is not None and key[2] != dimension:
            continue

        total += abs(actual.get(key, 0) - targets.get(key, 0))

    return total


def move_changes(group, question, source, destination):
    changes = Counter()

    for key in dimension_keys(group, question, source):
        changes[key] -= 1

    for key in dimension_keys(group, question, destination):
        changes[key] += 1

    return {
        key: value
        for key, value in changes.items()
        if value != 0
    }


def change_cost(changes, actual, targets):
    delta = 0

    for key, change in changes.items():
        old = actual.get(key, 0)
        target = targets.get(key, 0)

        delta += (
            abs(old + change - target)
            - abs(old - target)
        )

    return delta


def optimize_question(
    question,
    by_age,
    allocations,
    targets,
    actual,
):
    """
    Pairwise swaps preserve age-response totals and
    joint demographic group sizes.

    The positive disability quota may never drop below
    the severe-limitation quota in the same joint group.
    """
    swaps = 0

    for _ in range(OPTIMIZATION_ROUNDS):
        for age_key, groups in by_age.items():
            responses = sorted({
                response
                for g in groups
                for response in allocations[question][g]
            })

            for _step in range(MAX_SWAPS_PER_CELL):
                best = None

                for response_a, response_b in combinations(
                    responses, 2
                ):
                    candidates_ab = []
                    candidates_ba = []

                    for group in groups:
                        current = allocations[question][group]

                        severe_count = 0
                        if question == "disability_or_severe_limitation":
                            severe_count = (
                                allocations["limitation_level"][
                                    group
                                ].get(SEVERE, 0)
                            )

                        floor_a = (
                            severe_count
                            if (
                                question
                                == "disability_or_severe_limitation"
                                and response_a == DISABILITY_POSITIVE
                            )
                            else 0
                        )

                        floor_b = (
                            severe_count
                            if (
                                question
                                == "disability_or_severe_limitation"
                                and response_b == DISABILITY_POSITIVE
                            )
                            else 0
                        )

                        if current.get(response_a, 0) > floor_a:
                            change = move_changes(
                                group,
                                question,
                                response_a,
                                response_b,
                            )
                            score = change_cost(
                                change, actual, targets
                            )

                            candidates_ab.append(
                                (score, group, change)
                            )

                        if current.get(response_b, 0) > floor_b:
                            change = move_changes(
                                group,
                                question,
                                response_b,
                                response_a,
                            )
                            score = change_cost(
                                change, actual, targets
                            )

                            candidates_ba.append(
                                (score, group, change)
                            )

                    # Shortlist promising single moves, but
                    # evaluate each combined swap exactly.
                    candidates_ab.sort(
                        key=lambda x: (x[0], x[1])
                    )
                    candidates_ba.sort(
                        key=lambda x: (x[0], x[1])
                    )

                    for _, ga, change_a in candidates_ab[:8]:
                        for _, gb, change_b in candidates_ba[:8]:
                            if ga == gb:
                                continue

                            combined = Counter(change_a)
                            combined.update(change_b)

                            combined = {
                                k: v for k, v in combined.items()
                                if v
                            }

                            delta = change_cost(
                                combined, actual, targets
                            )

                            if delta < 0 and (
                                best is None or delta < best[0]
                            ):
                                best = (
                                    delta,
                                    ga,
                                    gb,
                                    response_a,
                                    response_b,
                                    combined,
                                )

                if best is None:
                    break

                _, ga, gb, ra, rb, changes = best

                allocations[question][ga][ra] -= 1
                allocations[question][ga][rb] += 1
                allocations[question][gb][rb] -= 1
                allocations[question][gb][ra] += 1

                for key, delta in changes.items():
                    actual[key] += delta

                swaps += 1

    return swaps


def validate(
    joint_counts,
    by_age,
    allocations,
    age_targets,
    margin_targets,
    actual_margins,
):
    # Every agent receives exactly one answer per question.
    for question in QUESTIONS:
        for group, population in joint_counts.items():
            responses = allocations[question].get(group, {})

            if any(v < 0 for v in responses.values()):
                raise AssertionError("Negative allocation")

            if sum(responses.values()) != population:
                raise AssertionError(
                    f"Joint group population mismatch: {group}"
                )

    # Hard age targets must be exact.
    age_errors = 0

    for age_key, groups in by_age.items():
        for question in QUESTIONS:
            expected = age_targets[age_key + (question,)]

            for response, target in expected.items():
                assigned = sum(
                    allocations[question][g].get(response, 0)
                    for g in groups
                )

                age_errors += abs(assigned - target)

    if age_errors:
        raise AssertionError(
            f"Age target errors: {age_errors}"
        )

    # Logical implication at joint-group level.
    logic_conflicts = 0

    for group in joint_counts:
        severe = allocations["limitation_level"][group].get(
            SEVERE, 0
        )
        positive = allocations[
            "disability_or_severe_limitation"
        ][group].get(DISABILITY_POSITIVE, 0)

        if severe > positive:
            logic_conflicts += 1

    if logic_conflicts:
        raise AssertionError(
            f"Health logic conflicts: {logic_conflicts}"
        )

    return age_errors, logic_conflicts


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    print("1/6 Reading agent demographic counts...")

    joint_counts, employment, total, under_5 = (
        count_joint_groups()
    )

    by_age = defaultdict(list)

    for group in sorted(joint_counts):
        by_age[group[:3]].append(group)

    print("Joint demographic groups:", len(joint_counts))
    print("Geography-age groups:", len(by_age))

    joint_rows = [
        dict(zip(JOINT_COLUMNS, group), agent_count=count)
        for group, count in sorted(joint_counts.items())
    ]

    pd.DataFrame(joint_rows).to_csv(
        JOINT_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    print("2/6 Loading age and marginal targets...")

    age_targets, margin_targets = load_targets()

    allocations = {q: {} for q in QUESTIONS}


    print("3/6 Initializing and optimizing health quotas...")

    allocations = {q: {} for q in QUESTIONS}

    before = {}
    swaps_by_question = {}

    # IMPORTANT:
    # First optimize limitation.
    # Only afterwards initialize disability using the
    # FINAL severe-limitation quotas.
    #
    # Chronic disease is handled independently.

    processing_order = [
        "limitation_level",
        "disability_or_severe_limitation",
        "chronic_disease",
    ]

    actual_margins = Counter()

    for question in processing_order:

        print(
            f"\nInitializing: {question}",
            flush=True,
        )

        initialize_question(
            question,
            joint_counts,
            by_age,
            age_targets,
            allocations,
        )

        # Recompute margins after initializing this question.
        actual_margins = build_actual_margins(
            allocations
        )

        before[question] = total_l1(
            actual_margins,
            margin_targets,
            question=question,
        )

        print(
            f"Initial L1: {before[question]:,}",
            flush=True,
        )

        swaps = optimize_question(
            question,
            by_age,
            allocations,
            margin_targets,
            actual_margins,
        )

        swaps_by_question[question] = swaps

        after_l1 = total_l1(
            actual_margins,
            margin_targets,
            question=question,
        )

        print(
            f"{question}: "
            f"swaps={swaps:,}; "
            f"L1 before={before[question]:,}; "
            f"L1 after={after_l1:,}",
            flush=True,
        )

    print("\n4/6 All health questions optimized.")


    print("5/6 Validating hard constraints...")

    # Recount from final allocations independently.
    final_actual = build_actual_margins(allocations)

    if final_actual != actual_margins:
        raise AssertionError(
            "Incremental marginal counts do not match recount"
        )

    age_errors, logic_conflicts = validate(
        joint_counts,
        by_age,
        allocations,
        age_targets,
        margin_targets,
        final_actual,
    )

    quota_rows = []

    for question in QUESTIONS:
        for group in sorted(joint_counts):
            for response, count in sorted(
                allocations[question][group].items()
            ):
                quota_rows.append({
                    **dict(zip(JOINT_COLUMNS, group)),
                    "health_question": question,
                    "health_response_category": response,
                    "assigned_quota": count,
                    "joint_group_count": joint_counts[group],
                })

    pd.DataFrame(quota_rows).to_csv(
        QUOTAS_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    validation_rows = []

    all_margin_keys = sorted(
        set(margin_targets) | set(final_actual)
    )

    for key in all_margin_keys:
        target = margin_targets.get(key, 0)
        assigned = final_actual.get(key, 0)

        validation_rows.append({
            "county_name": key[0],
            "settlement_type": key[1],
            "dimension_group": key[2],
            "dimension_category": key[3],
            "health_question": key[4],
            "health_response_category": key[5],
            "target_count": target,
            "assigned_count": assigned,
            "difference": assigned - target,
            "absolute_difference": abs(assigned - target),
        })

    pd.DataFrame(validation_rows).to_csv(
        VALIDATION_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    print("6/6 Writing nationwide summary...")

    summary = [
        ("total_agents", total),
        ("age_5plus_agents", sum(joint_counts.values())),
        ("under_5_agents", under_5),
        ("joint_demographic_groups", len(joint_counts)),
        ("geography_age_groups", len(by_age)),
        ("hard_age_target_absolute_error", age_errors),
        ("severe_disability_logic_conflicts", logic_conflicts),
    ]

    for status, count in sorted(employment.items()):
        summary.append(
            (f"employment__{status}", count)
        )

    for question in QUESTIONS:
        final_l1 = total_l1(
            final_actual,
            margin_targets,
            question=question,
        )

        summary.extend([
            (
                f"initial_l1__{question}",
                before[question],
            ),
            (
                f"optimized_l1__{question}",
                final_l1,
            ),
            (
                f"accepted_swaps__{question}",
                swaps_by_question[question],
            ),
        ])

        for dimension in DIMENSION_NAMES:
            summary.append((
                f"optimized_l1__{question}__{dimension}",
                total_l1(
                    final_actual,
                    margin_targets,
                    question=question,
                    dimension=dimension,
                ),
            ))

        assigned_total = sum(
            sum(responses.values())
            for responses in allocations[question].values()
        )

        summary.append((
            f"assigned_total__{question}",
            assigned_total,
        ))

        if assigned_total != EXPECTED_5PLUS:
            raise AssertionError(
                f"Question total mismatch: {question}"
            )

    pd.DataFrame(
        summary,
        columns=["metric", "value"],
    ).to_csv(
        SUMMARY_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 65)
    print("PANSIM HEALTH QUOTA OPTIMIZATION FINISHED")
    print("=" * 65)

    print(f"Total agents: {total:,}")
    print(f"5+ agents: {sum(joint_counts.values()):,}")
    print(f"Under 5: {under_5:,}")
    print(f"Age target absolute error: {age_errors:,}")
    print(f"Logical conflicts: {logic_conflicts:,}")

    for question in QUESTIONS:
        print(
            f"{question}: "
            f"{before[question]:,} -> "
            f"{total_l1(final_actual, margin_targets, question=question):,}"
        )

    print("\nReports:")
    for path in (
        JOINT_OUT,
        QUOTAS_OUT,
        VALIDATION_OUT,
        SUMMARY_OUT,
    ):
        print(path)


if __name__ == "__main__":
    main()
