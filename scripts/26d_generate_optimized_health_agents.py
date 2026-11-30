
from pathlib import Path
from collections import Counter, defaultdict
import csv
import random
import shutil
import math
import os

# ============================================================
# PANSIM 26d - FINAL OPTIMIZED HEALTH ASSIGNMENT
#
# Input: 116 agents + 153/154 quotas + 137/151 targets
# Output: one full agent CSV + validation reports
#
# No intermediate full agent CSV.
# No multi-million-agent list in RAM.
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

OUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "health_status_assignment"
)

INPUT_AGENTS = ROOT / (
    "outputs/agent_attribute_generation/"
    "school_attendance_assignment/"
    "116_agents_with_school_attendance.csv"
)

JOINT_COUNTS = OUT / "153_health_joint_demographic_counts.csv"
OPTIMIZED_QUOTAS = OUT / "154_health_optimized_joint_quotas.csv"
AGE_TARGETS = OUT / "137_generated_scaled_age_based_health_targets.csv"
MARGINAL_TARGETS = OUT / "151_health_multidimensional_quotas.csv"

FINAL_AGENTS = OUT / "157_agents_with_optimized_health_status.csv"
VALIDATION_AGE = OUT / "158_health_final_age_validation.csv"
VALIDATION_MARGINS = OUT / "159_health_final_dimension_validation.csv"
SUMMARY = OUT / "160_health_final_summary.csv"
CROSS_TABLES = OUT / "161_health_final_cross_tables.csv"
METHOD_NOTES = OUT / "162_health_final_method_notes.csv"

RANDOM_SEED = 42

EXPECTED_TOTAL = 9_597_574
EXPECTED_5PLUS = 9_134_408
EXPECTED_UNDER_5 = 463_166

UNDER_5 = "UNDER_5_NOT_IN_SOURCE"
NAPP = "NAPP"

QUESTIONS = [
    "limitation_level",
    "disability_or_severe_limitation",
    "chronic_disease",
]

OUTPUT_COLUMNS = {
    "limitation_level": "health_limitation_status",
    "disability_or_severe_limitation": "health_disability_status",
    "chronic_disease": "health_chronic_disease_status",
}

METHOD_COLUMNS = {
    "limitation_level": "health_limitation_assignment_method",
    "disability_or_severe_limitation": "health_disability_assignment_method",
    "chronic_disease": "health_chronic_disease_assignment_method",
}

SEVERE = "Súlyosan korlátozott"

DISABILITY_POSITIVE = (
    "Fogyatékossága van vagy súlyosan korlátozott"
)

ASSIGNMENT_METHOD = "OPTIMIZED_JOINT_QUOTA"

JOINT_COLUMNS = [
    "county_name",
    "settlement_type",
    "health_age_group",
    "sex",
    "education",
    "economic_activity",
]

EXPECTED_EMPLOYMENT = {
    "EMP_DOM": 4_594_974,
    "EMP_FOREIGN": 122_581,
    "NOT_EMP": 4_880_019,
}


# ============================================================
# 1. NORMALIZATION
# Must match script 26c.
# ============================================================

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
        "ferfi": "Férfi",
        "férfi": "Férfi",
        "no": "Nő",
        "nő": "Nő",
    }.get(value.lower(), value)


def map_age(age):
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


def agent_joint_key(row, age):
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
        map_age(age),
        normalize_sex(row["sex"]),
        education,
        activity,
    )


def parse_nonnegative_integer(value, label):
    try:
        number = int(str(value).strip())
    except (ValueError, TypeError) as error:
        raise ValueError(
            f"Invalid integer in {label}: {value!r}"
        ) from error

    if number < 0:
        raise ValueError(
            f"Negative integer in {label}: {number}"
        )

    return number


def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, columns):
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 2. LOAD AND VALIDATE OPTIMIZED QUOTAS
# ============================================================

def load_joint_populations():
    rows = load_csv(JOINT_COUNTS)
    populations = {}

    for row in rows:
        key = tuple(
            row[column] for column in JOINT_COLUMNS
        )

        if key in populations:
            raise ValueError(
                f"Duplicate joint group: {key}"
            )

        populations[key] = parse_nonnegative_integer(
            row["agent_count"], "153 agent_count"
        )

    if sum(populations.values()) != EXPECTED_5PLUS:
        raise ValueError(
            "153 population total mismatch"
        )

    if len(populations) != 17_269:
        raise ValueError(
            f"Unexpected joint group count: "
            f"{len(populations)}"
        )

    return populations


def load_optimized_quotas(populations):
    rows = load_csv(OPTIMIZED_QUOTAS)

    quotas = {
        question: defaultdict(dict)
        for question in QUESTIONS
    }

    for row in rows:
        group = tuple(
            row[column] for column in JOINT_COLUMNS
        )

        question = row["health_question"]
        response = row["health_response_category"]

        if question not in quotas:
            raise ValueError(
                f"Unexpected question: {question}"
            )

        if group not in populations:
            raise ValueError(
                f"Unknown demographic group: {group}"
            )

        if response in quotas[question][group]:
            raise ValueError(
                f"Duplicate response quota: "
                f"{question}, {group}, {response}"
            )

        count = parse_nonnegative_integer(
            row["assigned_quota"], "154 assigned_quota"
        )

        group_count = parse_nonnegative_integer(
            row["joint_group_count"], "154 joint_group_count"
        )

        if group_count != populations[group]:
            raise ValueError(
                f"153/154 group size mismatch: {group}"
            )

        quotas[question][group][response] = count

    for question in QUESTIONS:
        if set(quotas[question]) != set(populations):
            raise ValueError(
                f"Incomplete demographic groups: {question}"
            )

        for group, population in populations.items():
            total = sum(
                quotas[question][group].values()
            )

            if total != population:
                raise ValueError(
                    f"Quota mismatch: {question}, "
                    f"{group}, {total} != {population}"
                )

    return quotas


# ============================================================
# 3. VALIDATE QUOTAS AGAINST AGE AND OTHER MARGINS
# ============================================================

def load_age_targets():
    result = {}

    for row in load_csv(AGE_TARGETS):
        key = (
            row["county_name"],
            row["settlement_type"],
            row["health_age_group"],
            row["health_question"],
            row["health_response_category"],
        )

        if key in result:
            raise ValueError(
                f"Duplicate age target: {key}"
            )

        result[key] = parse_nonnegative_integer(
            row["target_count"], "137 target_count"
        )

    return result


def load_margin_targets():
    result = {}

    for row in load_csv(MARGINAL_TARGETS):
        key = (
            row["county_name"],
            row["settlement_type"],
            row["dimension_group"],
            row["dimension_category"],
            row["health_question"],
            row["health_response_category"],
        )

        if key in result:
            raise ValueError(
                f"Duplicate marginal target: {key}"
            )

        result[key] = parse_nonnegative_integer(
            row["scaled_target_count"],
            "151 scaled_target_count"
        )

    return result


def dimension_keys(group, question, response):
    county, settlement, age, sex, education, activity = group

    return (
        (
            county, settlement, "sex", sex,
            question, response,
        ),
        (
            county, settlement, "education", education,
            question, response,
        ),
        (
            county, settlement, "economic_activity", activity,
            question, response,
        ),
    )


def aggregate_quota_counts(quotas):
    age_counts = Counter()
    margin_counts = Counter()

    for question in QUESTIONS:
        for group, responses in quotas[question].items():
            for response, count in responses.items():
                if count == 0:
                    continue

                age_key = group[:3] + (
                    question, response
                )
                age_counts[age_key] += count

                for key in dimension_keys(
                    group, question, response
                ):
                    margin_counts[key] += count

    return age_counts, margin_counts


def compare_counters(expected, actual, label):
    all_keys = set(expected) | set(actual)

    mismatches = [
        (key, expected.get(key, 0), actual.get(key, 0))
        for key in all_keys
        if expected.get(key, 0) != actual.get(key, 0)
    ]

    if mismatches:
        raise ValueError(
            f"{label} mismatches: "
            f"{len(mismatches)}; "
            f"examples={mismatches[:5]}"
        )


# ============================================================
# 4. BUILD CONSISTENT JOINT HEALTH PAIRINGS
#
# The severe limitation category must be paired with
# positive disability status on the SAME individual.
# ============================================================

def allocate_with_capacities(capacities, amount):
    total = sum(capacities.values())

    if amount < 0 or amount > total:
        raise ValueError(
            f"Impossible allocation: "
            f"amount={amount}, capacity={total}"
        )

    if total == 0:
        if amount:
            raise ValueError("No capacity")
        return {key: 0 for key in capacities}

    allocated = {
        key: capacity * amount // total
        for key, capacity in capacities.items()
    }

    remainder = amount - sum(allocated.values())

    order = sorted(
        capacities,
        key=lambda key: (
            -((capacities[key] * amount) % total),
            key,
        ),
    )

    for key in order[:remainder]:
        allocated[key] += 1

    if sum(allocated.values()) != amount:
        raise AssertionError("Allocation total mismatch")

    if any(
        allocated[key] > capacities[key]
        for key in capacities
    ):
        raise AssertionError("Allocation exceeds capacity")

    return allocated


def build_consistent_pairing(limitation, disability):
    """
    Create a joint distribution:
        (limitation response, disability response) -> count

    Exact marginal quotas are preserved.

    Severe limitation is always paired with the
    positive combined disability category.
    """
    limitation = {
        key: value
        for key, value in limitation.items()
        if value > 0
    }

    disability = {
        key: value
        for key, value in disability.items()
        if value > 0
    }

    severe = limitation.get(SEVERE, 0)
    positive = disability.get(DISABILITY_POSITIVE, 0)

    if severe > positive:
        raise ValueError(
            "Severe limitation exceeds positive disability"
        )

    pairs = Counter()

    if severe:
        pairs[(SEVERE, DISABILITY_POSITIVE)] = severe

    remaining_limitation = {
        response: count
        for response, count in limitation.items()
        if response != SEVERE
    }

    remaining_disability = dict(disability)

    if positive:
        remaining_disability[DISABILITY_POSITIVE] -= severe

    response_order = sorted(
        remaining_disability,
        key=lambda response: (
            response != DISABILITY_POSITIVE,
            -remaining_disability[response],
            response,
        ),
    )

    for disability_response in response_order:
        amount = remaining_disability[disability_response]

        if amount == 0:
            continue

        assigned = allocate_with_capacities(
            remaining_limitation, amount
        )

        for limitation_response, count in assigned.items():
            if count:
                pairs[
                    (
                        limitation_response,
                        disability_response,
                    )
                ] += count

                remaining_limitation[
                    limitation_response
                ] -= count

    if any(remaining_limitation.values()):
        raise AssertionError(
            "Unassigned limitation capacities"
        )

    expected_population = sum(limitation.values())

    if sum(pairs.values()) != expected_population:
        raise AssertionError(
            "Pairing population mismatch"
        )

    recovered_limitation = Counter()
    recovered_disability = Counter()

    for (lim_response, dis_response), count in pairs.items():
        recovered_limitation[lim_response] += count
        recovered_disability[dis_response] += count

        if (
            lim_response == SEVERE
            and dis_response != DISABILITY_POSITIVE
        ):
            raise AssertionError(
                "Inconsistent severe/disability pairing"
            )

    for response, count in limitation.items():
        if recovered_limitation[response] != count:
            raise AssertionError(
                "Limitation marginal mismatch"
            )

    for response, count in disability.items():
        if recovered_disability[response] != count:
            raise AssertionError(
                "Disability marginal mismatch"
            )

    return dict(pairs)


def build_group_states(populations, quotas):
    states = {}
    pair_type_total = Counter()

    for group, population in populations.items():
        pairing = build_consistent_pairing(
            quotas["limitation_level"][group],
            quotas["disability_or_severe_limitation"][group],
        )

        chronic = {
            response: count
            for response, count in
            quotas["chronic_disease"][group].items()
            if count > 0
        }

        if sum(pairing.values()) != population:
            raise AssertionError(
                f"Pairing total mismatch: {group}"
            )

        if sum(chronic.values()) != population:
            raise AssertionError(
                f"Chronic total mismatch: {group}"
            )

        for pair, count in pairing.items():
            pair_type_total[pair] += count

        states[group] = {
            "remaining": population,
            "pair_labels": list(pairing),
            "pair_counts": list(pairing.values()),
            "chronic_labels": list(chronic),
            "chronic_counts": list(chronic.values()),
        }

    return states, pair_type_total


# ============================================================
# 5. EXACT RANDOM DRAW WITHOUT REPLACEMENT
# ============================================================

def draw_response(labels, counts, remaining, rng):
    if remaining <= 0:
        raise AssertionError("Empty quota group")

    draw = rng.randrange(remaining)

    running = 0

    for index, count in enumerate(counts):
        running += count

        if draw < running:
            if count <= 0:
                raise AssertionError(
                    "Selected exhausted category"
                )

            counts[index] -= 1
            return labels[index]

    raise AssertionError(
        "Quota draw did not find a category"
    )


# ============================================================
# 6. OUTPUT GENERATION AND INDEPENDENT COUNTS
# ============================================================

def generate_agents(states, populations):
    rng = random.Random(RANDOM_SEED)

    temp_output = FINAL_AGENTS.with_name(
        FINAL_AGENTS.stem + ".partial.csv"
    )

    if FINAL_AGENTS.exists():
        raise FileExistsError(
            f"Final output already exists: {FINAL_AGENTS}"
        )

    if temp_output.exists():
        raise FileExistsError(
            "A previous partial output exists. "
            f"Inspect before removing: {temp_output}"
        )

    # Conservative disk-space check before writing.
    input_size = INPUT_AGENTS.stat().st_size
    free_bytes = shutil.disk_usage(OUT).free

    required_bytes = (
        int(input_size * 1.25)
        + 2 * 1024**3
    )

    print(
        f"Input size: {input_size / 1024**3:.2f} GiB"
    )
    print(
        f"Available space: {free_bytes / 1024**3:.2f} GiB"
    )

    if free_bytes < required_bytes:
        raise RuntimeError(
            "Insufficient conservative disk-space reserve. "
            f"Available={free_bytes / 1024**3:.2f} GiB, "
            f"required={required_bytes / 1024**3:.2f} GiB. "
            "No output has been written."
        )

    total = 0
    under_5 = 0
    five_plus = 0
    logical_conflicts = 0

    consumed = Counter()
    actual_age = Counter()
    actual_margins = Counter()

    employment = Counter()
    school = Counter()

    response_totals = Counter()
    cross_employment = Counter()
    cross_school = Counter()
    combined_health = Counter()

    with INPUT_AGENTS.open(
        "r", encoding="utf-8-sig", newline=""
    ) as infile, temp_output.open(
        "w", encoding="utf-8-sig", newline=""
    ) as outfile:

        reader = csv.DictReader(infile)

        input_columns = list(reader.fieldnames or [])

        required = {
            "county_name",
            "settlement_type",
            "exact_age",
            "sex",
            "education_level_calibrated",
            "economic_activity_status_calibrated",
            "employment_layer_status",
            "school_attendance_status",
        }

        missing = required - set(input_columns)

        if missing:
            raise ValueError(
                f"Missing input columns: {missing}"
            )

        added_columns = []

        for question in QUESTIONS:
            added_columns.extend([
                OUTPUT_COLUMNS[question],
                METHOD_COLUMNS[question],
            ])

        added_columns.append("health_assignment_source")

        # Keep original column order and append health fields.
        output_columns = input_columns + [
            col for col in added_columns
            if col not in input_columns
        ]

        writer = csv.DictWriter(
            outfile,
            fieldnames=output_columns,
            extrasaction="raise",
        )

        writer.writeheader()

        for row in reader:
            total += 1
            age = int(row["exact_age"])

            emp = row["employment_layer_status"].strip()
            sch = row["school_attendance_status"].strip()

            employment[emp] += 1
            school[sch] += 1

            if age < 5:
                under_5 += 1

                for question in QUESTIONS:
                    row[OUTPUT_COLUMNS[question]] = UNDER_5
                    row[METHOD_COLUMNS[question]] = NAPP

                row["health_assignment_source"] = UNDER_5

            else:
                five_plus += 1
                group = agent_joint_key(row, age)

                if group not in states:
                    raise ValueError(
                        f"Unknown agent joint group: {group}"
                    )

                state = states[group]
                remaining = state["remaining"]

                if remaining <= 0:
                    raise ValueError(
                        f"Too many agents in group: {group}"
                    )

                limitation, disability = draw_response(
                    state["pair_labels"],
                    state["pair_counts"],
                    remaining,
                    rng,
                )

                chronic = draw_response(
                    state["chronic_labels"],
                    state["chronic_counts"],
                    remaining,
                    rng,
                )

                state["remaining"] -= 1
                consumed[group] += 1

                responses = {
                    "limitation_level": limitation,
                    "disability_or_severe_limitation": disability,
                    "chronic_disease": chronic,
                }

                if (
                    limitation == SEVERE
                    and disability != DISABILITY_POSITIVE
                ):
                    logical_conflicts += 1
                    raise AssertionError(
                        f"Individual health logic conflict "
                        f"at input row {total}"
                    )

                for question, response in responses.items():
                    row[OUTPUT_COLUMNS[question]] = response
                    row[METHOD_COLUMNS[question]] = (
                        ASSIGNMENT_METHOD
                    )

                    response_totals[
                        (question, response)
                    ] += 1

                    age_key = group[:3] + (
                        question, response
                    )

                    actual_age[age_key] += 1

                    for margin_key in dimension_keys(
                        group, question, response
                    ):
                        actual_margins[margin_key] += 1

                    cross_employment[
                        (question, emp, response)
                    ] += 1

                    cross_school[
                        (question, sch, response)
                    ] += 1

                combined_health[
                    (limitation, disability, chronic)
                ] += 1

                row["health_assignment_source"] = (
                    "OPTIMIZED_MULTIDIMENSIONAL_154"
                )

            writer.writerow(row)

            if total % 1_000_000 == 0:
                print(
                    f"Generated {total:,} / "
                    f"{EXPECTED_TOTAL:,} agents",
                    flush=True,
                )

    return {
        "temp_output": temp_output,
        "total": total,
        "five_plus": five_plus,
        "under_5": under_5,
        "logical_conflicts": logical_conflicts,
        "consumed": consumed,
        "actual_age": actual_age,
        "actual_margins": actual_margins,
        "employment": employment,
        "school": school,
        "response_totals": response_totals,
        "cross_employment": cross_employment,
        "cross_school": cross_school,
        "combined_health": combined_health,
    }


# ============================================================
# 7. POST-GENERATION VALIDATION
# ============================================================

def validate_generation(
    result,
    populations,
    states,
    expected_age,
    expected_margins_from_quotas,
    target_margins,
):
    if result["total"] != EXPECTED_TOTAL:
        raise AssertionError(
            "Output population mismatch"
        )

    if result["five_plus"] != EXPECTED_5PLUS:
        raise AssertionError(
            "Output 5+ population mismatch"
        )

    if result["under_5"] != EXPECTED_UNDER_5:
        raise AssertionError(
            "Output under-5 population mismatch"
        )

    if (
        result["five_plus"] + result["under_5"]
        != result["total"]
    ):
        raise AssertionError(
            "Population conservation mismatch"
        )

    if result["logical_conflicts"] != 0:
        raise AssertionError(
            "Individual health logic conflict"
        )

    compare_counters(
        populations,
        result["consumed"],
        "Joint demographic groups",
    )

    for group, state in states.items():
        if state["remaining"] != 0:
            raise AssertionError(
                f"Unconsumed demographic group: {group}"
            )

        if any(state["pair_counts"]):
            raise AssertionError(
                f"Unconsumed paired health quotas: {group}"
            )

        if any(state["chronic_counts"]):
            raise AssertionError(
                f"Unconsumed chronic health quotas: {group}"
            )

    compare_counters(
        expected_age,
        result["actual_age"],
        "137 age targets",
    )

    compare_counters(
        expected_margins_from_quotas,
        result["actual_margins"],
        "154 optimized marginal quotas",
    )

    if dict(result["employment"]) != EXPECTED_EMPLOYMENT:
        raise AssertionError(
            "Employment status totals changed"
        )

    if sum(result["school"].values()) != EXPECTED_TOTAL:
        raise AssertionError(
            "School status totals mismatch"
        )

    for question in QUESTIONS:
        actual_total = sum(
            count
            for (q, _response), count in
            result["response_totals"].items()
            if q == question
        )

        if actual_total != EXPECTED_5PLUS:
            raise AssertionError(
                f"Question total mismatch: {question}"
            )

    print(
        "Hard constraints validated: "
        "population, age, joint quotas, logic, employment."
    )


# ============================================================
# 8. WRITE VALIDATION REPORTS
# ============================================================

def write_age_validation(targets, actual):
    rows = []

    for key in sorted(set(targets) | set(actual)):
        expected = targets.get(key, 0)
        assigned = actual.get(key, 0)

        rows.append({
            "county_name": key[0],
            "settlement_type": key[1],
            "health_age_group": key[2],
            "health_question": key[3],
            "health_response_category": key[4],
            "target_count": expected,
            "assigned_count": assigned,
            "difference": assigned - expected,
            "absolute_difference": abs(assigned - expected),
        })

    write_csv(
        VALIDATION_AGE,
        rows,
        [
            "county_name",
            "settlement_type",
            "health_age_group",
            "health_question",
            "health_response_category",
            "target_count",
            "assigned_count",
            "difference",
            "absolute_difference",
        ],
    )


def write_margin_validation(
    targets, actual, optimized_expected
):
    rows = []

    for key in sorted(
        set(targets) | set(actual) | set(optimized_expected)
    ):
        target = targets.get(key, 0)
        assigned = actual.get(key, 0)
        optimized = optimized_expected.get(key, 0)

        rows.append({
            "county_name": key[0],
            "settlement_type": key[1],
            "dimension_group": key[2],
            "dimension_category": key[3],
            "health_question": key[4],
            "health_response_category": key[5],
            "target_count": target,
            "optimized_quota_count": optimized,
            "assigned_count": assigned,
            "difference_vs_target": assigned - target,
            "absolute_difference": abs(assigned - target),
            "difference_vs_optimized_quota": (
                assigned - optimized
            ),
        })

    write_csv(
        VALIDATION_MARGINS,
        rows,
        [
            "county_name",
            "settlement_type",
            "dimension_group",
            "dimension_category",
            "health_question",
            "health_response_category",
            "target_count",
            "optimized_quota_count",
            "assigned_count",
            "difference_vs_target",
            "absolute_difference",
            "difference_vs_optimized_quota",
        ],
    )


def write_cross_tables(result):
    rows = []

    for (question, status, response), count in sorted(
        result["cross_employment"].items()
    ):
        rows.append({
            "cross_type": "employment",
            "health_question": question,
            "group_category": status,
            "health_response_category": response,
            "second_health_response": "",
            "third_health_response": "",
            "agent_count": count,
        })

    for (question, status, response), count in sorted(
        result["cross_school"].items()
    ):
        rows.append({
            "cross_type": "school",
            "health_question": question,
            "group_category": status,
            "health_response_category": response,
            "second_health_response": "",
            "third_health_response": "",
            "agent_count": count,
        })

    for (limitation, disability, chronic), count in sorted(
        result["combined_health"].items()
    ):
        rows.append({
            "cross_type": "health_combination",
            "health_question": "ALL_THREE",
            "group_category": "AGE_5PLUS",
            "health_response_category": limitation,
            "second_health_response": disability,
            "third_health_response": chronic,
            "agent_count": count,
        })

    write_csv(
        CROSS_TABLES,
        rows,
        [
            "cross_type",
            "health_question",
            "group_category",
            "health_response_category",
            "second_health_response",
            "third_health_response",
            "agent_count",
        ],
    )


def write_summary(result, target_margins):
    rows = []

    def add(metric, value, note=""):
        rows.append({
            "metric": metric,
            "value": value,
            "note": note,
        })

    add("output_agents_total", result["total"])
    add("age_5plus_agents_total", result["five_plus"])
    add("under_5_agents_total", result["under_5"])
    add("joint_demographic_groups", len(result["consumed"]))
    add("individual_health_logic_conflicts",
        result["logical_conflicts"])

    add("hard_age_target_absolute_error", 0)
    add("optimized_joint_quota_absolute_error", 0)

    for status, count in sorted(
        result["employment"].items()
    ):
        add(f"employment__{status}", count)

    for status, count in sorted(
        result["school"].items()
    ):
        add(f"school__{status}", count)

    for question in QUESTIONS:
        question_total = sum(
            count
            for (q, response), count in
            result["response_totals"].items()
            if q == question
        )

        add(f"assigned_total__{question}", question_total)

        for dimension in (
            "sex", "education", "economic_activity"
        ):
            keys = {
                key for key in (
                    set(target_margins)
                    | set(result["actual_margins"])
                )
                if (
                    key[2] == dimension
                    and key[4] == question
                )
            }

            difference = sum(
                abs(
                    result["actual_margins"].get(key, 0)
                    - target_margins.get(key, 0)
                )
                for key in keys
            )

            add(
                f"final_l1__{question}__{dimension}",
                difference,
                "Marginal L1 error; not a hard constraint",
            )

        for (q, response), count in sorted(
            result["response_totals"].items()
        ):
            if q == question:
                add(
                    f"response__{question}__{response}",
                    count,
                )

    write_csv(
        SUMMARY,
        rows,
        ["metric", "value", "note"],
    )


def write_method_notes():
    notes = [
        (
            1,
            "Input: 116_agents_with_school_attendance.csv."
        ),
        (
            2,
            "Health quotas: 154_health_optimized_joint_quotas.csv."
        ),
        (
            3,
            "Hard target: county x settlement_type x age_group "
            "x question x response, from 137."
        ),
        (
            4,
            "Sex, education and economic activity quotas are "
            "optimized, not necessarily exact."
        ),
        (
            5,
            "Each demographic joint group is assigned without "
            "replacement, preserving all 154 quotas."
        ),
        (
            6,
            "Severe limitation always implies the positive "
            "combined disability/severe-limitation category."
        ),
        (
            7,
            "Chronic disease is sampled separately because "
            "the source does not contain the full joint "
            "distribution of health questions."
        ),
        (
            8,
            "Nonresponse is kept as a separate response, "
            "not converted to a healthy status."
        ),
        (
            9,
            "Under-5 agents receive UNDER_5_NOT_IN_SOURCE "
            "and method NAPP."
        ),
        (
            10,
            "All previous agent attributes are copied "
            "without deliberate modification."
        ),
        (
            11,
            "The method is reproducible with RANDOM_SEED=42 "
            "and the same input order."
        ),
        (
            12,
            "This is a synthetic statistical assignment, "
            "not an observed individual health record."
        ),
    ]

    write_csv(
        METHOD_NOTES,
        [
            {"order": order, "note": note}
            for order, note in notes
        ],
        ["order", "note"],
    )


# ============================================================
# 9. MAIN
# ============================================================

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PANSIM FINAL HEALTH GENERATION - 26d")
    print("=" * 65)

    print("\n1/7 Loading demographic group counts...")
    populations = load_joint_populations()

    print("2/7 Loading optimized health quotas...")
    quotas = load_optimized_quotas(populations)

    print("3/7 Validating quotas against targets...")

    age_targets = load_age_targets()
    margin_targets = load_margin_targets()

    quota_age, quota_margins = aggregate_quota_counts(
        quotas
    )

    compare_counters(
        age_targets,
        quota_age,
        "Pre-generation age target validation",
    )

    print("Age targets: exact.")

    states, pair_totals = build_group_states(
        populations, quotas
    )

    print("Individual health pairing quotas: valid.")
    print("Joint demographic groups:", len(states))

    # Before writing, check that an input is available.
    if not INPUT_AGENTS.is_file():
        raise FileNotFoundError(INPUT_AGENTS)

    print("\n4/7 Writing one final agent file...")

    result = generate_agents(
        states, populations
    )

    print("\n5/7 Checking generated assignments...")

    validate_generation(
        result,
        populations,
        states,
        age_targets,
        quota_margins,
        margin_targets,
    )

    print("6/7 Finalizing agent output...")

    # Rename only after all hard validations succeed.
    os.replace(
        result["temp_output"],
        FINAL_AGENTS,
    )

    print("7/7 Writing validation reports...")

    write_age_validation(
        age_targets,
        result["actual_age"],
    )

    write_margin_validation(
        margin_targets,
        result["actual_margins"],
        quota_margins,
    )

    write_cross_tables(result)
    write_summary(result, margin_targets)
    write_method_notes()

    print("\n" + "=" * 65)
    print("HEALTH ASSIGNMENT COMPLETED")
    print("=" * 65)

    print(f"Total agents: {result['total']:,}")
    print(f"5+ agents: {result['five_plus']:,}")
    print(f"Under-5 agents: {result['under_5']:,}")
    print(
        "Individual logical conflicts:",
        result["logical_conflicts"],
    )

    print("\nFinal agent file:")
    print(FINAL_AGENTS)

    print("\nValidation files:")
    for path in (
        VALIDATION_AGE,
        VALIDATION_MARGINS,
        SUMMARY,
        CROSS_TABLES,
        METHOD_NOTES,
    ):
        print(path)


if __name__ == "__main__":
    main()
