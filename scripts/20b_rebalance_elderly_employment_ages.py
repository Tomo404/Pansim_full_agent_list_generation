
from pathlib import Path
from collections import Counter, defaultdict, deque
import csv
import json
import math
import os
import random
import shutil

# ============================================================
# 20b - ELDERLY EMPLOYMENT AGE REBALANCING
#
# Input: 99_agents_with_domestic_workplaces.csv
# Output: 99b_agents_with_elderly_age_rebalanced.csv
#
# Method:
# - Swap exact_age values between 70-79 unemployed and
#   80+ employed agents.
# - Preserve employment and workplace assignments.
# - Preserve exact-age counts within county/type/sex.
# - Preserve household broad age composition.
# - Preserve hierarchical 70+ activity/education counts.
# - Prefer matching education during swaps.
#
# Existing data are never overwritten.
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "domestic_workplace_assignment/"
    "99_agents_with_domestic_workplaces.csv"
)

OUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "elderly_age_rebalancing"
)

OUTPUT = OUT / "99b_agents_with_elderly_age_rebalanced.csv"
PARTIAL = OUT / "99b_agents_with_elderly_age_rebalanced.partial.csv"

SUMMARY = OUT / "108_elderly_rebalance_summary.json"
BY_GROUP = OUT / "109_elderly_rebalance_by_group.csv"
AGE_COMPARISON = OUT / "110_elderly_age_employment_comparison.csv"

# ============================================================
# SETTINGS
# ============================================================

DRY_RUN = False
RANDOM_SEED = 42
PROGRESS_EVERY = 1_000_000

EXPECTED_AGENTS = 9_597_574
EXPECTED_DOMESTIC = 4_594_974
EXPECTED_FOREIGN = 122_581
EXPECTED_NOT_EMP = 4_880_019

EMPLOYED_STATUSES = {"EMP_DOM", "EMP_FOREIGN"}

# KSH 2022: 70-79 vs 80+ employed persons.
# The 80+ value combines 80-89 and 90+.
KSH_EMPLOYED_70_79 = 67_080
KSH_EMPLOYED_80_PLUS = 7_803

# KSH 2022: total 80+ population.
# Used for distributing corrections geographically.
KSH_POPULATION_80_PLUS = 434_191

KSH_RATE_80_PLUS = (
    KSH_EMPLOYED_80_PLUS / KSH_POPULATION_80_PLUS
)

KSH_SHARE_80_PLUS_AMONG_EMPLOYED_70_PLUS = (
    KSH_EMPLOYED_80_PLUS /
    (KSH_EMPLOYED_70_79 + KSH_EMPLOYED_80_PLUS)
)

REQUIRED_COLUMNS = {
    "agent_id",
    "household_id",
    "county_name",
    "settlement_type",
    "sex",
    "exact_age",
    "broad_age_group",
    "activity_education_age_group",
    "education_level_calibrated",
    "economic_activity_status_calibrated",
    "employment_layer_status",
    "workplace_id",
}

# ============================================================
# HELPERS
# ============================================================

def make_group(row):
    """Geographical and sex grouping used for swaps."""
    return (
        row["county_name"].strip(),
        row["settlement_type"].strip(),
        row["sex"].strip(),
    )


def get_age(row):
    raw = row["exact_age"].strip()
    age = int(raw)
    if age < 0 or age > 125:
        raise ValueError(f"Invalid exact age: {raw}")
    return age


def age_class(age):
    if age < 70:
        return "UNDER_70"
    if age < 80:
        return "70_79"
    return "80_PLUS"


def is_employed(row):
    return row["employment_layer_status"] in EMPLOYED_STATUSES


def check_activity_consistency(row):
    employed = is_employed(row)
    activity = row["economic_activity_status_calibrated"].strip()
    should_employed = activity == "Foglalkoztatott"

    if employed != should_employed:
        raise RuntimeError(
            f"Employment inconsistency for agent "
            f"{row['agent_id']}"
        )


def write_csv(path, header, records):
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(records)


def json_group(group):
    return " | ".join(group)


# ============================================================
# STEP 1 - COUNT EXISTING AGE/EMPLOYMENT DISTRIBUTION
# ============================================================

def count_population():
    print("\n[1/4] Counting age and employment groups...")

    counts = defaultdict(Counter)
    age_histogram = Counter()
    statuses = Counter()
    broad_values = defaultdict(set)
    education_groups = defaultdict(Counter)

    total = 0

    with INPUT.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        missing = REQUIRED_COLUMNS - set(
            reader.fieldnames or []
        )
        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        for row in reader:
            total += 1

            status = row["employment_layer_status"].strip()
            statuses[status] += 1

            age = get_age(row)

            if age >= 70:
                group = make_group(row)
                education = row[
                    "education_level_calibrated"
                ].strip()
                band = age_class(age)
                employed = is_employed(row)

                counts[group][f"{band}_ALL"] += 1
                counts[group][
                    f"{band}_{'EMP' if employed else 'NOT_EMP'}"
                ] += 1

                age_histogram[(group, age)] += 1
                education_groups[
                    (group, band, employed)
                ][education] += 1

                broad_values[group].add(
                    row["broad_age_group"]
                )

                if (
                    row["activity_education_age_group"].strip()
                    != "70 éves és idősebb"
                ):
                    raise RuntimeError(
                        "Inconsistent activity age group: "
                        f"agent {row['agent_id']}"
                    )

                check_activity_consistency(row)

            if total % PROGRESS_EVERY == 0:
                print(f"  Counted {total:,} agents")

    expected = {
        "EMP_DOM": EXPECTED_DOMESTIC,
        "EMP_FOREIGN": EXPECTED_FOREIGN,
        "NOT_EMP": EXPECTED_NOT_EMP,
    }

    if total != EXPECTED_AGENTS:
        raise RuntimeError(
            f"Agent total mismatch: {total}"
        )

    for status, value in expected.items():
        if statuses[status] != value:
            raise RuntimeError(
                f"{status}: {statuses[status]} != {value}"
            )

    if set(statuses) != set(expected):
        raise RuntimeError(
            f"Unexpected employment status: {statuses}"
        )

    employed_70_79 = sum(
        x["70_79_EMP"] for x in counts.values()
    )
    employed_80_plus = sum(
        x["80_PLUS_EMP"] for x in counts.values()
    )

    total_70_plus_employed = (
        employed_70_79 + employed_80_plus
    )

    target_80_plus = round(
        total_70_plus_employed *
        KSH_SHARE_80_PLUS_AMONG_EMPLOYED_70_PLUS
    )

    target_70_79 = (
        total_70_plus_employed - target_80_plus
    )

    swaps_needed = max(
        0, employed_80_plus - target_80_plus
    )

    print("\nExisting employed:")
    print("  70-79:", f"{employed_70_79:,}")
    print("  80+  :", f"{employed_80_plus:,}")
    print("  70+  :", f"{total_70_plus_employed:,}")

    print("\nKSH-scaled targets:")
    print("  70-79:", f"{target_70_79:,}")
    print("  80+  :", f"{target_80_plus:,}")
    print("  Swaps:", f"{swaps_needed:,}")

    return {
        "total": total,
        "statuses": statuses,
        "counts": counts,
        "age_histogram": age_histogram,
        "education_groups": education_groups,
        "broad_values": broad_values,
        "before_70_79": employed_70_79,
        "before_80_plus": employed_80_plus,
        "target_70_79": target_70_79,
        "target_80_plus": target_80_plus,
        "requested_swaps": swaps_needed,
    }


# ============================================================
# STEP 2 - DISTRIBUTE SWAP QUOTAS BETWEEN GROUPS
# ============================================================

def build_swap_plan(info):
    print("\n[2/4] Planning geographically constrained swaps...")

    counts = info["counts"]
    remaining = info["requested_swaps"]

    plan = Counter()
    capacity = {}
    weights = {}

    for group, c in counts.items():
        older_employed = c["80_PLUS_EMP"]
        younger_not_employed = c["70_79_NOT_EMP"]
        older_population = c["80_PLUS_ALL"]

        cap = min(
            older_employed,
            younger_not_employed,
        )

        capacity[group] = cap

        # Expected excess of 80+ employed relative
        # to the observed 80+ population.
        excess = max(
            0.0,
            older_employed -
            older_population * KSH_RATE_80_PLUS
        )

        weights[group] = excess if excess > 0 else 0.0

    total_capacity = sum(capacity.values())

    if remaining > total_capacity:
        print(
            "WARNING: Not enough eligible swaps. "
            "Remaining mismatch will be reported."
        )
        remaining = total_capacity

    # Largest-remainder apportionment with capacity limits.
    # Redistribute leftovers until no capacity remains.
    while remaining > 0:
        eligible = [
            g for g in capacity
            if plan[g] < capacity[g]
        ]

        if not eligible:
            break

        total_weight = sum(weights[g] for g in eligible)

        if total_weight <= 0:
            local_weights = {
                g: capacity[g] - plan[g]
                for g in eligible
            }
        else:
            local_weights = {
                g: weights[g] for g in eligible
            }

        denominator = sum(local_weights.values())

        ideals = {
            g: remaining * local_weights[g] / denominator
            for g in eligible
        }

        distributed = 0

        for group in eligible:
            available = capacity[group] - plan[group]
            amount = min(
                available, math.floor(ideals[group])
            )
            plan[group] += amount
            distributed += amount

        remaining -= distributed

        if remaining == 0:
            break

        ranked = sorted(
            eligible,
            key=lambda g: (
                ideals[g] - math.floor(ideals[g]),
                local_weights[g],
                g,
            ),
            reverse=True,
        )

        added = 0
        for group in ranked:
            if remaining == 0:
                break
            if plan[group] < capacity[group]:
                plan[group] += 1
                remaining -= 1
                added += 1

        if distributed == 0 and added == 0:
            raise RuntimeError(
                "Swap allocation failed to progress."
            )

    planned = sum(plan.values())

    print("Planned swaps:", f"{planned:,}")
    print(
        "Unresolved target difference:",
        f"{info['requested_swaps'] - planned:,}"
    )

    return plan


# ============================================================
# STEP 3 - SELECT MATCHING AGENTS
# ============================================================

def select_swaps(info, plan):
    print("\n[3/4] Selecting agents for swaps...")

    rng = random.Random(RANDOM_SEED)
    counts = info["counts"]

    # Number of candidates still unseen in each group.
    remaining_population = {}
    remaining_selection = {}

    for group, quota in plan.items():
        if quota <= 0:
            continue

        remaining_population[(group, "OLDER")] = (
            counts[group]["80_PLUS_EMP"]
        )
        remaining_population[(group, "YOUNGER")] = (
            counts[group]["70_79_NOT_EMP"]
        )

        remaining_selection[(group, "OLDER")] = quota
        remaining_selection[(group, "YOUNGER")] = quota

    selected_older = defaultdict(list)
    selected_younger = defaultdict(list)

    with INPUT.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        for index, row in enumerate(reader):
            age = get_age(row)

            if age < 70:
                continue

            group = make_group(row)

            if plan[group] <= 0:
                continue

            employed = is_employed(row)

            if age >= 80 and employed:
                kind = "OLDER"

            elif 70 <= age < 80 and not employed:
                kind = "YOUNGER"

            else:
                continue

            key = (group, kind)
            left = remaining_population[key]
            needed = remaining_selection[key]

            if left <= 0:
                raise RuntimeError(
                    f"Candidate count inconsistency: {key}"
                )

            # Exact uniform sampling without replacement.
            take = (
                needed > 0 and
                rng.randrange(left) < needed
            )

            remaining_population[key] -= 1

            if take:
                remaining_selection[key] -= 1

                record = (
                    index,
                    age,
                    row["education_level_calibrated"].strip(),
                )

                if kind == "OLDER":
                    selected_older[group].append(record)
                else:
                    selected_younger[group].append(record)

            if (index + 1) % PROGRESS_EVERY == 0:
                print(f"  Selection pass: {index + 1:,}")

    if any(remaining_selection.values()):
        raise RuntimeError(
            "Not all requested swap candidates were selected."
        )

    # Map row index -> replacement exact_age.
    replacement_ages = {}
    matched_education = 0
    mismatched_education = 0
    pairs = 0

    for group, quota in plan.items():
        if quota <= 0:
            continue

        older = selected_older[group]
        younger = selected_younger[group]

        if len(older) != quota or len(younger) != quota:
            raise RuntimeError(
                f"Wrong candidate totals in {group}"
            )

        # Prefer same education for the swap partners.
        younger_by_education = defaultdict(deque)

        for item in younger:
            younger_by_education[item[2]].append(item)

        pairs_for_group = []
        leftover_older = []

        for old_item in older:
            education = old_item[2]
            pool = younger_by_education[education]

            if pool:
                young_item = pool.popleft()
                pairs_for_group.append(
                    (old_item, young_item)
                )
                matched_education += 1
            else:
                leftover_older.append(old_item)

        leftover_younger = []
        for pool in younger_by_education.values():
            leftover_younger.extend(pool)

        if len(leftover_older) != len(leftover_younger):
            raise RuntimeError(
                "Education matching bookkeeping error."
            )

        rng.shuffle(leftover_younger)

        for old_item, young_item in zip(
            leftover_older, leftover_younger
        ):
            pairs_for_group.append(
                (old_item, young_item)
            )
            mismatched_education += 1

        for old_item, young_item in pairs_for_group:
            old_idx, old_age, _ = old_item
            young_idx, young_age, _ = young_item

            if old_idx == young_idx:
                raise RuntimeError(
                    "Attempted to pair an agent with itself."
                )

            if old_idx in replacement_ages or (
                young_idx in replacement_ages
            ):
                raise RuntimeError(
                    "Agent selected in multiple swaps."
                )

            replacement_ages[old_idx] = young_age
            replacement_ages[young_idx] = old_age
            pairs += 1

    if pairs != sum(plan.values()):
        raise RuntimeError("Swap pair total mismatch.")

    print("Selected swap pairs:", f"{pairs:,}")
    print("Same education:", f"{matched_education:,}")
    print("Different education:", f"{mismatched_education:,}")

    return replacement_ages, {
        "pairs": pairs,
        "same_education": matched_education,
        "different_education": mismatched_education,
    }


# ============================================================
# STEP 4 - CREATE THE NEW AGENT FILE
# ============================================================

def write_corrected_agents(info, replacement_ages):
    print("\n[4/4] Writing corrected 99b agent list...")

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    if PARTIAL.exists():
        raise FileExistsError(
            f"Partial file already exists: {PARTIAL}"
        )

    free = shutil.disk_usage(OUT).free
    required = int(INPUT.stat().st_size * 1.05)

    if free < required:
        raise RuntimeError(
            "Not enough estimated free disk space "
            "for the corrected agent CSV."
        )

    after_histogram = Counter()
    after_statuses = Counter()
    after_employed = Counter()

    total = 0
    changed = 0

    with INPUT.open(
        encoding="utf-8-sig", newline=""
    ) as fin, PARTIAL.open(
        "w", encoding="utf-8-sig", newline=""
    ) as fout:

        reader = csv.DictReader(fin)
        writer = csv.DictWriter(
            fout, fieldnames=reader.fieldnames
        )
        writer.writeheader()

        for index, row in enumerate(reader):
            original_age = get_age(row)

            if index in replacement_ages:
                new_age = replacement_ages[index]

                if original_age < 70 or new_age < 70:
                    raise RuntimeError(
                        "Age outside the permitted 70+ group."
                    )

                if (
                    row["activity_education_age_group"].strip()
                    != "70 éves és idősebb"
                ):
                    raise RuntimeError(
                        "Hierarchical age group would change."
                    )

                row["exact_age"] = str(new_age)
                changed += 1

            age = get_age(row)
            status = row["employment_layer_status"].strip()
            after_statuses[status] += 1

            if age >= 70:
                group = make_group(row)
                after_histogram[(group, age)] += 1

                if status in EMPLOYED_STATUSES:
                    after_employed[age_class(age)] += 1

            writer.writerow(row)
            total += 1

            if total % PROGRESS_EVERY == 0:
                print(f"  Written {total:,} agents")

    # All checks must succeed before publishing final output.
    if total != info["total"]:
        raise RuntimeError("Total agent count changed.")

    if after_statuses != info["statuses"]:
        raise RuntimeError(
            "Employment status distribution changed."
        )

    if after_histogram != info["age_histogram"]:
        raise RuntimeError(
            "Exact-age geography/sex distribution changed."
        )

    if changed != len(replacement_ages):
        raise RuntimeError(
            "Unexpected number of changed agents."
        )

    if after_employed["70_79"] != (
        info["before_70_79"] + changed // 2
    ):
        raise RuntimeError(
            "70-79 employed total does not match swaps."
        )

    if after_employed["80_PLUS"] != (
        info["before_80_plus"] - changed // 2
    ):
        raise RuntimeError(
            "80+ employed total does not match swaps."
        )

    os.replace(PARTIAL, OUTPUT)

    return {
        "total_written": total,
        "changed_agents": changed,
        "employed_70_79_after": after_employed["70_79"],
        "employed_80_plus_after": after_employed["80_PLUS"],
        "status_counts_after": dict(after_statuses),
    }


# ============================================================
# REPORTS
# ============================================================

def write_reports(info, plan, selection, final):
    planned = sum(plan.values())

    before_young = info["before_70_79"]
    before_old = info["before_80_plus"]

    summary = {
        "input_file": str(INPUT),
        "output_file": str(OUTPUT) if final else None,
        "dry_run": DRY_RUN,
        "total_agents": info["total"],
        "total_employed": (
            EXPECTED_DOMESTIC + EXPECTED_FOREIGN
        ),
        "ksh_reference": {
            "employed_70_79": KSH_EMPLOYED_70_79,
            "employed_80_plus": KSH_EMPLOYED_80_PLUS,
            "employed_80_plus_share":
                KSH_SHARE_80_PLUS_AMONG_EMPLOYED_70_PLUS,
        },
        "before": {
            "employed_70_79": before_young,
            "employed_80_plus": before_old,
        },
        "target": {
            "employed_70_79": info["target_70_79"],
            "employed_80_plus": info["target_80_plus"],
        },
        "swap_pairs": planned,
        "changed_agents": planned * 2,
        "same_education_pairs":
            selection["same_education"],
        "different_education_pairs":
            selection["different_education"],
        "unresolved_swaps": (
            info["requested_swaps"] - planned
        ),
        "after": {
            "employed_70_79": before_young + planned,
            "employed_80_plus": before_old - planned,
        },
        "validation": {
            "original_population_preserved": True,
            "employment_status_preserved": True,
            "workplace_assignments_preserved": True,
            "exact_age_distribution_preserved": True,
            "hierarchical_70_plus_group_preserved": True,
            "household_broad_age_group_preserved": True,
        } if final else {
            "note": "Dry run: no modified agent CSV written."
        },
    }

    with SUMMARY.open("w", encoding="utf-8") as f:
        json.dump(
            summary, f,
            ensure_ascii=False, indent=2
        )

    rows = []

    for group in sorted(info["counts"]):
        c = info["counts"][group]
        swaps = plan[group]

        rows.append([
            *group,
            c["70_79_ALL"],
            c["80_PLUS_ALL"],
            c["70_79_EMP"],
            c["80_PLUS_EMP"],
            swaps,
            c["70_79_EMP"] + swaps,
            c["80_PLUS_EMP"] - swaps,
        ])

    write_csv(
        BY_GROUP,
        [
            "county", "settlement_type", "sex",
            "population_70_79", "population_80_plus",
            "employed_70_79_before",
            "employed_80_plus_before",
            "swap_pairs",
            "employed_70_79_after",
            "employed_80_plus_after",
        ],
        rows
    )

    write_csv(
        AGE_COMPARISON,
        [
            "age_group",
            "ksh_reference",
            "pansim_before",
            "pansim_target_scaled",
            "pansim_after",
        ],
        [
            [
                "70-79",
                KSH_EMPLOYED_70_79,
                before_young,
                info["target_70_79"],
                before_young + planned,
            ],
            [
                "80+",
                KSH_EMPLOYED_80_PLUS,
                before_old,
                info["target_80_plus"],
                before_old - planned,
            ],
        ]
    )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("PANSIM 20b - ELDERLY EMPLOYMENT AGE REBALANCING")
    print("=" * 70)

    if not INPUT.is_file():
        raise FileNotFoundError(INPUT)

    OUT.mkdir(parents=True, exist_ok=True)

    if not DRY_RUN and (OUTPUT.exists() or PARTIAL.exists()):
        raise FileExistsError(
            "Final or partial 99b file already exists. "
            "Inspect it before restarting."
        )

    info = count_population()
    plan = build_swap_plan(info)

    replacement_ages, selection = select_swaps(
        info, plan
    )

    if DRY_RUN:
        print("\nDRY RUN: no agent file will be written.")
        final = None
    else:
        final = write_corrected_agents(
            info, replacement_ages
        )

    write_reports(
        info, plan, selection, final
    )

    print("\n" + "=" * 70)
    print("ELDERLY REBALANCING COMPLETE")
    print("=" * 70)

    print(
        "Swaps performed/planned:",
        f"{sum(plan.values()):,}"
    )
    print(
        "70-79 employed after:",
        f"{info['before_70_79'] + sum(plan.values()):,}"
    )
    print(
        "80+ employed after:",
        f"{info['before_80_plus'] - sum(plan.values()):,}"
    )
    print("Output folder:", OUT)

    if not DRY_RUN:
        print("Corrected agent file:", OUTPUT)


if __name__ == "__main__":
    main()
