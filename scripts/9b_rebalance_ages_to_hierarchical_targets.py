
from pathlib import Path
from collections import Counter, defaultdict
from bisect import bisect_left
import csv
import random

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix


# ============================================================
# 9b - HIERARCHICAL AGE REBALANCING
#
# Input:
#   29_generated_agents_with_exact_age_sex_experimental.csv
#   30_age_sex_distribution_long.csv
#
# Hierarchical data are primary.
# Flat targets are NOT used.
# Household age compositions must remain unchanged.
# ============================================================

ROOT = Path(__file__).resolve().parent

if ROOT.name.lower() == "scripts":
    ROOT = ROOT.parent

BASE = ROOT / "outputs/household_generation"

AGENTS = BASE / (
    "29_generated_agents_with_exact_age_sex_experimental.csv"
)

HIER = BASE / "30_age_sex_distribution_long.csv"

OUTPUT = BASE / "49_agents_hier_age_rebalanced.csv"
AREA_REPORT = BASE / "49_hier_age_balance_by_area.csv"
SUMMARY = BASE / "49_hier_age_balance_summary.txt"

SEED = 42
EXPECTED_AGENTS = 9_597_574

GROUPS = (
    "under_30",
    "age_30_64",
    "age_65_plus",
)


# ============================================================
# 1. BASIC HELPERS
# ============================================================

def age_group(age):
    if age < 30:
        return 0
    if age <= 64:
        return 1
    return 2


def composition_mask(label):
    mask = 0

    if "30 évesnél fiatalabb" in label:
        mask |= 1

    if "30–64" in label or "30-64" in label:
        mask |= 2

    if "65 éves" in label:
        mask |= 4

    if not mask:
        raise ValueError(
            f"Unknown household composition: {label!r}"
        )

    return mask


def options(mask):
    return [
        i for i in range(3)
        if mask & (1 << i)
    ]


# ============================================================
# 2. STREAM HOUSEHOLDS WITHOUT LOADING ALL AGENTS
# ============================================================

def households():
    with AGENTS.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:

        reader = csv.DictReader(f)

        required = {
            "agent_id",
            "household_id",
            "county_name",
            "settlement_type",
            "household_age_composition",
            "exact_age",
            "broad_age_group",
            "sex",
        }

        available = set(reader.fieldnames or [])

        if not required.issubset(available):
            raise ValueError(
                f"Missing columns: {required - available}"
            )

        group = []
        last_id = None

        for row in reader:
            hid = row["household_id"]

            if last_id is not None and hid != last_id:
                yield group
                group = []

            group.append(row)
            last_id = hid

        if group:
            yield group


def examine(rows):
    first = rows[0]

    area = (
        first["county_name"],
        first["settlement_type"],
    )

    mask = composition_mask(
        first["household_age_composition"]
    )

    # One mandatory anchor per required age group.
    anchor_indices = {}

    for i, row in enumerate(rows):

        row_area = (
            row["county_name"],
            row["settlement_type"],
        )

        if (
            row_area != area
            or row["household_age_composition"]
            != first["household_age_composition"]
        ):
            raise AssertionError(
                f"Inconsistent household: {first['household_id']}"
            )

        g = age_group(int(row["exact_age"]))

        if (
            row["broad_age_group"] != GROUPS[g]
            or not (mask & (1 << g))
        ):
            raise AssertionError(
                f"Invalid age group: {row['agent_id']}"
            )

        anchor_indices.setdefault(g, i)

    if set(anchor_indices) != set(options(mask)):
        raise AssertionError(
            "Household age composition already violated: "
            + first["household_id"]
        )

    return area, mask, set(anchor_indices.values())


# ============================================================
# 3. LOAD HIERARCHICAL AGE DISTRIBUTION
# ============================================================

def hierarchical_reference():
    counts = defaultdict(lambda: [0, 0, 0])
    age_weights = defaultdict(Counter)

    with HIER.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:

        for row in csv.DictReader(f):

            n = int(round(float(row["value"])))

            if n <= 0:
                continue

            area = (
                row["county_name"],
                row["settlement_type"],
            )

            g = GROUPS.index(row["broad_age_group"])
            age = int(row["exact_age"])
            sex = row["sex"]

            if age_group(age) != g:
                raise AssertionError(
                    f"Hierarchical age inconsistency: {area}"
                )

            counts[area][g] += n

            age_weights[(area, sex, g)][age] += n
            age_weights[(area, None, g)][age] += n

    distributions = {}

    for key, ages in age_weights.items():
        cumulative = []
        values = []
        total = 0

        for age, weight in sorted(ages.items()):
            total += weight
            values.append(age)
            cumulative.append(total)

        distributions[key] = (
            values,
            cumulative,
            total,
        )

    return counts, distributions


def scale_reference(raw, n, fallback):
    """
    Scale hierarchical group totals to synthetic area size.
    Largest-remainder rounding preserves the exact total.
    """
    total = sum(raw)

    if total == 0:
        return list(fallback), True

    base = [
        v * n // total
        for v in raw
    ]

    remainders = [
        v * n % total
        for v in raw
    ]

    missing = n - sum(base)

    order = sorted(
        range(3),
        key=lambda j: (-remainders[j], j)
    )

    for j in order[:missing]:
        base[j] += 1

    return base, False


# ============================================================
# 4. OPTIMIZE ALLOWED AGE-GROUP TRANSFERS
# ============================================================

def solve_area(area, buckets, anchors, target):
    """
    Find minimum-deviation transfers within one county/type.

    Constraints:
    - Preserve all mandatory household age-group anchors.
    - Move other agents only to groups already present in
      their household's required composition.
    - Preserve total agent count.

    Objective:
    - Hierarchical mismatch has high penalty.
    - Number of moved agents has secondary penalty.
    """

    sources = sorted(
        (mask, src, n)
        for (a, mask, src), n in buckets.items()
        if a == area and n > 0
    )

    edges = [
        (mask, src, dst, n)
        for mask, src, n in sources
        for dst in options(mask)
    ]

    m = len(sources)
    k = len(edges)

    # k transfer variables + 6 deviation variables.
    A = lil_matrix(
        (m + 3, k + 6),
        dtype=float
    )

    rhs = np.array(
        [n for _, _, n in sources]
        + [
            target[g] - anchors[g]
            for g in range(3)
        ],
        dtype=float,
    )

    cost = []
    bounds = []

    source_index = {
        (mask, src): i
        for i, (mask, src, _) in enumerate(sources)
    }

    for j, (mask, src, dst, n) in enumerate(edges):
        A[source_index[(mask, src)], j] = 1
        A[m + dst, j] = 1

        # Staying in the same group is free.
        cost.append(
            0.0 if src == dst else 1.0
        )

        bounds.append((0, n))

    for g in range(3):
        # Surplus relative to hierarchy.
        A[m + g, k + g] = -1

        # Deficit relative to hierarchy.
        A[m + g, k + 3 + g] = 1

    # Prioritize hierarchical fit over the number of edits.
    cost += [1000.0] * 6
    bounds += [(0, None)] * 6

    result = linprog(
        cost,
        A_eq=A.tocsr(),
        b_eq=rhs,
        bounds=bounds,
        method="highs",
    )

    if not result.success:
        raise RuntimeError(
            f"Optimization failed for {area}: "
            f"{result.message}"
        )

    # This is a network-flow structure with integer supplies.
    x = np.rint(result.x).astype(np.int64)

    if not np.allclose(A @ x, rhs, atol=1e-5):
        raise AssertionError(
            f"Non-integer transfer solution: {area}"
        )

    plan = defaultdict(lambda: [0, 0, 0])
    predicted = list(anchors)

    for j, (mask, src, dst, _) in enumerate(edges):
        count = int(x[j])

        plan[(area, mask, src)][dst] += count
        predicted[dst] += count

    return plan, predicted


# ============================================================
# 5. ASSIGN NEW EXACT AGES WHEN BROAD GROUP CHANGES
# ============================================================

def draw_age(distributions, area, sex, group, rng):

    distribution = distributions.get(
        (area, sex, group)
    )

    if distribution is None:
        distribution = distributions.get(
            (area, None, group)
        )

    if distribution is None:
        raise ValueError(
            f"No hierarchical age reference: "
            f"{area}, {GROUPS[group]}"
        )

    ages, cumulative, total = distribution

    random_value = rng.randint(1, total)
    index = bisect_left(cumulative, random_value)

    return ages[index]


# ============================================================
# 6. MAIN PROCEDURE
# ============================================================

def main():

    for path in (AGENTS, HIER):
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT}"
        )

    reference, age_distributions = (
        hierarchical_reference()
    )

    before = defaultdict(lambda: [0, 0, 0])
    fixed = defaultdict(lambda: [0, 0, 0])
    flexible = Counter()

    total_agents = 0
    total_households = 0

    # --------------------------------------------------------
    # FIRST PASS: available household transfer slots
    # --------------------------------------------------------

    print("PASS 1/2: Counting household age-group slots...")

    for rows in households():

        area, mask, anchors = examine(rows)

        for i, row in enumerate(rows):

            group = age_group(int(row["exact_age"]))

            before[area][group] += 1

            if i in anchors:
                fixed[area][group] += 1
            else:
                flexible[(area, mask, group)] += 1

        total_agents += len(rows)
        total_households += 1

        if total_households % 1_000_000 == 0:
            print(
                f"Processed households: "
                f"{total_households:,}"
            )

    if total_agents != EXPECTED_AGENTS:
        raise AssertionError(
            f"Unexpected agent count: {total_agents:,}"
        )

    # --------------------------------------------------------
    # CALCULATE HIERARCHICAL TARGETS AND OPTIMAL TRANSFERS
    # --------------------------------------------------------

    print("Calculating hierarchical targets...")

    plans = {}
    targets = {}
    predictions = {}
    fallback_areas = []

    for area in sorted(before):

        targets[area], fallback = scale_reference(
            reference.get(area, [0, 0, 0]),
            sum(before[area]),
            before[area],
        )

        if fallback:
            fallback_areas.append(area)

        plan, predictions[area] = solve_area(
            area,
            flexible,
            fixed[area],
            targets[area],
        )

        plans.update(plan)

    # --------------------------------------------------------
    # SECOND PASS: WRITE REBALANCED AGENT FILE
    # --------------------------------------------------------

    print("PASS 2/2: Writing rebalanced agents...")

    rng = random.Random(SEED)

    after = defaultdict(lambda: [0, 0, 0])

    changed_agents = 0
    changed_households = 0
    written_agents = 0

    temporary_output = OUTPUT.with_suffix(".csv.tmp")

    try:
        with (
            AGENTS.open(
                "r", encoding="utf-8-sig", newline=""
            ) as input_file,
            temporary_output.open(
                "w", encoding="utf-8-sig", newline=""
            ) as output_file
        ):

            columns = list(
                csv.DictReader(input_file).fieldnames or []
            )

            columns += [
                "exact_age_before_hier_rebalance",
                "broad_age_group_before_hier_rebalance",
            ]

            writer = csv.DictWriter(
                output_file,
                fieldnames=columns,
            )

            writer.writeheader()

            for rows in households():

                area, mask, anchors = examine(rows)

                household_changed = False
                observed_groups = set()

                for i, row in enumerate(rows):

                    original_group = age_group(
                        int(row["exact_age"])
                    )

                    new_group = original_group

                    row[
                        "exact_age_before_hier_rebalance"
                    ] = row["exact_age"]

                    row[
                        "broad_age_group_before_hier_rebalance"
                    ] = row["broad_age_group"]

                    # Anchors are never moved.
                    if i not in anchors:

                        quotas = plans[
                            area, mask, original_group
                        ]

                        draw = rng.randrange(sum(quotas))

                        for g in range(3):

                            if draw < quotas[g]:
                                new_group = g
                                quotas[g] -= 1
                                break

                            draw -= quotas[g]

                    if new_group != original_group:

                        new_age = draw_age(
                            age_distributions,
                            area,
                            row["sex"],
                            new_group,
                            rng,
                        )

                        row["exact_age"] = str(new_age)
                        row["broad_age_group"] = GROUPS[
                            new_group
                        ]

                        changed_agents += 1
                        household_changed = True

                    observed_groups.add(new_group)
                    after[area][new_group] += 1

                    writer.writerow(row)
                    written_agents += 1

                # Validate every household while writing.
                if observed_groups != set(options(mask)):
                    raise AssertionError(
                        "Household age composition violated: "
                        + rows[0]["household_id"]
                    )

                changed_households += int(
                    household_changed
                )

                if (
                    written_agents % 1_000_000
                    < len(rows)
                ):
                    print(
                        f"Written agents: {written_agents:,}"
                    )

        # ----------------------------------------------------
        # FINAL INTEGRITY CHECKS
        # ----------------------------------------------------

        if written_agents != total_agents:
            raise AssertionError(
                "Agent count changed during processing."
            )

        if any(sum(x) for x in plans.values()):
            raise AssertionError(
                "Unused transfer quotas remain."
            )

        for area in before:

            if after[area] != predictions[area]:
                raise AssertionError(
                    f"Area target mismatch: {area}"
                )

        # Keep the completed CSV only after validation.
        temporary_output.replace(OUTPUT)

    except Exception:
        temporary_output.unlink(missing_ok=True)
        raise

    # --------------------------------------------------------
    # SAVE AREA-LEVEL VALIDATION
    # --------------------------------------------------------

    with AREA_REPORT.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "county_name",
            "settlement_type",
            "broad_age_group",
            "hier_original",
            "hier_scaled",
            "before",
            "after",
            "difference_after_scaled",
        ])

        for area in sorted(before):

            for g in range(3):

                writer.writerow([
                    *area,
                    GROUPS[g],
                    reference.get(area, [0, 0, 0])[g],
                    targets[area][g],
                    before[area][g],
                    after[area][g],
                    after[area][g] - targets[area][g],
                ])

    # --------------------------------------------------------
    # SAVE SUMMARY
    # --------------------------------------------------------

    initial_l1 = sum(
        abs(before[area][g] - targets[area][g])
        for area in before
        for g in range(3)
    )

    final_l1 = sum(
        abs(after[area][g] - targets[area][g])
        for area in before
        for g in range(3)
    )

    summary = (
        f"Agents: {written_agents:,}\n"
        f"Households: {total_households:,}\n"
        f"Reassigned broad age groups: {changed_agents:,}\n"
        f"Households with changed group: "
        f"{changed_households:,}\n"
        f"Household composition violations: 0\n"
        f"Hierarchical area-group L1 before: "
        f"{initial_l1:,}\n"
        f"Hierarchical area-group L1 after: "
        f"{final_l1:,}\n"
        f"Areas without hierarchy data: "
        f"{len(fallback_areas)}\n"
        "Unavailable targets are reported, not forced.\n"
    )

    SUMMARY.write_text(
        summary, encoding="utf-8"
    )

    print("\n" + summary)

    print("Output files:")
    print(OUTPUT)
    print(AREA_REPORT)
    print(SUMMARY)


if __name__ == "__main__":
    main()
