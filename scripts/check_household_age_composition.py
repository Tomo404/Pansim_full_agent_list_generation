
from pathlib import Path
from collections import Counter, defaultdict
import csv

# ============================================================
# HOUSEHOLD AGE COMPOSITION VALIDATION
# Hierarchikus összetétel: 9-es vs. 10-es szkript
# ============================================================

ROOT = Path(__file__).resolve().parent

if ROOT.name.lower() == "scripts":
    ROOT = ROOT.parent

INPUT = (
    ROOT
    / "outputs/household_generation"
    / "43_generated_agents_with_exact_age_sex_age_calibrated.csv"
)

OUT = (
    ROOT
    / "outputs/household_generation"
    / "household_age_validation"
)

EXPECTED_TOTAL = 9_597_574
MAX_EXAMPLES = 80


def broad(age):
    if age < 30:
        return "under_30"
    if age <= 64:
        return "age_30_64"
    return "age_65_plus"


def required_groups(label):
    """Az 5-ös szkript eredeti kategóriafelismerése."""
    text = label.casefold()
    result = set()

    if "30 évesnél fiatalabb" in text:
        result.add("under_30")

    if "30–64" in text or "30-64" in text:
        result.add("age_30_64")

    if "65 éves" in text:
        result.add("age_65_plus")

    return result


def save_csv(path, columns, rows):
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not INPUT.is_file():
        raise FileNotFoundError(INPUT)

    OUT.mkdir(parents=True, exist_ok=True)

    totals = Counter()
    by_label = defaultdict(Counter)
    by_county = defaultdict(Counter)

    examples = []
    current = None

    # ========================================================
    # EGY HÁZTARTÁS KIÉRTÉKELÉSE
    # ========================================================

    def finish_household(h):
        if h is None:
            return

        expected = required_groups(h["composition"])
        before = h["before_groups"]
        after = h["after_groups"]

        size = len(h["ages_before"])

        totals["households"] += 1

        for counter in (
            by_label[h["composition"]],
            by_county[h["county"]],
        ):
            counter["households"] += 1
            counter["agents"] += size

        if size != h["size"]:
            totals["household_size_mismatches"] += 1

        if not expected:
            totals["unrecognized_compositions"] += 1
            return

        # Mindhárom tág korcsoport jelenlétét vizsgáljuk.
        wrong_before = before != expected
        wrong_after = after != expected

        missing_after = bool(expected - after)
        extra_after = bool(after - expected)

        keys = []

        if wrong_before:
            keys.append("wrong_before")

        if wrong_after:
            keys.append("wrong_after")

        if not wrong_before and wrong_after:
            keys.append("newly_broken")

        if wrong_before and not wrong_after:
            keys.append("repaired")

        if missing_after:
            keys.append("missing_required_after")

        if extra_after:
            keys.append("extra_groups_after")

        if h["changed"] > 0:
            keys.append("households_with_changed_age")

        for key in keys:
            totals[key] += 1
            by_label[h["composition"]][key] += 1
            by_county[h["county"]][key] += 1

        # Példák a megsérült háztartásokból.
        if wrong_after and len(examples) < MAX_EXAMPLES:
            examples.append({
                "household_id": h["id"],
                "county": h["county"],
                "settlement": h["settlement"],
                "household_size": h["size"],
                "composition_label": h["composition"],
                "required": " | ".join(sorted(expected)),
                "before_groups": " | ".join(sorted(before)),
                "after_groups": " | ".join(sorted(after)),
                "missing_after": " | ".join(
                    sorted(expected - after)
                ),
                "extra_after": " | ".join(
                    sorted(after - expected)
                ),
                "ages_before": " | ".join(
                    map(str, h["ages_before"])
                ),
                "ages_after": " | ".join(
                    map(str, h["ages_after"])
                ),
                "newly_broken": int(
                    not wrong_before and wrong_after
                ),
            })

    # ========================================================
    # ÁGENSTÁBLA BEOLVASÁSA
    # ========================================================

    print("Reading:", INPUT)

    with INPUT.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:

        reader = csv.DictReader(f)

        required_columns = {
            "agent_id",
            "household_id",
            "county_name",
            "settlement_name",
            "household_size_numeric",
            "household_age_composition",
            "exact_age",
            "broad_age_group",
            "economic_activity_status",
            "original_exact_age_before_age_calibration",
            "original_broad_age_group_before_age_calibration",
        }

        missing_columns = (
            required_columns - set(reader.fieldnames or [])
        )

        if missing_columns:
            raise ValueError(
                f"Missing CSV columns: {missing_columns}"
            )

        # A 9-es és 10-es szkript megtartja az ágensek
        # eredeti, háztartásonként egymás utáni sorrendjét.
        for row in reader:

            household_id = row["household_id"]

            if (
                current is None
                or household_id != current["id"]
            ):
                finish_household(current)

                current = {
                    "id": household_id,
                    "county": row["county_name"],
                    "settlement": row["settlement_name"],
                    "composition": row[
                        "household_age_composition"
                    ],
                    "size": int(
                        row["household_size_numeric"]
                    ),
                    "before_groups": set(),
                    "after_groups": set(),
                    "ages_before": [],
                    "ages_after": [],
                    "changed": 0,
                }

            elif (
                row["household_age_composition"]
                != current["composition"]
                or int(row["household_size_numeric"])
                != current["size"]
            ):
                raise ValueError(
                    "Inconsistent household: " + household_id
                )

            old_age = int(
                row[
                    "original_exact_age_before_age_calibration"
                ]
            )

            new_age = int(row["exact_age"])

            old_group = row[
                "original_broad_age_group_before_age_calibration"
            ]

            new_group = row["broad_age_group"]

            # Életkor és tág korcsoport belső egyezése.
            if broad(old_age) != old_group:
                totals["original_age_group_errors"] += 1

            if broad(new_age) != new_group:
                totals["calibrated_age_group_errors"] += 1

            if old_age != new_age:
                totals["changed_exact_age_agents"] += 1
                current["changed"] += 1

            if old_group != new_group:
                totals["changed_broad_age_agents"] += 1

            # Előzetes foglalkoztatottsági sanity check.
            # A végleges státusz még nincs kiosztva.
            if row["economic_activity_status"] == "employed":
                if old_age < 15:
                    totals["employed_under15_before"] += 1

                if new_age < 15:
                    totals["employed_under15_after"] += 1

            current["before_groups"].add(old_group)
            current["after_groups"].add(new_group)

            current["ages_before"].append(old_age)
            current["ages_after"].append(new_age)

            totals["agents"] += 1

            if totals["agents"] % 1_000_000 == 0:
                print(
                    f"Checked {totals['agents']:,} agents"
                )

    finish_household(current)

    if totals["agents"] != EXPECTED_TOTAL:
        raise AssertionError(
            f"Unexpected total: {totals['agents']:,}"
        )

    # ========================================================
    # ÖSSZESÍTŐ RIPORT
    # ========================================================

    report = [
        "HOUSEHOLD AGE COMPOSITION VALIDATION",
        "Comparison: after script 9 vs after script 10",
        "Primary reference: hierarchical household composition",
        "",
        f"Agents: {totals['agents']:,}",
        f"Households: {totals['households']:,}",
        "",
        "AGE MODIFICATIONS",
        f"Changed exact ages: "
        f"{totals['changed_exact_age_agents']:,}",
        f"Changed broad age groups: "
        f"{totals['changed_broad_age_agents']:,}",
        f"Households with changed ages: "
        f"{totals['households_with_changed_age']:,}",
        "",
        "HIERARCHICAL COMPOSITION",
        f"Incorrect before script 10: "
        f"{totals['wrong_before']:,}",
        f"Incorrect after script 10: "
        f"{totals['wrong_after']:,}",
        f"Newly broken: "
        f"{totals['newly_broken']:,}",
        f"Repaired: "
        f"{totals['repaired']:,}",
        f"Missing required group after: "
        f"{totals['missing_required_after']:,}",
        f"Unexpected extra group after: "
        f"{totals['extra_groups_after']:,}",
        "",
        "DATA INTEGRITY",
        f"Unrecognized composition labels: "
        f"{totals['unrecognized_compositions']:,}",
        f"Household size errors: "
        f"{totals['household_size_mismatches']:,}",
        f"Original age/group errors: "
        f"{totals['original_age_group_errors']:,}",
        f"Calibrated age/group errors: "
        f"{totals['calibrated_age_group_errors']:,}",
        "",
        "PRELIMINARY EMPLOYMENT SANITY CHECK",
        f"Employed under age 15, before: "
        f"{totals['employed_under15_before']:,}",
        f"Employed under age 15, after: "
        f"{totals['employed_under15_after']:,}",
        "",
        "This script does not modify agent data.",
    ]

    report_path = OUT / "01_summary.txt"

    report_path.write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("\n".join(report))

    # ========================================================
    # RÉSZLETES KIMENETEK
    # ========================================================

    columns = [
        "households",
        "agents",
        "households_with_changed_age",
        "wrong_before",
        "wrong_after",
        "newly_broken",
        "repaired",
        "missing_required_after",
        "extra_groups_after",
    ]

    save_csv(
        OUT / "02_by_composition.csv",
        ["composition"] + columns,
        [
            {
                "composition": name,
                **{k: counter[k] for k in columns},
            }
            for name, counter in sorted(by_label.items())
        ],
    )

    save_csv(
        OUT / "03_by_county.csv",
        ["county"] + columns,
        [
            {
                "county": name,
                **{k: counter[k] for k in columns},
            }
            for name, counter in sorted(by_county.items())
        ],
    )

    if examples:
        save_csv(
            OUT / "04_examples.csv",
            list(examples[0]),
            examples,
        )

    print("\nValidation results:", OUT)


if __name__ == "__main__":
    main()
