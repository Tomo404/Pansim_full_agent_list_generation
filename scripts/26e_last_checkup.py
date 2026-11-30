
from pathlib import Path
from collections import Counter
import csv
import random

# ============================================================
# 29a - PANSIM OLD 144 vs NEW 157
# Sample-based schema and attribute comparison
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

NEW_CSV = ROOT / (
    "outputs/agent_attribute_generation/"
    "health_status_assignment/"
    "157_agents_with_optimized_health_status.csv"
)

# IMPORTANT:
# Set this to the actual location of the OLD 144.
OLD_CSV = ROOT / (
    "outputs/agent_attribute_generation/"
    "health_status_assignment/"
    "144_agents_with_refined_health_status.csv"
)

OUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "health_status_assignment"
)

SCHEMA_OUT = OUT / "163_agent_schema_comparison.csv"
COLUMN_OUT = OUT / "164_agent_sample_column_validation.csv"
DIFFERENCES_OUT = OUT / "165_agent_sample_differences.csv"
SUMMARY_OUT = OUT / "166_agent_comparison_summary.csv"

SAMPLE_SIZE = 10_000
RANDOM_SEED = 42
EXPECTED_NEW_ROWS = 9_597_574

ID_CANDIDATES = [
    "agent_id",
    "agentID",
    "agent_ID",
    "person_id",
    "individual_id",
    "unique_agent_id",
    "agent_index",
]

MAX_EXAMPLES_PER_COLUMN = 5


def read_header(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.reader(file)
        return next(reader)


def choose_identifier(old_columns, new_columns):
    common = set(old_columns) & set(new_columns)

    for column in ID_CANDIDATES:
        if column in common:
            return column

    return None


def sample_new_file(path, sample_size, seed):
    """
    Reservoir sampling:
    every input row has the same probability of
    being included in the sample.
    """
    rng = random.Random(seed)

    sample = []
    total = 0

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            total += 1

            item = (total, row)

            if len(sample) < sample_size:
                sample.append(item)
            else:
                index = rng.randrange(total)

                if index < sample_size:
                    sample[index] = item

            if total % 1_000_000 == 0:
                print(
                    f"New file sampled: {total:,} rows",
                    flush=True,
                )

    return sorted(sample), total


def collect_old_matches(path, sampled, id_column):
    """
    If there is an ID, find the corresponding old records.
    Otherwise compare the same physical row positions.
    """
    matches = {}
    old_total = 0
    duplicate_matches = 0

    if id_column:
        requested = {
            row[id_column]
            for _, row in sampled
        }

        if (
            len(requested) != len(sampled)
            or "" in requested
        ):
            raise ValueError(
                "Duplicate or empty IDs within new sample. "
                "Cannot safely align agents."
            )

    else:
        requested = {
            position
            for position, _ in sampled
        }

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)

        for position, row in enumerate(reader, start=1):
            old_total += 1

            key = (
                row[id_column]
                if id_column else position
            )

            if key in requested:
                if key in matches:
                    duplicate_matches += 1
                else:
                    matches[key] = row

            if old_total % 1_000_000 == 0:
                print(
                    f"Old file scanned: {old_total:,} rows",
                    flush=True,
                )

    if duplicate_matches:
        raise ValueError(
            f"Duplicate matching IDs in old file: "
            f"{duplicate_matches}"
        )

    return matches, old_total


def save_schema(old_columns, new_columns):
    old_set = set(old_columns)
    new_set = set(new_columns)

    rows = []

    for column in sorted(old_set | new_set):
        if column in old_set and column in new_set:
            status = "COMMON"
        elif column in old_set:
            status = "OLD_ONLY"
        else:
            status = "NEW_ONLY"

        rows.append({
            "column_name": column,
            "status": status,
            "old_position": (
                old_columns.index(column) + 1
                if column in old_set else ""
            ),
            "new_position": (
                new_columns.index(column) + 1
                if column in new_set else ""
            ),
        })

    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    if OLD_CSV.resolve() == NEW_CSV.resolve():
        raise ValueError(
            "Old and new paths must be different."
        )

    print("1/5 Reading CSV schemas...")

    old_columns = read_header(OLD_CSV)
    new_columns = read_header(NEW_CSV)

    if len(old_columns) != len(set(old_columns)):
        raise ValueError("Duplicate old column names")

    if len(new_columns) != len(set(new_columns)):
        raise ValueError("Duplicate new column names")

    common_columns = [
        column for column in new_columns
        if column in set(old_columns)
    ]

    id_column = choose_identifier(
        old_columns, new_columns
    )

    print(f"Old columns: {len(old_columns)}")
    print(f"New columns: {len(new_columns)}")
    print(f"Common columns: {len(common_columns)}")

    if id_column:
        print(f"Matching ID: {id_column}")
    else:
        print(
            "WARNING: No common stable ID detected. "
            "Using ROW POSITION, which does not prove "
            "individual identity."
        )

    schema_rows = save_schema(
        old_columns, new_columns
    )

    print("2/5 Sampling 10,000 agents from 157...")

    sample, new_total = sample_new_file(
        NEW_CSV, SAMPLE_SIZE, RANDOM_SEED
    )

    if new_total != EXPECTED_NEW_ROWS:
        raise ValueError(
            f"Unexpected 157 row count: {new_total:,}"
        )

    print("3/5 Finding corresponding agents in 144...")

    old_matches, old_total = collect_old_matches(
        OLD_CSV, sample, id_column
    )

    print("4/5 Comparing common attributes...")

    compared = 0
    missing_old = 0
    completely_equal = 0

    column_matches = Counter()
    column_differences = Counter()
    example_counts = Counter()

    difference_rows = []

    for position, new_row in sample:
        key = (
            new_row[id_column]
            if id_column else position
        )

        old_row = old_matches.get(key)

        if old_row is None:
            missing_old += 1
            continue

        compared += 1
        row_equal = True

        for column in common_columns:
            old_value = old_row[column]
            new_value = new_row[column]

            if old_value == new_value:
                column_matches[column] += 1
                continue

            column_differences[column] += 1
            row_equal = False

            if example_counts[column] < MAX_EXAMPLES_PER_COLUMN:
                difference_rows.append({
                    "agent_reference": key,
                    "new_row_number": position,
                    "column_name": column,
                    "old_value": old_value,
                    "new_value": new_value,
                    "difference_type": (
                        "WHITESPACE_ONLY"
                        if old_value.strip() == new_value.strip()
                        else "VALUE_CHANGED"
                    ),
                })

                example_counts[column] += 1

        if row_equal:
            completely_equal += 1

    column_rows = []

    for column in common_columns:
        matches = column_matches[column]
        differences = column_differences[column]

        column_rows.append({
            "column_name": column,
            "compared_agents": compared,
            "matching_agents": matches,
            "different_agents": differences,
            "match_percentage": (
                round(100 * matches / compared, 4)
                if compared else 0
            ),
        })

    column_rows.sort(
        key=lambda row: (
            -row["different_agents"],
            row["column_name"],
        )
    )

    all_compared_values = compared * len(common_columns)
    all_differences = sum(column_differences.values())

    summary_rows = [
        ("old_rows", old_total),
        ("new_rows", new_total),
        ("old_columns", len(old_columns)),
        ("new_columns", len(new_columns)),
        ("common_columns", len(common_columns)),
        (
            "old_only_columns",
            len(set(old_columns) - set(new_columns)),
        ),
        (
            "new_only_columns",
            len(set(new_columns) - set(old_columns)),
        ),
        ("sample_requested", SAMPLE_SIZE),
        ("matched_agents", compared),
        ("missing_old_agents", missing_old),
        ("matching_method", (
            f"ID:{id_column}"
            if id_column else "ROW_POSITION_UNVERIFIED"
        )),
        ("completely_equal_agents", completely_equal),
        ("total_compared_values", all_compared_values),
        ("different_values", all_differences),
        (
            "overall_value_match_percentage",
            round(
                100 * (
                    all_compared_values - all_differences
                ) / all_compared_values, 4
            ) if all_compared_values else 0,
        ),
    ]

    print("5/5 Saving reports...")

    def write_report(path, columns, rows):
        with path.open(
            "w", encoding="utf-8-sig", newline=""
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=columns
            )
            writer.writeheader()
            writer.writerows(rows)

    write_report(
        SCHEMA_OUT,
        [
            "column_name", "status",
            "old_position", "new_position",
        ],
        schema_rows,
    )

    write_report(
        COLUMN_OUT,
        [
            "column_name",
            "compared_agents",
            "matching_agents",
            "different_agents",
            "match_percentage",
        ],
        column_rows,
    )

    write_report(
        DIFFERENCES_OUT,
        [
            "agent_reference",
            "new_row_number",
            "column_name",
            "old_value",
            "new_value",
            "difference_type",
        ],
        difference_rows,
    )

    write_report(
        SUMMARY_OUT,
        ["metric", "value"],
        [
            {"metric": metric, "value": value}
            for metric, value in summary_rows
        ],
    )

    print("\n" + "=" * 65)
    print("PANSIM 144 vs 157 COMPARISON")
    print("=" * 65)

    print(f"Old population: {old_total:,}")
    print(f"New population: {new_total:,}")
    print(f"Matched sample: {compared:,}")
    print(f"Missing sample IDs: {missing_old:,}")
    print(f"Common columns: {len(common_columns):,}")
    print(f"Completely equal agents: {completely_equal:,}")
    print(f"Different cell values: {all_differences:,}")

    print("\nMost different columns:")

    for row in column_rows[:20]:
        if row["different_agents"] == 0:
            break

        print(
            f"  {row['column_name']}: "
            f"{row['different_agents']:,} / "
            f"{compared:,} different"
        )

    print("\nReports:")
    for path in (
        SCHEMA_OUT,
        COLUMN_OUT,
        DIFFERENCES_OUT,
        SUMMARY_OUT,
    ):
        print(path)

    if not id_column:
        print(
            "\nIMPORTANT: Row-position matching is only "
            "meaningful if row order was preserved."
        )


if __name__ == "__main__":
    main()
