
from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd

# ============================================================
# 23 - HEALTH SOURCE PROFILE AND CONSISTENCY CHECK
#
# Source:
# hier_Egeszseg_allapot_varmegyenkent_telepulestipusonkent.xlsx
#
# This script DOES NOT assign health statuses to agents.
# It only prepares and validates the KSH source.
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

HEALTH_XLSX = ROOT / (
    "data/raw_hier_tables/"
    "hier_Egeszseg_allapot_varmegyenkent_telepulestipusonkent.xlsx"
)

OUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "health_status_assignment"
)

HEALTH_LONG_CSV = OUT / "121_health_status_hier_long.csv"
BLOCK_INVENTORY_CSV = OUT / "122_health_status_block_inventory.csv"
QUESTION_TOTALS_CSV = OUT / "123_health_status_question_totals.csv"
DIMENSION_TOTALS_CSV = OUT / "124_health_status_dimension_totals.csv"
DUPLICATE_CHECK_CSV = OUT / "125_health_status_duplicate_label_check.csv"
PROFILE_SUMMARY_CSV = OUT / "126_health_status_profile_summary.csv"

CONSISTENCY_CSV = OUT / "126a_health_source_consistency.csv"
GEOGRAPHY_CSV = OUT / "126b_health_population_by_geography.csv"

EXPECTED_POPULATION_5PLUS = 9_140_394
EXPECTED_UNDER_15 = 929_992

EXPECTED_DIMENSION_CATEGORIES = {
    "sex": [
        "Férfi",
        "Nő",
    ],
    "age_group": [
        "5–14 éves",
        "15–24 éves",
        "25–34 éves",
        "35–44 éves",
        "45–54 éves",
        "55–64 éves",
        "65–74 éves",
        "75–84 éves",
        "85 éves és idősebb",
    ],
    "education": [
        "Általános iskola 8. évfolyamnál alacsonyabb",
        "Általános iskola 8. évfolyam",
        "Középfokú iskola érettségi nélkül, szakmai oklevéllel",
        "Érettségi",
        "Egyetem, főiskola stb. oklevéllel",
        "15 évesnél fiatalabb személy",
    ],
    "economic_activity": [
        "Foglalkoztatott",
        "Munkanélküli",
        "Ellátásban részesülő inaktív",
        "Eltartott",
        "15 évesnél fiatalabb személy",
    ],
}

QUESTION_RESPONSES = {
    "disability_or_severe_limitation": [
        "Fogyatékossága van vagy súlyosan korlátozott",
        "Nincs fogyatékossága és nem súlyosan korlátozott",
        "Nem válaszolt a fogyatékossági és a korlátozottsági kérdésekre",
    ],
    "chronic_disease": [
        "Van tartós betegsége",
        "Nincs tartós betegsége",
        "Nem válaszolt a tartós betegségre vonatkozó kérdésre",
    ],
    "limitation_level": [
        "Nem korlátozott",
        "Mérsékelten korlátozott",
        "Súlyosan korlátozott",
        "Nem válaszolt a korlátozottsági kérdésekre",
    ],
}

EXPECTED_RESPONSE_ORDER = [
    (question, response)
    for question, responses in QUESTION_RESPONSES.items()
    for response in responses
]

DIMENSION_ORDER = list(EXPECTED_DIMENSION_CATEGORIES)
HEALTH_QUESTIONS = list(QUESTION_RESPONSES)


# ============================================================
# HELPERS
# ============================================================

def normalize_text(value):
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().split())


def normalize_county(value):
    name = normalize_text(value)

    if name.endswith(" vármegye"):
        name = name[:-len(" vármegye")]

    aliases = {
        "Gyor-Moson-Sopron": "Győr-Moson-Sopron",
        "Főváros": "Budapest",
        "Fováros": "Budapest",
    }
    return aliases.get(name, name)


def normalize_settlement_type(value):
    return normalize_text(value)


def convert_count(value, excel_row, excel_column):
    """Never silently convert a suppressed value to zero."""
    if value is None or pd.isna(value):
        return 0

    text = str(value).strip()

    if text in {"…", "...", "-", "x", "X"}:
        raise ValueError(
            "Suppressed/unknown KSH value at "
            f"Excel row={excel_row}, column={excel_column}: "
            f"{text!r}"
        )

    if text == "":
        return 0

    if isinstance(value, (int, float)):
        number = float(value)
    else:
        cleaned = text.replace(" ", "").replace("\u00a0", "")

        if cleaned.count(".") and all(
            len(part) == 3
            for part in cleaned.split(".")[1:]
        ):
            cleaned = cleaned.replace(".", "")

        number = float(cleaned)

    if number < 0 or not number.is_integer():
        raise ValueError(
            f"Invalid health count at row={excel_row}, "
            f"column={excel_column}: {value!r}"
        )

    return int(number)


def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def check(condition, explanation):
    if not condition:
        raise RuntimeError(explanation)


# ============================================================
# STEP 1 - SOURCE GEOGRAPHY
# ============================================================

def read_geography(table):
    check(
        table.shape[1] == 82,
        f"Expected 82 columns, got {table.shape[1]}"
    )

    county_headers = (
        table.iloc[0, 2:]
        .replace("", pd.NA)
        .ffill()
    )
    type_headers = table.iloc[1, 2:]

    geography = []

    for column_index in range(2, table.shape[1]):
        county = normalize_county(
            county_headers.iloc[column_index - 2]
        )
        settlement_type = normalize_settlement_type(
            type_headers.iloc[column_index - 2]
        )

        check(
            bool(county) and bool(settlement_type),
            f"Invalid geography header at column {column_index + 1}"
        )

        geography.append({
            "column_index": column_index,
            "county_name": county,
            "settlement_type": settlement_type,
        })

    check(
        len(geography) == 80,
        "Expected 80 geographical columns."
    )

    unique_counties = {g["county_name"] for g in geography}

    check(
        len(unique_counties) == 20,
        f"Expected 20 counties/capital, got {len(unique_counties)}"
    )

    return geography


# ============================================================
# STEP 2 - STRUCTURE AND LONG FORMAT
# ============================================================

def convert_health_table_to_long():
    print("\n[1/3] Reading health source Excel...")

    if not HEALTH_XLSX.is_file():
        raise FileNotFoundError(HEALTH_XLSX)

    table = pd.read_excel(
        HEALTH_XLSX,
        sheet_name="Adattábla",
        header=None,
        keep_default_na=False,
    )

    # Convert empty cells to blank text consistently.
    # Numeric zero remains a valid value.
    geography = read_geography(table)

    expected_blocks = [
        (dimension, category)
        for dimension, categories
        in EXPECTED_DIMENSION_CATEGORIES.items()
        for category in categories
    ]

    check(
        len(expected_blocks) == 22,
        "Internal configuration error: expected 22 blocks."
    )

    check(
        table.shape[0] == 222,
        f"Expected 222 Excel rows, got {table.shape[0]}"
    )

    rows = []
    suppressed_count = 0
    empty_numeric_cells = 0
    zero_numeric_cells = 0

    for block_index, (dimension, category) in enumerate(
        expected_blocks
    ):
        # Excel has two header rows, then 22 * 10 data rows.
        start = 2 + block_index * 10

        actual_category = normalize_text(
            table.iat[start, 0]
        )

        check(
            actual_category == category,
            f"Unexpected block at Excel row {start + 1}: "
            f"{actual_category!r}, expected {category!r}"
        )

        for offset, (question, response) in enumerate(
            EXPECTED_RESPONSE_ORDER
        ):
            row_index = start + offset

            actual_response = normalize_text(
                table.iat[row_index, 1]
            )

            check(
                actual_response == response,
                f"Unexpected response at Excel row {row_index + 1}: "
                f"{actual_response!r}"
            )

            # Within a 10-row block, only the first row
            # may introduce the demographic category.
            if offset > 0:
                check(
                    normalize_text(table.iat[row_index, 0]) == "",
                    f"Unexpected category within block: "
                    f"Excel row {row_index + 1}"
                )

            for geo in geography:
                col = geo["column_index"]
                raw = table.iat[row_index, col]

                if normalize_text(raw) == "":
                    empty_numeric_cells += 1
                    continue

                if normalize_text(raw) in {"…", "..."}:
                    suppressed_count += 1

                count = convert_count(
                    raw,
                    excel_row=row_index + 1,
                    excel_column=col + 1,
                )

                if count == 0:
                    zero_numeric_cells += 1
                    continue

                rows.append({
                    "county_name": geo["county_name"],
                    "settlement_type": geo["settlement_type"],
                    "dimension_group": dimension,
                    "dimension_category": category,
                    "health_question": question,
                    "health_response_category": response,
                    "health_count": count,
                    "source_excel_row": row_index + 1,
                })

    health_long = pd.DataFrame(rows)

    check(
        not health_long.empty,
        "Health long table unexpectedly empty."
    )

    # Retain the existing output schema, so that scripts
    # 24, 27 and 28 can read 121 without changes.
    group_cols = [
        "county_name",
        "settlement_type",
        "dimension_group",
        "dimension_category",
        "health_question",
        "health_response_category",
    ]

    health_long = (
        health_long
        .groupby(group_cols, as_index=False, dropna=False)
        ["health_count"]
        .sum()
    )

    check(
        not health_long.duplicated(group_cols).any(),
        "Duplicate rows remain after grouping."
    )

    print(f"Source blocks: {len(expected_blocks):,}")
    print(f"Nonzero long rows: {len(health_long):,}")
    print(f"Empty source cells: {empty_numeric_cells:,}")
    print(f"Explicit zero cells: {zero_numeric_cells:,}")
    print(f"Suppressed cells: {suppressed_count:,}")

    return health_long, {
        "source_blocks": len(expected_blocks),
        "geographical_columns": len(geography),
        "empty_numeric_cells": empty_numeric_cells,
        "zero_numeric_cells": zero_numeric_cells,
        "suppressed_cells": suppressed_count,
    }


# ============================================================
# STEP 3 - SOURCE CONSISTENCY
# ============================================================

def validate_health_source(health_long):
    print("\n[2/3] Validating demographic and health totals...")

    dimension_question = (
        health_long
        .groupby(
            ["dimension_group", "health_question"],
            as_index=False
        )["health_count"]
        .sum()
    )

    validation_rows = []

    for dimension in DIMENSION_ORDER:
        for question in HEALTH_QUESTIONS:
            subset = dimension_question.loc[
                (dimension_question["dimension_group"] == dimension)
                & (dimension_question["health_question"] == question)
            ]

            actual = int(subset["health_count"].sum())

            validation_rows.append({
                "validation_level": "NATIONAL_DIMENSION_QUESTION",
                "county_name": "ALL",
                "settlement_type": "ALL",
                "dimension_group": dimension,
                "health_question": question,
                "expected_population": EXPECTED_POPULATION_5PLUS,
                "actual_population": actual,
                "difference": actual - EXPECTED_POPULATION_5PLUS,
                "passed": actual == EXPECTED_POPULATION_5PLUS,
            })

    # Every question must cover the same base population
    # within the same geographical unit, regardless of
    # which demographic breakdown is used.
    geo_totals = (
        health_long
        .groupby(
            [
                "county_name",
                "settlement_type",
                "dimension_group",
                "health_question",
            ],
            as_index=False
        )["health_count"]
        .sum()
    )

    geographical_rows = []

    all_geographies = sorted({
        (row.county_name, row.settlement_type)
        for row in health_long[
            ["county_name", "settlement_type"]
        ].itertuples(index=False)
    })

    for county, settlement_type in all_geographies:
        subset = geo_totals.loc[
            (geo_totals["county_name"] == county)
            & (geo_totals["settlement_type"] == settlement_type)
        ]

        totals = {
            (row.dimension_group, row.health_question):
                int(row.health_count)
            for row in subset.itertuples(index=False)
        }

        values = [
            totals.get((dimension, question), 0)
            for dimension in DIMENSION_ORDER
            for question in HEALTH_QUESTIONS
        ]

        baseline = values[0]
        equal = all(value == baseline for value in values)

        geographical_rows.append({
            "county_name": county,
            "settlement_type": settlement_type,
            "population_5plus": baseline,
            "minimum_dimension_question_total": min(values),
            "maximum_dimension_question_total": max(values),
            "consistent": equal,
        })

        validation_rows.append({
            "validation_level": "GEOGRAPHY_ALL_DIMENSIONS",
            "county_name": county,
            "settlement_type": settlement_type,
            "dimension_group": "ALL",
            "health_question": "ALL",
            "expected_population": baseline,
            "actual_population": max(values),
            "difference": max(values) - min(values),
            "passed": equal,
        })

    # The label "15 évesnél fiatalabb személy" occurs
    # independently in education and economic_activity.
    # It is the same population, not two populations.
    under15 = (
        health_long.loc[
            health_long["dimension_category"]
            == "15 évesnél fiatalabb személy"
        ]
        .groupby(
            ["dimension_group", "health_question"]
        )["health_count"]
        .sum()
    )

    for dimension in ("education", "economic_activity"):
        for question in HEALTH_QUESTIONS:
            actual = int(under15.get((dimension, question), 0))

            validation_rows.append({
                "validation_level": "UNDER15_DUPLICATE_LABEL",
                "county_name": "ALL",
                "settlement_type": "ALL",
                "dimension_group": dimension,
                "health_question": question,
                "expected_population": EXPECTED_UNDER_15,
                "actual_population": actual,
                "difference": actual - EXPECTED_UNDER_15,
                "passed": actual == EXPECTED_UNDER_15,
            })

    validation = pd.DataFrame(validation_rows)
    geography = pd.DataFrame(geographical_rows)

    failures = validation.loc[~validation["passed"]]

    print(
        "National dimension/question checks:",
        len(DIMENSION_ORDER) * len(HEALTH_QUESTIONS)
    )
    print("Geographical units with data:", len(geography))
    print("Failed checks:", len(failures))

    if not failures.empty:
        print("\nFAILED VALIDATIONS:")
        print(failures.head(20).to_string(index=False))

    return validation, geography


# ============================================================
# STEP 4 - ORIGINAL REPORTS
# ============================================================

def write_reports(health_long, validation, geography, stats):
    print("\n[3/3] Writing health source reports...")

    save_csv(health_long, HEALTH_LONG_CSV)

    group_columns = [
        "dimension_group",
        "dimension_category",
        "health_question",
    ]

    block_inventory = (
        health_long.groupby(group_columns, as_index=False)
        ["health_count"].sum()
    )

    save_csv(block_inventory, BLOCK_INVENTORY_CSV)

    question_totals = (
        health_long.groupby(
            [
                "dimension_group",
                "health_question",
                "health_response_category",
            ],
            as_index=False
        )["health_count"].sum()
    )

    save_csv(question_totals, QUESTION_TOTALS_CSV)

    dimension_totals = (
        health_long.groupby(group_columns, as_index=False)
        ["health_count"].sum()
    )

    save_csv(dimension_totals, DIMENSION_TOTALS_CSV)

    duplicate_check = (
        health_long.groupby(
            [
                "dimension_category",
                "dimension_group",
                "health_question",
            ],
            as_index=False
        )["health_count"].sum()
    )

    save_csv(duplicate_check, DUPLICATE_CHECK_CSV)

    save_csv(validation, CONSISTENCY_CSV)
    save_csv(geography, GEOGRAPHY_CSV)

    summary_rows = [
        {
            "metric": "health_long_rows",
            "value": len(health_long),
            "note": "Nonzero cells in the normalized health table.",
        },
        {
            "metric": "raw_health_count_sum",
            "value": int(health_long["health_count"].sum()),
            "note": "Repeated counts across dimensions and questions; NOT population.",
        },
        {
            "metric": "unique_dimension_groups",
            "value": health_long["dimension_group"].nunique(),
            "note": "Four independent demographic breakdowns.",
        },
        {
            "metric": "unique_health_questions",
            "value": health_long["health_question"].nunique(),
            "note": "Three separate health response variables.",
        },
        {
            "metric": "unique_health_response_categories",
            "value": health_long["health_response_category"].nunique(),
            "note": "Ten response categories across the three questions.",
        },
        {
            "metric": "source_population_5plus",
            "value": EXPECTED_POPULATION_5PLUS,
            "note": "Unique statistical population base.",
        },
        {
            "metric": "source_population_under15",
            "value": EXPECTED_UNDER_15,
            "note": "Duplicated label in education and economic activity.",
        },
        {
            "metric": "source_suppressed_cells",
            "value": stats["suppressed_cells"],
            "note": "Suppressed values must not be interpreted as zero.",
        },
        {
            "metric": "validation_failed_checks",
            "value": int((~validation["passed"]).sum()),
            "note": "Ideally zero.",
        },
    ]

    dimension_question = (
        health_long.groupby(
            ["dimension_group", "health_question"],
            as_index=False
        )["health_count"].sum()
    )

    for row in dimension_question.itertuples(index=False):
        summary_rows.append({
            "metric": (
                f"total__{row.dimension_group}__"
                f"{row.health_question}"
            ),
            "value": int(row.health_count),
            "note": "One demographic breakdown, one health question.",
        })

    save_csv(pd.DataFrame(summary_rows), PROFILE_SUMMARY_CSV)


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("PANSIM 23 - HEALTH SOURCE PROFILE")
    print("=" * 70)

    OUT.mkdir(parents=True, exist_ok=True)

    health_long, source_stats = convert_health_table_to_long()

    validation, geography = validate_health_source(
        health_long
    )

    # Fail closed: do not publish an invalid 121 long source.
    failures = int((~validation["passed"]).sum())

    if failures:
        save_csv(validation, CONSISTENCY_CSV)
        raise RuntimeError(
            f"Health source validation failed: "
            f"{failures} checks. "
            f"See {CONSISTENCY_CSV}"
        )

    write_reports(
        health_long,
        validation,
        geography,
        source_stats,
    )

    print("\n" + "=" * 70)
    print("HEALTH SOURCE PROFILE COMPLETE")
    print("=" * 70)

    print(
        "Unique source population age 5+:",
        f"{EXPECTED_POPULATION_5PLUS:,}"
    )
    print(
        "Raw repeated count sum:",
        f"{int(health_long['health_count'].sum()):,}"
    )
    print("Health questions:", len(HEALTH_QUESTIONS))
    print("Demographic dimensions:", len(DIMENSION_ORDER))
    print("Failed consistency checks:", failures)
    print("Output folder:", OUT)


if __name__ == "__main__":
    main()
