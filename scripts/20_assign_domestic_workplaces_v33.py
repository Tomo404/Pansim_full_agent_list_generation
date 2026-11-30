
from pathlib import Path
from collections import Counter, defaultdict
import csv
import json
import os
import re
import shutil
import sqlite3

# ============================================================
# 20 - DOMESTIC WORKPLACE ASSIGNMENT / V3.3
#
# Input:
#   95 - Current hierarchical agents
#   agents_with_workplaces_v33.csv
#
# Output:
#   99  - Agents with domestic workplaces
#   100 - Assignment validation
#   101 - Assignment summary
#   102 - Unused V3.3 records
#   103 - Method notes
#   104 - County commuting OD
#   105 - Settlement commuting summary
#   106 - Assignment by residence county
#   107 - V3.3 vs new county OD comparison
#
# Uses a temporary SQLite database to limit RAM usage.
# Original input files are never modified.
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

CURRENT = ROOT / (
    "outputs/agent_attribute_generation/"
    "foreign_workplace_assignment/"
    "95_agents_with_compact_foreign_domestic_workplace_status.csv"
)

V33 = ROOT / "data/raw_reference/agents_with_workplaces_v33.csv"

OUT = ROOT / (
    "outputs/agent_attribute_generation/"
    "domestic_workplace_assignment_new"
)

OUTPUT = OUT / "99_agents_with_domestic_workplaces.csv"
TEMP_OUTPUT = OUT / "99_agents_with_domestic_workplaces.partial.csv"
DB_PATH = OUT / "_20_v33_temporary.sqlite"

EXPECTED_AGENTS = 9_597_574
EXPECTED_DOMESTIC = 4_594_974
EXPECTED_FOREIGN = 122_581
EXPECTED_NOT_EMP = 4_880_019

PENDING = "EMP_DOM_PENDING"
DOMESTIC = "EMP_DOM"
FOREIGN = "EMP_FOREIGN"
NOT_EMP = "NOT_EMP"

# A teljes generálás során az új populációt nem módosítjuk.
# A munkahelyi rekordokat hozzárendeljük.
#
# Országos fallback engedélyezett, de külön jelölést kap.
# A végső ellenőrzésnek ki kell mutatnia a hatását.
ALLOW_NATIONAL_FALLBACK = True

PROGRESS_EVERY = 500_000

TRANSFER_FIELDS = [
    "previous_worker_record_id",
    "old_worker_residence_county",
    "old_worker_sector_code",
    "old_worker_gender",
    "old_worker_age_group",
    "old_worker_education",
    "target_work_county",
    "final_work_county",
    "old_worker_used_fallback",
    "old_worker_fallback_level",
    "old_worker_used_teaor_fallback",
    "workplace_id",
    "workplace_county",
    "workplace_settlement",
    "workplace_settlement_type",
    "workplace_teaor_code",
    "workplace_size",
]

EXTRA_FIELDS = [
    "domestic_worker_assignment_method",
    "domestic_worker_demographic_match",
    "domestic_worker_residence_county_match",
    "domestic_worker_source_version",
] + TRANSFER_FIELDS

SOURCE_FIELDS = [
    "agent_id", "county", "teaor_code", "gender",
    "age_group", "education", "target_work_county",
    "final_work_county", "used_fallback",
    "fallback_level", "used_teaor_fallback",
    "workplace_id", "workplace_county",
    "workplace_teaor_code", "workplace_settlement",
    "workplace_settlement_type", "workplace_size",
]

# ============================================================
# NORMALIZATION
# ============================================================

def norm(value):
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def county(value):
    x = norm(value)
    if x.lower().endswith(" vármegye"):
        x = x[:-len(" vármegye")].strip()

    aliases = {
        "Főváros": "Budapest",
        "főváros": "Budapest",
        "Fovaros": "Budapest",
        "Gyor-Moson-Sopron": "Győr-Moson-Sopron",
    }
    return aliases.get(x, x)


def sex(value):
    x = norm(value).lower()
    return {
        "férfi": "male", "ferfi": "male",
        "nő": "female", "no": "female",
    }.get(x, x)


def age_group(value):
    return norm(value).replace("-", "–")


def age_from_exact(value):
    age = int(value)
    if age < 15:
        return "15 évesnél fiatalabb"
    if age >= 70:
        return "70 éves és idősebb"
    low = 15 if age < 20 else 20 + (age - 20) // 5 * 5
    return f"{low}–{low + 4} éves"


def make_key(c, s, a, e):
    return json.dumps(
        [county(c), sex(s), age_group(a), norm(e)],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def current_key(row):
    return make_key(
        row["county_name"],
        row["sex"],
        age_from_exact(row["exact_age"]),
        row["education_level_calibrated"],
    )


def source_key(row):
    return make_key(
        row["county"],
        row["gender"],
        row["age_group"],
        row["education"],
    )


def valid_workplace(value):
    x = norm(value)
    return x.lower() not in {
        "", "nan", "none", "null", "na", "n/a",
        "napp", "no_work", "missing",
    }


def save_counter(name, counter, columns):
    with (OUT / name).open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for key, n in sorted(
            counter.items(), key=lambda p: str(p[0])
        ):
            values = key if isinstance(key, tuple) else (key,)
            writer.writerow([*values, n])


def save_metrics(name, rows):
    with (OUT / name).open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerows(rows)


def ensure_columns(fieldnames, required, description):
    missing = set(required) - set(fieldnames or [])
    if missing:
        raise ValueError(
            f"{description}: missing columns: {sorted(missing)}"
        )


def connect_db():
    if DB_PATH.exists():
        raise RuntimeError(
            f"Temporary database already exists: {DB_PATH}. "
            "Check for an interrupted run before removing it."
        )

    db = sqlite3.connect(DB_PATH)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA temp_store=MEMORY")

    db.execute("""
        CREATE TABLE exact_pool (
            match_key TEXT NOT NULL,
            seq INTEGER NOT NULL,
            payload TEXT NOT NULL,
            PRIMARY KEY (match_key, seq)
        ) WITHOUT ROWID
    """)

    db.execute("""
        CREATE TABLE spare_pool (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            county TEXT NOT NULL,
            work_county TEXT NOT NULL,
            sex TEXT NOT NULL,
            age TEXT NOT NULL,
            education TEXT NOT NULL,
            payload TEXT NOT NULL,
            used INTEGER NOT NULL DEFAULT 0
        )
    """)

    return db


# ============================================================
# PASS 1 - CURRENT DEMOGRAPHIC TARGETS
# ============================================================

def count_current():
    targets = Counter()
    statuses = Counter()
    residence_counties = Counter()

    with CURRENT.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        ensure_columns(reader.fieldnames, [
            "employment_layer_status", "county_name",
            "sex", "exact_age", "education_level_calibrated",
        ], "Current 95")

        for n, row in enumerate(reader, 1):
            status = norm(row["employment_layer_status"])
            statuses[status] += 1

            if status == PENDING:
                key = current_key(row)
                targets[key] += 1
                residence_counties[county(row["county_name"])] += 1

            if n % PROGRESS_EVERY == 0:
                print(f"95 target pass: {n:,}")

    if sum(statuses.values()) != EXPECTED_AGENTS:
        raise ValueError("Unexpected total current agent count.")

    for status, expected in [
        (PENDING, EXPECTED_DOMESTIC),
        (FOREIGN, EXPECTED_FOREIGN),
        (NOT_EMP, EXPECTED_NOT_EMP),
    ]:
        if statuses[status] != expected:
            raise ValueError(
                f"Unexpected {status}: {statuses[status]} "
                f"(expected {expected})"
            )

    if set(statuses) != {PENDING, FOREIGN, NOT_EMP}:
        raise ValueError(f"Unexpected status categories: {statuses}")

    return targets, statuses, residence_counties


# ============================================================
# PASS 2 - V3.3 POOLS
# ============================================================

def prepare_v33(db, targets):
    valid_by_key = Counter()
    exact_reserved = Counter()
    source_county_od = Counter()
    source_fallback = Counter()
    source_wp_count = Counter()

    total = 0
    invalid = 0
    exact_total = 0
    spare_total = 0

    exact_batch = []
    spare_batch = []

    with V33.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)
        ensure_columns(reader.fieldnames, SOURCE_FIELDS, "V3.3")

        for row in reader:
            total += 1

            if not valid_workplace(row["workplace_id"]):
                invalid += 1
                continue

            key = source_key(row)
            home = county(row["county"])
            work = county(
                row["workplace_county"]
                or row["final_work_county"]
            )

            if not home or not work:
                raise ValueError(
                    f"V3.3 row {total}: missing residence/work county"
                )

            valid_by_key[key] += 1
            source_county_od[(home, work)] += 1
            source_fallback[norm(row["fallback_level"])] += 1
            source_wp_count[norm(row["workplace_id"])] += 1

            # Keep the original V3.3 values for transfer.
            payload = json.dumps(
                [norm(row[field]) for field in SOURCE_FIELDS],
                ensure_ascii=False,
                separators=(",", ":"),
            )

            if exact_reserved[key] < targets.get(key, 0):
                exact_reserved[key] += 1
                exact_total += 1
                exact_batch.append((
                    key, exact_reserved[key], payload
                ))
            else:
                spare_total += 1
                spare_batch.append((
                    home,
                    work,
                    sex(row["gender"]),
                    age_group(row["age_group"]),
                    norm(row["education"]),
                    payload,
                ))

            if len(exact_batch) >= 10000:
                db.executemany(
                    "INSERT INTO exact_pool VALUES (?, ?, ?)",
                    exact_batch
                )
                exact_batch.clear()

            if len(spare_batch) >= 10000:
                db.executemany("""
                    INSERT INTO spare_pool
                    (county, work_county, sex, age, education, payload)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, spare_batch)
                spare_batch.clear()

            if total % PROGRESS_EVERY == 0:
                db.commit()
                print(f"V3.3 pool pass: {total:,}")

    if exact_batch:
        db.executemany(
            "INSERT INTO exact_pool VALUES (?, ?, ?)",
            exact_batch
        )

    if spare_batch:
        db.executemany("""
            INSERT INTO spare_pool
            (county, work_county, sex, age, education, payload)
            VALUES (?, ?, ?, ?, ?, ?)
        """, spare_batch)

    db.commit()

    print("Creating fallback indexes...")
    db.execute("""
        CREATE INDEX idx_spare_county
        ON spare_pool(county, used, id)
    """)
    db.execute("""
        CREATE INDEX idx_spare_sex_age
        ON spare_pool(sex, age, used, id)
    """)
    db.execute("""
        CREATE INDEX idx_spare_work_county
        ON spare_pool(work_county, used, id)
    """)
    db.commit()

    return {
        "total": total,
        "invalid": invalid,
        "valid": total - invalid,
        "exact_reserved": exact_total,
        "spare": spare_total,
        "source_county_od": source_county_od,
        "source_fallback": source_fallback,
        "source_wp_count": source_wp_count,
        "valid_by_key": valid_by_key,
    }


# ============================================================
# FALLBACK SELECTION
# ============================================================

def get_fallback(db, home, s, a, e):
    """
    V3.3 fallback with workplace geography protection.

    Priority:
    1. Same original residence county.
    2. Different original residence county,
       but workplace in the new agent's home county.
    3. National fallback with matching sex and age.
    4. Any remaining valid V3.3 record.

    Every source record is used at most once.
    """

    def choose_best(candidates):
        if not candidates:
            return None

        def score(item):
            _, old_s, old_a, old_e, _ = item
            return (
                int(old_s == s),
                int(old_a == a),
                int(old_e == e),
            )

        return max(candidates, key=score)

    # --------------------------------------------------------
    # 1. SAME ORIGINAL RESIDENCE COUNTY
    # --------------------------------------------------------

    candidates = db.execute("""
        SELECT id, sex, age, education, payload
        FROM spare_pool
        WHERE county = ? AND used = 0
        ORDER BY id
        LIMIT 500
    """, (home,)).fetchall()

    if candidates:
        chosen = choose_best(candidates)
        method = "FALLBACK_SAME_COUNTY"

    else:
        # ----------------------------------------------------
        # 2. NATIONAL SOURCE, LOCAL WORKPLACE COUNTY
        # ----------------------------------------------------

        candidates = db.execute("""
            SELECT id, sex, age, education, payload
            FROM spare_pool
            WHERE work_county = ? AND used = 0
            ORDER BY id
            LIMIT 500
        """, (home,)).fetchall()

        if candidates:
            chosen = choose_best(candidates)
            method = "FALLBACK_NATIONAL_LOCAL_WORK"

        elif ALLOW_NATIONAL_FALLBACK:
            # ------------------------------------------------
            # 3. NATIONAL: MATCH SEX AND AGE
            # ------------------------------------------------

            chosen = db.execute("""
                SELECT id, sex, age, education, payload
                FROM spare_pool
                WHERE sex = ?
                  AND age = ?
                  AND used = 0
                ORDER BY id
                LIMIT 1
            """, (s, a)).fetchone()

            if chosen is None:
                # --------------------------------------------
                # 4. FINAL NATIONAL FALLBACK
                # --------------------------------------------

                chosen = db.execute("""
                    SELECT id, sex, age, education, payload
                    FROM spare_pool
                    WHERE used = 0
                    ORDER BY id
                    LIMIT 1
                """).fetchone()

            method = "FALLBACK_NATIONAL_OTHER"

        else:
            chosen = None
            method = "FAILED"

    if chosen is None:
        return None, "FAILED"

    db.execute(
        """
        UPDATE spare_pool
        SET used = 1
        WHERE id = ? AND used = 0
        """,
        (chosen[0],)
    )

    return chosen[-1], method


# ============================================================
# TRANSFER
# ============================================================

def decode_source(payload):
    values = json.loads(payload)
    return dict(zip(SOURCE_FIELDS, values))


def apply_assignment(row, source, method):
    old_home = county(source["county"])
    new_home = county(row["county_name"])

    row["employment_layer_status"] = DOMESTIC
    row["workplace_assignment_type"] = "DOMESTIC"
    row["workplace_assignment_source"] = "V33_WORKER"
    row["workplace_country"] = "HU"

    row["workplace_id"] = source["workplace_id"]
    row["workplace_county"] = county(
        source["workplace_county"]
        or source["final_work_county"]
    )
    row["workplace_settlement"] = source["workplace_settlement"]
    row["workplace_settlement_type"] = source[
        "workplace_settlement_type"
    ]
    row["workplace_teaor_code"] = source["workplace_teaor_code"]
    row["workplace_size"] = source["workplace_size"]

    row["previous_worker_record_id"] = source["agent_id"]
    row["old_worker_residence_county"] = old_home
    row["old_worker_sector_code"] = source["teaor_code"]
    row["old_worker_gender"] = source["gender"]
    row["old_worker_age_group"] = source["age_group"]
    row["old_worker_education"] = source["education"]

    row["target_work_county"] = county(
        source["target_work_county"]
    )
    row["final_work_county"] = county(
        source["final_work_county"]
    )

    row["old_worker_used_fallback"] = source["used_fallback"]
    row["old_worker_fallback_level"] = source["fallback_level"]
    row["old_worker_used_teaor_fallback"] = source[
        "used_teaor_fallback"
    ]

    row["domestic_worker_assignment_method"] = method
    row["domestic_worker_source_version"] = "V3.3"

    old_key = source_key(source)
    new_key = current_key(row)

    row["domestic_worker_demographic_match"] = (
        "YES" if old_key == new_key else "NO"
    )
    row["domestic_worker_residence_county_match"] = (
        "YES" if old_home == new_home else "NO"
    )


def mark_not_applicable(row):
    for field in EXTRA_FIELDS:
        # Preserve pre-existing 95 fields.
        if field not in row:
            row[field] = "NAPP"

    for field in EXTRA_FIELDS:
        if field.startswith("old_worker_") or field.startswith(
            "domestic_worker_"
        ) or field in {
            "target_work_county", "final_work_county"
        }:
            row[field] = "NAPP"


# ============================================================
# PASS 3 - WRITE THE NEW 99 AGENTS
# ============================================================

def generate_99(db, prepared, expected_statuses):
    exact_cursors = defaultdict(int)

    output_status = Counter()
    methods = Counter()
    county_methods = Counter()
    county_od = Counter()
    settlement_commuting = Counter()
    demographics = Counter()
    selected_workplaces = Counter()

    assigned = 0
    missing_ids = 0
    cross_home_county = 0
    total_written = 0
    national_fallback = 0

    with CURRENT.open(
        encoding="utf-8-sig", newline=""
    ) as fin, TEMP_OUTPUT.open(
        "w", encoding="utf-8-sig", newline=""
    ) as fout:

        reader = csv.DictReader(fin)
        fieldnames = list(reader.fieldnames)
        output_fields = fieldnames + [
            x for x in EXTRA_FIELDS if x not in fieldnames
        ]

        writer = csv.DictWriter(
            fout, fieldnames=output_fields
        )
        writer.writeheader()

        for row in reader:
            original_status = norm(row["employment_layer_status"])

            if original_status == PENDING:
                key = current_key(row)
                home = county(row["county_name"])

                exact_cursors[key] += 1
                seq = exact_cursors[key]

                result = db.execute("""
                    SELECT payload
                    FROM exact_pool
                    WHERE match_key = ? AND seq = ?
                """, (key, seq)).fetchone()

                if result is not None:
                    payload = result[0]
                    method = "EXACT"
                else:
                    fields = json.loads(key)
                    payload, method = get_fallback(
                        db, home, fields[1],
                        fields[2], fields[3]
                    )

                if payload is None:
                    raise RuntimeError(
                        f"No V3.3 workplace available for {key}"
                    )

                source = decode_source(payload)
                apply_assignment(row, source, method)

                if not valid_workplace(row["workplace_id"]):
                    missing_ids += 1

                if source["county"] and county(
                    source["county"]
                ) != home:
                    cross_home_county += 1

                if method.startswith("FALLBACK_NATIONAL"):
                    national_fallback += 1

                assigned += 1
                methods[method] += 1
                county_methods[(home, method)] += 1

                work_county = county(row["workplace_county"])
                county_od[(home, work_county)] += 1

                home_settlement = norm(
                    row.get("settlement_ksh_code", "")
                ) or norm(row.get("settlement_name", ""))

                work_settlement = norm(
                    row["workplace_settlement"]
                )

                if home_settlement and work_settlement:
                    # Do not equate KSH codes with names.
                    home_name = norm(
                        row.get("settlement_name", "")
                    )
                    if home_name:
                        if home_name.casefold() == (
                            work_settlement.casefold()
                        ) and home == work_county:
                            category = "SAME_SETTLEMENT_NAME"
                        else:
                            category = "DIFFERENT_OR_UNCERTAIN"
                    else:
                        category = "UNKNOWN"

                    settlement_commuting[
                        (home, category)
                    ] += 1

                demographics[
                    row["domestic_worker_demographic_match"]
                ] += 1

                selected_workplaces[row["workplace_id"]] += 1

            elif original_status in {FOREIGN, NOT_EMP}:
                mark_not_applicable(row)

            else:
                raise ValueError(
                    f"Unexpected status in 95: {original_status}"
                )

            output_status[row["employment_layer_status"]] += 1
            writer.writerow(row)

            total_written += 1

            if total_written % PROGRESS_EVERY == 0:
                db.commit()
                print(f"99 output pass: {total_written:,}")

    db.commit()

    assert total_written == EXPECTED_AGENTS
    assert assigned == EXPECTED_DOMESTIC
    assert output_status[FOREIGN] == EXPECTED_FOREIGN
    assert output_status[NOT_EMP] == EXPECTED_NOT_EMP
    assert output_status[DOMESTIC] == EXPECTED_DOMESTIC
    assert missing_ids == 0

    return {
        "total": total_written,
        "assigned": assigned,
        "missing_ids": missing_ids,
        "cross_home_county": cross_home_county,
        "national_fallback": national_fallback,
        "output_status": output_status,
        "methods": methods,
        "county_methods": county_methods,
        "county_od": county_od,
        "settlement_commuting": settlement_commuting,
        "demographics": demographics,
        "selected_workplaces": selected_workplaces,
    }


# ============================================================
# VALIDATION AND REPORTS
# ============================================================

def write_reports(result, prepared, input_status):
    methods = result["methods"]

    save_metrics("100_domestic_assignment_validation.csv", [
        ("total_agents", result["total"]),
        ("domestic_assigned", result["assigned"]),
        ("foreign_unchanged", result["output_status"][FOREIGN]),
        ("not_employed_unchanged", result["output_status"][NOT_EMP]),
        ("pending_remaining", result["output_status"][PENDING]),
        ("missing_workplace_id", result["missing_ids"]),
        ("different_residence_county_source",
         result["cross_home_county"]),
        ("national_fallback", result["national_fallback"]),
        ("demographic_exact_match",
         result["demographics"]["YES"]),
        ("demographic_mismatch",
         result["demographics"]["NO"]),
    ])

    summary = [
        ("output_agents_total", result["total"]),
        ("domestic_employed", result["assigned"]),
        ("foreign_employed", input_status[FOREIGN]),
        ("not_employed", input_status[NOT_EMP]),
        ("total_employed",
         result["assigned"] + input_status[FOREIGN]),
        ("v33_total_records", prepared["total"]),
        ("v33_valid_records", prepared["valid"]),
        ("v33_invalid_workplace_records", prepared["invalid"]),
        ("exact_assignments", methods["EXACT"]),
        ("same_county_fallback",
         methods["FALLBACK_SAME_COUNTY"]),
        ("national_fallback_local_work",
         methods["FALLBACK_NATIONAL_LOCAL_WORK"]),

        ("national_fallback_other",
         methods["FALLBACK_NATIONAL_OTHER"]),

        ("national_fallback_total",
         result["national_fallback"]),
        ("distinct_assigned_workplaces",
         len(result["selected_workplaces"])),
    ]

    save_metrics("101_domestic_assignment_summary.csv", summary)

    unused = prepared["valid"] - result["assigned"]
    save_metrics("102_unused_old_worker_records_summary.csv", [
        ("v33_records_total", prepared["total"]),
        ("v33_records_valid", prepared["valid"]),
        ("v33_records_invalid", prepared["invalid"]),
        ("v33_records_used", result["assigned"]),
        ("v33_valid_records_unused", unused),
        ("v33_exact_reserved", prepared["exact_reserved"]),
        ("v33_spare_pool_initial", prepared["spare"]),
        ("v33_spare_pool_used",
         result["assigned"] - methods["EXACT"]),
    ])

    notes = [
        ("reference_source", "agents_with_workplaces_v33.csv"),
        ("input_agents", "95 compact agent list"),
        ("exact_key", "county, sex, age_group, education"),
        ("fallback_1", "same source residence county"),
        ("fallback_2", "national unused V3.3 record"),
        ("invalid_workplace_id", "excluded"),
        ("foreign_workers", "unchanged"),
        ("not_employed", "unchanged"),
        ("matching_policy", "source V3.3 records used once"),
        ("population_calibration", "no demographic changes"),
        ("settlement_limitation",
         "V3.3 has no source residence settlement"),
    ]

    save_counter(
        "103_domestic_assignment_method_notes.csv",
        Counter(dict(notes)),
        ["note", "value"]
    )

    save_counter(
        "104_domestic_county_commuting_od.csv",
        result["county_od"],
        ["home_county", "work_county", "agents"]
    )

    save_counter(
        "105_domestic_settlement_commuting.csv",
        result["settlement_commuting"],
        ["home_county", "classification", "agents"]
    )

    save_counter(
        "106_domestic_assignment_by_county.csv",
        result["county_methods"],
        ["home_county", "assignment_method", "agents"]
    )

    old_od = prepared["source_county_od"]
    new_od = result["county_od"]

    with (OUT / "107_v33_vs_new_county_od.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "home_county", "work_county",
            "v33_valid_count", "new_99_count",
            "difference", "v33_share",
            "new_99_share", "difference_share_pp"
        ])

        old_total = sum(old_od.values())
        new_total = sum(new_od.values())

        for pair in sorted(set(old_od) | set(new_od)):
            a = old_od[pair]
            b = new_od[pair]
            old_share = a / old_total if old_total else 0
            new_share = b / new_total if new_total else 0

            writer.writerow([
                *pair, a, b, b - a,
                old_share, new_share,
                100 * (new_share - old_share),
            ])


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("PANSIM 20 - V3.3 DOMESTIC WORKPLACE ASSIGNMENT")
    print("=" * 70)

    for path in (CURRENT, V33):
        if not path.is_file():
            raise FileNotFoundError(path)

    OUT.mkdir(parents=True, exist_ok=True)

    if OUTPUT.exists():
        raise FileExistsError(
            f"Final 99 already exists: {OUTPUT}"
        )

    if TEMP_OUTPUT.exists() or DB_PATH.exists():
        raise RuntimeError(
            "Previous temporary files exist. Inspect them "
            "before restarting the generation."
        )

    free_bytes = shutil.disk_usage(OUT).free
    estimated = int(
        CURRENT.stat().st_size * 1.5
        + V33.stat().st_size * 2.5
    )

    print(f"Free disk space: {free_bytes / 2**30:.2f} GiB")
    print(f"Estimated minimum working space: "
          f"{estimated / 2**30:.2f} GiB")

    if free_bytes < estimated:
        raise RuntimeError(
            "Insufficient estimated free space. "
            "Archive or remove validated intermediate "
            "files before running."
        )

    print("\n[1/4] Counting current 95 demographic targets")
    targets, statuses, residence = count_current()

    print("\n[2/4] Preparing V3.3 workplace pools")
    db = connect_db()
    success = False

    try:
        prepared = prepare_v33(db, targets)

        if prepared["valid"] < EXPECTED_DOMESTIC:
            raise RuntimeError(
                "Not enough valid V3.3 workplace records."
            )

        print("\nV3.3 total:", prepared["total"])
        print("V3.3 invalid:", prepared["invalid"])
        print("V3.3 exact reserved:",
              prepared["exact_reserved"])
        print("V3.3 spare pool:", prepared["spare"])

        print("\n[3/4] Generating the 99 agent table")
        result = generate_99(db, prepared, statuses)

        print("\n[4/4] Writing validation tables")
        write_reports(result, prepared, statuses)

        # Publish only after all required checks succeed.
        os.replace(TEMP_OUTPUT, OUTPUT)
        success = True

        print("\n" + "=" * 70)
        print("99 GENERATION COMPLETED")
        print("=" * 70)

        print("Agents:", f"{result['total']:,}")
        print("Domestic:", f"{result['assigned']:,}")
        print("Foreign:", f"{statuses[FOREIGN]:,}")
        print("Not employed:", f"{statuses[NOT_EMP]:,}")
        print("Exact:", f"{result['methods']['EXACT']:,}")
        print(
            "Same-county fallback:",
            f"{result['methods']['FALLBACK_SAME_COUNTY']:,}"
        )
        print(
            "National fallback:",
            f"{result['national_fallback']:,}"
        )
        print(
            "Cross-home-county transfers:",
            f"{result['cross_home_county']:,}"
        )
        print("Final output:", OUTPUT)

    finally:
        db.close()

        # SQLite is an intermediate record pool.
        # Keep it only if the run fails, for inspection.
        if success and DB_PATH.exists():
            DB_PATH.unlink()

        if not success:
            print(
                "\nGeneration incomplete. Do not use the "
                "partial 99 file. Existing source data "
                "remains unchanged."
            )


if __name__ == "__main__":
    main()
