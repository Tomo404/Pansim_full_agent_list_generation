
from pathlib import Path
from collections import Counter
import pandas as pd
import csv
import json

# ============================================================
# 00b - PANSIM WORKPLACE AND COMMUTING AUDIT
# READ-ONLY; NO ASSIGNMENT; NO SOURCE MODIFICATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "pipeline_audit" / "workplace"

FILES = {
    "new_95": ROOT / (
        "outputs/agent_attribute_generation/"
        "foreign_workplace_assignment/"
        "95_agents_with_compact_foreign_domestic_workplace_status.csv"
    ),
    "old_original": ROOT / (
        "data/raw_reference/agents_with_workplaces.csv"
    ),
    "old_v33": ROOT / (
        "data/raw_reference/agents_with_workplaces_v33.csv"
    ),
}

CHUNK_SIZE = 100_000

# Candidate names only. No positional column guessing.
ALIASES = {
    "status": [
        "workplace_status_code", "workplace_status",
        "employment_workplace_status",
        "foreign_domestic_status",
        "foreign_domestic_workplace_status",
        "work_status",
    ],
    "home_county": [
        "county", "home_county", "residence_county",
        "county_name", "lakomegye", "lakhely_megye",
    ],
    "work_county": [
        "final_work_county", "work_county",
        "target_work_county", "workplace_county",
    ],
    "home_settlement": [
        "residence_settlement", "home_settlement",
        "settlement_name", "home_city",
        "residence_city", "lakotelepules",
    ],
    "work_settlement": [
        "workplace_settlement",
        "final_work_settlement",
        "work_settlement",
        "work_city",
    ],
    "teaor": [
        "workplace_teaor_code", "work_teaor_code",
        "teaor_code", "teaor",
    ],
    "fallback": [
        "fallback_level", "used_fallback",
    ],
}

MISSING = {
    "", "nan", "none", "null", "<na>", "n/a"
}


def valid(value):
    s = str(value).strip()
    return s if s.lower() not in MISSING else ""


def detect_columns(columns):
    lookup = {
        str(column).lower().strip(): column
        for column in columns
    }
    chosen = {}
    for role, aliases in ALIASES.items():
        chosen[role] = next(
            (lookup[a] for a in aliases if a in lookup),
            None
        )
    return chosen


def save_counter(filename, counter, columns, limit=None):
    items = counter.most_common(limit)
    path = OUT / filename
    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for key, count in items:
            if not isinstance(key, tuple):
                key = (key,)
            writer.writerow([*key, count])


def read_columns(path):
    return list(pd.read_csv(
        path, nrows=0, encoding="utf-8-sig"
    ).columns)


def process_file(name, path):
    if not path.exists():
        print(f"FILE MISSING: {path}")
        return {"name": name, "error": "File not found"}

    print("\n" + "=" * 68)
    print("PROCESSING:", name)
    print(path)
    print("=" * 68)

    columns = read_columns(path)
    detected = detect_columns(columns)

    print("Columns:", len(columns))
    for role, col in detected.items():
        print(f"  {role:18s}: {col or 'NOT FOUND'}")

    counters = {
        "status": Counter(),
        "home_county": Counter(),
        "work_county": Counter(),
        "county_od": Counter(),
        "local_vs_commute": Counter(),
        "teaor": Counter(),
        "fallback": Counter(),
        "home_settlement": Counter(),
        "settlement_od": Counter(),
    }

    n_rows = 0
    rows_with_destination_county = 0
    rows_with_both_counties = 0
    rows_with_both_settlements = 0

    used_columns = list(dict.fromkeys(
        c for c in detected.values() if c is not None
    ))

    # Read only the columns needed for the audit.
    reader = pd.read_csv(
        path,
        usecols=used_columns if used_columns else None,
        dtype=str,
        chunksize=CHUNK_SIZE,
        encoding="utf-8-sig",
        encoding_errors="replace",
        keep_default_na=False,
        low_memory=False,
    )

    for chunk_index, chunk in enumerate(reader, 1):
        n_rows += len(chunk)

        def series(role):
            col = detected[role]
            if col is None:
                return pd.Series(
                    [""] * len(chunk), index=chunk.index
                )
            return chunk[col].fillna("").astype(str).str.strip()

        status = series("status")
        hc = series("home_county")
        wc = series("work_county")
        hs = series("home_settlement")
        ws = series("work_settlement")
        teaor = series("teaor")
        fallback = series("fallback")

        for role, values in [
            ("status", status),
            ("home_county", hc),
            ("work_county", wc),
            ("teaor", teaor),
            ("fallback", fallback),
            ("home_settlement", hs),
        ]:
            cleaned = values.map(valid)
            counters[role].update(
                cleaned[cleaned != ""].value_counts().to_dict()
            )

        # County-level origin-destination matrix.
        has_wc = wc.map(valid) != ""
        has_hc = hc.map(valid) != ""
        both_counties = has_hc & has_wc

        rows_with_destination_county += int(has_wc.sum())
        rows_with_both_counties += int(both_counties.sum())

        if both_counties.any():
            pairs = pd.DataFrame({
                "home": hc[both_counties],
                "work": wc[both_counties],
            })

            od_counts = pairs.value_counts()
            counters["county_od"].update({
                tuple(idx): int(v)
                for idx, v in od_counts.items()
            })

            same = (
                pairs["home"].str.casefold()
                == pairs["work"].str.casefold()
            )
            counters["local_vs_commute"].update({
                "same_county": int(same.sum()),
                "different_county": int((~same).sum()),
            })

        # Settlement-level OD only if BOTH explicit columns exist.
        if (
            detected["home_settlement"] is not None
            and detected["work_settlement"] is not None
        ):
            both_settlements = (
                (hs.map(valid) != "") &
                (ws.map(valid) != "")
            )

            rows_with_both_settlements += int(
                both_settlements.sum()
            )

            if both_settlements.any():
                s_pairs = pd.DataFrame({
                    "home": hs[both_settlements],
                    "work": ws[both_settlements],
                })
                s_counts = s_pairs.value_counts()
                counters["settlement_od"].update({
                    tuple(idx): int(v)
                    for idx, v in s_counts.items()
                })

        if chunk_index % 10 == 0:
            print(f"  Processed {n_rows:,} rows...")

    prefix = name

    save_counter(
        f"{prefix}_status.csv",
        counters["status"],
        ["status", "count"]
    )
    save_counter(
        f"{prefix}_home_county.csv",
        counters["home_county"],
        ["county", "count"]
    )
    save_counter(
        f"{prefix}_work_county.csv",
        counters["work_county"],
        ["county", "count"]
    )
    save_counter(
        f"{prefix}_county_od.csv",
        counters["county_od"],
        ["home_county", "work_county", "count"]
    )
    save_counter(
        f"{prefix}_county_commuting.csv",
        counters["local_vs_commute"],
        ["category", "count"]
    )
    save_counter(
        f"{prefix}_teaor.csv",
        counters["teaor"],
        ["teaor", "count"]
    )
    save_counter(
        f"{prefix}_fallback.csv",
        counters["fallback"],
        ["fallback", "count"]
    )
    save_counter(
        f"{prefix}_home_settlements.csv",
        counters["home_settlement"],
        ["settlement", "count"]
    )
    save_counter(
        f"{prefix}_settlement_od.csv",
        counters["settlement_od"],
        ["home_settlement", "work_settlement", "count"],
        limit=10000
    )

    result = {
        "name": name,
        "file": str(path.relative_to(ROOT)),
        "total_rows": n_rows,
        "columns": columns,
        "detected_columns": detected,
        "rows_with_destination_county":
            rows_with_destination_county,
        "rows_with_both_counties":
            rows_with_both_counties,
        "rows_with_both_settlements":
            rows_with_both_settlements,
        "county_commuting": dict(
            counters["local_vs_commute"]
        ),
        "distinct_county_od": len(
            counters["county_od"]
        ),
        "distinct_settlement_od": len(
            counters["settlement_od"]
        ),
        "warnings": [],
    }

    if not detected["home_county"]:
        result["warnings"].append(
            "Residence county not detected."
        )
    if not detected["work_county"]:
        result["warnings"].append(
            "Work county not detected."
        )
    if not detected["home_settlement"]:
        result["warnings"].append(
            "Residence settlement not detected."
        )

    print("Rows:", f"{n_rows:,}")
    print("County commuting:",
          dict(counters["local_vs_commute"]))
    print("Warnings:", result["warnings"])

    return result


def compare_county_od():
    a = OUT / "old_original_county_od.csv"
    b = OUT / "old_v33_county_od.csv"

    if not a.exists() or not b.exists():
        return

    old = pd.read_csv(a)
    v33 = pd.read_csv(b)

    keys = ["home_county", "work_county"]

    # Only compare matched geographic pairs.
    combined = old.merge(
        v33, on=keys, how="outer",
        suffixes=("_old", "_v33")
    ).fillna(0)

    total_old = combined["count_old"].sum()
    total_v33 = combined["count_v33"].sum()

    combined["share_old"] = (
        combined["count_old"] / total_old
        if total_old else 0
    )
    combined["share_v33"] = (
        combined["count_v33"] / total_v33
        if total_v33 else 0
    )

    combined["difference_count"] = (
        combined["count_v33"] - combined["count_old"]
    )
    combined["difference_share_pp"] = (
        combined["share_v33"] - combined["share_old"]
    ) * 100

    combined = combined.sort_values(
        "difference_share_pp",
        key=lambda x: x.abs(),
        ascending=False
    )

    combined.to_csv(
        OUT / "comparison_old_vs_v33_county_od.csv",
        index=False, encoding="utf-8-sig"
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    results = {}

    for name, path in FILES.items():
        try:
            results[name] = process_file(name, path)
        except Exception as exc:
            print(f"ERROR processing {name}: {exc}")
            results[name] = {
                "name": name,
                "error": repr(exc)
            }

    compare_county_od()

    with (OUT / "00_workplace_audit_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(
            results, f,
            ensure_ascii=False, indent=2
        )

    print("\n" + "=" * 68)
    print("WORKPLACE AUDIT COMPLETE")
    print("Reports:", OUT)
    print("No source files were modified.")
    print("=" * 68)


if __name__ == "__main__":
    main()
