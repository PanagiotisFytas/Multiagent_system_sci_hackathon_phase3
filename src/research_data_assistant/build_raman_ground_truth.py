from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


EXPECTED_COLUMNS = [
    "file_id",
    "source_file_path",
    "trace_file_path",
    "sample_id",
    "material",
    "thickness_nm",
    "exposure_time_s",
    "laser_exposure_pct",
    "run_id",
    "measurement_type",
    "x_column",
    "y_column",
    "parse_status",
    "notes",
]


def parse_trace_file(file_path: Path) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.replace(",", " ").split()
            if len(parts) < 2:
                continue
            try:
                x_value = float(parts[0])
                y_value = float(parts[1])
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric row at line {line_number} in {file_path.name}"
                ) from exc
            rows.append({"x": x_value, "y": y_value})

    if not rows:
        raise ValueError(f"No numeric x/y data found in {file_path.name}")
    return pd.DataFrame(rows)


def _stable_file_id(relative_path: str) -> str:
    digest = hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:10]
    stem = Path(relative_path).stem.replace(".", "_")
    return f"{stem}_{digest}"


def parse_filename(file_path: Path, raw_root: Path) -> dict[str, object]:
    relative_path = file_path.relative_to(raw_root).as_posix()
    stem_parts = file_path.stem.split("_")

    if len(stem_parts) not in {6, 7}:
        return {
            "file_id": _stable_file_id(relative_path),
            "source_file_path": relative_path,
            "trace_file_path": "",
            "sample_id": file_path.stem,
            "material": "missing",
            "thickness_nm": None,
            "exposure_time_s": None,
            "laser_exposure_pct": None,
            "run_id": None,
            "measurement_type": "raman",
            "x_column": "raman_shift",
            "y_column": "intensity",
            "parse_status": "warning",
            "notes": "Filename did not match expected pattern.",
        }

    material, substrate_id, flake_id, thickness_token, date_token, laser_token, *rest = stem_parts

    thickness_nm = None
    if thickness_token.endswith("nm"):
        thickness_nm = float(thickness_token[:-2])

    laser_exposure_pct = None
    try:
        laser_exposure_pct = float(laser_token.replace("p", "."))
    except ValueError:
        laser_exposure_pct = None

    run_id = 0
    if rest:
        run_id = int(rest[0])

    sample_id = f"{substrate_id}_{flake_id}"

    return {
        "file_id": _stable_file_id(relative_path),
        "source_file_path": relative_path,
        "trace_file_path": "",
        "sample_id": sample_id,
        "material": material,
        "thickness_nm": thickness_nm,
        "exposure_time_s": None,
        "laser_exposure_pct": laser_exposure_pct,
        "run_id": run_id,
        "measurement_type": "raman",
        "x_column": "raman_shift",
        "y_column": "intensity",
        "parse_status": "ok",
        "notes": "",
    }


def build_ground_truth(raw_root: str | Path, output_dir: str | Path) -> pd.DataFrame:
    raw_root = Path(raw_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    parsed_traces_dir = output_dir / "parsed_traces_txt"
    output_dir.mkdir(parents=True, exist_ok=True)
    parsed_traces_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows: list[dict[str, object]] = []
    failures: list[str] = []

    for batch_dir in sorted(path for path in raw_root.glob("batch_*") if path.is_dir()):
        for file_path in sorted(batch_dir.glob("*.txt")):
            metadata_row = parse_filename(file_path, raw_root)
            try:
                trace_df = parse_trace_file(file_path)
                trace_output_path = parsed_traces_dir / f"{metadata_row['file_id']}.txt"
                trace_df.to_csv(trace_output_path, sep="\t", index=False)
                metadata_row["trace_file_path"] = trace_output_path.relative_to(output_dir).as_posix()
            except Exception as exc:
                metadata_row["parse_status"] = "failed"
                metadata_row["notes"] = (
                    f"{metadata_row['notes']}; parse_error={exc}"
                    if metadata_row["notes"]
                    else f"parse_error={exc}"
                )
                failures.append(f"{metadata_row['source_file_path']}: {exc}")
            metadata_rows.append(metadata_row)

    metadata_df = pd.DataFrame(metadata_rows, columns=EXPECTED_COLUMNS)
    metadata_df.to_csv(output_dir / "metadata_table.csv", index=False)
    metadata_df.to_pickle(output_dir / "metadata_table.pkl")

    report_lines = [
        "# Phase 1 Ground Truth Report",
        "",
        f"- Raw root: `{raw_root}`",
        f"- Files discovered: {len(metadata_df)}",
        f"- Parsed successfully: {int((metadata_df['parse_status'] == 'ok').sum())}",
        f"- Failed parses: {int((metadata_df['parse_status'] == 'failed').sum())}",
        f"- Cleaned trace directory: `{parsed_traces_dir}`",
        "",
        "## Filename Rule",
        "",
        "`<material>_<substrate_id>_<flake_id>_<thickness>_<date>_<laser_intensity>_<run_id>.txt`",
        "",
        "Notes:",
        "- `run_id` is optional in the current parser.",
        "- `material` is stored separately from `sample_id`.",
        "- `sample_id` is built as `<substrate_id>_<flake_id>`.",
        "- `thickness_nm` is parsed from tokens like `20nm` and stored as a numeric value in nm.",
        "- `exposure_time_s` is left blank because it is not present in the filename.",
        "- `laser_exposure_pct` is parsed from tokens like `0p1` and stored as `0.1`.",
        "- missing run suffix is treated as `run_id = 0`.",
        "- `date` is not currently written as a separate output field.",
        "",
        "## Failed Files",
        "",
    ]
    report_lines.extend([f"- {item}" for item in failures] or ["- None"])
    (output_dir / "phase1_report.md").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    summary = {
        "raw_root": str(raw_root),
        "file_count": len(metadata_df),
        "ok_count": int((metadata_df["parse_status"] == "ok").sum()),
        "failed_count": int((metadata_df["parse_status"] == "failed").sum()),
    }
    (output_dir / "build_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    return metadata_df


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    metadata_df = build_ground_truth(args.raw_root, args.output_dir)
    print(metadata_df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
