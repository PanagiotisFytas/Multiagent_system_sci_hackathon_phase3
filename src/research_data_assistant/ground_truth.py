from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .schemas import (
    Phase1EvaluationConfig,
    Phase1GroundTruthBuildConfig,
    Phase1GroundTruthInitConfig,
)

REQUIRED_METADATA_COLUMNS = [
    "file_id",
    "file_path",
    "sample_id",
    "material",
    "thickness_nm",
    "exposure_time_s",
    "measurement_type",
    "x_column",
    "y_column",
    "parse_status",
    "metadata_confidence",
    "notes",
]

VALID_PARSE_STATUS = {"ok", "warning", "failed"}
VALID_METADATA_CONFIDENCE = {"high", "medium", "low"}


def _stable_file_id(relative_path: str) -> str:
    digest = hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:12]
    return f"xy_{digest}"


def _normalize_blank(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _normalize_nullable_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    return float(text)


def _find_xy_files(source_dir: Path) -> list[Path]:
    return sorted(path for path in source_dir.rglob("*.xy") if path.is_file())


def _parse_numeric_pair(line: str) -> tuple[float, float] | None:
    normalized = line.strip().replace(",", " ").replace(";", " ")
    if not normalized:
        return None
    parts = [part for part in normalized.split() if part]
    if len(parts) < 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def parse_xy_file(file_path: str | Path) -> pd.DataFrame:
    path = Path(file_path)
    rows: list[dict[str, float]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            parsed = _parse_numeric_pair(raw_line)
            if parsed is None:
                continue
            x_value, y_value = parsed
            rows.append({"x": x_value, "y": y_value})
    if not rows:
        raise ValueError(f"No numeric x/y rows found in {path}")
    return pd.DataFrame(rows)


def initialize_phase1_ground_truth_template(
    config: Phase1GroundTruthInitConfig,
) -> pd.DataFrame:
    source_dir = config.resolved_source_dir()
    output_dir = config.resolved_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for file_path in _find_xy_files(source_dir):
        relative_path = file_path.relative_to(source_dir).as_posix()
        rows.append(
            {
                "file_id": _stable_file_id(relative_path),
                "file_path": relative_path,
                "sample_id": file_path.stem,
                "material": "missing",
                "thickness_nm": "",
                "exposure_time_s": "",
                "measurement_type": "unknown",
                "x_column": "x",
                "y_column": "y",
                "parse_status": "warning",
                "metadata_confidence": "low",
                "notes": "",
            }
        )

    template_df = pd.DataFrame(rows, columns=REQUIRED_METADATA_COLUMNS)
    template_path = output_dir / config.template_name
    template_df.to_csv(template_path, index=False)
    return template_df


def _validate_annotations_df(annotations_df: pd.DataFrame) -> pd.DataFrame:
    missing_columns = [
        column for column in REQUIRED_METADATA_COLUMNS if column not in annotations_df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Annotations CSV is missing required columns: {', '.join(missing_columns)}"
        )

    output_df = annotations_df[REQUIRED_METADATA_COLUMNS].copy()
    for text_column in [
        "file_id",
        "file_path",
        "sample_id",
        "material",
        "measurement_type",
        "x_column",
        "y_column",
        "parse_status",
        "metadata_confidence",
        "notes",
    ]:
        output_df[text_column] = output_df[text_column].map(_normalize_blank)

    for numeric_column in ["thickness_nm", "exposure_time_s"]:
        output_df[numeric_column] = output_df[numeric_column].map(_normalize_nullable_float)

    invalid_parse_status = sorted(
        set(output_df["parse_status"]) - VALID_PARSE_STATUS - {""}
    )
    if invalid_parse_status:
        raise ValueError(
            f"Invalid parse_status values: {', '.join(invalid_parse_status)}"
        )

    invalid_confidence = sorted(
        set(output_df["metadata_confidence"]) - VALID_METADATA_CONFIDENCE - {""}
    )
    if invalid_confidence:
        raise ValueError(
            f"Invalid metadata_confidence values: {', '.join(invalid_confidence)}"
        )

    duplicate_file_ids = output_df["file_id"][output_df["file_id"].duplicated()].tolist()
    if duplicate_file_ids:
        raise ValueError(f"Duplicate file_id values found: {duplicate_file_ids}")

    return output_df


def build_phase1_ground_truth_dataset(
    config: Phase1GroundTruthBuildConfig,
) -> pd.DataFrame:
    source_dir = config.resolved_source_dir()
    output_dir = config.resolved_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    parsed_traces_dir = output_dir / "parsed_traces"
    parsed_traces_dir.mkdir(parents=True, exist_ok=True)

    annotations_df = pd.read_csv(config.annotations_csv)
    metadata_df = _validate_annotations_df(annotations_df)
    metadata_records = metadata_df.to_dict(orient="records")

    failed_files: list[str] = []
    parsed_rows = 0
    parse_report_rows: list[dict[str, Any]] = []

    for row in metadata_records:
        source_file = source_dir / row["file_path"]
        if not source_file.exists():
            failed_files.append(f"{row['file_id']}: missing source file {row['file_path']}")
            row["parse_status"] = "failed"
            parse_report_rows.append(
                {"file_id": row["file_id"], "status": "failed", "reason": "missing source file"}
            )
            continue

        if row["parse_status"] == "failed":
            parse_report_rows.append(
                {"file_id": row["file_id"], "status": "failed", "reason": "marked failed in annotations"}
            )
            continue

        try:
            trace_df = parse_xy_file(source_file)
            trace_df.to_csv(parsed_traces_dir / f"{row['file_id']}.csv", index=False)
            parsed_rows += len(trace_df)
            parse_report_rows.append(
                {
                    "file_id": row["file_id"],
                    "status": row["parse_status"] or "ok",
                    "reason": "",
                    "point_count": len(trace_df),
                }
            )
        except Exception as exc:
            row["parse_status"] = "failed"
            failed_files.append(f"{row['file_id']}: {exc}")
            parse_report_rows.append(
                {"file_id": row["file_id"], "status": "failed", "reason": str(exc)}
            )

    final_metadata_df = pd.DataFrame(metadata_records, columns=REQUIRED_METADATA_COLUMNS)
    final_metadata_df.to_csv(output_dir / "metadata_table.csv", index=False)
    pd.DataFrame(parse_report_rows).to_csv(output_dir / "parse_report.csv", index=False)

    phase1_report_lines = [
        f"# {config.dataset_name} Phase 1 Ground Truth Report",
        "",
        f"- Source directory: `{source_dir}`",
        f"- Total annotated files: {len(final_metadata_df)}",
        f"- Parsed numeric rows written: {parsed_rows}",
        f"- Files marked failed: {int((final_metadata_df['parse_status'] == 'failed').sum())}",
        f"- Files marked warning: {int((final_metadata_df['parse_status'] == 'warning').sum())}",
        "",
        "## Filename Rules",
        "",
        config.filename_rules.strip() or "Manual filename rules were not documented yet.",
        "",
        "## Failed Files",
        "",
    ]
    if failed_files:
        phase1_report_lines.extend(f"- {item}" for item in failed_files)
    else:
        phase1_report_lines.append("- None")

    (output_dir / "phase1_report.md").write_text(
        "\n".join(phase1_report_lines) + "\n",
        encoding="utf-8",
    )
    (output_dir / "build_summary.json").write_text(
        json.dumps(
            {
                "dataset_name": config.dataset_name,
                "file_count": len(final_metadata_df),
                "parsed_rows": parsed_rows,
                "failed_count": int((final_metadata_df["parse_status"] == "failed").sum()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return final_metadata_df


def _compare_values(expected: object, actual: object) -> bool:
    if expected is None or (isinstance(expected, float) and pd.isna(expected)):
        return actual is None or (isinstance(actual, float) and pd.isna(actual)) or str(actual).strip() == ""
    if actual is None or (isinstance(actual, float) and pd.isna(actual)):
        return str(expected).strip() == ""
    if isinstance(expected, float) or isinstance(actual, float):
        try:
            return abs(float(expected) - float(actual)) < 1e-9
        except (TypeError, ValueError):
            return str(expected).strip() == str(actual).strip()
    return str(expected).strip() == str(actual).strip()


def evaluate_phase1_predictions(config: Phase1EvaluationConfig) -> dict[str, Any]:
    gold_metadata = pd.read_csv(config.gold_metadata_csv)
    predicted_metadata = pd.read_csv(config.predicted_metadata_csv)

    gold_lookup = gold_metadata.set_index("file_id").to_dict(orient="index")
    predicted_lookup = predicted_metadata.set_index("file_id").to_dict(orient="index")

    missing_file_ids = sorted(set(gold_lookup) - set(predicted_lookup))
    extra_file_ids = sorted(set(predicted_lookup) - set(gold_lookup))

    compared_fields = REQUIRED_METADATA_COLUMNS[1:]
    field_match_counts = {field: 0 for field in compared_fields}
    mismatches: list[dict[str, Any]] = []

    for file_id in sorted(set(gold_lookup) & set(predicted_lookup)):
        expected_row = gold_lookup[file_id]
        actual_row = predicted_lookup[file_id]
        for field in compared_fields:
            expected_value = expected_row.get(field)
            actual_value = actual_row.get(field)
            if _compare_values(expected_value, actual_value):
                field_match_counts[field] += 1
            else:
                mismatches.append(
                    {
                        "file_id": file_id,
                        "field": field,
                        "expected": expected_value,
                        "actual": actual_value,
                    }
                )

    shared_count = max(len(set(gold_lookup) & set(predicted_lookup)), 1)
    field_accuracy = {
        field: field_match_counts[field] / shared_count for field in compared_fields
    }

    summary = {
        "gold_file_count": len(gold_lookup),
        "predicted_file_count": len(predicted_lookup),
        "shared_file_count": len(set(gold_lookup) & set(predicted_lookup)),
        "missing_file_ids": missing_file_ids,
        "extra_file_ids": extra_file_ids,
        "field_accuracy": field_accuracy,
        "mismatch_count": len(mismatches),
    }

    output_dir = config.resolved_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "phase1_evaluation.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Phase 1 Evaluation Report",
        "",
        f"- Gold rows: {summary['gold_file_count']}",
        f"- Predicted rows: {summary['predicted_file_count']}",
        f"- Shared rows: {summary['shared_file_count']}",
        f"- Missing file IDs: {len(missing_file_ids)}",
        f"- Extra file IDs: {len(extra_file_ids)}",
        f"- Field mismatches: {len(mismatches)}",
        "",
        "## Field Accuracy",
        "",
    ]
    for field, score in field_accuracy.items():
        lines.append(f"- {field}: {score:.3f}")
    lines.extend(["", "## Missing File IDs", ""])
    lines.extend([f"- {value}" for value in missing_file_ids] or ["- None"])
    lines.extend(["", "## Extra File IDs", ""])
    lines.extend([f"- {value}" for value in extra_file_ids] or ["- None"])
    lines.extend(["", "## Example Mismatches", ""])
    for item in mismatches[:25]:
        lines.append(
            f"- {item['file_id']} `{item['field']}` expected `{item['expected']}` got `{item['actual']}`"
        )
    if not mismatches:
        lines.append("- None")
    (output_dir / "phase1_evaluation.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    return summary
