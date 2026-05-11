from __future__ import annotations

import csv
import json
import mimetypes
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd

from .schemas import Agent1Input, Agent1Output


class Agent1State(TypedDict, total=False):
    agent_input: Agent1Input
    artifacts: list[dict[str, Any]]
    metadata_records: list[dict[str, Any]]
    clarification_questions: list[str]
    summary: str
    dataframe_csv_path: str
    dataset_profile: dict[str, Any]
    runtime_mode: str


def _preview_text(path: Path, max_chars: int = 160) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    preview = " ".join(text.split())
    return preview[:max_chars]


def _sniff_tabular_columns(path: Path) -> list[str]:
    try:
        if path.suffix.lower() == ".csv":
            return list(pd.read_csv(path, nrows=0).columns)
        if path.suffix.lower() in {".tsv", ".tab"}:
            return list(pd.read_csv(path, sep="\t", nrows=0).columns)
    except Exception:
        return []
    return []


def _estimate_record_count(path: Path) -> int | None:
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                return max(sum(1 for _ in handle) - 1, 0)
        if suffix in {".tsv", ".tab"}:
            with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                return max(sum(1 for _ in handle) - 1, 0)
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                return len(payload)
    except Exception:
        return None
    return None


def _infer_role(path: Path, columns: list[str]) -> str:
    lower_name = path.name.lower()
    lower_columns = {column.lower() for column in columns}
    if "groundtruth" in lower_name or "ground_truth" in lower_name:
        return "ground_truth_labels"
    if {"text", "content", "abstract", "document", "section"} & lower_columns:
        return "primary_text_table"
    if "report" in lower_name or "notes" in lower_name or "text" in lower_name:
        return "primary_text_table"
    if {"study_id", "subject_id"} & lower_columns:
        return "study_metadata"
    if "image" in lower_name:
        return "image_or_image_metadata"
    if path.suffix.lower() in {".txt", ".md"}:
        return "unstructured_text"
    return "unknown"


def inspect_files_node(state: Agent1State) -> Agent1State:
    agent_input = state["agent_input"]
    artifacts: list[dict[str, Any]] = []
    for raw_path in agent_input.file_paths:
        path = Path(raw_path).expanduser().resolve()
        mime_type, _ = mimetypes.guess_type(str(path))
        columns = _sniff_tabular_columns(path) if path.exists() else []
        artifacts.append(
            {
                "file_path": str(path),
                "file_name": path.name,
                "exists": path.exists(),
                "extension": path.suffix.lower(),
                "mime_type": mime_type or "application/octet-stream",
                "size_bytes": path.stat().st_size if path.exists() else None,
                "sample_columns": columns,
                "record_count_estimate": _estimate_record_count(path) if path.exists() else None,
                "preview": _preview_text(path) if path.exists() else "",
                "likely_role": _infer_role(path, columns),
            }
        )
    return {"artifacts": artifacts}


def infer_metadata_node(state: Agent1State) -> Agent1State:
    artifacts = state["artifacts"]
    metadata_records: list[dict[str, Any]] = []
    role_counts: dict[str, int] = {}

    for index, artifact in enumerate(artifacts, start=1):
        role = artifact["likely_role"]
        role_counts[role] = role_counts.get(role, 0) + 1
        metadata_records.append(
            {
                "asset_id": f"asset_{index:03d}",
                "dataset_name": state["agent_input"].dataset_name,
                "file_name": artifact["file_name"],
                "file_path": artifact["file_path"],
                "exists": artifact["exists"],
                "file_type": artifact["extension"].lstrip("."),
                "mime_type": artifact["mime_type"],
                "size_bytes": artifact["size_bytes"],
                "record_count_estimate": artifact["record_count_estimate"],
                "sample_columns": ", ".join(artifact["sample_columns"]),
                "likely_role": role,
                "preview": artifact["preview"],
                "research_use": (
                    "Candidate input for structured metadata inference"
                    if role != "ground_truth_labels"
                    else "Evaluation labels or gold-standard annotations"
                ),
            }
        )

    dataset_profile = {
        "dataset_name": state["agent_input"].dataset_name,
        "file_count": len(artifacts),
        "role_counts": role_counts,
        "contains_ground_truth": role_counts.get("ground_truth_labels", 0) > 0,
        "contains_primary_text": role_counts.get("primary_text_table", 0) > 0,
    }
    return {"metadata_records": metadata_records, "dataset_profile": dataset_profile}


def clarify_node(state: Agent1State) -> Agent1State:
    questions: list[str] = []
    profile = state["dataset_profile"]

    if not profile.get("contains_primary_text"):
        questions.append("Which file contains the main researcher-facing text, content, or records?")
    if not profile.get("contains_ground_truth"):
        questions.append("Which file should be treated as the gold-standard label table for evaluation?")
    if not state["agent_input"].schema_hints:
        questions.append("Which columns are mandatory in the final metadata dataframe?")

    summary = (
        f"Inspected {profile['file_count']} files for dataset '{profile['dataset_name']}'. "
        f"Detected roles: {profile['role_counts']}."
    )
    return {"clarification_questions": questions, "summary": summary}


def finalize_node(state: Agent1State) -> Agent1State:
    metadata_df = pd.DataFrame(state["metadata_records"])
    output_dir = state["agent_input"].resolved_output_dir()
    csv_path = ""
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_file = output_dir / "agent1_metadata_dataframe.csv"
        metadata_df.to_csv(csv_file, index=False, quoting=csv.QUOTE_MINIMAL)
        csv_path = str(csv_file)
    return {"dataframe_csv_path": csv_path}


def _run_sequential(agent_input: Agent1Input) -> Agent1Output:
    state: Agent1State = {"agent_input": agent_input, "runtime_mode": "sequential-fallback"}
    state.update(inspect_files_node(state))
    state.update(infer_metadata_node(state))
    state.update(clarify_node(state))
    state.update(finalize_node(state))
    return Agent1Output(
        dataset_name=agent_input.dataset_name,
        metadata_columns=list(pd.DataFrame(state["metadata_records"]).columns),
        metadata_records=state["metadata_records"],
        dataframe_csv_path=state["dataframe_csv_path"],
        summary=state["summary"],
        clarification_questions=state["clarification_questions"],
        dataset_profile=state["dataset_profile"],
        runtime_mode=state["runtime_mode"],
    )


def build_agent1_graph():
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise ImportError(
            "LangGraph is not installed. Install project dependencies with "
            "`python3 -m pip install -e .` from the project root."
        ) from exc

    graph = StateGraph(Agent1State)
    graph.add_node("inspect_files", inspect_files_node)
    graph.add_node("infer_metadata", infer_metadata_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "inspect_files")
    graph.add_edge("inspect_files", "infer_metadata")
    graph.add_edge("infer_metadata", "clarify")
    graph.add_edge("clarify", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def invoke_agent1(agent_input: Agent1Input) -> Agent1Output:
    try:
        graph = build_agent1_graph()
    except ImportError:
        return _run_sequential(agent_input)

    result = graph.invoke({"agent_input": agent_input, "runtime_mode": "langgraph"})
    metadata_df = pd.DataFrame(result["metadata_records"])
    return Agent1Output(
        dataset_name=agent_input.dataset_name,
        metadata_columns=list(metadata_df.columns),
        metadata_records=result["metadata_records"],
        dataframe_csv_path=result.get("dataframe_csv_path", ""),
        summary=result["summary"],
        clarification_questions=result["clarification_questions"],
        dataset_profile=result["dataset_profile"],
        runtime_mode=result.get("runtime_mode", "langgraph"),
    )
