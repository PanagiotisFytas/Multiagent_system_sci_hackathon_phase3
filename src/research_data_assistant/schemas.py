from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Phase1GroundTruthInitConfig:
    source_dir: str
    output_dir: str
    template_name: str = "ground_truth_annotations_template.csv"

    def resolved_source_dir(self) -> Path:
        return Path(self.source_dir).expanduser().resolve()

    def resolved_output_dir(self) -> Path:
        return Path(self.output_dir).expanduser().resolve()


@dataclass
class Phase1GroundTruthBuildConfig:
    source_dir: str
    annotations_csv: str
    output_dir: str
    dataset_name: str = "scientific_xy_dataset"
    filename_rules: str = ""

    def resolved_source_dir(self) -> Path:
        return Path(self.source_dir).expanduser().resolve()

    def resolved_output_dir(self) -> Path:
        return Path(self.output_dir).expanduser().resolve()


@dataclass
class Phase1EvaluationConfig:
    gold_metadata_csv: str
    predicted_metadata_csv: str
    output_dir: str

    def resolved_output_dir(self) -> Path:
        return Path(self.output_dir).expanduser().resolve()


@dataclass
class Agent1Input:
    dataset_name: str
    file_paths: list[str]
    researcher_goal: str = (
        "Infer a structured pandas metadata dataframe from heterogeneous research files."
    )
    researcher_notes: str = ""
    schema_hints: list[str] = field(default_factory=list)
    output_dir: str = ""

    def resolved_output_dir(self) -> Path | None:
        if not self.output_dir:
            return None
        return Path(self.output_dir).expanduser().resolve()


@dataclass
class Agent1Output:
    dataset_name: str
    metadata_columns: list[str]
    metadata_records: list[dict[str, Any]]
    dataframe_csv_path: str
    summary: str
    clarification_questions: list[str]
    dataset_profile: dict[str, Any]
    runtime_mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Phase3LiteratureCheckInput:
    plot_image_path: str
    data_description_path: str
    paper_paths: list[str]
    paper_figure_paths: list[str] = field(default_factory=list)
    question: str = (
        "Compare the plot with the related research and surface agreements, inconsistencies, and follow-up questions."
    )
    output_dir: str = ""
    model: str = "gpt-4.1-mini"

    def resolved_output_dir(self) -> Path | None:
        if not self.output_dir:
            return None
        return Path(self.output_dir).expanduser().resolve()


@dataclass
class Phase3LiteratureCheckOutput:
    question: str
    plot_image_path: str
    paper_figure_paths: list[str]
    plot_claims: list[str]
    paper_summaries: list[dict[str, Any]]
    agreements: list[dict[str, Any]]
    inconsistencies: list[dict[str, Any]]
    follow_up_questions: list[str]
    report_markdown_path: str
    report_json_path: str
    runtime_mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Phase3ChatTurn:
    role: str
    message: str
    citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Phase3ChatSession:
    question: str
    initial_comment: str
    plot_image_path: str
    paper_figure_paths: list[str]
    model: str
    multimodal_status: str
    multimodal_detail: str
    plot_claims: list[str]
    paper_summaries: list[dict[str, Any]]
    agreements: list[dict[str, Any]]
    inconsistencies: list[dict[str, Any]]
    follow_up_questions: list[str]
    history: list[Phase3ChatTurn]
    runtime_mode: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["history"] = [turn.to_dict() for turn in self.history]
        return payload
