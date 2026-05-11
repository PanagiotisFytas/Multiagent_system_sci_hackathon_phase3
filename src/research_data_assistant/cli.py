from __future__ import annotations

import argparse
import json

from .agent1 import invoke_agent1
from .ground_truth import (
    build_phase1_ground_truth_dataset,
    evaluate_phase1_predictions,
    initialize_phase1_ground_truth_template,
)
from .phase3_literature_agent import run_phase3_literature_check
from .phase3_literature_agent import create_phase3_chat_session, respond_in_phase3_chat
from .schemas import (
    Agent1Input,
    Phase1EvaluationConfig,
    Phase1GroundTruthBuildConfig,
    Phase1GroundTruthInitConfig,
    Phase3LiteratureCheckInput,
)


def _init_phase1_ground_truth_command(args: argparse.Namespace) -> int:
    config = Phase1GroundTruthInitConfig(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        template_name=args.template_name,
    )
    df = initialize_phase1_ground_truth_template(config)
    print(f"Wrote template with {len(df)} files to {args.output_dir}")
    return 0


def _build_phase1_ground_truth_command(args: argparse.Namespace) -> int:
    config = Phase1GroundTruthBuildConfig(
        source_dir=args.source_dir,
        annotations_csv=args.annotations_csv,
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        filename_rules=args.filename_rules,
    )
    df = build_phase1_ground_truth_dataset(config)
    print(f"Wrote Stage 1 ground truth for {len(df)} files to {args.output_dir}")
    return 0


def _evaluate_phase1_command(args: argparse.Namespace) -> int:
    config = Phase1EvaluationConfig(
        gold_metadata_csv=args.gold_metadata_csv,
        predicted_metadata_csv=args.predicted_metadata_csv,
        output_dir=args.output_dir,
    )
    summary = evaluate_phase1_predictions(config)
    print(json.dumps(summary, indent=2))
    return 0


def _run_agent1_command(args: argparse.Namespace) -> int:
    agent_input = Agent1Input(
        dataset_name=args.dataset_name,
        file_paths=args.file_paths,
        researcher_goal=args.researcher_goal,
        researcher_notes=args.researcher_notes,
        schema_hints=args.schema_hints,
        output_dir=args.output_dir,
    )
    result = invoke_agent1(agent_input)
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def _run_phase3_literature_check_command(args: argparse.Namespace) -> int:
    phase3_input = Phase3LiteratureCheckInput(
        plot_image_path=args.plot_image_path,
        data_description_path=args.data_description_path,
        paper_paths=args.paper_paths,
        paper_figure_paths=args.paper_figure_paths,
        question=args.question,
        output_dir=args.output_dir,
        model=args.model,
    )
    result = run_phase3_literature_check(phase3_input)
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def _chat_phase3_literature_command(args: argparse.Namespace) -> int:
    phase3_input = Phase3LiteratureCheckInput(
        plot_image_path=args.plot_image_path,
        data_description_path=args.data_description_path,
        paper_paths=args.paper_paths,
        paper_figure_paths=args.paper_figure_paths,
        question=args.question,
        output_dir=args.output_dir,
        model=args.model,
    )
    session = create_phase3_chat_session(phase3_input)
    print("\nAssistant:")
    print(session.initial_comment)
    print("\nAsk follow-up questions. Type `exit` or `quit` to stop.\n")

    while True:
        try:
            user_message = input("You: ").strip()
        except EOFError:
            break
        if not user_message:
            continue
        if user_message.lower() in {"exit", "quit"}:
            break
        assistant_turn = respond_in_phase3_chat(session, user_message)
        print("\nAssistant:")
        print(assistant_turn.message)
        if assistant_turn.citations:
            print("Citations: " + ", ".join(assistant_turn.citations))
        print()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="research-assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_gt_parser = subparsers.add_parser("init-phase1-ground-truth")
    init_gt_parser.add_argument("--source-dir", required=True)
    init_gt_parser.add_argument("--output-dir", required=True)
    init_gt_parser.add_argument(
        "--template-name",
        default="ground_truth_annotations_template.csv",
    )
    init_gt_parser.set_defaults(func=_init_phase1_ground_truth_command)

    build_gt_parser = subparsers.add_parser("build-phase1-ground-truth")
    build_gt_parser.add_argument("--source-dir", required=True)
    build_gt_parser.add_argument("--annotations-csv", required=True)
    build_gt_parser.add_argument("--output-dir", required=True)
    build_gt_parser.add_argument("--dataset-name", default="scientific_xy_dataset")
    build_gt_parser.add_argument("--filename-rules", default="")
    build_gt_parser.set_defaults(func=_build_phase1_ground_truth_command)

    eval_parser = subparsers.add_parser("evaluate-phase1")
    eval_parser.add_argument("--gold-metadata-csv", required=True)
    eval_parser.add_argument("--predicted-metadata-csv", required=True)
    eval_parser.add_argument("--output-dir", required=True)
    eval_parser.set_defaults(func=_evaluate_phase1_command)

    agent_parser = subparsers.add_parser("run-agent1")
    agent_parser.add_argument("--dataset-name", required=True)
    agent_parser.add_argument("--output-dir", default="")
    agent_parser.add_argument(
        "--researcher-goal",
        default="Infer a structured pandas metadata dataframe from heterogeneous research files.",
    )
    agent_parser.add_argument("--researcher-notes", default="")
    agent_parser.add_argument("--schema-hints", nargs="*", default=[])
    agent_parser.add_argument("file_paths", nargs="+")
    agent_parser.set_defaults(func=_run_agent1_command)

    phase3_parser = subparsers.add_parser("run-phase3-literature-check")
    phase3_parser.add_argument("--output-dir", required=True)
    phase3_parser.add_argument(
        "--question",
        default="Compare the plot with the related research and surface agreements, inconsistencies, and follow-up questions.",
    )
    phase3_parser.add_argument("--plot-image-path", required=True)
    phase3_parser.add_argument("--data-description-path", required=True)
    phase3_parser.add_argument("--paper-paths", nargs="+", required=True)
    phase3_parser.add_argument("--paper-figure-paths", nargs="*", default=[])
    phase3_parser.add_argument("--model", default="gpt-4.1-mini")
    phase3_parser.set_defaults(func=_run_phase3_literature_check_command)

    phase3_chat_parser = subparsers.add_parser("chat-phase3-literature")
    phase3_chat_parser.add_argument("--output-dir", default="")
    phase3_chat_parser.add_argument(
        "--question",
        default="Compare the plot with the related research and surface agreements, inconsistencies, and follow-up questions.",
    )
    phase3_chat_parser.add_argument("--plot-image-path", required=True)
    phase3_chat_parser.add_argument("--data-description-path", required=True)
    phase3_chat_parser.add_argument("--paper-paths", nargs="+", required=True)
    phase3_chat_parser.add_argument("--paper-figure-paths", nargs="*", default=[])
    phase3_chat_parser.add_argument("--model", default="gpt-4.1-mini")
    phase3_chat_parser.set_defaults(func=_chat_phase3_literature_command)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)
