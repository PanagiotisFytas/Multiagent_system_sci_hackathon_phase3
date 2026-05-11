"""Research data assistant demo package."""

from .agent1 import Agent1Input, Agent1Output, invoke_agent1
from .ground_truth import (
    build_phase1_ground_truth_dataset,
    evaluate_phase1_predictions,
    initialize_phase1_ground_truth_template,
)
from .phase3_literature_agent import run_phase3_literature_check
from .phase3_literature_agent import create_phase3_chat_session, respond_in_phase3_chat
from .schemas import (
    Phase1EvaluationConfig,
    Phase1GroundTruthBuildConfig,
    Phase1GroundTruthInitConfig,
    Phase3ChatSession,
    Phase3ChatTurn,
    Phase3LiteratureCheckInput,
    Phase3LiteratureCheckOutput,
)

__all__ = [
    "Agent1Input",
    "Agent1Output",
    "Phase1EvaluationConfig",
    "Phase1GroundTruthBuildConfig",
    "Phase1GroundTruthInitConfig",
    "Phase3ChatSession",
    "Phase3ChatTurn",
    "Phase3LiteratureCheckInput",
    "Phase3LiteratureCheckOutput",
    "build_phase1_ground_truth_dataset",
    "create_phase3_chat_session",
    "evaluate_phase1_predictions",
    "initialize_phase1_ground_truth_template",
    "invoke_agent1",
    "respond_in_phase3_chat",
    "run_phase3_literature_check",
]
