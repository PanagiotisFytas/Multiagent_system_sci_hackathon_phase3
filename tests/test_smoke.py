from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from research_data_assistant.agent1 import Agent1Input, invoke_agent1
from research_data_assistant.ground_truth import (
    build_phase1_ground_truth_dataset,
    evaluate_phase1_predictions,
    initialize_phase1_ground_truth_template,
)
from research_data_assistant.phase3_literature_agent import run_phase3_literature_check
from research_data_assistant.phase3_literature_agent import (
    create_phase3_chat_session,
    respond_in_phase3_chat,
)
from research_data_assistant.schemas import (
    Phase1EvaluationConfig,
    Phase1GroundTruthBuildConfig,
    Phase1GroundTruthInitConfig,
    Phase3LiteratureCheckInput,
)


class SmokeTest(unittest.TestCase):
    def test_phase1_ground_truth_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            source_dir = tmp_path / "raw_xy"
            source_dir.mkdir()
            (source_dir / "sample_a.xy").write_text(
                "# comment\n0 1\n1 3\n2 5\n",
                encoding="utf-8",
            )
            (source_dir / "sample_b.xy").write_text(
                "0,2\n1,4\n2,6\n",
                encoding="utf-8",
            )

            template_df = initialize_phase1_ground_truth_template(
                Phase1GroundTruthInitConfig(
                    source_dir=str(source_dir),
                    output_dir=str(tmp_path / "seed"),
                )
            )
            self.assertEqual(len(template_df), 2)

            annotations_csv = tmp_path / "seed" / "annotations.csv"
            template_df["material"] = ["Si", "Au"]
            template_df["measurement_type"] = ["xrd", "raman"]
            template_df["parse_status"] = ["ok", "warning"]
            template_df["metadata_confidence"] = ["high", "medium"]
            template_df.to_csv(annotations_csv, index=False)

            df = build_phase1_ground_truth_dataset(
                Phase1GroundTruthBuildConfig(
                    source_dir=str(source_dir),
                    annotations_csv=str(annotations_csv),
                    output_dir=str(tmp_path / "gold"),
                    dataset_name="demo_xy",
                    filename_rules="Measurement type manually assigned.",
                )
            )
            self.assertEqual(len(df), 2)
            self.assertTrue((tmp_path / "gold" / "metadata_table.csv").exists())
            self.assertTrue((tmp_path / "gold" / "parsed_traces").exists())

            predicted_csv = tmp_path / "predicted_metadata_table.csv"
            df.to_csv(predicted_csv, index=False)
            summary = evaluate_phase1_predictions(
                Phase1EvaluationConfig(
                    gold_metadata_csv=str(tmp_path / "gold" / "metadata_table.csv"),
                    predicted_metadata_csv=str(predicted_csv),
                    output_dir=str(tmp_path / "eval"),
                )
            )
            self.assertEqual(summary["mismatch_count"], 0)

    def test_invoke_agent1(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            sample_csv = tmp_path / "sample_reports.csv"
            pd.DataFrame(
                [{"id": "r1", "text": "Example document text", "study_id": 1}]
            ).to_csv(sample_csv, index=False)

            result = invoke_agent1(
                Agent1Input(
                    dataset_name="demo",
                    file_paths=[str(sample_csv)],
                    output_dir=str(tmp_path / "agent1"),
                )
            )

            self.assertEqual(result.dataset_name, "demo")
            self.assertTrue(result.metadata_records)

    def test_phase3_literature_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            plot_image = tmp_path / "graph.png"
            plot_summary = tmp_path / "plot_summary.md"
            paper_text = tmp_path / "paper1.txt"

            plot_image.write_bytes(b"fakepng")
            plot_summary.write_text(
                "The plot shows higher Raman intensity for thicker samples and a peak shift at higher laser exposure.",
                encoding="utf-8",
            )
            paper_text.write_text(
                "Prior work reports higher Raman intensity in thicker films. However, excessive laser power can reduce signal stability.",
                encoding="utf-8",
            )

            result = run_phase3_literature_check(
                Phase3LiteratureCheckInput(
                    plot_image_path=str(plot_image),
                    data_description_path=str(plot_summary),
                    paper_paths=[str(paper_text)],
                    paper_figure_paths=[],
                    output_dir=str(tmp_path / "phase3"),
                )
            )

            self.assertTrue(result.plot_claims)
            self.assertTrue((tmp_path / "phase3" / "phase3_literature_report.md").exists())

            session = create_phase3_chat_session(
                Phase3LiteratureCheckInput(
                    plot_image_path=str(plot_image),
                    data_description_path=str(plot_summary),
                    paper_paths=[str(paper_text)],
                    paper_figure_paths=[],
                    output_dir=str(tmp_path / "phase3_chat"),
                )
            )
            self.assertTrue(session.initial_comment)
            turn = respond_in_phase3_chat(session, "Does the paper agree about thicker samples?")
            self.assertEqual(turn.role, "assistant")
            self.assertTrue(turn.message)


if __name__ == "__main__":
    unittest.main()
