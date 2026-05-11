# Research Data Assistant Demo

Python scaffold for the hackathon workflow. The immediate focus here is your Stage 1 responsibility: building a gold dataset for messy scientific `.xy` files that matches the shared contract exactly.

## What is included

- Stage 1 ground-truth template generation for `.xy` files.
- Stage 1 gold dataset builder that writes `metadata_table.csv`, `parsed_traces/`, and `phase1_report.md`.
- Stage 1 evaluator for comparing a teammate's `metadata_table.csv` against your gold version.
- A separate LangGraph Agent 1 scaffold for later integration.

## Install

```bash
cd research_data_assistant_demo
python3 -m pip install -e .
```

## Stage 1 Shared Contract

Gold output folder should contain:

- `metadata_table.csv`
- `parsed_traces/{file_id}.csv`
- `phase1_report.md`

`metadata_table.csv` columns:

- `file_id`
- `file_path`
- `sample_id`
- `material`
- `thickness_nm`
- `exposure_time_s`
- `measurement_type`
- `x_column`
- `y_column`
- `parse_status`
- `metadata_confidence`
- `notes`

Each parsed trace CSV must contain:

- `x`
- `y`

## Workflow

### 1. Seed a manual annotation template

```bash
research-assistant init-phase1-ground-truth \
  --source-dir /path/to/raw_xy_files \
  --output-dir /path/to/out/ground_truth_seed
```

This scans for `.xy` files and creates `ground_truth_annotations_template.csv`.

### 2. Fill the template manually

You should review and edit the generated CSV. The tool pre-fills only safe defaults:

- `file_id`: stable hash-based ID
- `file_path`: relative path from the source directory
- `sample_id`: file stem
- `material`: `missing`
- `measurement_type`: `unknown`
- `x_column`, `y_column`: `x`, `y`
- `parse_status`: `warning`
- `metadata_confidence`: `low`

Use:

- `missing` for unknown material
- blank for unknown numeric fields
- `warning` or `failed` instead of guessing

### 3. Build the gold dataset

```bash
research-assistant build-phase1-ground-truth \
  --source-dir /path/to/raw_xy_files \
  --annotations-csv /path/to/out/ground_truth_seed/ground_truth_annotations_template.csv \
  --dataset-name lab_demo \
  --filename-rules "Thickness comes from tokens like 200nm; exposure comes from tokens like 30s; unclear names stay as warning." \
  --output-dir /path/to/out/phase1_gold
```

This writes:

- `metadata_table.csv`
- `parsed_traces/*.csv`
- `parse_report.csv`
- `phase1_report.md`
- `build_summary.json`

### 4. Evaluate a teammate's Phase 1 output

```bash
research-assistant evaluate-phase1 \
  --gold-metadata-csv /path/to/out/phase1_gold/metadata_table.csv \
  --predicted-metadata-csv /path/to/teammate_output/metadata_table.csv \
  --output-dir /path/to/out/phase1_eval
```

This writes:

- `phase1_evaluation.json`
- `phase1_evaluation.md`

## Agent 1 integration

The Agent 1 scaffold is still available separately. Another teammate should integrate against the `Agent1Output` contract instead of your internal implementation.

## Phase 3 Literature Check

This is a separate module for your new Phase 3 track: compare plot context with related papers and surface possible agreements, inconsistencies, and follow-up questions.

Inputs:

- one graph image such as `.png`
- one text or markdown file that describes the data and the plot
- one or more paper files as `.txt`, `.md`, or `.pdf`

Notes:

- direct PDF reading and automatic PDF figure extraction require `pypdf`
- without `pypdf`, use text extracts of the papers and optionally provide figure images manually

Run it with:

```bash
research-assistant run-phase3-literature-check \
  --output-dir /path/to/out/phase3_literature \
  --plot-image-path /path/to/graph.png \
  --data-description-path /path/to/plot_summary.md \
  --paper-paths /path/to/paper1.txt /path/to/paper2.txt
```

Outputs:

- `phase3_literature_report.md`
- `phase3_literature_report.json`

For an interactive back-and-forth chat:

```bash
research-assistant chat-phase3-literature \
  --plot-image-path /path/to/graph.png \
  --data-description-path /path/to/plot_summary.md \
  --paper-paths /path/to/paper1.pdf /path/to/paper2.pdf
```

That flow:

- creates an initial literature-grounded comment
- lets the user ask follow-up questions
- answers using retrieved plot claims and paper snippets
- shows lightweight citations inline
- when `OPENAI_API_KEY` is set, it can also send the plot image plus automatically extracted paper figures to an OpenAI multimodal model

If you want manual override, you can still add:

```bash
--paper-figure-paths /path/to/paper1_fig1.png /path/to/paper2_fig2.png
```

## Graphical Chat UI

There is also a Streamlit UI for Phase 3.

Run it with:

```bash
cd research_data_assistant_demo
PYTHONPATH=src streamlit run src/research_data_assistant/phase3_streamlit_app.py
```

In the UI you can:

- upload the graph image
- type an initial task prompt
- type an initial data description
- upload the paper PDFs
- use `OPENAI_API_KEY` from the environment if you want multimodal OpenAI calls
- start the initial agent comment
- continue with a back-and-forth chat
