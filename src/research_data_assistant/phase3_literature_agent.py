from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, TypedDict

from .schemas import (
    Phase3ChatSession,
    Phase3ChatTurn,
    Phase3LiteratureCheckInput,
    Phase3LiteratureCheckOutput,
)

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "are", "was", "were",
    "have", "has", "had", "using", "use", "used", "than", "then", "their", "there",
    "about", "between", "within", "over", "under", "into", "onto", "also", "show",
    "shows", "shown", "plot", "paper", "study", "figure", "table", "data", "result",
}
POSITIVE_DIRECTION = {"increase", "increases", "increased", "higher", "greater", "improves", "improved", "enhanced", "stronger"}
NEGATIVE_DIRECTION = {"decrease", "decreases", "decreased", "lower", "reduced", "weaker", "drops", "drop", "decline", "declines"}
RAMAN_KEYWORDS = {
    "raman", "spectra", "spectrum", "phonon", "peak", "peaks", "shift", "cm", "mode",
    "linewidth", "intensity", "vibrational",
}
OXIDATION_KEYWORDS = {
    "oxidation", "oxide", "air", "exposure", "degradation", "degrade", "aging", "ageing",
    "ambient", "surface", "oxidized", "oxidation-related",
}
MAGNETISM_KEYWORDS = {
    "exchange", "bias", "magnetic", "ferromagnet", "ferromagnetic", "spin", "spintronic",
    "hysteresis", "rmcd", "coercivity", "antiferromagnetic", "antiferromagnet",
}


class Phase3State(TypedDict, total=False):
    phase3_input: Phase3LiteratureCheckInput
    plot_image_path: str
    paper_figure_paths: list[str]
    plot_context_text: str
    data_description_text: str
    plot_claims: list[str]
    paper_summaries: list[dict[str, Any]]
    agreements: list[dict[str, Any]]
    inconsistencies: list[dict[str, Any]]
    follow_up_questions: list[str]
    report_markdown_path: str
    report_json_path: str
    runtime_mode: str


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf_file(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF reading requires `pypdf`. Install it with `python3 -m pip install pypdf`."
        ) from exc

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def _read_any_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".csv", ".json"}:
        return _read_text_file(path)
    if suffix == ".pdf":
        return _read_pdf_file(path)
    return _read_text_file(path)


def _extract_paper_figures_from_pdfs(
    paper_paths: list[str],
    output_dir: str | None,
) -> list[str]:
    if output_dir:
        figures_dir = Path(output_dir).expanduser().resolve() / "extracted_paper_figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
    else:
        figures_dir = Path(tempfile.mkdtemp(prefix="phase3_paper_figures_"))

    extracted_paths: list[str] = []
    pypdf_reader = None
    try:
        from pypdf import PdfReader as pypdf_reader  # type: ignore
    except ImportError:
        pypdf_reader = None

    for raw_path in paper_paths:
        paper_path = Path(raw_path).expanduser().resolve()
        if paper_path.suffix.lower() != ".pdf":
            continue
        extracted_for_pdf = 0

        if pypdf_reader is not None:
            try:
                reader = pypdf_reader(str(paper_path))
            except Exception:
                reader = None
            if reader is not None:
                for page_index, page in enumerate(reader.pages, start=1):
                    images = getattr(page, "images", [])
                    for image_index, image in enumerate(images, start=1):
                        image_name = getattr(image, "name", f"page_{page_index}_image_{image_index}.bin")
                        suffix = Path(image_name).suffix or ".png"
                        output_path = figures_dir / (
                            f"{paper_path.stem}_page{page_index}_img{image_index}{suffix}"
                        )
                        try:
                            output_path.write_bytes(image.data)
                        except Exception:
                            continue
                        extracted_paths.append(str(output_path))
                        extracted_for_pdf += 1

        if extracted_for_pdf == 0:
            extracted_paths.extend(_render_pdf_preview_images_with_qlmanage(paper_path, figures_dir))
    return extracted_paths


def _render_pdf_preview_images_with_qlmanage(paper_path: Path, figures_dir: Path) -> list[str]:
    qlmanage = shutil.which("qlmanage")
    if not qlmanage:
        return []

    temp_dir = figures_dir / f"{paper_path.stem}_qlpreview"
    temp_dir.mkdir(parents=True, exist_ok=True)
    command = [
        qlmanage,
        "-t",
        "-s",
        "2000",
        "-o",
        str(temp_dir),
        str(paper_path),
    ]
    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except Exception:
        return []

    preview_paths: list[str] = []
    for candidate in sorted(temp_dir.glob("*.png")):
        final_path = figures_dir / f"{paper_path.stem}_{candidate.name}"
        try:
            if final_path.exists():
                final_path.unlink()
            candidate.replace(final_path)
        except Exception:
            continue
        preview_paths.append(str(final_path))
    return preview_paths


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
    return {token for token in tokens if len(token) > 2 and token not in STOPWORDS}


def _split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    parts = re.split(r"(?<=[.!?])\s+", normalized)
    return [part.strip() for part in parts if part.strip()]


def _extract_plot_context_node(state: Phase3State) -> Phase3State:
    image_path = Path(state["phase3_input"].plot_image_path).expanduser().resolve()
    description_path = Path(state["phase3_input"].data_description_path).expanduser().resolve()
    manual_figure_paths = [
        str(Path(raw_path).expanduser().resolve())
        for raw_path in state["phase3_input"].paper_figure_paths
    ]
    auto_figure_paths = _extract_paper_figures_from_pdfs(
        state["phase3_input"].paper_paths,
        state["phase3_input"].output_dir,
    )
    figure_paths = list(dict.fromkeys(manual_figure_paths + auto_figure_paths))
    data_description_text = _read_any_text(description_path)
    plot_context_text = (
        f"[PLOT_IMAGE: {image_path.name}]\n"
        f"The main graph image is stored at: {image_path}\n\n"
        f"[DATA_DESCRIPTION: {description_path.name}]\n"
        f"{data_description_text}"
    )
    return {
        "plot_context_text": plot_context_text,
        "data_description_text": data_description_text,
        "plot_image_path": str(image_path),
        "paper_figure_paths": figure_paths,
    }


def _extract_plot_claims_node(state: Phase3State) -> Phase3State:
    claims: list[str] = []
    for sentence in _split_sentences(state["data_description_text"]):
        lower = sentence.lower()
        if any(keyword in lower for keyword in [
            "increase", "decrease", "higher", "lower", "peak", "thickness",
            "laser", "material", "run", "shift", "intensity", "trend",
        ]):
            claims.append(sentence)
    if not claims:
        claims = _split_sentences(state["data_description_text"])[:5]
    return {"plot_claims": claims[:12]}


def _chunk_text(text: str) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if paragraphs:
        return paragraphs
    return _split_sentences(text)


def _score_overlap(query_tokens: set[str], text: str) -> int:
    return len(query_tokens & _tokenize(text))


def _keyword_hits(text: str, keywords: set[str]) -> int:
    tokens = _tokenize(text)
    return len(tokens & keywords)


def _infer_task_focus(text: str) -> str:
    lower = text.lower()
    raman_score = sum(keyword in lower for keyword in RAMAN_KEYWORDS)
    oxidation_score = sum(keyword in lower for keyword in OXIDATION_KEYWORDS)
    magnetism_score = sum(keyword in lower for keyword in MAGNETISM_KEYWORDS)
    if raman_score >= magnetism_score and raman_score > 0:
        return "raman"
    if magnetism_score > raman_score and magnetism_score > 0:
        return "magnetism"
    if oxidation_score > 0:
        return "oxidation"
    return "generic"


def _relevance_score(query: str, text: str, task_focus: str) -> int:
    query_tokens = _tokenize(query)
    score = _score_overlap(query_tokens, text)
    raman_hits = _keyword_hits(text, RAMAN_KEYWORDS)
    oxidation_hits = _keyword_hits(text, OXIDATION_KEYWORDS)
    magnetism_hits = _keyword_hits(text, MAGNETISM_KEYWORDS)

    if task_focus == "raman":
        score += 6 * raman_hits
        score += 3 * oxidation_hits
        if raman_hits == 0 and magnetism_hits > 0:
            score -= 6 * magnetism_hits
    elif task_focus == "magnetism":
        score += 4 * magnetism_hits
    elif task_focus == "oxidation":
        score += 4 * oxidation_hits
        score += 2 * raman_hits

    return score


def _best_evidence_for_query(
    query: str,
    plot_claims: list[str],
    paper_summaries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    task_focus = _infer_task_focus(query + " " + " ".join(plot_claims))
    query_tokens = _tokenize(query)
    evidence: list[dict[str, Any]] = []

    for claim in plot_claims:
        score = _relevance_score(query, claim, task_focus)
        if score > 0:
            evidence.append(
                {
                    "kind": "plot_claim",
                    "source": "plot_context",
                    "text": claim,
                    "score": score,
                }
            )

    for paper in paper_summaries:
        for snippet in paper["top_snippets"]:
            score = _relevance_score(query, snippet, task_focus)
            if score > 0:
                evidence.append(
                    {
                        "kind": "paper_snippet",
                        "source": paper["paper_name"],
                        "text": snippet,
                        "score": score,
                    }
                )

    evidence.sort(key=lambda item: item["score"], reverse=True)
    return evidence[:6]


def _extract_paper_summaries_node(state: Phase3State) -> Phase3State:
    query_text = state["phase3_input"].question + " " + state["data_description_text"]
    task_focus = _infer_task_focus(query_text)
    summaries: list[dict[str, Any]] = []

    for raw_path in state["phase3_input"].paper_paths:
        path = Path(raw_path).expanduser().resolve()
        text = _read_any_text(path)
        chunks = _chunk_text(text)
        ranked_chunks = sorted(
            chunks,
            key=lambda chunk: _relevance_score(query_text, chunk, task_focus),
            reverse=True,
        )
        top_chunks = [chunk for chunk in ranked_chunks[:3] if chunk and _relevance_score(query_text, chunk, task_focus) > 0]
        summaries.append(
            {
                "paper_path": str(path),
                "paper_name": path.name,
                "top_snippets": top_chunks,
                "text_available": bool(text.strip()),
                "task_focus": task_focus,
            }
        )
    return {"paper_summaries": summaries}


def _direction_label(text: str) -> str:
    tokens = _tokenize(text)
    if tokens & POSITIVE_DIRECTION:
        return "positive"
    if tokens & NEGATIVE_DIRECTION:
        return "negative"
    return "neutral"


def _compare_with_papers_node(state: Phase3State) -> Phase3State:
    agreements: list[dict[str, Any]] = []
    inconsistencies: list[dict[str, Any]] = []
    follow_up_questions: list[str] = []

    for claim in state["plot_claims"]:
        claim_tokens = _tokenize(claim)
        claim_direction = _direction_label(claim)
        best_matches: list[tuple[int, str, str]] = []

        for paper in state["paper_summaries"]:
            for snippet in paper["top_snippets"]:
                score = _score_overlap(claim_tokens, snippet)
                if score > 0:
                    best_matches.append((score, paper["paper_name"], snippet))

        best_matches.sort(key=lambda item: item[0], reverse=True)
        if not best_matches:
            follow_up_questions.append(
                f"What paper evidence supports or contradicts this plot claim: '{claim}'?"
            )
            continue

        top_score, paper_name, snippet = best_matches[0]
        snippet_direction = _direction_label(snippet)
        evidence = {
            "claim": claim,
            "paper_name": paper_name,
            "snippet": snippet,
            "overlap_score": top_score,
        }

        if claim_direction != "neutral" and snippet_direction != "neutral":
            if claim_direction == snippet_direction:
                agreements.append(evidence)
            else:
                inconsistencies.append(evidence)
                follow_up_questions.append(
                    f"Why does the plot suggest one trend while {paper_name} suggests another for: '{claim}'?"
                )
        else:
            follow_up_questions.append(
                f"Can we verify this plot claim more explicitly against {paper_name}: '{claim}'?"
            )

    return {
        "agreements": agreements,
        "inconsistencies": inconsistencies,
        "follow_up_questions": list(dict.fromkeys(follow_up_questions))[:12],
    }


def _write_report_node(state: Phase3State) -> Phase3State:
    output_dir = state["phase3_input"].resolved_output_dir()
    markdown_path = ""
    json_path = ""
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        markdown_file = output_dir / "phase3_literature_report.md"
        json_file = output_dir / "phase3_literature_report.json"

        lines = [
            "# Phase 3 Literature Check",
            "",
            f"Question: {state['phase3_input'].question}",
            f"Plot image: {state['plot_image_path']}",
            f"Data description: {Path(state['phase3_input'].data_description_path).expanduser().resolve()}",
            f"Paper figure count: {len(state.get('paper_figure_paths', []))}",
            "",
            "## Plot Claims",
            "",
        ]
        lines.extend([f"- {claim}" for claim in state["plot_claims"]] or ["- None"])
        lines.extend(["", "## Possible Agreements", ""])
        for item in state["agreements"]:
            lines.append(
                f"- Claim: {item['claim']}\n  Evidence: {item['paper_name']} -> {item['snippet']}"
            )
        if not state["agreements"]:
            lines.append("- None")
        lines.extend(["", "## Possible Inconsistencies", ""])
        for item in state["inconsistencies"]:
            lines.append(
                f"- Claim: {item['claim']}\n  Evidence: {item['paper_name']} -> {item['snippet']}"
            )
        if not state["inconsistencies"]:
            lines.append("- None")
        lines.extend(["", "## Follow-Up Questions", ""])
        lines.extend([f"- {item}" for item in state["follow_up_questions"]] or ["- None"])
        lines.extend(["", "## Extracted Paper Figures", ""])
        lines.extend(
            [f"- {Path(path).name}" for path in state.get("paper_figure_paths", [])] or ["- None"]
        )

        markdown_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        payload = {
            "question": state["phase3_input"].question,
            "plot_image_path": state["plot_image_path"],
            "paper_figure_paths": state.get("paper_figure_paths", []),
            "data_description_path": str(Path(state["phase3_input"].data_description_path).expanduser().resolve()),
            "plot_claims": state["plot_claims"],
            "paper_summaries": state["paper_summaries"],
            "agreements": state["agreements"],
            "inconsistencies": state["inconsistencies"],
            "follow_up_questions": state["follow_up_questions"],
            "runtime_mode": state["runtime_mode"],
        }
        json_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        markdown_path = str(markdown_file)
        json_path = str(json_file)

    return {"report_markdown_path": markdown_path, "report_json_path": json_path}


def _image_path_to_data_url(image_path: str) -> str:
    path = Path(image_path).expanduser().resolve()
    normalized_path, mime_type = _prepare_supported_image(path)
    encoded = base64.b64encode(normalized_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _prepare_supported_image(path: Path) -> tuple[Path, str]:
    supported_mimes = {"image/jpeg", "image/png", "image/gif", "image/webp"}
    mime_type, _ = mimetypes.guess_type(str(path))
    if mime_type in supported_mimes:
        return path, mime_type

    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Unsupported image format encountered and Pillow is not installed."
        ) from exc

    converted_path = path.with_suffix(".png")
    with Image.open(path) as image:
        converted = image.convert("RGB")
        converted.save(converted_path, format="PNG")
    return converted_path, "image/png"


def _call_openai_multimodal(
    session: Phase3ChatSession,
    user_message: str,
    evidence: list[dict[str, Any]],
) -> tuple[Phase3ChatTurn | None, str, str]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None, "no_api_key", "OPENAI_API_KEY is not set."

    input_blocks: list[dict[str, Any]] = []
    prompt_parts = [
        "You are a scientific discussion agent.",
        "Compare the user's plot against paper text snippets and optional paper figures.",
        "Be concise and grounded.",
        "State agreements, inconsistencies, and uncertainties.",
        "End with 1-2 concrete follow-up questions if uncertainty remains.",
        "",
        f"Task question: {session.question}",
        f"User follow-up: {user_message}",
        "",
        "Plot claims:",
    ]
    prompt_parts.extend([f"- {claim}" for claim in session.plot_claims])
    prompt_parts.extend(["", "Retrieved evidence:"])
    for item in evidence:
        prompt_parts.append(f"- [{item['source']}] {item['text']}")

    input_blocks.append({"type": "input_text", "text": "\n".join(prompt_parts)})
    try:
        input_blocks.append(
            {
                "type": "input_image",
                "image_url": _image_path_to_data_url(session.plot_image_path),
            }
        )
    except Exception as exc:
        return None, "image_error", f"Failed to encode plot image: {exc}"

    for figure_path in session.paper_figure_paths[:4]:
        try:
            input_blocks.append(
                {
                    "type": "input_image",
                    "image_url": _image_path_to_data_url(figure_path),
                }
            )
        except Exception:
            continue

    payload = {
        "model": session.model,
        "input": [
            {
                "role": "user",
                "content": input_blocks,
            }
        ],
    }

    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            raw = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="ignore")
        except Exception:
            body = str(exc)
        return None, "http_error", body[:500]
    except (urllib.error.URLError, TimeoutError) as exc:
        return None, "request_error", str(exc)

    text_parts: list[str] = []
    for item in raw.get("output", []):
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                text_parts.append(content.get("text", ""))
    message = "\n".join(part for part in text_parts if part).strip()
    if not message:
        return None, "empty_response", "OpenAI returned no output text."

    citations = list(dict.fromkeys(item["source"] for item in evidence[:4]))
    return Phase3ChatTurn(role="assistant", message=message, citations=citations), "success", "OpenAI multimodal response succeeded."


def _build_initial_comment(
    plot_claims: list[str],
    agreements: list[dict[str, Any]],
    inconsistencies: list[dict[str, Any]],
    follow_up_questions: list[str],
) -> str:
    lines: list[str] = []
    if plot_claims:
        lines.append(f"I found {len(plot_claims)} plot claims worth checking against the papers.")
    if agreements:
        top = agreements[0]
        lines.append(
            f"One likely agreement is that '{top['claim']}' is supported by {top['paper_name']}."
        )
    if inconsistencies:
        top = inconsistencies[0]
        lines.append(
            f"One likely inconsistency is that '{top['claim']}' may conflict with {top['paper_name']}."
        )
    if follow_up_questions:
        lines.append(f"First question to probe: {follow_up_questions[0]}")
    if not lines:
        lines.append("I did not find strong evidence yet. Ask about a specific trend, material, thickness, or laser exposure.")
    return " ".join(lines)


def _prioritize_plot_claims(claims: list[str]) -> list[str]:
    def sort_key(claim: str) -> tuple[int, int]:
        lower = claim.lower()
        specificity = 0
        if "compare" in lower:
            specificity += 3
        if "peak" in lower or "shift" in lower:
            specificity += 4
        if "raman" in lower:
            specificity += 2
        if "thickness" in lower and "spectra" in lower:
            specificity -= 1
        return (specificity, len(claim))

    return sorted(claims, key=sort_key, reverse=True)


def _normalize_follow_up_query(session: Phase3ChatSession, user_message: str) -> str:
    normalized = user_message.strip().lower()
    generic_affirmations = {
        "yes",
        "yeah",
        "yep",
        "ok",
        "okay",
        "sure",
        "go on",
        "continue",
        "tell me more",
        "more",
    }
    if normalized in generic_affirmations:
        if session.follow_up_questions:
            return session.follow_up_questions[0]
        if session.plot_claims:
            return session.plot_claims[0]
    return user_message


def create_phase3_chat_session(
    phase3_input: Phase3LiteratureCheckInput,
) -> Phase3ChatSession:
    report = run_phase3_literature_check(phase3_input)
    session = Phase3ChatSession(
        question=report.question,
        initial_comment="",
        plot_image_path=report.plot_image_path,
        paper_figure_paths=report.paper_figure_paths,
        model=phase3_input.model,
        multimodal_status="not_attempted",
        multimodal_detail="Session created.",
        plot_claims=report.plot_claims,
        paper_summaries=report.paper_summaries,
        agreements=report.agreements,
        inconsistencies=report.inconsistencies,
        follow_up_questions=report.follow_up_questions,
        history=[],
        runtime_mode=report.runtime_mode,
    )
    initial_evidence = _best_evidence_for_query(
        report.question,
        report.plot_claims,
        report.paper_summaries,
    )
    initial_turn, status, detail = _call_openai_multimodal(session, report.question, initial_evidence)
    session.multimodal_status = status
    session.multimodal_detail = detail
    if initial_turn is None:
        initial_comment = _build_initial_comment(
            report.plot_claims,
            report.agreements,
            report.inconsistencies,
            report.follow_up_questions,
        )
        initial_turn = Phase3ChatTurn(role="assistant", message=initial_comment, citations=[])
    session.initial_comment = initial_turn.message
    session.history = [initial_turn]
    return session


def respond_in_phase3_chat(session: Phase3ChatSession, user_message: str) -> Phase3ChatTurn:
    effective_query = _normalize_follow_up_query(session, user_message)
    evidence = _best_evidence_for_query(
        effective_query,
        session.plot_claims,
        session.paper_summaries,
    )
    citations: list[str] = []
    response_parts: list[str] = []

    multimodal_turn, status, detail = _call_openai_multimodal(session, effective_query, evidence)
    session.multimodal_status = status
    session.multimodal_detail = detail
    if multimodal_turn is not None:
        session.history.append(Phase3ChatTurn(role="user", message=user_message, citations=[]))
        session.history.append(multimodal_turn)
        return multimodal_turn

    if evidence:
        top_evidence = evidence[:3]
        response_parts.append("Best evidence I found for that question:")
        for item in top_evidence:
            source = item["source"]
            text = item["text"]
            response_parts.append(f"[{source}] {text}")
            citations.append(source)

        if any(item["kind"] == "plot_claim" for item in top_evidence) and any(
            item["kind"] == "paper_snippet" for item in top_evidence
        ):
            response_parts.append(
                "This suggests the plot and literature overlap on at least part of the question, but it still needs interpretation."
            )
        elif all(item["kind"] == "paper_snippet" for item in top_evidence):
            response_parts.append(
                "I found paper evidence, but I do not yet see a closely matching explicit plot claim for the same wording."
            )
        else:
            response_parts.append(
                "I found relevant plot evidence, but the paper linkage is still weak for this exact question."
            )
    else:
        response_parts.append(
            "I could not retrieve strong matching evidence for that question from the current plot context and papers."
        )
        response_parts.append(
            "Try asking about a specific material, thickness, laser exposure, peak shift, or intensity trend described in the graph and notes."
        )

    assistant_turn = Phase3ChatTurn(
        role="assistant",
        message="\n".join(response_parts),
        citations=list(dict.fromkeys(citations)),
    )
    session.history.append(Phase3ChatTurn(role="user", message=user_message, citations=[]))
    session.history.append(assistant_turn)
    return assistant_turn


def _run_sequential(phase3_input: Phase3LiteratureCheckInput) -> Phase3LiteratureCheckOutput:
    state: Phase3State = {"phase3_input": phase3_input, "runtime_mode": "sequential-fallback"}
    state.update(_extract_plot_context_node(state))
    state.update(_extract_plot_claims_node(state))
    state.update(_extract_paper_summaries_node(state))
    state.update(_compare_with_papers_node(state))
    state.update(_write_report_node(state))
    return Phase3LiteratureCheckOutput(
        question=phase3_input.question,
        plot_image_path=state["plot_image_path"],
        paper_figure_paths=state.get("paper_figure_paths", []),
        plot_claims=state["plot_claims"],
        paper_summaries=state["paper_summaries"],
        agreements=state["agreements"],
        inconsistencies=state["inconsistencies"],
        follow_up_questions=state["follow_up_questions"],
        report_markdown_path=state["report_markdown_path"],
        report_json_path=state["report_json_path"],
        runtime_mode=state["runtime_mode"],
    )


def build_phase3_graph():
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(Phase3State)
    graph.add_node("extract_plot_context", _extract_plot_context_node)
    graph.add_node("extract_plot_claims", _extract_plot_claims_node)
    graph.add_node("extract_paper_summaries", _extract_paper_summaries_node)
    graph.add_node("compare_with_papers", _compare_with_papers_node)
    graph.add_node("write_report", _write_report_node)
    graph.add_edge(START, "extract_plot_context")
    graph.add_edge("extract_plot_context", "extract_plot_claims")
    graph.add_edge("extract_plot_claims", "extract_paper_summaries")
    graph.add_edge("extract_paper_summaries", "compare_with_papers")
    graph.add_edge("compare_with_papers", "write_report")
    graph.add_edge("write_report", END)
    return graph.compile()


def run_phase3_literature_check(
    phase3_input: Phase3LiteratureCheckInput,
) -> Phase3LiteratureCheckOutput:
    try:
        graph = build_phase3_graph()
    except Exception:
        return _run_sequential(phase3_input)

    result = graph.invoke({"phase3_input": phase3_input, "runtime_mode": "langgraph"})
    return Phase3LiteratureCheckOutput(
        question=phase3_input.question,
        plot_image_path=result["plot_image_path"],
        paper_figure_paths=result.get("paper_figure_paths", []),
        plot_claims=result["plot_claims"],
        paper_summaries=result["paper_summaries"],
        agreements=result["agreements"],
        inconsistencies=result["inconsistencies"],
        follow_up_questions=result["follow_up_questions"],
        report_markdown_path=result.get("report_markdown_path", ""),
        report_json_path=result.get("report_json_path", ""),
        runtime_mode=result.get("runtime_mode", "langgraph"),
    )
