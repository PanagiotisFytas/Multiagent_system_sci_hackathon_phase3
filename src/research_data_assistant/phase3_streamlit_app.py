from __future__ import annotations

import os
import tempfile
from pathlib import Path

try:
    from .phase3_literature_agent import create_phase3_chat_session, respond_in_phase3_chat
    from .schemas import Phase3LiteratureCheckInput
except ImportError:
    from research_data_assistant.phase3_literature_agent import (
        create_phase3_chat_session,
        respond_in_phase3_chat,
    )
    from research_data_assistant.schemas import Phase3LiteratureCheckInput


def _write_upload(upload, directory: Path) -> str:
    path = directory / upload.name
    path.write_bytes(upload.getvalue())
    return str(path)


def _write_text_file(filename: str, content: str, directory: Path) -> str:
    path = directory / filename
    path.write_text(content, encoding="utf-8")
    return str(path)


def main() -> None:
    try:
        import streamlit as st
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Streamlit is not installed. Install project dependencies with "
            "`python3 -m pip install -e .`."
        ) from exc

    st.set_page_config(page_title="Phase 3 Literature Chat", layout="wide")
    st.title("Phase 3 Literature Chat")
    st.caption("Compare a graph against related papers and chat about agreements, inconsistencies, and follow-up questions.")

    if "phase3_session" not in st.session_state:
        st.session_state.phase3_session = None
    if "phase3_workdir" not in st.session_state:
        st.session_state.phase3_workdir = None

    with st.sidebar:
        st.header("Inputs")
        api_key_present = bool(os.environ.get("OPENAI_API_KEY", "").strip())
        if api_key_present:
            st.success("OpenAI API key detected from environment.")
        else:
            st.warning("OpenAI API key not detected in environment.")
        model = st.selectbox(
            "OpenAI model",
            options=[
                "gpt-4.1-mini",
                "gpt-4.1",
                "gpt-4o-mini",
                "gpt-4o",
            ],
            index=0,
        )
        st.write(
            "Multimodal mode is active only when `OPENAI_API_KEY` is set and the paper PDFs can be read."
        )
        question = st.text_area(
            "Task",
            value=(
                "Compare the plot with the related research and surface agreements, "
                "inconsistencies, and follow-up questions."
            ),
            height=120,
        )
        data_description = st.text_area(
            "Initial data description",
            value="Describe the graph, the experimental setup, and the main trend you want compared against the papers.",
            height=180,
        )
        graph_file = st.file_uploader(
            "Graph image",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=False,
        )
        paper_files = st.file_uploader(
            "Paper PDFs or text extracts",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        initialize = st.button("Start chat", use_container_width=True)

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Graph")
        if graph_file is not None:
            st.image(graph_file, width="stretch")
        else:
            st.info("Upload a graph image to begin.")

    with right:
        st.subheader("Session status")
        if st.session_state.phase3_session is None:
            st.info("No active chat session.")
        else:
            session = st.session_state.phase3_session
            st.write(f"Runtime mode: `{session.runtime_mode}`")
            st.write(f"Model: `{session.model}`")
            st.write(f"Plot claims: {len(session.plot_claims)}")
            st.write(f"Paper figure images available: {len(session.paper_figure_paths)}")
            st.write(f"Multimodal status: `{session.multimodal_status}`")
            st.caption(session.multimodal_detail)

    if initialize:
        if graph_file is None or not data_description.strip() or not question.strip() or not paper_files:
            st.error("Provide a graph image, a task, a data description, and at least one paper file.")
        else:
            workdir = Path(tempfile.mkdtemp(prefix="phase3_streamlit_"))
            st.session_state.phase3_workdir = str(workdir)

            graph_path = _write_upload(graph_file, workdir)
            summary_path = _write_text_file("summary.md", data_description.strip(), workdir)
            paper_paths = [_write_upload(upload, workdir) for upload in paper_files]

            phase3_input = Phase3LiteratureCheckInput(
                plot_image_path=graph_path,
                data_description_path=summary_path,
                paper_paths=paper_paths,
                question=question,
                output_dir=str(workdir / "phase3_output"),
                model=model,
            )
            try:
                st.session_state.phase3_session = create_phase3_chat_session(phase3_input)
            except Exception as exc:
                st.session_state.phase3_session = None
                st.error(f"Failed to initialize chat: {exc}")

    session = st.session_state.phase3_session
    if session is not None:
        st.subheader("Initial comment")
        st.write(session.initial_comment)

        with st.expander("Evidence summary", expanded=False):
            st.write("Plot claims")
            for claim in session.plot_claims:
                st.write(f"- {claim}")
            st.write("Follow-up questions")
            for item in session.follow_up_questions:
                st.write(f"- {item}")

        st.subheader("Chat")
        for turn in session.history:
            with st.chat_message(turn.role):
                st.write(turn.message)
                if turn.citations:
                    st.caption("Citations: " + ", ".join(turn.citations))

        user_prompt = st.chat_input("Ask a follow-up question")
        if user_prompt:
            respond_in_phase3_chat(session, user_prompt)
            st.rerun()


if __name__ == "__main__":  # pragma: no cover
    main()
