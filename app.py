import os
import json
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from utils.chatbot import MissingApiKeyError, StudyAssistantLLM
from utils.pdf_loader import save_uploaded_file
from utils.retriever import StudyVectorStore


load_dotenv()

APP_ROOT = Path(__file__).parent
UPLOAD_DIR = APP_ROOT / "uploads"
CHROMA_DIR = APP_ROOT / "chroma_db"


st.set_page_config(
    page_title="AI Study Assistant",
    page_icon=":books:",
    layout="wide",
)


def apply_streamlit_secrets() -> None:
    try:
        for key, value in st.secrets.items():
            os.environ.setdefault(str(key), str(value))
    except Exception:
        pass


apply_streamlit_secrets()


@st.cache_resource(show_spinner=False)
def get_vector_store(cache_version: str) -> StudyVectorStore:
    return StudyVectorStore(persist_directory=str(CHROMA_DIR))


def reset_chat() -> None:
    st.session_state.messages = []


def reset_quiz() -> None:
    st.session_state.quiz = {
        "questions": [],
        "current": 0,
        "answers": {},
        "score": 0,
        "submitted": {},
        "sources": [],
    }


def parse_quiz_questions(raw_output: str) -> list[dict]:
    cleaned = raw_output.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1:
        cleaned = cleaned[start : end + 1]

    data = json.loads(cleaned)
    if not isinstance(data, list):
        raise ValueError("Quiz response was not a JSON list.")

    questions: list[dict] = []
    for index, item in enumerate(data, start=1):
        question = str(item.get("question", "")).strip()
        options = item.get("options", {})
        answer = str(item.get("answer", "")).strip().upper()
        explanation = str(item.get("explanation", "")).strip()

        if isinstance(options, list):
            labels = ["A", "B", "C", "D"]
            options = {
                labels[position]: str(option)
                for position, option in enumerate(options[:4])
            }

        normalized_options = {
            label: str(options.get(label, "")).strip()
            for label in ["A", "B", "C", "D"]
        }

        if not question or answer not in normalized_options:
            raise ValueError(f"Question {index} has invalid quiz format.")
        if any(not value for value in normalized_options.values()):
            raise ValueError(f"Question {index} is missing one or more options.")

        questions.append(
            {
                "question": question,
                "options": normalized_options,
                "answer": answer,
                "explanation": explanation,
            }
        )

    return questions


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return

    with st.expander("Retrieved sources"):
        for index, source in enumerate(sources, start=1):
            filename = source.get("source", "Unknown file")
            page = source.get("page", "N/A")
            method = source.get("method", "text")
            method_label = " OCR" if method == "ocr" else ""
            st.markdown(f"**{index}. {filename} - Page {page}{method_label}**")
            preview = source.get("preview", "").strip()
            if preview:
                st.caption(preview)


def require_documents(vector_store: StudyVectorStore) -> bool:
    if vector_store.has_documents():
        return True

    st.warning("Upload and process at least one PDF first.")
    return False


def render_quiz_panel() -> None:
    quiz = st.session_state.quiz
    questions = quiz.get("questions", [])
    if not questions:
        return

    st.divider()
    st.subheader("Interactive Quiz Mode")

    total = len(questions)
    current = int(quiz.get("current", 0))
    current = min(current, total - 1)
    question = questions[current]
    submitted = quiz["submitted"].get(current, False)

    st.progress((current + 1) / total)
    st.caption(f"Question {current + 1} of {total} | Score: {quiz['score']} / {total}")
    st.markdown(f"**{question['question']}**")

    option_labels = [
        f"{label}. {text}"
        for label, text in question["options"].items()
    ]
    selected = st.radio(
        "Choose your answer",
        option_labels,
        key=f"quiz_choice_{current}",
        disabled=submitted,
    )

    selected_label = selected.split(".", 1)[0]

    col_submit, col_next, col_reset = st.columns(3)
    with col_submit:
        if st.button("Submit Answer", disabled=submitted, use_container_width=True):
            quiz["answers"][current] = selected_label
            quiz["submitted"][current] = True
            if selected_label == question["answer"]:
                quiz["score"] += 1
            st.rerun()

    if submitted:
        chosen = quiz["answers"].get(current)
        correct = question["answer"]
        if chosen == correct:
            st.success(f"Correct. Answer: {correct}")
        else:
            st.error(f"Wrong. Correct answer: {correct}")
        if question.get("explanation"):
            st.info(question["explanation"])

    with col_next:
        next_disabled = not submitted or current >= total - 1
        if st.button("Next", disabled=next_disabled, use_container_width=True):
            quiz["current"] = current + 1
            st.rerun()

    with col_reset:
        if st.button("Reset Quiz", use_container_width=True):
            reset_quiz()
            st.rerun()

    if submitted and current == total - 1:
        percentage = round((quiz["score"] / total) * 100, 1)
        st.success(f"Quiz completed. Final score: {quiz['score']} / {total} ({percentage}%).")
        with st.expander("Review answers"):
            for index, item in enumerate(questions):
                chosen = quiz["answers"].get(index, "Not answered")
                st.markdown(
                    f"**Q{index + 1}. {item['question']}**\n\n"
                    f"Your answer: `{chosen}` | Correct answer: `{item['answer']}`"
                )
                if item.get("explanation"):
                    st.caption(item["explanation"])

    render_sources(quiz.get("sources", []))


vector_store = get_vector_store("fast-index-v1")

if "messages" not in st.session_state:
    reset_chat()

if "quiz" not in st.session_state:
    reset_quiz()

with st.sidebar:
    st.title("AI Study Assistant")
    st.caption("Upload PDFs, process them, then ask exam-focused questions.")

    uploaded_files = st.file_uploader(
        "Upload study PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    selected_provider = st.selectbox(
        "LLM provider",
        ["gemini", "openrouter", "openai"],
        index=["gemini", "openrouter", "openai"].index(
            os.getenv("LLM_PROVIDER", "gemini").lower()
            if os.getenv("LLM_PROVIDER", "gemini").lower()
            in ["gemini", "openrouter", "openai"]
            else "gemini"
        ),
    )

    top_k = st.slider("Retrieved chunks", min_value=2, max_value=8, value=4)
    use_ocr = st.checkbox(
        "OCR scanned pages",
        value=True,
        help="Uses Gemini to extract text from PDF pages that do not contain selectable text.",
    )
    ocr_mode_label = st.selectbox(
        "OCR type",
        ["Printed scan", "Handwritten notes"],
        help="Choose handwritten notes for photo/scanned notebook pages.",
    )
    ocr_mode = "handwritten" if ocr_mode_label == "Handwritten notes" else "printed"
    force_ocr = st.checkbox(
        "Force OCR all pages",
        value=ocr_mode == "handwritten",
        help="Use this for handwritten/photo PDFs where PyPDF only extracts page numbers or garbage text.",
    )
    indexed_sources = vector_store.list_sources()
    selected_source = st.selectbox(
        "Answer from",
        ["All indexed PDFs", *indexed_sources],
        help="Choose one PDF to avoid retrieving answers from older uploaded files.",
    )
    active_source = None if selected_source == "All indexed PDFs" else selected_source
    retrieval_mode_label = st.selectbox(
        "Retrieval mode",
        ["keyword (fast)", "semantic (slower)"],
        help="Keyword mode is faster. Semantic mode may understand vague questions better but loads the embedding model.",
    )
    retrieval_mode = "semantic" if retrieval_mode_label.startswith("semantic") else "keyword"
    build_semantic_index = st.checkbox(
        "Build semantic index",
        value=os.getenv("SEMANTIC_INDEX_ON_PROCESS", "false").lower() == "true",
        help="Leave off for fastest demos. Turn on only if you want semantic search with ChromaDB embeddings.",
    )

    process_clicked = st.button("Process PDF", type="primary", use_container_width=True)

    if process_clicked:
        if not uploaded_files:
            st.error("Choose at least one PDF before processing.")
        else:
            with st.spinner("Extracting text and building the fast local index..."):
                processed = []
                for uploaded_file in uploaded_files:
                    try:
                        saved_path = save_uploaded_file(uploaded_file, UPLOAD_DIR)
                        result = vector_store.add_pdf(
                            saved_path,
                            use_ocr=use_ocr,
                            ocr_mode=ocr_mode,
                            force_ocr=force_ocr,
                            build_semantic_index=build_semantic_index,
                        )
                        processed.append(result)
                    except Exception as exc:
                        st.error(f"Could not process {uploaded_file.name}: {exc}")

            for item in processed:
                st.success(
                    f"Processed {item.filename}: {item.pages} pages, "
                    f"{item.chunks} chunks stored, {item.ocr_pages} OCR pages"
                    f"{', semantic index built' if item.semantic_indexed else ''}."
                )
            reset_chat()

    st.divider()

    if st.button("Clear chat", use_container_width=True):
        reset_chat()
        st.rerun()

    if st.button("Reset vector database", use_container_width=True):
        vector_store.reset()
        reset_chat()
        st.success("Document index cleared.")
        st.rerun()

    st.caption(f"Documents indexed: {vector_store.document_count()}")


st.title("AI Study Assistant using RAG")

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Chat with your PDF")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))

    prompt = st.chat_input("Ask a question from the uploaded PDF...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        if require_documents(vector_store):
            llm = StudyAssistantLLM(provider=selected_provider)
            with st.chat_message("assistant"):
                with st.spinner("Searching your notes and generating an answer..."):
                    try:
                        retrieved = vector_store.retrieve(
                            prompt,
                            k=top_k,
                            source=active_source,
                            mode=retrieval_mode,
                        )
                        answer = llm.answer_question(prompt, retrieved.context)
                    except MissingApiKeyError as exc:
                        retrieved = vector_store.retrieve(
                            prompt,
                            k=top_k,
                            source=active_source,
                            mode=retrieval_mode,
                        )
                        answer = str(exc)
                    except Exception as exc:
                        retrieved = vector_store.retrieve(
                            prompt,
                            k=top_k,
                            source=active_source,
                            mode=retrieval_mode,
                        )
                        answer = f"Something went wrong while generating the answer: {exc}"
                st.markdown(answer)
                render_sources(retrieved.sources)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": retrieved.sources,
                }
            )

with col_right:
    st.subheader("Exam tools")

    summary_topic = st.text_input("Summary topic", value="Summarize the document")
    mcq_count = st.number_input("MCQ count", min_value=3, max_value=25, value=10, step=1)
    quiz_count = st.number_input("Quiz questions", min_value=3, max_value=15, value=5, step=1)

    generate_summary = st.button("Generate Summary", use_container_width=True)
    generate_mcqs = st.button("Generate MCQs", use_container_width=True)
    start_quiz = st.button("Start Interactive Quiz", type="primary", use_container_width=True)
    generate_viva = st.button("Generate Viva Questions", use_container_width=True)
    generate_notes = st.button("Generate Notes", use_container_width=True)

    action = None
    if generate_summary:
        action = "summary"
    elif generate_mcqs:
        action = "mcqs"
    elif start_quiz:
        action = "quiz"
    elif generate_viva:
        action = "viva"
    elif generate_notes:
        action = "notes"

    if action and require_documents(vector_store):
        llm = StudyAssistantLLM(provider=selected_provider)
        with st.spinner("Preparing exam material from the uploaded documents..."):
            try:
                if action == "summary":
                    retrieved = vector_store.retrieve(
                        summary_topic,
                        k=max(top_k, 6),
                        source=active_source,
                        mode=retrieval_mode,
                    )
                    output = llm.generate_summary(summary_topic, retrieved.context)
                elif action == "mcqs":
                    retrieved = vector_store.representative_context(
                        max_chunks=20,
                        source=active_source,
                    )
                    output = llm.generate_mcqs(int(mcq_count), retrieved.context)
                elif action == "quiz":
                    retrieved = vector_store.representative_context(
                        max_chunks=20,
                        source=active_source,
                    )
                    raw_quiz = llm.generate_quiz_json(int(quiz_count), retrieved.context)
                    questions = parse_quiz_questions(raw_quiz)
                    st.session_state.quiz = {
                        "questions": questions,
                        "current": 0,
                        "answers": {},
                        "score": 0,
                        "submitted": {},
                        "sources": retrieved.sources,
                    }
                    output = f"Quiz created with {len(questions)} questions. Start below."
                elif action == "viva":
                    retrieved = vector_store.representative_context(
                        max_chunks=16,
                        source=active_source,
                    )
                    output = llm.generate_viva_questions(retrieved.context)
                else:
                    retrieved = vector_store.representative_context(
                        max_chunks=18,
                        source=active_source,
                    )
                    output = llm.generate_study_notes(retrieved.context)
            except MissingApiKeyError as exc:
                retrieved = vector_store.representative_context(
                    max_chunks=4,
                    source=active_source,
                )
                output = str(exc)
            except Exception as exc:
                retrieved = vector_store.representative_context(
                    max_chunks=4,
                    source=active_source,
                )
                output = f"Something went wrong while generating the material: {exc}"

        st.markdown(output)
        if action != "quiz":
            render_sources(retrieved.sources)

render_quiz_panel()
