import os
import json
import pdfplumber
import docx
from fpdf import FPDF
from typing import List, Dict, Any
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain


# ------------------- Utilities -------------------
def read_text_from_file(path: str) -> str:
    ext = path.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        with pdfplumber.open(path) as pdf:
            return "\n".join([p.extract_text() or "" for p in pdf.pages])
    elif ext == "docx":
        doc = docx.Document(path)
        return "\n".join([para.text for para in doc.paragraphs])
    elif ext == "txt":
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: .{ext}")


def parse_llm_output(raw: str) -> List[Dict[str, Any]]:
    """Parse LLM JSON output into MCQ dicts, supporting list or dict top-level JSON."""
    try:
        obj = json.loads(raw)
    except Exception:
        return []

    if isinstance(obj, list):
        mcqs = obj  # output is directly a list of MCQ dicts
    elif isinstance(obj, dict):
        mcqs = obj.get("mcqs", [])
    else:
        return []

    out = []
    for m in mcqs:
        q = m.get("question", "").strip()
        opts = m.get("options", [])
        ans = m.get("answer_index", 0)
        exp = m.get("explanation", "")
        if q and len(opts) == 4:
            out.append({
                "question": q,
                "options": opts,
                "answer_index": ans,
                "explanation": exp
            })
    return out


def export_txt(mcqs: List[Dict[str, Any]]) -> str:
    labels = ["A", "B", "C", "D"]
    lines = []
    for i, m in enumerate(mcqs, 1):
        lines.append(f"## MCQ {i}")
        lines.append(f"Question: {m['question']}")
        for j, opt in enumerate(m["options"]):
            lines.append(f"{labels[j]}) {opt}")
        lines.append(f"Correct Answer: {labels[m['answer_index']]}")
        if m['explanation']:
            lines.append(f"Explanation: {m['explanation']}")
        lines.append("")  # blank line between MCQs
    return "\n".join(lines)


def sanitize_text_for_pdf(text: str) -> str:
    replacements = {
        "—": "-",  # em dash to hyphen
        "–": "-",  # en dash to hyphen
        "“": "\"",
        "”": "\"",
        "‘": "'",
        "’": "'",
        "…": "...",
        "\u2014": "-",  # extra safeguard for em dash Unicode char
        "\u2013": "-",  # extra for en dash Unicode char
    }
    for orig, repl in replacements.items():
        text = text.replace(orig, repl)
    # Remove any remaining characters not supported by latin1
    return text.encode("latin1", errors="ignore").decode("latin1")


def export_pdf_bytes(mcqs: List[Dict[str, Any]]) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    labels = ["A", "B", "C", "D"]
    for i, m in enumerate(mcqs, 1):
        block = [
            f"MCQ {i}",
            f"Question: {sanitize_text_for_pdf(m['question'])}"
        ]
        for j, opt in enumerate(m["options"]):
            block.append(f"{labels[j]}) {sanitize_text_for_pdf(opt)}")
        block.append(f"Correct Answer: {labels[m['answer_index']]}")
        if m["explanation"]:
            block.append(f"Explanation: {sanitize_text_for_pdf(m['explanation'])}")
        pdf.multi_cell(0, 8, "\n".join(block))
        pdf.ln(4)

    pdf_bytes = pdf.output(dest='S').encode('latin1')
    return pdf_bytes


# ------------------- LLM Chain -------------------
JSON_PROMPT = PromptTemplate(
    input_variables=["context", "num_questions"],
    template=(
        "You are an expert assessment designer. From the CONTEXT below, write exactly "
        "{num_questions} MCQs in STRICT JSON (no extra text).\n\n"
        "Rules:\n"
        "- 4 options per question\n"
        "- Include 'explanation'\n"
        "- Output valid JSON only\n\n"
        "CONTEXT:\n{context}"
    )
)


@st.cache_resource
def get_chain(model_name: str, api_key: str) -> LLMChain:
    llm = ChatGroq(api_key=api_key, model=model_name, temperature=0.0)
    return LLMChain(llm=llm, prompt=JSON_PROMPT)


# ------------------- Streamlit App -------------------
def main():
    st.set_page_config(page_title="MCQ Generator", page_icon="📘", layout="wide")
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")

    if "source_text" not in st.session_state:
        st.session_state.source_text = ""
        st.session_state.uploaded_name = None
        st.session_state.mcqs = None
        st.session_state.num_questions = 5
        st.session_state.model_name = "llama-3.3-70b-versatile"

    st.markdown(
        "<h1 style='text-align:center;'>📘 Auto MCQ Generator</h1>",
        unsafe_allow_html=True
    )

    tab1, tab2, tab3 = st.tabs(["📂 Upload / Input", "✨ Generate", "📥 Download"])

    # -------- Tab 1: Upload/Input --------
    with tab1:
        left, right = st.columns(2)
        with left:
            uploaded_file = st.file_uploader("Upload PDF/DOCX/TXT", type=["pdf", "docx", "txt"])
            if uploaded_file:
                temp_dir = "temp"
                os.makedirs(temp_dir, exist_ok=True)
                path = os.path.join(temp_dir, uploaded_file.name)
                with open(path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                st.session_state.source_text = read_text_from_file(path)
                st.session_state.uploaded_name = uploaded_file.name
                st.success(f"Loaded file: {uploaded_file.name}")
        with right:
            text_input = st.text_area("Or paste text here", height=220)
            if st.button("Use this text"):
                if text_input.strip():
                    st.session_state.source_text = text_input.strip()
                    st.session_state.uploaded_name = "pasted_text.txt"
                    st.success(f"Text captured ({len(text_input.strip())} chars)")
                else:
                    st.warning("Please enter some text.")

        st.session_state.num_questions = st.slider(
            "Number of MCQs",
            min_value=1,
            max_value=50,
            value=st.session_state.get("num_questions", 5),
            key="num_questions_slider"
        )

        st.session_state.model_name = st.selectbox(
            "Groq Model",
            ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
            index=["llama-3.3-70b-versatile", "llama-3.1-8b-instant"].index(st.session_state.model_name)
            if st.session_state.model_name in ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
            else 0
        )

        if not api_key:
            st.error("GROQ_API_KEY missing in .env!")

    # -------- Tab 2: Generate --------
    with tab2:
        if not st.session_state.source_text:
            st.info("Upload file or paste text in Tab 1")
        elif not api_key:
            st.warning("GROQ_API_KEY missing!")
        else:
            if st.button("✨ Generate MCQs"):
                with st.spinner("Generating..."):
                    chain = get_chain(st.session_state.model_name, api_key)
                    raw_mcqs = chain.run(
                        context=st.session_state.source_text,
                        num_questions=str(st.session_state.num_questions),
                    )
                    parsed_mcqs = parse_llm_output(raw_mcqs)
                    # Enforce exact number of MCQs requested by slicing output
                    st.session_state.mcqs = parsed_mcqs[:st.session_state.num_questions]
                st.success(f"Generated {len(st.session_state.mcqs)} MCQs ✅")

            if st.session_state.mcqs:
                labels = ["A", "B", "C", "D"]
                for i, m in enumerate(st.session_state.mcqs, 1):
                    with st.expander(f"MCQ {i}: {m['question'][:120]}"):
                        st.markdown(f"**Question:** {m['question']}")
                        for j, opt in enumerate(m["options"]):
                            st.write(f"- {labels[j]}) {opt}")
                        st.markdown(f"**Correct Answer:** {labels[m['answer_index']]}")
                        if m["explanation"]:
                            st.markdown(f"**Explanation:** {m['explanation']}")

    # -------- Tab 3: Download --------
    with tab3:
        if not st.session_state.mcqs:
            st.info("Generate MCQs first in Tab 2")
        else:
            base = (st.session_state.uploaded_name or "mcqs").rsplit(".", 1)[0]
            st.download_button(
                "⬇️ Download TXT",
                data=export_txt(st.session_state.mcqs),
                file_name=f"{base}.txt",
                mime="text/plain",
            )
            st.download_button(
                "⬇️ Download PDF",
                data=export_pdf_bytes(st.session_state.mcqs),
                file_name=f"{base}.pdf",
                mime="application/pdf",
            )


if __name__ == "__main__":
    main()
