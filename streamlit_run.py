import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from groq_lim import ask_groq
import re

st.set_page_config(
    page_title="AI Research Paper Summarizer & Insight Extractor",
    layout="wide"
)

@st.cache_resource
def load_db():
    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local(
        "research_papers_faiss",
        emb,
        allow_dangerous_deserialization=True
    )

def clean_text(text):
    text = str(text) if text else ""
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()

def generate_top_match_insight(text, query):
    prompt = f"""
Explain briefly why this research paper relates to the user query.

Rules:
- Use only the given paper content.
- If the paper is not clearly related, say exactly: NOT RELEVANT
- Write 2 to 4 simple sentences if relevant.
- Do not invent details.

User query:
{query}

Paper content:
{text[:4000]}
"""
    try:
        return ask_groq(text[:4000], prompt).strip()
    except Exception:
        return "AI insight unavailable."

def paper_card(doc, insight, top=False):
    meta = doc.metadata or {}

    title = meta.get("title", "Untitled Paper")
    abstract = meta.get("abstract", doc.page_content)
    abstract = clean_text(abstract).replace("\n", "<br>")

    border = "#06b6d4" if top else "#374151"
    tag = "Top Match" if top else "Matching Paper"

    style = f"""
        border:2px solid {border};
        border-radius:14px;
        padding:18px;
        margin:14px 0;
        background:#1f2937;
        color:white;
    """

    st.markdown(
        f"""
        <div style="{style}">
            <div style="font-size:13px;font-weight:600;color:#67e8f9;margin-bottom:8px;">{tag}</div>
            <h3 style="margin-bottom:10px;">{title}</h3>
            <p><b>Paper Content:</b></p>
            <p>{abstract}</p>
            <p><b>Insight:</b></p>
            <p>{insight}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

st.title("AI Research Paper Summarizer & Insight Extractor")

st.session_state.setdefault("results", [])
st.session_state.setdefault("top_match_insight", "")
st.session_state.setdefault("searched", False)
st.session_state.setdefault("match_percent", 0.0)

db = load_db()

st.write(f"📚 Total Papers in Database: {db.index.ntotal}")

query = st.text_input("Ask a question about research papers")

if st.button("Search"):
    st.session_state["searched"] = True
    st.session_state["results"] = []
    st.session_state["top_match_insight"] = ""
    st.session_state["match_percent"] = 0.0

    if query.strip():
        with st.spinner("Searching papers..."):
            results_with_scores = db.similarity_search_with_score(query.strip(), k=10)

            if not results_with_scores:
                st.session_state["results"] = []
            else:
                best_distance = results_with_scores[0][1]
                similarity = 1 / (1 + best_distance)
                similarity_percent = similarity * 100
                st.session_state["match_percent"] = similarity_percent

                threshold = 38

                if similarity_percent < threshold:
                    st.session_state["results"] = []
                else:
                    top_results = [doc for doc, score in results_with_scores[:3]]

                    query_lower = query.lower()

                    results = sorted(
                        top_results,
                        key=lambda doc: (
                            "decision making" not in ((doc.metadata.get("title", "") or "").lower())
                            if "decision making" in query_lower
                            else False
                        )
                    )

                    st.session_state["results"] = results

        results = st.session_state["results"]

        # if results:
        #     with st.spinner("Generating top match insight..."):
        #         top_doc = results[0]
        #         top_reason = generate_top_match_insight(top_doc.page_content, query)

        #         if top_reason == "NOT RELEVANT":
        #             st.session_state["results"] = []
        #             st.session_state["top_match_insight"] = ""
        #         else:
        #             st.session_state["top_match_insight"] = top_reason
        if results:
            with st.spinner("Generating top match insight..."):
                top_doc = results[0]
                top_reason = generate_top_match_insight(top_doc.page_content, query).strip()

                if "NOT RELEVANT" in top_reason.upper():
                    st.session_state["results"] = []
                    st.session_state["top_match_insight"] = ""
                else:
                    st.session_state["top_match_insight"] = top_reason
    else:
        st.warning("Please enter a question.")

results = st.session_state.get("results", [])
top_match_insight = st.session_state.get("top_match_insight", "")
match_percent = st.session_state.get("match_percent", 0.0)

if results:
    st.caption(f"Match confidence: {match_percent:.1f}%")

    st.subheader("Top Match")
    paper_card(results[0], top_match_insight, top=True)

    if len(results) > 1:
        with st.expander("Other Matching Papers"):
            for doc in results[1:]:
                title = doc.metadata.get("title", "Untitled Paper")
                reason = generate_top_match_insight(doc.page_content, query)

                if "does not contain" not in reason.lower() and "not related" not in reason.lower():
                    st.markdown(f"**{title}**")
                    st.write(reason)

elif st.session_state["searched"] and query.strip():
    st.info("No similar papers found.")

    if match_percent > 0:
        st.caption(f"Best match confidence was only {match_percent:.1f}%")