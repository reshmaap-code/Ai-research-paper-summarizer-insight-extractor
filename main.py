
# requirements
# neo4j
# pyvis
# openpyxl

import streamlit as st

st.set_page_config(layout="wide")

def load_css(file_name):
    with open(file_name, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
# from gemini_code import ask_gemini
# from groq_lim import ask_groq
from llm_utils import ask_gemini, ask_groq

from neo4j import GraphDatabase
from pyvis.network import Network
import streamlit.components.v1 as components
import pandas as pd
import io

# page title 

# Title
st.markdown("""
<div class="hero-card">
  <div class="hero-title">📖 AI-Powered Research Paper Summarizer & Insight Extractor</div>
  <div class="hero-subtitle">Ask questions and get AI-powered insights from research papers</div>
</div>
""", unsafe_allow_html=True)


# Tabs

tab1, tab2 = st.tabs(['📖 Research Paper QA', '🔗 Knowledge Graph Explorer'])


# Tab 1-> RAG Research Paper Question Answering 

with tab1:   
    @st.cache_resource
    def load_vector_db():

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vector_db = FAISS.load_local(
            "research_papers_faiss",
            embeddings,
            allow_dangerous_deserialization=True
        )

        return vector_db


    vector_db = load_vector_db()

    # Show total papers
    st.markdown(f"""
    <div class="stats-strip">
        <span>📚 Total Papers in Database: <span class="value">{vector_db.index.ntotal:,}</span></span>
    </div>
    """, unsafe_allow_html=True)

    # User input
    user_query = st.text_input("🔎 Ask a question about research papers:")

    # Search button
    if st.button("Search"):

        results = vector_db.similarity_search(user_query, k=3)

        content = ""

        for idx, doc in enumerate(results, 1):

            title = doc.metadata.get("title", f"Paper {idx}")

            content += f"""
            Paper Title: {title}

            Paper Content:
            {doc.page_content}

            """

        print("whole content",content )
        # Call Gemini

        # with st.spinner("🤖 Analyzing research papers and generating insights..."):
        #     response = ask_gemini(content, user_query)
        # print("gemini response", response)


        with st.spinner("🤖 Analyzing research papers and generating insights..."):
            try:
                response = ask_gemini(content, user_query)
                print("gemini response:", response) 

            except Exception as e:
                print("Gemini failed:", e)
                st.warning("Gemini failed, switching to Groq...")

                try:
                    response = ask_groq(content, user_query)
                    print("groq response:", response)   

                except Exception as e2:
                    print("Groq also failed:", e2)
                    st.error("Both Gemini and Groq failed. Try again later.")
                    response = "No response generated."
        # -------------------------
        # Extract Answer and Paper
        # -------------------------

        answer = ""
        paper_titles = []

        if "Research Paper:" in response:
            parts = response.split("Research Paper:")
            
            answer = parts[0].replace("Answer:", "").strip()

            papers_text = parts[1].strip()

            # Split multiple papers by comma
            paper_titles = [p.strip() for p in papers_text.split(",")]

        else:
            answer = response.strip()

        # Show AI answer
        st.subheader("🤖 AI Generated Insight")
        st.write(answer)

        # -------------------------
        # Show Only Relevant Paper
        # -------------------------

        if paper_titles and "none" not in [p.lower() for p in paper_titles]:

            st.subheader("📄 Relevant Research Papers")

            # for doc in results:

            #     title = doc.metadata.get("title", "")

            #     for p in paper_titles:

            #         if title.lower() == p.lower():

            #             with st.expander(f"📄 {title}"):

            #                 st.write(doc.page_content)
        # else:
        #     st.warning("No relevant research paper found.")
            found = False

            for doc in results:
                title = doc.metadata.get("title", "")

                for p in paper_titles:
                    if any(word in title.lower() for word in p.lower().split()):
                        found = True
                        with st.expander(f"📄 {title}"):
                            st.write(doc.page_content)

            if not found:
                st.warning("No relevant research paper found.")

        
            
            
            
with tab2:
    st.subheader("Knowledge Graph Explorer")            
    
    
    # Neo4j connection
    @st.cache_resource
    def get_driver():
        return GraphDatabase.driver(
            "neo4j://127.0.0.1:7687",
            auth=('neo4j','neo4j234')
        )
    
    driver = get_driver()
    
    # get domain
    
    @st.cache_data
    def get_domain():
        
        query=""" 
        MATCH (d:Domain)
        RETURN d.name as domain
        """
        
        with driver.session() as session:
            result = session.run(query)
            domains = [r["domain"] for r in result]
        
        normalized={}
        
        for d in domains:
            normalized[d.lower()]=d.title()
            
        return sorted(normalized.values())
        
        
    st.markdown("""
    <div class="card-surface">
        <div class="card-title">Select Research Domain</div>
    """, unsafe_allow_html=True)

    domain = st.selectbox(
        "Select Research Domain",
        get_domain(),
        label_visibility="collapsed"
    )

    st.markdown("</div>", unsafe_allow_html=True)
    
    # Fetch Graph Data
    def get_graph_data(domain):
        
        query= """ 
        
        MATCH (p:Paper)-[:BELONGS_TO]->(d:Domain)
        WHERE toLower(d.name) = toLower($domain)
        
        OPTIONAL MATCH (p)<-[:WROTE]-(a:Author)
        OPTIONAL MATCH (p)-[:USES]-(m:Method)
        
        RETURN p.title AS paper,
        a.name AS author,
        m.name AS method,
        d.name AS domain
        """
        
        with driver.session() as session:
            result = session.run(query, domain=domain)
            return [r.data() for r in result]
        
    
    # Draw Graph
    
    def draw_graph(data):
        
        net = Network(
            height="600px",
            width="100%",
            bgcolor="#111111",
            font_color="white"
        )
        
        
        for row in data:
            paper = row['paper']
            author = row['author']
            method = row['method']
            domain = row['domain']
            
            short_paper = paper[:25] + "..." if len(paper) > 25 else paper
            net.add_node(
                paper,
                label=short_paper,
                title=f"Type: Paper\nTitle: {paper}\nDomain: {domain if domain else 'N/A'}\nMethod: {method if method else 'N/A'}",
                color="#f6a43a",
                size=22
            )
            
            if author:
                net.add_node(
                    author,
                    label=author,
                    title=f"Type: Author\nName: {author}",
                    color="#4db8ff",
                    size=18
                )
                net.add_edge(author, paper)
                
            if method:
                net.add_node(
                    method,
                    label=method,
                    title=f"Type: Method\nName: {method}",
                    color="#33d17a",
                    size=18
                )
                net.add_edge(paper, method)
                
            if domain:
                net.add_node(
                    domain,
                    label=domain,
                    title=f"Type: Domain\nName: {domain}",
                    color="#9b5de5",
                    size=20
                )
                net.add_edge(paper, domain)
        net.save_graph("graph.html")
        
        with open("graph.html", "r", encoding="utf-8") as f:
            html_content = f.read()

        html_content = html_content.replace("border: 1px solid lightgray;", "border: none;")

        components.html(f"""
        <div style="display:flex; justify-content:center;">
            <div class="card-surface" style="width:1000px;">
                {html_content}
            </div>
        </div>
        """, height=620)
        
    
    # display data
    if domain:
      st.subheader(f"Knowledge Graph for Domain: {domain}")  
      
      data = get_graph_data(domain)
      
      if len(data)==0:
          st.warning("No papers found")
          
      else:
        df= pd.DataFrame(data)
          
        papers = df['paper'].nunique()
        authors = df['author'].nunique()
        methods = df['method'].nunique()
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">📄</div>
                <div class="metric-value">{papers}</div>
                <div class="metric-label">Total Papers</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">👤</div>
                <div class="metric-value">{authors}</div>
                <div class="metric-label">Total Authors</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-icon">🔬</div>
                <div class="metric-value">{methods}</div>
                <div class="metric-label">Total Methods</div>
            </div>
            """, unsafe_allow_html=True)
                
        st.divider()
                
          
        # st.subheader("Filtered Research Data")
        st.markdown("""
        <div class="section-head">
            <span class="icon">📋</span>
            <span>Filtered Research Data</span>
        </div>
        """, unsafe_allow_html=True)
        # st.dataframe(df, use_container_width=True)
        st.dataframe(df, width="stretch")
          
          
        #Export Excel Button
        
        excel_buffer = io.BytesIO()
        df.to_excel(excel_buffer, index=False)
        excel_buffer.seek(0)
        
        st.download_button(
            "Export Excel",
            excel_buffer,
            file_name=f"{domain}_research_data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
          
        st.divider()
        
        st.markdown("""
        <div class="section-head">
            <span class="icon">🕸️</span>
            <span>Knowledge Graph Visualization</span>
        </div>
        <div class="graph-legend">
            <span><span class="graph-dot" style="background:hsl(30 100% 60%);"></span>Paper</span>
            <span><span class="graph-dot" style="background:hsl(200 80% 60%);"></span>Author</span>
            <span><span class="graph-dot" style="background:hsl(150 60% 50%);"></span>Method</span>
            <span><span class="graph-dot" style="background:hsl(270 60% 60%);"></span>Domain</span>
        </div>
        """, unsafe_allow_html=True)
        draw_graph(data)
                
          
        
            
