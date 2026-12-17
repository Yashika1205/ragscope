import plotly.express as px 
import pandas as pd 
from src.experiment import RESULTS_FILE, run_experiments, save_results 
import streamlit as st 
 
from src.loader import load_directory 
from src.pipeline import RAGPipeline 
 
st.set_page_config(page_title="RAGScope", layout="wide") 
st.title("RAGScope") 
st.caption("Evaluate and compare RAG pipelines: chunking strategy, chunk size and top-k.") 
 
 
@st.cache_resource(show_spinner="Indexing documents...") 
def get_pipeline(strategy, chunk_size, top_k): 
    name = f"app_{strategy}_{chunk_size}_{top_k}" 
    pipe = RAGPipeline(strategy, chunk_size, chunk_size // 10, top_k, name) 
    pipe.index(load_directory()) 
    return pipe 
 
 
with st.sidebar: 
    st.header("Pipeline settings") 
    strategy = st.selectbox("Chunking strategy", ["fixed", "sentence"]) 
    chunk_size = st.select_slider("Chunk size", options=[200, 400, 500, 800, 1000], value=500) 
    top_k = st.slider("Top-k", 1, 8, 4) 
 
tab_ask, tab_eval = st.tabs(["Ask", "Experiments"]) 
 
with tab_ask: 
    pipe = get_pipeline(strategy, chunk_size, top_k) 
    st.write(f"Indexed **{pipe.num_chunks}** chunks.") 
    question = st.text_input("Ask a question about your documents") 
    if question: 
        out = pipe.ask(question) 
        st.subheader("Answer") 
        st.write(out["answer"]) 
        st.subheader("Retrieved context") 
        for c in out["contexts"]: 
            with st.expander(f"{c['source']} #{c['chunk_id']} (score {c['score']})"): 
                st.write(c["text"]) 
 
with tab_eval: 
    st.write("Runs every combination of chunking strategy, chunk size and top-k on data/eval_questions.json.") 
    if st.button("Run experiments"): 
        with st.spinner("Running experiments..."): 
            new_df = run_experiments() 
            save_results(new_df) 
            st.session_state["results"] = new_df 
    df = st.session_state.get("results") 
    if df is None and RESULTS_FILE.exists(): 
        df = pd.read_csv(RESULTS_FILE) 
    if df is None: 
        st.info("No results yet. Click Run experiments.") 
    else: 
        st.dataframe(df, use_container_width=True) 
        best = df.sort_values(["hit_rate", "mrr"], ascending=False).iloc[0] 
        st.success(f"Best by hit rate then MRR: {best['strategy']}, chunk size {int(best['chunk_size'])}, top-k {int(best['top_k'])}") 
        metric = st.selectbox("Metric", ["hit_rate", "mrr", "context_precision", "answer_relevance", "faithfulness"]) 
        plot_df = df.assign(config=df["strategy"] + " / " + df["chunk_size"].astype(str), top_k=df["top_k"].astype(str)) 
        fig = px.bar(plot_df, x="config", y=metric, color="top_k", barmode="group", title=f"{metric} by configuration") 
        st.plotly_chart(fig, use_container_width=True) 
