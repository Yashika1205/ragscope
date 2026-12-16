import streamlit as st 
 
st.set_page_config(page_title="RAGScope", layout="wide") 
st.title("RAGScope") 
st.caption("Evaluate and compare RAG pipelines: chunking strategy, chunk size and top-k.") 
 
with st.sidebar: 
    st.header("Pipeline settings") 
    strategy = st.selectbox("Chunking strategy", ["fixed", "sentence"]) 
    chunk_size = st.select_slider("Chunk size", options=[200, 400, 500, 800, 1000], value=500) 
    top_k = st.slider("Top-k", 1, 8, 4) 
 
tab_ask, tab_eval = st.tabs(["Ask", "Experiments"]) 
 
with tab_ask: 
    st.write("Question answering will go here.") 
    st.write(f"Current settings: {strategy}, chunk size {chunk_size}, top-k {top_k}") 
 
with tab_eval: 
    st.write("Experiment results will go here.") 
