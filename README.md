# RAGScope

Evaluate and compare RAG pipelines. Choose a chunking strategy, chunk size and top-k, ask questions over your own documents, and see which setup retrieves the right passages.

## What it does
- Loads PDF, TXT and Markdown files
- Two chunking strategies: fixed-size with overlap, and sentence-based
- Embeds chunks with `all-MiniLM-L6-v2` and stores them in ChromaDB
- Retrieves the top-k chunks and answers with any OpenAI-compatible LLM (falls back to the top chunk when no API key is set)
- Runs a grid of 12 configurations (2 strategies x 3 chunk sizes x 2 top-k values) and scores each one
- Streamlit dashboard: ask questions, upload documents, compare configurations in a chart

## Architecture
```
Documents -> Loader -> Chunker -> Embedder -> ChromaDB -> Retriever -> Generator -> Answer + sources
                                                 ^
                          Evaluation over data/eval_questions.json
                          (retrieval metrics + answer metrics)
```

## Metrics
| Metric | What it measures | How it is computed |
|---|---|---|
| hit_rate | Was a relevant chunk retrieved? | Expected keywords appear in a retrieved chunk |
| mrr | How high is the first relevant chunk? | 1 / rank of the first relevant chunk |
| context_precision | Share of retrieved chunks that are relevant | Keyword match per chunk |
| answer_relevance | Is the answer related to the question? | Embedding cosine similarity |
| faithfulness | Is the answer supported by the retrieved context? | Embedding similarity to the closest chunk |

These are lightweight proxy metrics, not LLM-judge metrics like RAGAS. Without an LLM key the answer is the top retrieved chunk, so faithfulness is close to 1 by construction.

## Results
Top 5 configurations by hit rate, then MRR, on 18 questions over two public papers:

RESULTS_TABLE_PLACEHOLDER

## Quick start
```bash
git clone https://github.com/Yashika1205/ragscope.git
cd ragscope
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Put your own `.pdf`, `.txt` or `.md` files in `data/`. The reported results use two public arXiv papers (not included in this repo):
```bash
curl -L -o data/attention_paper.pdf https://arxiv.org/pdf/1706.03762
curl -L -o data/rag_paper.pdf https://arxiv.org/pdf/2005.11401
```

Run it:
```bash
python cli.py "What retriever does RAG use?"   # ask from the terminal
python -m src.experiment                        # run all 12 configs, writes results/experiment_results.csv
python -m streamlit run app.py                  # dashboard
python -m pytest tests -q                       # unit tests
```

## Configuration
Copy `.env.example` to `.env` and edit. To use a real LLM, set `LLM_API_KEY`, and for non-OpenAI providers also `LLM_BASE_URL` and `LLM_MODEL`. Never commit `.env`.

## Project structure
```
app.py                  Streamlit dashboard
cli.py                  Command line interface
src/
  config.py             Settings from .env
  loader.py             PDF / TXT / MD loading
  chunker.py            Fixed-size and sentence chunking
  embedder.py           Sentence-transformers embeddings
  store.py              ChromaDB vector store
  retriever.py          Top-k retrieval
  generator.py          LLM answer with offline fallback
  pipeline.py           RAGPipeline (index + ask)
  evaluate.py           Metrics
  experiment.py         Grid runner and CSV export
data/eval_questions.json  Questions with expected keywords
tests/                  pytest unit tests
results/                Experiment output
```

## Limitations
- Ground truth is keyword-based and the question set is small (18 questions)
- The sentence splitter is naive and can split on abbreviations such as "Dr."
- Metrics are proxies, not an LLM judge
- Without an LLM key, answers are the top retrieved chunk

## Roadmap
- RAGAS integration as an optional metric backend
- Better sentence splitting
- Hybrid (keyword + vector) retrieval and re-ranking
