# Multi-Hop-QA

Repository for the Multi-Hop QA coursework: open-domain question answering on
[HotpotQA](https://hotpotqa.github.io/) (fullwiki setting), using a retriever over
Wikipedia and an LLM or extractive reader to produce answers.

## Setup

These steps assume Windows and conda.

### 1. Clone the repo

```bash
git clone <repo-url>
cd Multi-Hop-QA
```

### 2. Create the conda environment

```bash
conda create -n hotpot-nlpcw python=3.13
conda activate hotpot-nlpcw
```

### 3. Install dependencies

If you have an NVIDIA GPU, install the CUDA build of [PyTorch](https://pytorch.org/get-started/locally/)
first (otherwise `pip` installs the CPU-only build from `requirements.txt`), then:

```bash
pip install -r requirements.txt
```

### 4. Set up Java for Pyserini

Pyserini (used for BM25 retrieval) runs on Lucene and needs JDK 21. Run:

```bat
setup_pyserini.bat
```

This installs Temurin JDK 21 via `winget` if it isn't already installed and sets `JAVA_HOME`.
Close and reopen your terminal / IDE afterwards so it picks up the new environment variables.

### 5. Download and unpack the Wikipedia dump

Download `enwiki-20171001-pages-meta-current-withlinks-processed.tar.bz2` from the
[HotpotQA Wikipedia page](https://hotpotqa.github.io/wiki-readme.html).

Unpack the outer archive **once**. The inner `wiki_XX.bz2` files stay compressed; the code reads them directly.

```bash
tar -xjf enwiki-20171001-pages-meta-current-withlinks-processed.tar.bz2
```

This produces a folder `enwiki-20171001-pages-meta-current-withlinks-processed/` containing
subfolders `AA/`, `AB/`, ... each holding `wiki_00.bz2`, `wiki_01.bz2`, ...

### 6. Create the `.env` file

Create a file called `.env` in the repo root (`Multi-Hop-QA/.env`). It is git-ignored, so each
person keeps their own paths and API key in it.

```ini
# --- Wikipedia dump ---
# Folder produced by unpacking the dump in step 5
PP_WIKIDUMP_PATH=E:/dataset/enwiki-20171001-pages-meta-current-withlinks-processed
# The original .tar.bz2 (optional: only used by traverse_dataset() in main.py)
PP_WIKIDUMP_TAR_PATH=E:/dataset/enwiki-20171001-pages-meta-current-withlinks-processed.tar.bz2
# JSON index mapping each Wikipedia page id to its location in the dump (see step 7)
WIKIDUMP_JSON_INDEX_PATH=wikidump_index.json

# --- BM25 (Pyserini) ---
# Where Pyserini stores downloaded prebuilt indexes (default: ~/.cache/pyserini)
PYSERINI_CACHE=E:/dataset/hotpotqa
# Path to an already-downloaded BM25 Lucene index. If unset, the prebuilt
# "beir-v1.0.0-hotpotqa.multifield" index is downloaded into PYSERINI_CACHE on first use.
BM25_INDEX_PATH=E:/dataset/hotpotqa/lucene-inverted.beir-v1.0.0-hotpotqa.multifield.20221116.505594

# --- LLM ---
# Mistral API key, used by the LLM generator
MISTRAL_API_KEY=your-key-here
```

Use forward slashes or escaped backslashes in Windows paths.

### 7. Build the Wikipedia JSON index (once)

BM25 returns Wikipedia page ids. To fetch each page's text, the pipeline needs to know which
`wiki_XX.bz2` file and line each id is stored on. `WikiIndex.build` scans the whole dump once
and saves this mapping to `WIKIDUMP_JSON_INDEX_PATH`:

```json
{
  "url_template": "https://en.wikipedia.org/wiki?curid={id}",
  "files": ["AA/wiki_00.bz2", "AA/wiki_01.bz2", "..."],
  "ids":   {"7533751": [0, 3], "...": "..."},
  "titles": {"one night stand (1984 film)": 7533751, "...": "..."}
}
```

`ids` maps a page id to `[index into files, line number]`. Build it from the repo root with:

```bash
python -c "from dotenv import load_dotenv; load_dotenv(); import os; from wikidump_loader.index_wikidump import WikiIndex; WikiIndex.build(os.getenv('PP_WIKIDUMP_PATH'), os.getenv('WIKIDUMP_JSON_INDEX_PATH'))"
```

This is slow (it reads every file in the dump). After that, the pipeline loads the saved JSON
with `WikiIndex.load`, which is fast.

## Running

Run scripts from the repo root. For files inside a package folder, run them as modules
(e.g. `python -m retriever.hyperlink_retriever`), so imports like `retriever.*` resolve.

Run the pipeline on a single test question:

```bash
python main.py
```

Evaluate on HotpotQA dev data:

```bash
python evaluate_hotpotqa.py --dev <path-to-dev.json> --retriever bm25 --generator llm --k 10
```

Useful options: `--limit N` for a quick smoke test on N questions, `--out <dir>` for the output
directory (default `runs/<retriever>_<generator>_k<k>`). Run `python evaluate_hotpotqa.py --help`
for the full list.

## Repository layout

| Path | Contents |
|---|---|
| `retriever/` | Retrievers (BM25, FAISS, hyperlink) and the retriever factory |
| `generator/` | Answer generators: Mistral LLM and extractive readers (DeBERTa, ELECTRA, RoBERTa) |
| `pipeline/` | Retrieval + generation pipelines and the content getter that fetches page text |
| `wikidump_loader/` | Builds and loads the JSON index over the Wikipedia dump |
| `prompts/` | Versioned prompt templates (YAML) and the prompt manager |
| `llm_calls/` | Wrapper around LiteLLM for API calls |
| `notebooks/` | Exploratory data analysis |
| `runs/` | Evaluation outputs |
