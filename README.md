# Multi-Hop-QA

Repository for the Multi-Hop QA coursework: open-domain question answering on
[HotpotQA](https://hotpotqa.github.io/), using a retriever over Wikipedia and an LLM or
extractive reader to produce answers.

### Corpus setting

Retrieval runs over the **full-Wikipedia (fullwiki) setting**: the complete 2017 Wikipedia dump
released with HotpotQA (`enwiki-20171001-pages-meta-current-withlinks-processed`, 5,486,212
articles in `wikidump_index.json`), with BM25 served from Pyserini's prebuilt
`beir-v1.0.0-hotpotqa.multifield` index over the same dump.

This is **not** the pooled HotpotQA retrieval corpus suggested in the coursework brief (the
deduplicated paragraphs from the distractor `context` fields of train and Dev). The pooled
paragraphs come from this same dump, so the full-Wikipedia corpus contains all of them, including
every gold paragraph, plus several million extra articles. Retrieval is therefore harder than in
the pooled setting. The corpus was fixed before any experiment and built without questions,
answers, supporting-fact annotations or relevance labels.

The reader-only baselines in `runs/` (from the Kaggle notebooks) are a separate setting: the
reader is given the 10 distractor paragraphs of each question, so they measure reading with good
context, not retrieval.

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


## Hyperlink Graph & Retriever

The hyperlink retriever performs multi-hop retrieval by following Wikipedia links. Given a set of seed articles (for example, the top results from a first-hop text retriever), it returns the articles they link to. The links come from the HotpotQA Wikipedia dump (`enwiki-20171001-pages-meta-current-withlinks-processed`).

### How it works

```
HotpotQA dump (.bz2)  ──►  WikiIndex  ──►  build_hyperlink_graph  ──►  wiki_graph.npz + node_ids.npy
                                                                              │
                          seed documents  ──►  HyperlinkRetriever  ◄──────────┘
                                                      │
                                              1-hop neighbours
```

#### 1. Link extraction (`WikiRecord.out_links`)

In this dump, links are stored **inline** in each record's `text` field as HTML anchors, for example:

```
Anarchism is a <a href="political%20philosophy">political philosophy</a> that ...
```

`WikiRecord.out_links` scans every sentence of every paragraph with a regex and returns the unique link targets. Each target goes through `normalize_title`, which:

1. strips any `#section` anchor,
2. URL-decodes the href (`%20` → space, `%28` → `(`),
3. replaces underscores with spaces,
4. strips whitespace and lowercases.

`WikiIndex.build` applies the same `normalize_title` to every article title when it builds the `titles` lookup. Because both sides are normalised the same way, link targets and titles can be matched by direct dictionary lookup, even though raw hrefs often differ from the real title in case or encoding.

> The same inline anchors also appear in `text`, so `WikiRecord.full_text` strips the `<a>` tags before text is used for indexing or embedding.

#### 2. Graph construction (`build_hyperlink_graph`)

The graph is a directed adjacency matrix in SciPy CSR format, where an edge `u → v` means article `u` links to article `v`.

- Nodes are article ids, sorted ascending. Matrix row/column `i` corresponds to `node_ids[i]`.
- For each record, each link target is looked up in `title_to_idx` (normalised title → node index).
- Skipped: red links and links to pages not in the dump or corpus, self-loops, and duplicate edges.
- If `corpus_ids` is given, the graph is restricted to those articles. Otherwise it covers the whole dump.

Two files are written to `graph_dir`:

| File | Contents |
|---|---|
| `wiki_graph.npz` | CSR adjacency matrix (`uint8`, shape `n × n`) |
| `node_ids.npy` | Sorted article ids (`int64`), mapping matrix index → article id |

Building iterates over every record in the dump (thousands of compressed files), so it is slow. It only needs to be done once.

#### 3. Retrieval (`WikiHyperlinkGraph.expand_hop`)

At load time the retriever keeps both the adjacency matrix and its transpose in CSR form. Out-neighbours of a node are read directly from `indices[indptr[i]:indptr[i+1]]`, and in-neighbours (articles that link *to* it) from the transpose.

`expand_hop(seed_results, include_in_links=False, exclude_ids=None)`:

1. Maps each seed document id to a node index. Seeds not in the graph are ignored.
2. Collects each seed's out-neighbours, plus in-neighbours if `include_in_links=True`.
3. Returns each newly discovered article once, as a `RetrievalResult` with `score=0.0`.
4. Seeds and anything in `exclude_ids` are never returned.

Scores are `0.0` because graph traversal is unweighted. Ranking the expanded candidates (for example with a text retriever or re-ranker) is a separate step.

### Usage

```python
from pathlib import Path
from wikidump_loader.index_wikidump import WikiIndex
from retriever.hyperlink_retriever import HyperlinkRetriever

index = WikiIndex.load(DUMP_DIR, INDEX_PATH)           # or WikiIndex.build(...) the first time
retriever = HyperlinkRetriever(graph_dir=Path("graph_dir"), wiki_index=index)

retriever.index()   # loads the graph from graph_dir, or builds it on first run
neighbours = retriever._retrieve(seed_documents)       # seeds: list[Document] or list[RetrievalResult]
```

Document ids are strings (for example `"12"`), matching `node_ids`.

### Notes and limitations

- **Rebuilding.** `index()` skips the build if `wiki_graph.npz` and `node_ids.npy` already exist. Delete both files from `graph_dir` to force a rebuild, for example after changing link extraction or normalisation.
- **Unresolved links.** Links to redirects and to pages not in the dump cannot be matched by title and are dropped. After normalisation this is a small share of links.
- **Casefolding collisions.** Lowercasing makes a very small number of distinct titles collide, and the later one wins in the `titles` map.
- **Hop scope.** `expand_hop` is a single hop. For multiple hops, feed the output back in as seeds, passing earlier results in `exclude_ids` to avoid revisiting articles.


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

## Baseline metrics

```bash
python -m evaluation.baselines rescore                                  # re-score the notebook runs in runs/ (no GPU/API needed)
python -m evaluation.baselines split --train hotpot_train_v1.1.json     # cut train_fit.json / train_heldout.json into splits/
python -m evaluation.baselines commands --dev hotpot_dev_distractor_v1.json
```

`rescore` re-scores every `runs/*/predictions/*_responses.csv` with the official HotpotQA functions and writes
`runs/baselines/reader_baselines.{md,json}` (EM/F1 with 95% bootstrap CIs, yes/no vs span, paired significance).
These are reader-only runs on the 10 distractor paragraphs (see [Corpus setting](#corpus-setting)).
`split` makes the held-out slice of train used for development decisions, and `commands` prints the
evaluation commands for the LLM baselines over the full-Wikipedia corpus (closed-book, BM25 + LLM, oracle).
The Dev file is only read for its questions and answers; retrieval always searches the full-Wikipedia corpus.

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
