# Multi-Hop-QA

Repository for the Multi-Hop QA coursework: open-domain question answering on
[HotpotQA](https://hotpotqa.github.io/), using a retriever over Wikipedia and an LLM or
extractive reader to produce answers.

## Repository layout

The code is a small framework of **retrievers**, **generators** (answer readers) and
**pipelines** that connect them. Because of limited compute, model training and GPU-heavy runs
were done in notebooks on Kaggle; the fine-tuned adapters were published to Hugging Face, and the
framework loads them from there.

| Group | Path | Contents |
|---|---|---|
| **Core framework** | `wikidump_loader/` | Builds and loads the JSON index over the 2017 Wikipedia dump (page text, sentences, links) |
| | `retriever/` | BM25 and FAISS (Pyserini prebuilt indexes), hyperlink-graph and hybrid retrievers, and the retriever factory |
| | `generator/` | Answer readers: Mistral LLM, the fine-tuned Qwen3-8B and DeBERTa LoRA readers, and off-the-shelf extractive QA models (ELECTRA, RoBERTa) used for initial testing |
| | `pipeline/` | Retrieval + reading strategies: standard BM25 (`full_pipeline.py`), `aiso/`, `dspy/` (DSPy and DSPy + Qwen), `argRAG/` and `hybrid/` |
| | `prompts/` | Versioned prompt templates (YAML) and the prompt manager |
| | `llm_calls/` | Wrapper around LiteLLM for API calls |
| **Training and GPU runs (Kaggle)** | `notebooks/` | Reader fine-tuning (`SFT_Deberta_Qwen.ipynb`), the Mistral extractor evaluation, the Kaggle DSPy + Qwen evaluation and data exploration |
| **Evaluation** | `evaluation/` | Evaluation runner, official HotpotQA scoring, retrieval metrics, statistics, ablations, case studies and plots |
| | `tests/`, `generator/tests/` | Unit tests for evaluation and the readers |
| | `splits/` | Held-out development split of train (generated, git-ignored) |
| | `runs/` | Evaluation outputs, one folder per run (`runs/fullwiki/` holds the retrieval runs) |
| **Support** | `diagnostics/` | One-off checks of the Wikipedia dump and title matching |
| | `archive/` | Superseded scripts kept for reference |
| | `setup_pyserini.bat` | Java setup for Pyserini on Windows |

### Where each model lives

| Model | Trained in | Weights | Used through |
|---|---|---|---|
| Qwen3-8B LoRA reader | `notebooks/SFT_Deberta_Qwen.ipynb` (Kaggle) | [av1s/qwen3-8b-hotpotqa-reader](https://huggingface.co/av1s/qwen3-8b-hotpotqa-reader) | `generator/qwen_generator.py`, via `--pipeline dspy-qwen` |
| DeBERTa-v3-base LoRA reader (from SQuAD2 checkpoint) | `notebooks/SFT_Deberta_Qwen.ipynb` (Kaggle) | [av1s/deberta-v3-base-squad2-lora-hotpotqa](https://huggingface.co/av1s/deberta-v3-base-squad2-lora-hotpotqa) | `generator/deberta_base.py`, via `--generator deberta` (default adapter) |
| DeBERTa-v3-base LoRA reader (from base checkpoint) | `notebooks/SFT_Deberta_Qwen.ipynb` (Kaggle) | [av1s/deberta-v3-base-lora-hotpotqa](https://huggingface.co/av1s/deberta-v3-base-lora-hotpotqa) | `--generator deberta --deberta-adapter av1s/deberta-v3-base-lora-hotpotqa` |
| AISO retrieval policy | `pipeline/aiso/run_aiso_training.py` | local checkpoint | `--pipeline aiso --aiso-checkpoint <file>` |
| Mistral Small | not trained (API) | none | `generator/llm.py` and the DSPy pipelines |

Adapters given as a Hugging Face repo id are downloaded on first use. `--deberta-adapter none`
loads the off-the-shelf `deepset/deberta-v3-base-squad2` instead, for a zero-shot comparison.

## Corpus setting

Rather than pooling our own corpus from the distractor `context` fields, as the coursework brief
suggests, we used Pyserini's **prebuilt HotpotQA index** (`beir-v1.0.0-hotpotqa.multifield` for
BM25, with a FAISS index over the same BEIR HotpotQA document ids for dense retrieval). Having a
ready, standard index for HotpotQA's Wikipedia corpus was the main reason we did not build a pooled
corpus.

This index covers the full set of HotpotQA Wikipedia introductory paragraphs. The index is fixed and was not built from questions,
answers, supporting-fact annotations or relevance labels.

The retrievers only use the **document ids** returned by Pyserini. The text for each id is looked
up in the 2017 Wikipedia dump released with HotpotQA
(`enwiki-20171001-pages-meta-current-withlinks-processed`, 5,486,212 articles in
`wikidump_index.json`) through `WikiIndex.get_by_id`. The dump also provides what the index does
not: text split into sentences, which supporting-fact prediction needs as `(title, sentence index)`,
and the inline hyperlinks used to build the hyperlink graph for the link retriever.


## Setup

These steps assume Windows and conda. GPU-only parts (the Qwen reader) run on Kaggle instead,
see [Running](#running).

### 1. Clone the repo

```bash
git clone https://github.com/Raghav2608/Multi-Hop-QA.git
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

The GPU-only packages for the Qwen reader and the SFT notebook (`unsloth`, `peft`, ...) are listed
at the bottom of `requirements.txt` and are not installed by default. This is because it is run Kaggle due to local limitations with memory, compute and storage. 

### 4. Set up Java for Pyserini

Pyserini (used for BM25 and FAISS retrieval) runs on Lucene and needs JDK 21. Run:

```bat
setup_pyserini.bat
```

This installs Temurin JDK 21 via `winget` if it isn't already installed, and sets `JAVA_HOME` and
`PYSERINI_CACHE` (default `%USERPROFILE%\.cache\pyserini`; set `CACHE_DIR` before running the
script to use another folder). Close and reopen your terminal / IDE afterwards so it picks up the
new environment variables.

### 5. Download the HotpotQA question files

Download these from the [HotpotQA homepage](https://hotpotqa.github.io/) into the repo root
(they are git-ignored):

| File | Used for |
|---|---|
| `hotpot_train_v1.1.json` | training the readers |
| `hotpot_dev_distractor_v1.json` | final evaluation on Dev (questions, answers and gold paragraphs for oracle runs) |

### 6. Download and unpack the Wikipedia dump

Download `enwiki-20171001-pages-meta-current-withlinks-processed.tar.bz2` from the
[HotpotQA Wikipedia page](https://hotpotqa.github.io/wiki-readme.html). Retrieval returns document
ids, and this dump supplies each document's text, sentence splits and hyperlinks
(see [Corpus setting](#corpus-setting)).

Unpack the outer archive **once**. The inner `wiki_XX.bz2` files stay compressed; the code reads them directly.

```bash
tar -xjf enwiki-20171001-pages-meta-current-withlinks-processed.tar.bz2
```

This produces a folder `enwiki-20171001-pages-meta-current-withlinks-processed/` containing
subfolders `AA/`, `AB/`, ... each holding `wiki_00.bz2`, `wiki_01.bz2`, ...

### 7. Create the `.env` file

Create a file called `.env` in the repo root (`Multi-Hop-QA/.env`). It is git-ignored, so each
person keeps their own paths and API keys in it.

```ini
# --- Wikipedia dump ---
# Folder produced by unpacking the dump in step 6
PP_WIKIDUMP_PATH=E:/dataset/enwiki-20171001-pages-meta-current-withlinks-processed
# JSON index mapping each Wikipedia page id to its location in the dump (built in step 8)
WIKIDUMP_JSON_INDEX_PATH=wikidump_index.json
# Folder for the hyperlink graph (built in step 8), used by the AISO and DSPy pipelines
WIKI_GRAPH_DIR=E:/dataset/hotpotqa/graph_dir

# --- BM25 (Pyserini) ---
# Where Pyserini stores downloaded prebuilt indexes
PYSERINI_CACHE=E:/dataset/hotpotqa
# Path to an already-downloaded BM25 Lucene index. If unset, the prebuilt
# "beir-v1.0.0-hotpotqa.multifield" index is downloaded into PYSERINI_CACHE on first use.
BM25_INDEX_PATH=E:/dataset/hotpotqa/lucene-inverted.beir-v1.0.0-hotpotqa.multifield.20221116.505594

# --- LLMs ---
# Mistral API key, used by the LLM generator and the DSPy pipelines
MISTRAL_API_KEY=your-key-here
# Optional: KCL ARC-AI key, only for --dspy-model kcl_ai/...
KCL_API_KEY=your-key-here
```

Use forward slashes or escaped backslashes in Windows paths.

### 8. Build the Wikipedia JSON index and the hyperlink graph (once)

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

The AISO and DSPy pipelines also need the hyperlink graph (see
[Hyperlink Graph & Retriever](#hyperlink-graph--retriever)). Build it into `WIKI_GRAPH_DIR` with:

```bash
python -m evaluation.build_eval_graph
```

This also reads the whole dump and needs a lot of RAM, but only runs once.

> **Skip both builds:** the prebuilt index and graph are in our Kaggle dataset
> [raghavbaheti/hopot-qa](https://www.kaggle.com/datasets/raghavbaheti/hopot-qa). Download them and
> point `.env` at the files:
>
> | File in the dataset | `.env` variable |
> |---|---|
> | `hotpotQA/hotpotQA/wikidump_index.json` | `WIKIDUMP_JSON_INDEX_PATH` |
> | `hotpotQA/hotpotQA/graph_dir/` (`wiki_graph.npz`, `node_ids.npy`) | `WIKI_GRAPH_DIR` |
>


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

## Extractors

Once the relevant passages are retrieved, a reader (extractor) turns them into an answer. Most
systems on the HotpotQA leaderboard use extractive span readers built on pretrained encoders such
as BERT, RoBERTa, ELECTRA or DeBERTa: they pick the answer span out of the passages, with a
separate classifier for yes/no questions. More recent work leans towards large language models,
which read the passages and generate the answer directly.

The `generator/` directory has readers of both kinds:

| File | Reader | Type | Model | Used through |
|---|---|---|---|---|
| `llm.py` | `LLMGenerator` | LLM, prompted | Mistral Small (API, via LiteLLM), versioned prompts in `prompts/` | `--generator llm` (default) |
| `qwen_generator.py` | `QwenGenerator` | LLM, fine-tuned | Qwen3-8B + LoRA ([av1s/qwen3-8b-hotpotqa-reader](https://huggingface.co/av1s/qwen3-8b-hotpotqa-reader)), 4-bit, GPU only | `--pipeline dspy-qwen` |
| `deberta_base.py` | `DebertaBase` | Extractive, fine-tuned | DeBERTa-v3-base + LoRA with span and yes/no heads ([av1s/deberta-v3-base-squad2-lora-hotpotqa](https://huggingface.co/av1s/deberta-v3-base-squad2-lora-hotpotqa)) | `--generator deberta` |
| `electra_large.py` | `ElectraLarge` | Extractive, off-the-shelf | `VMware/electra-large-mrqa` | `--generator electra` |
| `roberta_large.py` | `RobertaLarge` | Extractive, off-the-shelf | `VMware/roberta-large-mrqa` | `--generator roberta` |

The off-the-shelf extractive readers were used early on, to test the retrieval-to-answer framework
end to end before any fine-tuning. Later they served as baselines and as a check on the
fine-tuned adapters (`--deberta-adapter none` runs DeBERTa without its adapter). That is why some
readers here do not appear in the final experiments.

Every reader implements `BaseGenerator.generate(query, context)` and returns a `Response`, so any of
them can be created by name with `generator_factory` and swapped into a pipeline.


## Running

Run everything from the repo root. Scripts inside a package folder are run as modules
(`python -m evaluation.evaluate_hotpotqa`), so imports like `retriever.*` resolve. Each subsection
below matches a group of experiments in the report and says where its outputs are saved.

Every evaluator run writes `metrics.json` (EM/F1 with 95% bootstrap CIs, retrieval recall and
full-hit, error counts, latency), `breakdown.json` (bridge/comparison and difficulty),
`records.jsonl` (per-question predictions and retrieved passages), `predictions.json` (official
HotpotQA format) and `config.json`. Add `--limit 20` to any command for a quick smoke test, and
`--resume` to continue an interrupted run from its checkpoint. Runs on the official Dev set need
`--split dev --final` and are recorded in `dev_runs.jsonl`.

### Running the baselines

What is the baseline made of 
how do we run it 
Where do we run it 
Where are the results of these runs from the past? 

<!-- Three diagnostic baselines show how much external evidence helps (RQ1). All use Mistral Small
(`--generator llm`, version-one prompt, temperature 0.1) over the 7,405 Dev questions:

| Baseline | What the reader gets | Command flags | Output |
|---|---|---|---|
| Closed-book | No passages, only the question | `--k 0` | `runs/fullwiki/dev/closedbook/` |
| BM25 + LLM | Top 5 BM25 passages from the full-Wikipedia corpus | `--retriever bm25 --k 5` | `runs/fullwiki/dev/bm25_k5/` |
| Gold oracle | The gold supporting paragraphs (privileged upper reference) | `--oracle` | `runs/fullwiki/dev/oracle/` |

```bash
python -m evaluation.evaluate_hotpotqa --dev hotpot_dev_distractor_v1.json --split dev --final --k 0 --out runs/fullwiki/dev/closedbook
python -m evaluation.evaluate_hotpotqa --dev hotpot_dev_distractor_v1.json --split dev --final --retriever bm25 --k 5 --out runs/fullwiki/dev/bm25_k5
python -m evaluation.evaluate_hotpotqa --dev hotpot_dev_distractor_v1.json --split dev --final --oracle --out runs/fullwiki/dev/oracle
```

Closed-book and oracle need only `MISTRAL_API_KEY` and ran in Google Colab; BM25 also needs the
Wikipedia index and Java setup from [Setup](#setup) and ran locally. The **retrieval-depth
analysis** (top 1, 2 and 5) needs no extra run: `recall@k` and `full_hit@k` for k = 1, 2, 5 are in
`runs/fullwiki/dev/bm25_k5/metrics.json`. -->

### Running the reader-only comparison

These experiments compare readers on the same supplied context, with no retrieval, and test
how extra distractors affect them. Each reader gets the 10 distractor-setting paragraphs of
each Dev question; a secondary run on 1,000 questions compares 2 gold + 2 distractor paragraphs
with 2 gold + 8 distractors. These readers were compared but also fine-tuned on Kaggle. 

| Notebook | Readers | Platform | Output |
|---|---|---|---|
| [notebooks/SFT_Deberta_Qwen.ipynb](notebooks/SFT_Deberta_Qwen.ipynb) | DeBERTa-v3-base (pretrained and SQuAD2, with and without HotpotQA LoRA) and Qwen3-8B QLoRA: training and evaluation | Kaggle, GPU T4 | `runs/SFT_Deberta_Qwen/` |
| [notebooks/mistral_extractor_eval.ipynb](notebooks/mistral_extractor_eval.ipynb) | Mistral Small zero-shot | Kaggle, no GPU (API) | `runs/mistral_extractor_eval/` |

To run them yourself, import the notebooks into Kaggle, add `MISTRAL_API_KEY` under
**Add-ons → Secrets**, and run the SFT notebook on a T4 GPU (the Mistral notebook only calls the
API, so it needs no GPU). In the SFT notebook, `RUN_DEBERTA_TRAINING`, `RUN_QWEN_TRAINING`,
`RUN_EVALUATION` and `EVAL_MODELS` choose what runs, so the evaluation can be repeated with the
published adapters without retraining.

Both notebooks save per-question `*_responses.csv` files. To re-score them with the official
HotpotQA functions and get bootstrap CIs and paired differences without a GPU or API:

```bash
python -m evaluation.baselines rescore
```

This writes `runs/baselines/reader_baselines.{md,json}`. The distractor-sensitivity results are in
`secondary_context_comparison.csv` in each notebook's run folder.

### Running the DSPy agent evaluation

How is it ran 
Where is it ran 
Is there a kaggle notebook 
<!-- The DSPy agent is the adaptive retrieval pipeline (RQ2): a Mistral controller that searches with
BM25, follows hyperlinks (and FAISS if given), prunes the evidence, then answers and predicts
supporting facts. It needs the hyperlink graph from Setup step 8.

```bash
python -m evaluation.evaluate_hotpotqa --dev hotpot_dev_distractor_v1.json --split dev --final \
    --pipeline dspy --graph-dir <WIKI_GRAPH_DIR> --max-hops 3 --k-per-hop 4
```

`--dspy-model kcl_ai/arc:lite` switches the controller to KCL ARC-AI. The DSPy predictions
reported in the paper are in `runs/dspy/` (`preds.json`, `errors.json`). -->

### Running the DSPy-Qwen agent evaluation (Final pipeline Sample notebook)

This runs the DSPy search, then answers with the fine-tuned Qwen3-8B reader
([av1s/qwen3-8b-hotpotqa-reader](https://huggingface.co/av1s/qwen3-8b-hotpotqa-reader)) over the
selected supporting sentences. Qwen needs Linux and a CUDA GPU (Unsloth, 4-bit), so this pipeline
runs on Kaggle with [notebooks/dspy_qwen_eval_kaggle.ipynb](notebooks/dspy_qwen_eval_kaggle.ipynb).
The notebook clones this repo, installs the GPU packages, reads the prebuilt index, hyperlink graph
and FAISS index from the attached Kaggle datasets, and runs:

```bash
python -m evaluation.evaluate_hotpotqa --dev <dev.json> --split dev --final \
    --pipeline dspy-qwen --adapter-dir av1s/qwen3-8b-hotpotqa-reader --faiss-index <faiss_index>
```

- **Ready-made notebook:** [dspy-qwen-eval-kaggle](https://www.kaggle.com/code/av1sf8/dspy-qwen-eval-kaggle)
  has all the datasets already attached.
- **Datasets:** if any are missing from the notebook, attach them under **Add Input**:
  - [raghavbaheti/hopot-qa](https://www.kaggle.com/datasets/raghavbaheti/hopot-qa): Wikipedia dump, `wikidump_index.json` and hyperlink graph
  - [raghavbaheti/hotpot-faiss](https://www.kaggle.com/datasets/raghavbaheti/hotpot-faiss): FAISS index
  - [raghavbaheti/hotpot-dev-set](https://www.kaggle.com/datasets/raghavbaheti/hotpot-dev-set): HotpotQA dev set
- **API key:** add `MISTRAL_API_KEY` under **Add-ons → Secrets** rather than writing it in a cell.
> **Note:** running this locally is unlikely to work. Unsloth needs Linux and a CUDA GPU, and
> Qwen3-8B needs more GPU memory than most local machines have. 
> This also takes around 30 hours for all queries in the dev set. It would be highly recommended to only do a 5 query test run. 
> Due to this limitation, we did a run of qwen on DSPy evidence. which is detailed in the section below.

#### Reported run: Qwen on saved DSPy evidence

> **Run this only from the Kaggle notebook:**
> [dspy-qwen-eval-kaggle3fbbbc215c](https://www.kaggle.com/code/av1sf8/dspy-qwen-eval-kaggle3fbbbc215c).
> It is the notebook that produced the reported results. The datasets and the GPU are already
> attached, so open it and click **Run All**. It will not run locally, because Qwen3-8B needs
> Linux and a CUDA GPU.

**What it does:** Qwen answers each dev question using the supporting facts that DSPy had already
found (`runs/dspy/preds.json`). It does not search again, and DSPy's supporting facts are
submitted unchanged. No API key or hyperlink graph is needed.

**Where the results are:** [runs/dspy_qwen/](runs/dspy_qwen/)
- `predictions.json`: official HotpotQA format
- `metrics.json`, `breakdown.json`, `config.json`
- `records.jsonl` (about 185 MB) is gitignored because it is over GitHub's file size limit.

For reference, a copy of the notebook is in the repo at
[notebooks/dspy_evidence_qwen_kaggle.ipynb](notebooks/dspy_evidence_qwen_kaggle.ipynb). It runs this
command:

```bash
python -m evaluation.evaluate_hotpotqa --dev <dev.json> --split dev --final \
    --pipeline dspy-evidence-qwen --dspy-preds runs/dspy/preds.json \
    --adapter-dir av1s/qwen3-8b-hotpotqa-reader --root-dir <wikidump_dir> --index-path <wikidump_index.json>
```

<!-- This reruns the
DSPy search for every question.

The **fixed-evidence comparisons in the report** (DSPy → Qwen on selected sentences or retrieved
paragraphs, and Qwen on gold sentences) do not search again. They reuse the saved DSPy predictions
and come from [notebooks/dspy_qwen_fixed_evidence_kaggle.ipynb](notebooks/dspy_qwen_fixed_evidence_kaggle.ipynb)
(Kaggle, GPU T4). Attach the DSPy `preds.json` and the Qwen adapter as Kaggle inputs; the notebook
looks up each predicted supporting sentence, asks Qwen over those sentences, and scores every
condition with the official script. The reported run used the 7,026-question `preds.json` from
commit `acdf407` (`git show acdf407:runs/dspy/preds.json > preds.json`). Its outputs are in
`runs/dspy_qwen/predictions_sp/`. -->

### Comparing runs and case studies

<!-- These work on any evaluator output folder:

```bash
python -m evaluation.compare_runs pair runs/fullwiki/dev/bm25_k5 runs/fullwiki/dev/oracle   # paired bootstrap and McNemar test
python -m evaluation.cases runs/fullwiki/dev/bm25_k5 --out cases.md                           # error categories and example questions
python -m evaluation.plot_results --runs <run dirs> --out runs/figures                         # figures and a summary table
``` -->
