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
conda create -n hotpot-nlpcw python=3.12
conda activate hotpot-nlpcw
```

### 3. Install dependencies

If you have an NVIDIA GPU, install the CUDA build of [PyTorch](https://pytorch.org/get-started/locally/)
first (otherwise `pip` installs the CPU-only build from `requirements.txt`), then:

```bash
pip install -r requirements.txt
```

The GPU-only packages for the Qwen reader and the SFT notebook (`unsloth`, `peft`, ...) are listed
at the bottom of `requirements.txt` and are not installed by default. We ran these on Kaggle because of local memory and GPU limits. 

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

```bash
python -c "from dotenv import load_dotenv; load_dotenv(); import os; from wikidump_loader.index_wikidump import WikiIndex; WikiIndex.build(os.environ['PP_WIKIDUMP_PATH'], os.environ['WIKIDUMP_JSON_INDEX_PATH'])"
```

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

```mermaid
flowchart TD
    %% Build pipeline (top row)
    A["HotpotQA dump (.bz2)"] --> B["WikiIndex"]
    B --> C["build_hyperlink_graph"]
    C --> D["wiki_graph.npz + node_ids.npy"]

    %% Retrieval pipeline (bottom row)
    E["seed documents"] --> F["HyperlinkRetriever"]
    D --> F
    F --> G["1-hop neighbours"]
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


## Running the evaluations

Run the commands below from the repository root. The examples use `hotpot_dev_distractor_v1.json` in the root; replace the path if your data is elsewhere. Commands are on single lines so they also work in PowerShell. Use a new output directory for a new run to avoid overwriting the submitted results.

```bash
python -m evaluation.evaluate_hotpotqa --help
```

For smoke tests and configuration changes, first create a held-out training split:

```bash
python -m evaluation.baselines split --train hotpot_train_v1.1.json
python -m evaluation.evaluate_hotpotqa --dev splits/train_heldout.json --split train_heldout --k 0 --limit 5 --out runs/reproduce/smoke_closedbook
```

The official Dev set requires `--split dev --final`. Each Dev run is logged in `dev_runs.jsonl`.

### Diagnostic baselines

All three use Mistral Small. Closed-book receives only the question; BM25 receives the top five retrieved passages; oracle receives the gold supporting paragraphs. Closed-book and oracle were run in Colab, and BM25 locally. The first and third commands do not need the Wikipedia index or Java.

```bash
python -m evaluation.evaluate_hotpotqa --dev hotpot_dev_distractor_v1.json --split dev --final --k 0 --out runs/reproduce/closedbook
python -m evaluation.evaluate_hotpotqa --dev hotpot_dev_distractor_v1.json --split dev --final --retriever bm25 --k 5 --out runs/reproduce/bm25_k5
python -m evaluation.evaluate_hotpotqa --dev hotpot_dev_distractor_v1.json --split dev --final --oracle --out runs/reproduce/oracle
```

The submitted results are in `runs/fullwiki/dev/{closedbook,bm25_k5,oracle}/`. Retrieval-depth results at k=1, 2 and 5 are already in the BM25 `metrics.json` (`recall@k` and `full_hit@k`); no extra API calls are needed to read them.

### Reader-only evaluation and fine-tuning

These experiments supply the question-specific HotpotQA context rather than searching Wikipedia. The full comparison uses ten paragraphs; the distractor ablation compares four and ten paragraphs on the same 1,000 questions.

| Notebook | Platform | Results |
|---|---|---|
| [SFT_Deberta_Qwen.ipynb](notebooks/SFT_Deberta_Qwen.ipynb) | Kaggle T4 | `runs/SFT_Deberta_Qwen/` |
| [mistral_extractor_eval.ipynb](notebooks/mistral_extractor_eval.ipynb) | Kaggle, Mistral API | `runs/mistral_extractor_eval/` |

Import the notebooks into Kaggle and enable internet access. Add `MISTRAL_API_KEY` in Kaggle Secrets for the Mistral notebook. In the SFT notebook, `RUN_DEBERTA_TRAINING`, `RUN_QWEN_TRAINING`, `RUN_EVALUATION` and `EVAL_MODELS` control training and evaluation. Published adapters are listed above. To rescore the saved reader responses without training or API calls:

```bash
python -m evaluation.baselines rescore
```

The output is `runs/baselines/reader_baselines.md` and `.json`. Distractor results are in `secondary_context_comparison.csv` in the respective run folders.

To evaluate the fine-tuned DeBERTa reader with open BM25 retrieval instead of supplied context:

```bash
python -m evaluation.evaluate_hotpotqa --dev hotpot_dev_distractor_v1.json --split dev --final --generator deberta --k 5 --out runs/reproduce/bm25_deberta
```

Use `--deberta-adapter none` for the SQuAD2 model without HotpotQA adaptation, or `--deberta-adapter av1s/deberta-v3-base-lora-hotpotqa` for the adapter trained from the base model. ELECTRA and RoBERTa are also available through `--generator electra` and `--generator roberta`.

### DSPy adaptive retrieval

To run the DSPy pipeline over the dev set use this [dspy-agent](https://www.kaggle.com/code/raghavbaheti/dspy-agent-run) notebook on kaggle, replace the api keys in the first cell with your own
```python
import os
# ======== SET-API-KEYS ==========
os.environ["KCL_API_KEY"] = "your kcl arc key"
os.environ["MISTRAL_API_KEY"] = "your mistral api key"
```
DSPy uses BM25 and hyperlink traversal by default. Passing `--faiss-index` adds dense retrieval. Set the Wikipedia paths and `WIKI_GRAPH_DIR` in `.env` first. The FAISS directory must contain `index` and `docid`; the compressed index is available in the [Kaggle FAISS dataset](https://www.kaggle.com/datasets/raghavbaheti/hotpot-faiss). The index builder is `retriever/build_quantized_faiss.py` (its default output is `/kaggle/temp/hotpotqa_bge_pq`).

```bash
python -m evaluation.evaluate_hotpotqa --dev hotpot_dev_distractor_v1.json --split dev --final --pipeline dspy --max-hops 3 --k-per-hop 4 --dspy-model mistral/mistral-small-latest --out runs/reproduce/dspy
```

For three-channel retrieval append `--faiss-index /path/to/faiss_directory`. For KCL ARC Lite use `--dspy-model kcl_ai/arc:lite` and set `KCL_API_KEY`. The evaluator uses a 2,048-token controller output limit and defaults to a 10-second minimum API interval; adjust `--min-interval` to suit the API account. The original DSPy predictions are in `runs/dspy/preds.json`, with errors in `runs/dspy/errors.json` and retrieval-channel ablation predictions in `runs/dspy/ablations/`. The CLI supports BM25+links and all three channels; it does not expose every saved two-channel ablation combination. The command above is the current evaluator entry point, not a guarantee of the exact historical controller settings.

### DSPy + Qwen: live retrieval

The live pipeline searches with DSPy and passes selected supporting sentences to the fine-tuned Qwen reader. Run [dspy_qwen_eval_kaggle.ipynb](notebooks/dspy_qwen_eval_kaggle.ipynb) on a Linux CUDA GPU, with internet access and the Mistral secret. Attach the Wikipedia, FAISS and Dev datasets listed below. The notebook is also available [on Kaggle](https://www.kaggle.com/code/av1sf8/dspy-qwen-eval-kaggle).

```bash
python -m evaluation.evaluate_hotpotqa --dev hotpot_dev_distractor_v1.json --split dev --final --pipeline dspy-qwen --adapter-dir av1s/qwen3-8b-hotpotqa-reader --faiss-index /path/to/faiss_directory --limit 5 --out runs/reproduce/dspy_qwen_smoke
```

Remove `--limit 5` for a full run. Live retrieval is expensive; the reported final evaluation below reuses the DSPy evidence instead.

### Final evaluation: Qwen on DSPy evidence

Use [dspy_evidence_qwen_kaggle.ipynb](notebooks/dspy_evidence_qwen_kaggle.ipynb), or the [Kaggle notebook used for the reported run](https://www.kaggle.com/code/av1sf8/dspy-qwen-eval-kaggle3fbbbc215c). Enable a CUDA GPU and internet access. Attach:

- [Wikipedia dump and index](https://www.kaggle.com/datasets/raghavbaheti/hopot-qa)
- [HotpotQA Dev set](https://www.kaggle.com/datasets/raghavbaheti/hotpot-dev-set)
- [FAISS index](https://www.kaggle.com/datasets/raghavbaheti/hotpot-faiss) (live retrieval only)

The final run uses `hotpot_dev_fullwiki_v1.json` from the Dev dataset, as recorded in `runs/dspy_qwen/config.json`. Qwen reads DSPy's saved supporting sentences and does not retrieve documents or predict supporting facts independently. No API key, FAISS index or hyperlink graph is needed for this evaluation, but the Wikipedia dump and JSON index are required.

```bash
python -m evaluation.evaluate_hotpotqa --dev hotpot_dev_fullwiki_v1.json --split dev --final --pipeline dspy-evidence-qwen --dspy-preds runs/dspy/preds.json --adapter-dir av1s/qwen3-8b-hotpotqa-reader --out runs/reproduce/dspy_evidence_qwen
```

Set the Wikipedia paths in `.env` or pass `--root-dir` and `--index-path`. The submitted final results are in `runs/dspy_qwen/` (`metrics.json`, `breakdown.json`, `predictions.json`, `config.json`). The large per-question records file is not committed.

### AISO (preliminary work)

The implementation remains in `pipeline/aiso/`. Evaluation requires a trained local policy checkpoint and the hyperlink graph; it was not part of the final comparison.

```bash
python -m evaluation.evaluate_hotpotqa --dev splits/train_heldout.json --split train_heldout --pipeline aiso --aiso-checkpoint /path/to/checkpoint.pt --limit 5 --out runs/reproduce/aiso_smoke
```

### Checkpoints, ablations and analysis

Each completed evaluator run writes `metrics.json`, `breakdown.json`, `records.jsonl`, `predictions.json` and `config.json`. Interrupted runs keep `checkpoint.sqlite3`. Repeat the same command with the same output directory and settings, adding `--resume` (and `--retry-errors` to retry failed questions). Use separate directories when changing settings.

For additional standard-pipeline ablations, create a YAML file with `defaults` and an `experiments` list. The example in `archive/experiments.example.yaml` shows the format; remove its v2 prompt experiment because `prompts/meta/v2.yaml` is empty. Run on held-out training questions first:

```bash
python -m evaluation.run_experiments archive/experiments.example.yaml --data splits/train_heldout.json --dry-run
```

After adjusting the YAML, remove `--dry-run` to execute it. The runner saves each repeat in `runs/<split>/<name>/seed<i>/`. It handles standard retrieval/reader experiments, not adaptive DSPy ablations.

To compare saved runs, export cases, plot results or score official-format predictions:

```bash
python -m evaluation.compare_runs pair runs/fullwiki/dev/bm25_k5 runs/fullwiki/dev/oracle
python -m evaluation.cases runs/fullwiki/dev/bm25_k5 --out cases.md
python -m evaluation.plot_results --runs runs/fullwiki/dev/closedbook runs/fullwiki/dev/bm25_k5 runs/fullwiki/dev/oracle --out runs/figures
python -m evaluation.hotpot_official runs/dspy/preds.json hotpot_dev_distractor_v1.json
```

Paired comparisons need per-question records for both runs. The comparison utility also reads `records.jsonl.gz`, used for the large BM25 output. Official scoring needs the matching gold question file.

### Tests

```bash
python -m unittest evaluation.test_base_evaluator tests.test_evaluation tests.test_api_retry
```

These cover evaluator scoring and checkpoint/retry behaviour. Model and retrieval runs additionally need the dependencies and data described above.
