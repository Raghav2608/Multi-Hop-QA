import os
import dspy
from dspy.teleprompt import BootstrapFewShot
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv
load_dotenv()
from pipeline.dspy.dspy_pipeline import DSPyMultiHopAgent
from retriever.retriever_factory import retriever_factory
from wikidump_loader.index_wikidump import WikiIndex

# 1. Configure Mistral API in DSPy
# Supported models: "mistral/mistral-small-latest", "mistral/mistral-medium-latest", "mistral/mistral-large-latest"

print("Configuring Language Model")
mistral_lm = dspy.LM(
    model="mistral/mistral-small-latest",
    temperature=0.0,
    max_tokens=512,
)
dspy.configure(lm=mistral_lm)

print("Loading your existing WikiIndex")
# 2. Load your existing WikiIndex & low-RAM retrievers (BM25 + Hyperlink)
wiki_index = WikiIndex.load(
    root_dir=os.getenv("PP_WIKIDUMP_PATH"),
    index_path=os.getenv("WIKIDUMP_JSON_INDEX_PATH"),
)

print("Initialising Retreivers")
bm25 = retriever_factory(retriever_name="bm25", prebuilt=True)
link = retriever_factory(retriever_name="link", graph_dir="graph_dir", wiki_index=wiki_index)

print("Initialising Agent")
agent = DSPyMultiHopAgent(
    retrievers={"fs": bm25, "fl": link},
    wiki_index=wiki_index,
    max_hops=3,
    k_per_hop=4,
)

print("Running Inference")
# 3. Run zero-shot inference immediately
pred = agent(question="Which magazine was started first Arthur's Magazine or First for Women?")
print("Answer:", pred.answer)
print("Retrieved Doc IDs:", pred.supporting_ids)