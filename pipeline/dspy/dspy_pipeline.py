from __future__ import annotations

import datetime
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import dspy
import time
import threading
from generator.base_generator import Response
from pipeline.full_pipeline import BasePipeline
from retriever.base_retriever import BaseRetriever, Document
from retriever.hyperlink_retriever import HyperlinkRetriever
from retriever.faiss_retriever import FaissRetriever
from wikidump_loader.index_wikidump import WikiIndex, WikiRecord, normalize_title
import os
import dspy
from dspy.lm15 import AccessPolicy, EndpointSupport, OpenAIChatCompat, ProviderDefinition
from wikidump_loader.index_wikidump import WikiRecord, normalize_title

class RateLimitedMistralLM(dspy.LM):
    """Enforces a minimum interval between Mistral API calls and retries 429s."""
    def __init__(self, model: str, min_interval: float = 1.1, **kwargs):
        super().__init__(model=model, num_retries=6, **kwargs)
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._last_call = 0.0

    def __call__(self, *args, **kwargs):
        with self._lock:
            elapsed = time.monotonic() - self._last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_call = time.monotonic()
        return super().__call__(*args, **kwargs)

# 2. Register KCL ARC-AI with DSPy's lm15 provider registry
dspy.lm15.register_provider(
    ProviderDefinition.chat(
        AccessPolicy(
            provider="kcl_ai",
            supports=EndpointSupport(complete=True, stream=True, models=True),
            auth_modes=("bearer",),
            env_keys=("KCL_API_KEY",),
            base_url="https://ai.create.kcl.ac.uk/api/v1",
        ),
        compat=OpenAIChatCompat(max_tokens_field="max_tokens"),
        aliases=(),
    ),
    replace=True,
)

lm = RateLimitedMistralLM(
    model="kcl_ai/arc:lite",
    api_base="https://ai.create.kcl.ac.uk/api/v1",
    min_interval=2,
    temperature=0.0,
    max_tokens=1024,
)
dspy.configure(lm=lm)

RET_MAP = {
    "bm25": "fs",
    "faiss": "fd",
    "link": "fl",
}


# ==============================================================================
# 1. DSPy Signatures (Declarative Multi-Hop Steps)
# ==============================================================================
class InitialQuery(dspy.Signature):
    """Generate a concise keyword search query to find the first supporting Wikipedia article."""
    question: str = dspy.InputField()
    search_query: str = dspy.OutputField(desc="Focused keyword query for BM25/dense search")


class HopController(dspy.Signature):
    """
    Evaluate collected passages against the question:
    1. Prune distractors (false positives) that do not help answer the question.
    2. Decide whether enough evidence has been gathered to answer completely.
    3. If evidence is missing, propose a next-hop keyword query and/or Wikipedia page titles to follow.
    """
    question: str = dspy.InputField()
    collected_notes: str = dspy.InputField(desc="Numbered passages gathered so far with titles")
    available_links: list[str] = dspy.InputField(desc="Outgoing hyperlink titles from current passages")

    relevant_indices: list[int] = dspy.OutputField(
        desc="1-based indices of passages from collected_notes that are genuinely relevant (exclude false positives)"
    )
    has_enough_evidence: bool = dspy.OutputField(
        desc="True ONLY if all hops needed to answer the question are present"
    )
    next_search_query: str = dspy.OutputField(
        desc="Targeted search query for missing bridge information (empty if has_enough_evidence is True)"
    )
    target_link_titles: list[str] = dspy.OutputField(
        desc="Up to 2 exact titles from available_links that likely contain the missing hop"
    )


class SynthesizeAnswerAndSP(dspy.Signature):
    """
    Using ONLY the numbered candidate sentences:
    1. Select the exact integer sentence indices that justify the answer.
    2. Write concise step-by-step reasoning.
    3. Output the short, exact entity or phrase answering the question.
    """
    question: str = dspy.InputField()
    numbered_sentences: str = dspy.InputField(desc="Lines formatted as 'idx | Title | Sentence'")

    supporting_indices: list[int] = dspy.OutputField(
        desc="Integer indices from numbered_sentences needed to prove the answer"
    )
    reasoning: str = dspy.OutputField(desc="Step-by-step multi-hop reasoning connecting the sentences")
    answer: str = dspy.OutputField(desc="Short, exact entity or phrase answering the question")


def _build_numbered_sentences(
    records: List[WikiRecord],
    max_sents_per_doc: int = 10,
) -> Tuple[str, List[Tuple[str, int]]]:
    """
    Flattens the lead paragraph of each WikiRecord into 0-based HotpotQA sentence IDs:
    - Walks `rec.text` (list[list[str]]) until it finds the first paragraph with real body text.
    - Strips a leading duplicate title sentence (`normalize_title(s) == normalize_title(rec.title)`).
    - Emits lines formatted as `idx | Title | Sentence` and maps `idx -> (rec.title, sent_id)`.
    """
    lines: List[str] = []
    idx_map: List[Tuple[str, int]] = []

    for rec in records:
        if not rec.text:
            continue

        lead_sents: List[str] = []
        for para in rec.text:
            if not para:
                continue
            cleaned = [s.strip() for s in para if isinstance(s, str) and s.strip()]
            # Drop sentence 0 if the dump prepended the article title
            if cleaned and normalize_title(cleaned[0]) == normalize_title(rec.title):
                cleaned = cleaned[1:]
            if cleaned:
                lead_sents = cleaned
                break

        for sent_id, clean_sent in enumerate(lead_sents[:max_sents_per_doc]):
            idx = len(idx_map)
            idx_map.append((rec.title, sent_id))
            lines.append(f"{idx} | {rec.title} | {clean_sent}")

    return "\n".join(lines), idx_map

def sp_facts_parse(out,idx_map):
    sp_facts: List[List[Any]] = []
    seen_sp: Set[Tuple[str, int]] = set()
    for idx in out.supporting_indices or []:
        if 0 <= idx < len(idx_map):
            pair = idx_map[idx]
            if pair not in seen_sp:
                seen_sp.add(pair)
                sp_facts.append([pair[0], pair[1]])
    return sp_facts

# ==============================================================================
# 2. DSPy Multi-Hop Retriever & Reader Module
# ==============================================================================
class DSPyMultiHopAgent(dspy.Module):
    """
    Multi-hop retrieval & reasoning agent wrapping BM25, FAISS, and Hyperlink retrievers,
    including integrated supporting-fact sentence extraction.
    """

    def __init__(
        self,
        retrievers: Dict[str, BaseRetriever],
        wiki_index: WikiIndex,
        max_hops: int = 3,
        k_per_hop: int = 4,
    ):
        super().__init__()
        self.retrievers = retrievers  # e.g. {"fs": bm25, "fl": link}
        self.wiki_index = wiki_index
        self.max_hops = max_hops
        self.k_per_hop = k_per_hop

        # In-memory reverse map so link resolution doesn't decompress .bz2 files
        self.id_to_title: Dict[int, str] = {
            int(pid): title for title, pid in wiki_index.titles.items()
        }

        self.init_query = dspy.Predict(InitialQuery)
        self.hop_step = dspy.ChainOfThought(HopController)
        self.answer_gen = dspy.ChainOfThought(SynthesizeAnswerAndSP)


    
    def _fetch_records(self, query: str, seen_ids: Set[str]) -> List[WikiRecord]:
        """Runs active text retrievers (fs / fd) and resolves unique WikiRecords."""
        candidate_ids: List[str] = []

        if "fs" in self.retrievers and query.strip():
            hits = self.retrievers["fs"].retrieve(query=query, k=self.k_per_hop)
            candidate_ids.extend(str(h.document.id) for h in hits)

        if "fd" in self.retrievers and query.strip():
            hits = self.retrievers["fd"].retrieve(query=query, k=self.k_per_hop)
            candidate_ids.extend(str(h.document.id) for h in hits)

        records: List[WikiRecord] = []
        for doc_id in candidate_ids:
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            rec = self.wiki_index.get_by_id(int(doc_id))
            if rec is not None:
                records.append(rec)
        return records

    def _follow_links(
        self,
        current_records: List[WikiRecord],
        target_titles: List[str],
        seen_ids: Set[str],
    ) -> List[WikiRecord]:
        """Resolves LLM-selected hyperlink titles and/or HyperlinkRetriever neighbors."""
        followed: List[WikiRecord] = []

        # 1. Direct title resolution from LLM-chosen outgoing links
        for title in target_titles[:2]:
            pid = self.wiki_index.titles.get(normalize_title(title))
            if pid is not None and str(pid) not in seen_ids:
                seen_ids.add(str(pid))
                rec = self.wiki_index.get_by_id(int(pid))
                if rec is not None:
                    followed.append(rec)

        # 2. Fallback/supplement via HyperlinkRetriever graph if enabled
        if "fl" in self.retrievers and current_records and not followed:
            seed_docs = [Document(id=str(r.id)) for r in current_records[-2:]]
            hits = self.retrievers["fl"].retrieve(
                documents=seed_docs, exclude_ids=seen_ids
            )
            for h in hits[:2]:
                doc_id = str(h.document.id)
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    rec = self.wiki_index.get_by_id(int(doc_id))
                    if rec is not None:
                        followed.append(rec)

        return followed

    def _extract_available_link_titles(self, records: List[WikiRecord]) -> List[str]:
        """Extracts readable titles for outgoing links stored on WikiRecords without disk I/O."""
        titles: List[str] = []
        for rec in records:
            for link in getattr(rec, "out_links", [])[:15]:
                if isinstance(link, int) or str(link).isdigit():
                    title = self.id_to_title.get(int(link))
                    if title and title not in titles:
                        titles.append(title)
                elif isinstance(link, str) and link not in titles:
                    titles.append(link)
        return titles[:25]

    @staticmethod
    def _format_notes(records: List[WikiRecord]) -> str:
        if not records:
            return "None"
        return "\n\n".join(
            f"[{i}] Title: {r.title}\nText: {r.full_text}"
            for i, r in enumerate(records, start=1)
        )

    def forward(self, question: str) -> dspy.Prediction:
        seen_ids: Set[str] = set()
        evidence: List[WikiRecord] = []

        # Hop 0: Initial retrieval (original question + LLM keyword query)
        q0 = self.init_query(question=question).search_query
        evidence.extend(self._fetch_records(question, seen_ids))
        if q0.lower().strip() != question.lower().strip():
            evidence.extend(self._fetch_records(q0, seen_ids))

        # Iterative multi-hop loop
        for _hop in range(self.max_hops):
            notes_str = self._format_notes(evidence)
            avail_links = self._extract_available_link_titles(evidence)

            decision = self.hop_step(
                question=question,
                collected_notes=notes_str,
                available_links=avail_links,
            )

            # Prune false positives based on LLM relevance indices
            if decision.relevant_indices:
                pruned = [
                    evidence[idx - 1]
                    for idx in decision.relevant_indices
                    if 1 <= idx <= len(evidence)
                ]
                if pruned:
                    evidence = pruned

            if decision.has_enough_evidence:
                break

            # Execute next hop via hyperlinks + search query
            new_records: List[WikiRecord] = []
            if decision.target_link_titles or "fl" in self.retrievers:
                new_records.extend(
                    self._follow_links(evidence, decision.target_link_titles or [], seen_ids)
                )
            if decision.next_search_query:
                new_records.extend(
                    self._fetch_records(decision.next_search_query, seen_ids)
                )

            if not new_records:
                break
            evidence.extend(new_records)

        numbered_sents, idx_map = _build_numbered_sentences(evidence)
        out = self.answer_gen(question=question, numbered_sentences=numbered_sents)
        sp_facts = sp_facts_parse(out,idx_map)

        return dspy.Prediction(
            answer=out.answer,
            reasoning=out.reasoning,
            supporting_facts=sp_facts,
            supporting_ids=[r.id for r in evidence],
            supporting_records=evidence,
        )


# ==============================================================================
# 3. Optional BasePipeline Adapter (Drop-In Replacement for AISOPipeline)
# ==============================================================================
class DSPyPipeline(BasePipeline):
    def __init__(
        self,
        root_dir: str,
        index_path: str,
        graph_dir: str,
        faiss_index_path:str,
        device:str = "cpu",
        retriever_names: List[str] = ["bm25", "link","faiss"],
        max_hops: int = 3,
        k_per_hop: int = 4,
    ):
        base_rets = [r for r in retriever_names if r != "link"]
        super().__init__(
            root_dir=root_dir,
            index_path=index_path,
            retrievers=base_rets,
            generators=[],
        )
        self.wiki_index = WikiIndex.load(root_dir=root_dir, index_path=index_path)

        ret_dict: Dict[str, BaseRetriever] = {}
        for r_name in base_rets:
            ret_dict[RET_MAP[r_name]] = self.retrievers[r_name].retriever

        if "link" in retriever_names:
            link_ret = HyperlinkRetriever(
                graph_dir=Path(graph_dir),
                wiki_index=self.wiki_index,
            )
            link_ret.index()
            ret_dict["fl"] = link_ret
        
        if "faiss" in retriever_names:
            faiss_index = FaissRetriever(index_name_or_path=faiss_index_path,device=device)
            ret_dict["fd"] = faiss_index

        self.agent = DSPyMultiHopAgent(
            retrievers=ret_dict,
            wiki_index=self.wiki_index,
            max_hops=max_hops,
            k_per_hop=k_per_hop,
        )

    def strategy(self, query: str) -> Tuple[List[WikiRecord], Response]:
        pred = self.agent(question=query)
        clean_answer = (pred.answer or "").strip()

        resp = Response(
            id=str(uuid.uuid4()),
            created_at=datetime.datetime.now(),
            error=None if clean_answer else "missing or empty answer in DSPy prediction",
            body={
                "answer": clean_answer if clean_answer else None,
                "sp": pred.supporting_facts,
            },
            metadata={
                "score": None,
                "raw_output": f"Reasoning: {pred.reasoning}\nAnswer: {clean_answer}",
                "supporting_ids": pred.supporting_ids,
                "supporting_facts": pred.supporting_facts,
            },
        )
        return pred.supporting_records, resp