from __future__ import annotations

import datetime
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import dspy

from generator.base_generator import Response
from pipeline.full_pipeline import BasePipeline
from retriever.base_retriever import BaseRetriever, Document
from retriever.hyperlink_retriever import HyperlinkRetriever
from wikidump_loader.index_wikidump import WikiIndex, WikiRecord, normalize_title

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


class SynthesizeAnswer(dspy.Signature):
    """Answer the multi-hop question concisely using ONLY the verified supporting passages."""
    question: str = dspy.InputField()
    verified_context: str = dspy.InputField()
    reasoning: str = dspy.OutputField(desc="Step-by-step multi-hop reasoning connecting the passages")
    answer: str = dspy.OutputField(desc="Short, exact entity or phrase answering the question")


class SelectSupportingSentences(dspy.Signature):
    """Select the exact 0-based sentence indices from the candidate sentences that justify the answer."""
    question: str = dspy.InputField()
    answer: str = dspy.InputField()
    numbered_sentences: str = dspy.InputField(desc="Lines formatted as 'idx | Title | Sentence'")
    selected_indices: list[int] = dspy.OutputField(
        desc="List of integer indices from numbered_sentences needed to prove the answer"
    )


def extract_sp_pairs(
    question: str,
    answer: str,
    records: List[WikiRecord],
    sp_selector: dspy.Module,
) -> List[List[Any]]:
    """
    Flattens WikiRecord.text ([paragraph][sentence]) into 0-based per-article
    sentence indices and uses DSPy to pick the exact [title, sent_id] pairs.
    """
    flat_candidates: List[tuple[str, int, str]] = []
    lines: List[str] = []

    for rec in records:
        sent_id = 0
        for para in rec.text:
            for sent in para:
                clean_sent = sent.strip()
                if clean_sent:
                    idx = len(flat_candidates)
                    flat_candidates.append((rec.title, sent_id, clean_sent))
                    lines.append(f"{idx} | {rec.title} | {clean_sent}")
                sent_id += 1

    if not flat_candidates:
        return []

    out = sp_selector(
        question=question,
        answer=answer,
        numbered_sentences="\n".join(lines),
    )

    sp_pairs: List[List[Any]] = []
    seen: set[tuple[str, int]] = set()
    for idx in out.selected_indices or []:
        if 0 <= idx < len(flat_candidates):
            title, sent_id, _ = flat_candidates[idx]
            if (title, sent_id) not in seen:
                seen.add((title, sent_id))
                sp_pairs.append([title, sent_id])

    return sp_pairs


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
        self.answer_gen = dspy.ChainOfThought(SynthesizeAnswer)
        self.sp_selector = dspy.Predict(SelectSupportingSentences)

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

        verified_context = self._format_notes(evidence)
        out = self.answer_gen(question=question, verified_context=verified_context)

        # Extract [title, sent_id] supporting facts directly inside the module
        sp_facts = extract_sp_pairs(
            question=question,
            answer=out.answer or "",
            records=evidence,
            sp_selector=self.sp_selector,
        )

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
        retriever_names: List[str] = ["bm25", "link"],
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