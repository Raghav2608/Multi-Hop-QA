from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Set, Tuple

import dspy
from dspy.teleprompt import BootstrapFewShot

from generator.base_generator import Response
from retriever.base_retriever import BaseRetriever, Document
from wikidump_loader.index_wikidump import WikiIndex, WikiRecord, normalize_title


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


# ==============================================================================
# 2. DSPy Multi-Hop Retriever & Reader Module
# ==============================================================================
class DSPyMultiHopAgent(dspy.Module):
    """
    Multi-hop retrieval & reasoning agent wrapping your BM25, FAISS, and Hyperlink retrievers.
    """

    def __init__(
        self,
        retrievers: Dict[str, BaseRetriever],
        wiki_index: WikiIndex,
        max_hops: int = 3,
        k_per_hop: int = 4,
    ):
        super().__init__()
        self.retrievers = retrievers  # e.g. {"fs": bm25, "fl": link} or {"fs": bm25, "fd": faiss, "fl": link}
        self.wiki_index = wiki_index
        self.max_hops = max_hops
        self.k_per_hop = k_per_hop

        self.init_query = dspy.Predict(InitialQuery)
        self.hop_step = dspy.ChainOfThought(HopController)
        self.answer_gen = dspy.ChainOfThought(SynthesizeAnswer)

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
            seed_docs = [Document(id=r.id) for r in current_records[-2:]]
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
        """Extracts readable titles for outgoing link IDs stored on WikiRecords."""
        titles: List[str] = []
        for rec in records:
            for link in getattr(rec, "out_links", [])[:15]:
                # If out_links stores page IDs, map to title; if strings, keep directly
                if isinstance(link, int) or str(link).isdigit():
                    target = self.wiki_index.get_by_id(int(link))
                    if target and target.title not in titles:
                        titles.append(target.title)
                elif isinstance(link, str) and link not in titles:
                    titles.append(link)
        return titles[:25]

    @staticmethod
    def _format_notes(records: List[WikiRecord]) -> str:
        if not records:
            return "None"
        return "\n\n".join(
            f"[{i}] Title: {r.title}\nText: {r.text}"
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

        return dspy.Prediction(
            answer=out.answer,
            reasoning=out.reasoning,
            supporting_ids=[r.id for r in evidence],
            supporting_records=evidence,
        )