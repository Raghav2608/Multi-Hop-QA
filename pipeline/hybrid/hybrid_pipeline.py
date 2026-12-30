from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple
import dspy
import torch

from pipeline.aiso.aiso_agent import AISOAgent
from retriever.base_retriever import BaseRetriever, Document
from wikidump_loader.index_wikidump import WikiIndex, WikiRecord, normalize_title
from pipeline.dspy.dspy_pipeline import InitialQuery, HopController


class SynthesizeAnswer(dspy.Signature):
    """Answer the multi-hop question concisely using ONLY the verified supporting passages."""
    question: str = dspy.InputField()
    verified_context: str = dspy.InputField()
    candidate_extractive_span: str = dspy.InputField(desc="Span extracted by neural reader (may be [NONE])")
    reasoning: str = dspy.OutputField(desc="Step-by-step multi-hop reasoning connecting the passages")
    answer: str = dspy.OutputField(desc="Short, exact entity or phrase answering the question")


# ==============================================================================
# 2. Hybrid AISO + DSPy Multi-Hop Agent
# ==============================================================================
class HybridAISODSPyAgent(dspy.Module):
    """
    Combines AISO's trained neural belief scorer & span extractors with DSPy + Mistral.
    """

    def __init__(
        self,
        retrievers: Dict[str, BaseRetriever],
        wiki_index: WikiIndex,
        aiso_agent: Optional[AISOAgent] = None,
        max_hops: int = 3,
        k_per_hop: int = 4,
    ):
        super().__init__()
        self.retrievers = retrievers
        self.wiki_index = wiki_index
        self.aiso_agent = aiso_agent
        self.max_hops = max_hops
        self.k_per_hop = k_per_hop

        # Fast in-memory ID -> title map (avoids decompressing .bz2 files for link titles)
        self.id_to_title: Dict[int, str] = {
            int(pid): title for title, pid in wiki_index.titles.items()
        }

        if self.aiso_agent is not None:
            self.aiso_agent.eval()

        self.init_query = dspy.Predict(InitialQuery)
        self.hop_step = dspy.ChainOfThought(HopController)
        self.answer_gen = dspy.ChainOfThought(SynthesizeAnswer)

    # --------------------------------------------------------------------------
    # AISO Neural Scoring & Span Extraction Helpers
    # --------------------------------------------------------------------------
    @torch.no_grad()
    def _neural_score_and_filter(
        self, question: str, records: List[WikiRecord]
    ) -> Tuple[List[WikiRecord], Dict[str, float]]:
        """
        Uses AISO's `belief_encoder` + `belief_scorer` to score every passage against [NONE].
        Drops passages scoring below [NONE] (falling back to top-2 if all are below threshold).
        """
        if self.aiso_agent is None or not records:
            return records, {}

        device = next(self.aiso_agent.parameters()).device
        scores: Dict[str, float] = {}
        accepted: List[WikiRecord] = []

        # Score in chunks of `max_passages` so every passage is evaluated cleanly
        chunk_size = self.aiso_agent.max_passages
        for start in range(0, len(records), chunk_size):
            chunk = records[start : start + chunk_size]
            text, kept = self.aiso_agent.format_belief_input(question, chunk)
            inputs = self.aiso_agent.tokenizer(
                text,
                max_length=self.aiso_agent.max_len,
                truncation=True,
                return_tensors="pt",
            ).to(device)

            hidden = self.aiso_agent.belief_encoder(**inputs).last_hidden_state[0]
            input_ids = inputs["input_ids"][0]

            none_pos = (input_ids == self.aiso_agent.none_token_id).nonzero(as_tuple=True)[0][0]
            threshold = self.aiso_agent.belief_scorer(hidden[none_pos]).item()
            sop_positions = (input_ids == self.aiso_agent.sop_token_id).nonzero(as_tuple=True)[0]

            for idx, pos in enumerate(sop_positions):
                if idx >= len(kept):
                    break
                rec = kept[idx]
                rel_score = self.aiso_agent.belief_scorer(hidden[pos]).item() - threshold
                scores[rec.id] = rel_score
                if rel_score > 0.0:
                    accepted.append(rec)

        # Fallback: keep top-2 highest-scoring passages if none beat [NONE] yet
        if not accepted:
            ranked = sorted(records, key=lambda r: scores.get(r.id, -999.0), reverse=True)
            return ranked[:2], scores

        accepted.sort(key=lambda r: scores[r.id], reverse=True)
        return accepted[: self.aiso_agent.max_passages], scores

    @torch.no_grad()
    def _neural_extract_spans(
        self, question: str, evidence: List[WikiRecord]
    ) -> Tuple[str, str]:
        """
        Runs AISO's `policy_encoder` span heads (`qa_outputs` and `sparse_query_outputs`)
        to extract:
          1. `answer_span` (u_o): candidate answer span (or "[NONE]")
          2. `query_span` (u_s): candidate bridge query span (or "[NONE]")
        """
        if self.aiso_agent is None or not evidence:
            return "[NONE]", "[NONE]"

        device = next(self.aiso_agent.parameters()).device
        text, _ = self.aiso_agent.format_belief_input(question, evidence)
        inputs = self.aiso_agent.tokenizer(
            text,
            max_length=self.aiso_agent.max_len,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        policy_hidden = self.aiso_agent.policy_encoder(**inputs).last_hidden_state[0]
        input_ids = inputs["input_ids"][0]
        none_pos = int((input_ids == self.aiso_agent.none_token_id).nonzero(as_tuple=True)[0][0].item())

        qa_logits = self.aiso_agent.qa_outputs(policy_hidden)
        answer_span, _ = self.aiso_agent._extract_span(qa_logits, input_ids, none_pos)

        s_logits = self.aiso_agent.sparse_query_outputs(policy_hidden)
        query_span, _ = self.aiso_agent._extract_span(s_logits, input_ids, none_pos)

        return answer_span, query_span

    # --------------------------------------------------------------------------
    # Retrieval & Link Helpers
    # --------------------------------------------------------------------------
    def _fetch_records(self, query: str, seen_ids: Set[str]) -> List[WikiRecord]:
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
        followed: List[WikiRecord] = []

        for title in target_titles[:2]:
            pid = self.wiki_index.titles.get(normalize_title(title))
            if pid is not None and str(pid) not in seen_ids:
                seen_ids.add(str(pid))
                rec = self.wiki_index.get_by_id(int(pid))
                if rec is not None:
                    followed.append(rec)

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
        titles: List[str] = []
        for rec in records:
            for link in getattr(rec, "out_links", [])[:15]:
                if isinstance(link, int) or str(link).isdigit():
                    t = self.id_to_title.get(int(link))
                    if t and t not in titles:
                        titles.append(t)
                elif isinstance(link, str) and link not in titles:
                    titles.append(link)
        return titles[:25]

    @staticmethod
    def _format_notes(records: List[WikiRecord], scores: Dict[str, float]) -> str:
        if not records:
            return "None"
        blocks = []
        for i, r in enumerate(records, start=1):
            score_tag = f" (Belief Score: {scores[r.id]:+.2f})" if r.id in scores else ""
            blocks.append(f"[{i}] Title: {r.title}{score_tag}\nText: {r.full_text if hasattr(r, 'full_text') else r.text}")
        return "\n\n".join(blocks)

    # --------------------------------------------------------------------------
    # Forward Loop
    # --------------------------------------------------------------------------
    def forward(self, question: str) -> dspy.Prediction:
        seen_ids: Set[str] = set()
        evidence: List[WikiRecord] = []
        all_scores: Dict[str, float] = {}

        # Hop 0: Initial retrieval
        q0 = self.init_query(question=question).search_query
        raw_hits = self._fetch_records(question, seen_ids)
        if q0.lower().strip() != question.lower().strip():
            raw_hits.extend(self._fetch_records(q0, seen_ids))

        # Score & filter Hop 0 passages using AISO's belief scorer
        evidence, scores = self._neural_score_and_filter(question, raw_hits)
        all_scores.update(scores)

        candidate_answer_span = "[NONE]"

        # Iterative multi-hop loop
        for _hop in range(self.max_hops):
            # Extract candidate answer span (u_o) and bridge query span (u_s)
            candidate_answer_span, bridge_span = self._neural_extract_spans(question, evidence)

            notes_str = self._format_notes(evidence, all_scores)
            avail_links = self._extract_available_link_titles(evidence)

            decision = self.hop_step(
                question=question,
                collected_notes=notes_str,
                available_links=avail_links,
                extracted_bridge_span=bridge_span,
            )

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

            # Execute next hop combining LLM query/links + AISO extracted bridge span
            new_raw: List[WikiRecord] = []
            if decision.target_link_titles or "fl" in self.retrievers:
                new_raw.extend(
                    self._follow_links(evidence, decision.target_link_titles or [], seen_ids)
                )

            queries_to_run = []
            if decision.next_search_query and decision.next_search_query.strip():
                queries_to_run.append(decision.next_search_query.strip())
            if bridge_span != "[NONE]" and bridge_span.lower() not in {q.lower() for q in queries_to_run}:
                queries_to_run.append(bridge_span)

            for q in queries_to_run:
                new_raw.extend(self._fetch_records(q, seen_ids))

            if not new_raw:
                break

            # Score newly retrieved passages together with existing evidence via belief_scorer
            evidence, scores = self._neural_score_and_filter(question, evidence + new_raw)
            all_scores.update(scores)

        # Final span extraction + Mistral synthesis
        candidate_answer_span, _ = self._neural_extract_spans(question, evidence)
        verified_context = self._format_notes(evidence, all_scores)

        out = self.answer_gen(
            question=question,
            verified_context=verified_context,
            candidate_extractive_span=candidate_answer_span,
        )

        return dspy.Prediction(
            answer=out.answer,
            extractive_span=candidate_answer_span,
            reasoning=out.reasoning,
            supporting_ids=[r.id for r in evidence],
            supporting_records=evidence,
            belief_scores=all_scores,
        )