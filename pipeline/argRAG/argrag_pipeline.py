from __future__ import annotations

import datetime
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

import dspy
from dspy.lm15 import AccessPolicy, EndpointSupport, OpenAIChatCompat, ProviderDefinition

from generator.base_generator import Response
from pipeline.dspy.dspy_pipeline import (
    HopController,
    InitialQuery,
    RET_MAP,
    RateLimitedMistralLM,
    SynthesizeAnswerAndSP,
    _build_numbered_sentences,
    sp_facts_parse,
)
from pipeline.full_pipeline import BasePipeline
from retriever.base_retriever import BaseRetriever, Document
from retriever.faiss_retriever import FaissRetriever
from retriever.hyperlink_retriever import HyperlinkRetriever
from wikidump_loader.index_wikidump import WikiIndex, WikiRecord, normalize_title


# ==============================================================================
# 1. DSPy Provider & LM Setup
# ==============================================================================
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


class ArgumentClassifier(dspy.Signature):
    """
    Given two pieces of evidence (or an evidence passage and a question/claim),
    classify whether argument_1 attacks (contradicts), supports, or is irrelevant
    to argument_2.
    """

    argument_1: str = dspy.InputField(desc="argument 1 (source passage)")
    argument_2: str = dspy.InputField(desc="argument 2 (target question/claim or passage)")
    classification: Literal["attacks", "supports", "irrelevant"] = dspy.OutputField(
        desc="classification"
    )


# ==============================================================================
# 2. Quadratic Energy (QE) Gradual Semantics with RK4 Solver
# ==============================================================================
def _qe_h(x: float) -> float:
    """Squashing function h(x) = max(x, 0)^2 / (1 + max(x, 0)^2)."""
    pos = max(x, 0.0)
    sq = pos * pos
    return sq / (1.0 + sq)


def solve_qbaf_qe_rk4(
    nodes: List[str],
    sup_edges: Dict[str, Set[str]],
    att_edges: Dict[str, Set[str]],
    base_scores: Optional[Dict[str, float]] = None,
    step_size: float = 0.1,
    tol: float = 1e-3,
    max_steps: int = 200,
) -> Dict[str, float]:
    """
    Computes final argument strengths under Quadratic Energy (QE) gradual
    semantics using the classical 4th-order Runge-Kutta (RK4) solver.
    """
    if not nodes:
        return {}

    beta = {n: (base_scores.get(n, 0.5) if base_scores else 0.5) for n in nodes}
    sigma = dict(beta)

    def derivatives(state: Dict[str, float]) -> Dict[str, float]:
        derivs: Dict[str, float] = {}
        for a in nodes:
            energy = sum(state.get(b, 0.0) for b in sup_edges.get(a, ())) - sum(
                state.get(b, 0.0) for b in att_edges.get(a, ())
            )
            b_a = beta[a]
            target = b_a + (1.0 - b_a) * _qe_h(energy) - b_a * _qe_h(-energy)
            derivs[a] = target - state[a]
        return derivs

    for _ in range(max_steps):
        k1 = derivatives(sigma)
        s2 = {n: sigma[n] + 0.5 * step_size * k1[n] for n in nodes}
        k2 = derivatives(s2)
        s3 = {n: sigma[n] + 0.5 * step_size * k2[n] for n in nodes}
        k3 = derivatives(s3)
        s4 = {n: sigma[n] + step_size * k3[n] for n in nodes}
        k4 = derivatives(s4)

        max_delta = 0.0
        next_sigma: Dict[str, float] = {}
        for n in nodes:
            val = sigma[n] + (step_size / 6.0) * (k1[n] + 2.0 * k2[n] + 2.0 * k3[n] + k4[n])
            val = min(1.0, max(0.0, val))
            max_delta = max(max_delta, abs(val - sigma[n]))
            next_sigma[n] = val

        sigma = next_sigma
        if max_delta < tol:
            break

    return sigma


# ==============================================================================
# 3. ArgRAG Multi-Hop DSPy Agent
# ==============================================================================
class ArgRAGMultiHopAgent(dspy.Module):
    """
    Multi-hop retrieval & reasoning agent integrating ArgRAG (QBAF construction,
    two-stage relation annotation, irrelevant evidence pruning, and QE gradual
    semantics via RK4) with BM25, FAISS, and Hyperlink retrievers.
    """

    def __init__(
        self,
        retrievers: Dict[str, BaseRetriever],
        wiki_index: WikiIndex,
        max_hops: int = 3,
        k_per_hop: int = 4,
        qe_threshold: float = 0.60,
        base_score: float = 0.5,
        max_ev_for_pairwise: int = 6,
    ):
        super().__init__()
        self.retrievers = retrievers
        self.wiki_index = wiki_index
        self.max_hops = max_hops
        self.k_per_hop = k_per_hop
        self.qe_threshold = qe_threshold
        self.base_score = base_score
        self.max_ev_for_pairwise = max_ev_for_pairwise

        # In-memory reverse map so link resolution doesn't decompress .bz2 files
        self.id_to_title: Dict[int, str] = {
            int(pid): title for title, pid in wiki_index.titles.items()
        }

        self.init_query = dspy.Predict(InitialQuery)
        self.hop_step = dspy.ChainOfThought(HopController)
        self.answer_gen = dspy.ChainOfThought(SynthesizeAnswerAndSP)
        self.argument_relation_gen = dspy.ChainOfThought(ArgumentClassifier)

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

        for title in target_titles[:2]:
            pid = self.wiki_index.titles.get(normalize_title(title))
            if pid is not None and str(pid) not in seen_ids:
                seen_ids.add(str(pid))
                rec = self.wiki_index.get_by_id(int(pid))
                if rec is not None:
                    followed.append(rec)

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

    @staticmethod
    def _format_arg_text(rec: WikiRecord, max_chars: int = 800) -> str:
        text = (rec.full_text or "").strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "..."
        return f"Title: {rec.title}\nText: {text}"

    def _build_and_score_qbaf(
        self,
        question: str,
        evidence: List[WikiRecord],
    ) -> Tuple[List[WikiRecord], Dict[str, Any], Dict[str, float], str]:
        """
        Two-stage ArgRAG QBAF construction & QE scoring:
          Step 1: Claim-evidence relations (prunes 'irrelevant' passages)
          Step 2: Pairwise evidence-evidence relations (bidirectional edges)
          Step 3: Deterministic QE gradual semantics via RK4
        """
        claim_node = "CLAIM"
        nodes: List[str] = [claim_node]
        sup_edges: Dict[str, Set[str]] = {claim_node: set()}
        att_edges: Dict[str, Set[str]] = {claim_node: set()}
        base_scores: Dict[str, float] = {claim_node: self.base_score}

        # Step 1: Claim-Evidence annotation & irrelevant pruning
        kept_records: List[WikiRecord] = []
        ev_node_ids: List[str] = []
        node_to_title: Dict[str, str] = {claim_node: question}

        for rec in evidence:
            ev_id = str(rec.id)
            arg_text = self._format_arg_text(rec)
            rel = self.argument_relation_gen(
                argument_1=arg_text,
                argument_2=f"Question/Claim: {question}",
            ).classification

            if rel == "irrelevant":
                continue

            kept_records.append(rec)
            ev_node_ids.append(ev_id)
            node_to_title[ev_id] = rec.title
            nodes.append(ev_id)
            sup_edges[ev_id] = set()
            att_edges[ev_id] = set()
            base_scores[ev_id] = self.base_score

            # Directed edge: evidence -> claim
            if rel == "supports":
                sup_edges[claim_node].add(ev_id)
            elif rel == "attacks":
                att_edges[claim_node].add(ev_id)

        # Step 2: Pairwise Evidence-Evidence annotation (bidirectional edges)
        pair_candidates = list(zip(ev_node_ids, kept_records))[: self.max_ev_for_pairwise]
        for i in range(len(pair_candidates)):
            id_i, rec_i = pair_candidates[i]
            text_i = self._format_arg_text(rec_i)
            for j in range(i + 1, len(pair_candidates)):
                id_j, rec_j = pair_candidates[j]
                text_j = self._format_arg_text(rec_j)
                rel = self.argument_relation_gen(
                    argument_1=text_i,
                    argument_2=text_j,
                ).classification

                if rel == "supports":
                    sup_edges[id_i].add(id_j)
                    sup_edges[id_j].add(id_i)
                elif rel == "attacks":
                    att_edges[id_i].add(id_j)
                    att_edges[id_j].add(id_i)

        # Step 3: Solve QE gradual semantics using RK4
        strengths = solve_qbaf_qe_rk4(
            nodes=nodes,
            sup_edges=sup_edges,
            att_edges=att_edges,
            base_scores=base_scores,
            step_size=0.1,
            tol=1e-3,
        )

        # Dialogical explanation (ArgRAG Section 4)
        claim_strength = strengths.get(claim_node, self.base_score)
        supporters = sorted(sup_edges[claim_node], key=lambda x: strengths[x], reverse=True)
        attackers = sorted(att_edges[claim_node], key=lambda x: strengths[x], reverse=True)

        if claim_strength >= self.base_score:
            if supporters and attackers:
                explanation = (
                    f"Evidence accepted (strength={claim_strength:.3f}) because "
                    f"[{node_to_title[supporters[0]]}] even though "
                    f"[{node_to_title[attackers[0]]}]."
                )
            elif supporters:
                explanation = (
                    f"Evidence accepted (strength={claim_strength:.3f}) because "
                    f"[{node_to_title[supporters[0]]}]."
                )
            else:
                explanation = f"Neutral evidence state (strength={claim_strength:.3f})."
        else:
            if attackers and supporters:
                explanation = (
                    f"Evidence contested/rejected (strength={claim_strength:.3f}) because "
                    f"[{node_to_title[attackers[0]]}] even though "
                    f"[{node_to_title[supporters[0]]}]."
                )
            elif attackers:
                explanation = (
                    f"Evidence contested/rejected (strength={claim_strength:.3f}) because "
                    f"[{node_to_title[attackers[0]]}]."
                )
            else:
                explanation = f"Insufficient evidence (strength={claim_strength:.3f})."

        qbaf = {
            "nodes": nodes,
            "node_titles": node_to_title,
            "support_edges": {k: list(v) for k, v in sup_edges.items()},
            "attack_edges": {k: list(v) for k, v in att_edges.items()},
            "base_scores": base_scores,
        }
        return kept_records, qbaf, strengths, explanation

    def forward(self, question: str) -> dspy.Prediction:
        seen_ids: Set[str] = set()
        evidence: List[WikiRecord] = []
        last_qbaf: Dict[str, Any] = {}
        last_strengths: Dict[str, float] = {}
        last_explanation: str = ""

        # Hop 0: Initial retrieval (original question + LLM keyword query)
        q0 = self.init_query(question=question).search_query
        evidence.extend(self._fetch_records(question, seen_ids))
        if q0.lower().strip() != question.lower().strip():
            evidence.extend(self._fetch_records(q0, seen_ids))

        # Iterative multi-hop loop gated by ArgRAG QBAF + QE semantics
        for _hop in range(self.max_hops):
            if evidence:
                pruned_records, last_qbaf, last_strengths, last_explanation = (
                    self._build_and_score_qbaf(question, evidence)
                )
                if pruned_records:
                    evidence = pruned_records

            claim_strength = last_strengths.get("CLAIM", 0.0)
            notes_str = self._format_notes(evidence)
            avail_links = self._extract_available_link_titles(evidence)

            decision = self.hop_step(
                question=question,
                collected_notes=notes_str,
                available_links=avail_links,
            )

            # Stop only when QBAF strength passes threshold AND controller agrees
            if claim_strength >= self.qe_threshold and decision.has_enough_evidence:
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
        sp_facts = sp_facts_parse(out, idx_map)

        return dspy.Prediction(
            answer=out.answer,
            reasoning=out.reasoning,
            supporting_facts=sp_facts,
            supporting_ids=[r.id for r in evidence],
            supporting_records=evidence,
            qbaf=last_qbaf,
            argument_strengths=last_strengths,
            claim_strength=last_strengths.get("CLAIM", self.base_score),
            explanation=last_explanation,
        )


# ==============================================================================
# 4. BasePipeline Adapter (Drop-In Replacement for DSPyPipeline / AISOPipeline)
# ==============================================================================
class ArgRAGPipeline(BasePipeline):
    def __init__(
        self,
        root_dir: str,
        index_path: str,
        graph_dir: str,
        faiss_index_path: str,
        device: str = "cpu",
        retriever_names: List[str] = ["bm25", "link", "faiss"],
        max_hops: int = 3,
        k_per_hop: int = 4,
        qe_threshold: float = 0.60,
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
            faiss_index = FaissRetriever(index_name_or_path=faiss_index_path, device=device)
            ret_dict["fd"] = faiss_index

        self.agent = ArgRAGMultiHopAgent(
            retrievers=ret_dict,
            wiki_index=self.wiki_index,
            max_hops=max_hops,
            k_per_hop=k_per_hop,
            qe_threshold=qe_threshold,
        )

    def strategy(self, query: str) -> Tuple[List[WikiRecord], Response]:
        pred = self.agent(question=query)
        clean_answer = (pred.answer or "").strip()

        resp = Response(
            id=str(uuid.uuid4()),
            created_at=datetime.datetime.now(),
            error=None if clean_answer else "missing or empty answer in ArgRAG prediction",
            body={
                "answer": clean_answer if clean_answer else None,
                "sp": pred.supporting_facts,
            },
            metadata={
                "score": pred.claim_strength,
                "raw_output": f"Reasoning: {pred.reasoning}\nAnswer: {clean_answer}",
                "supporting_ids": pred.supporting_ids,
                "supporting_facts": pred.supporting_facts,
                "qbaf": pred.qbaf,
                "argument_strengths": pred.argument_strengths,
                "explanation": pred.explanation,
            },
        )
        return pred.supporting_records, resp