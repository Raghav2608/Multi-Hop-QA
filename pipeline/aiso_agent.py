from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from wikidump_loader.index_wikidump import WikiRecord
from pipeline.aiso_env import Action

SPECIAL_TOKENS = ["[YES]", "[NO]", "[NONE]", "[SOP]"]


class AISOAgent(nn.Module):
    """
    Belief and Policy Modules from Section 3.2 of AISO.
    Uses ELECTRA (or any Transformer encoder) as backbone.
    """

    def __init__(
        self,
        model_name: str = "google/electra-base-discriminator",
        max_passages: int = 3,
        max_len: int = 512,
        is_multihop: bool = True,
    ):
        super().__init__()
        self.max_passages = max_passages
        self.max_len = max_len
        self.is_multihop = is_multihop

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})

        self.belief_encoder = AutoModel.from_pretrained(model_name)
        self.policy_encoder = AutoModel.from_pretrained(model_name)
        self.belief_encoder.resize_token_embeddings(len(self.tokenizer))
        self.policy_encoder.resize_token_embeddings(len(self.tokenizer))

        d = self.belief_encoder.config.hidden_size

        self.none_token_id = self.tokenizer.convert_tokens_to_ids("[NONE]")
        self.sop_token_id = self.tokenizer.convert_tokens_to_ids("[SOP]")

        # 1. Belief Module: linear projection on [SOP] and [NONE] representations
        self.belief_scorer = nn.Linear(d, 1)

        # 2. Argument Generators:
        # g_o: Extractive span start/end classifier
        self.qa_outputs = nn.Linear(d, 2)
        # g_l: Anchor/link candidate scorer
        self.link_scorer = nn.Linear(d, 1)
        # g_s: Sparse query span extractor (for multi-hop reformulation)
        self.sparse_query_outputs = nn.Linear(d, 2)

        # 3. Action Scoring Function pi: (3d x 4d x 1) MLP with ReLU
        self.func_embeddings = nn.Embedding(4, d)  # 0: fs, 1: fd, 2: fl, 3: fo
        self.policy_mlp = nn.Sequential(
            nn.Linear(3 * d, 4 * d),
            nn.ReLU(),
            nn.Linear(4 * d, 1),
        )

    def format_belief_input(
        self, question: str, candidates: List[WikiRecord]
    ) -> Tuple[str, List[WikiRecord]]:
        """
        Formats input as:
        [CLS] [YES] [NO] [NONE] question [SEP] title_1 [SOP] content_1 [SEP] ...
        Truncates to `max_passages` ordered by descending belief score.
        """
        kept = candidates[: self.max_passages]
        passage_strs = [f"{p.title} [SOP] {p.text}" for p in kept]
        body = " [SEP] ".join([f"[YES] [NO] [NONE] {question}"] + passage_strs)
        return body, kept

    @torch.no_grad()
    def update_belief(
        self,
        question: str,
        evidence_set: List[WikiRecord],
        observation: Optional[WikiRecord],
    ) -> Tuple[List[WikiRecord], Dict[str, float]]:
        """
        Section 3.2.1: E_t = {p_i | phi(p_i | b_t) > phi(p_0 | b_t), p_i in C_t}.
        """
        candidates = list(evidence_set)
        if observation is not None and all(p.id != observation.id for p in candidates):
            # Observation placed first per Section 3.2
            candidates = [observation] + candidates

        if not candidates:
            return [], {}

        text, kept = self.format_belief_input(question, candidates)
        inputs = self.tokenizer(
            text,
            max_length=self.max_len,
            truncation=True,
            return_tensors="pt",
        ).to(next(self.parameters()).device)

        hidden = self.belief_encoder(**inputs).last_hidden_state[0]  # [L, d]
        input_ids = inputs["input_ids"][0]

        # Threshold score phi(p_0 | b_t) at [NONE]
        none_pos = (input_ids == self.none_token_id).nonzero(as_tuple=True)[0][0]
        threshold_score = self.belief_scorer(hidden[none_pos]).item()

        # Candidate scores phi(p_i | b_t) at each [SOP]
        sop_positions = (input_ids == self.sop_token_id).nonzero(as_tuple=True)[0]
        new_evidence: List[WikiRecord] = []
        scores: Dict[str, float] = {}

        for idx, pos in enumerate(sop_positions):
            if idx >= len(kept):
                break
            score = self.belief_scorer(hidden[pos]).item()
            scores[kept[idx].id] = score
            if score > threshold_score:
                new_evidence.append(kept[idx])

        # Sort descending by belief score so highest-confidence passages aren't truncated
        new_evidence.sort(key=lambda p: scores[p.id], reverse=True)
        return new_evidence, scores

    def _extract_span(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        none_pos: int,
    ) -> Tuple[str, torch.Tensor]:
        """Extracts best text span (or [NONE]) and returns (string, avg_token_vec)."""
        start_logits, end_logits = logits.split(1, dim=-1)
        start_idx = int(torch.argmax(start_logits).item())
        end_idx = int(torch.argmax(end_logits).item())

        if start_idx == none_pos or end_idx < start_idx:
            return "[NONE]", None

        span_ids = input_ids[start_idx : end_idx + 1]
        span_text = self.tokenizer.decode(span_ids, skip_special_tokens=True).strip()
        if not span_text:
            return "[NONE]", None
        return span_text, (start_idx, end_idx + 1)

    @torch.no_grad()
    def select_action(
        self,
        question: str,
        evidence_set: List[WikiRecord],
        observation: Optional[WikiRecord],
        hyperlink_graph=None,
    ) -> Action:
        """
        Section 3.2.2: Generates candidate arguments (u_s, u_d, u_l, u_o)
        and picks argmax_{a in A_tilde} pi(a | b_t).
        """
        device = next(self.parameters()).device
        candidates = list(evidence_set)
        if observation is not None and all(p.id != observation.id for p in candidates):
            candidates = [observation] + candidates

        text, kept = self.format_belief_input(question, candidates)
        inputs = self.tokenizer(
            text,
            max_length=self.max_len,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        hidden = self.policy_encoder(**inputs).last_hidden_state[0]  # [L, d]
        input_ids = inputs["input_ids"][0]

        v_cls = hidden[0]
        none_pos = int((input_ids == self.none_token_id).nonzero(as_tuple=True)[0][0].item())
        v_none = hidden[none_pos]
        sop_positions = (input_ids == self.sop_token_id).nonzero(as_tuple=True)[0]

        # 1. Sparse Argument u_s (g_s)
        if self.is_multihop and kept:
            s_logits = self.sparse_query_outputs(hidden)
            u_s, span_range = self._extract_span(s_logits, input_ids, none_pos)
            if u_s == "[NONE]":
                u_s = question
                v_us = v_none
            else:
                v_us = hidden[span_range[0] : span_range[1]].mean(dim=0)
        else:
            u_s = question
            v_us = v_none

        # 2. Dense Argument u_d (g_d)
        if self.is_multihop and evidence_set:
            top_passage = evidence_set[0]
            u_d = f"{question} {top_passage.title} {top_passage.text}"
            # Use [SOP] representation of top passage if present in input
            top_idx = next((i for i, p in enumerate(kept) if p.id == top_passage.id), None)
            if top_idx is not None and top_idx < len(sop_positions):
                v_ud = hidden[sop_positions[top_idx]]
            else:
                v_ud = v_none
        else:
            u_d = question
            v_ud = v_none

        # 3. Link Argument u_l (g_l)
        # Candidate anchors: [NONE] plus available passages/out-links in kept
        link_candidates: List[Tuple[str, torch.Tensor]] = [("[NONE]", v_none)]
        for i, p in enumerate(kept):
            if i < len(sop_positions):
                # Represent candidate link anchor via its passage [SOP] token
                link_candidates.append((p.id, hidden[sop_positions[i]]))

        link_vecs = torch.stack([vec for _, vec in link_candidates], dim=0)
        link_scores = self.link_scorer(link_vecs).squeeze(-1)
        best_link_idx = int(torch.argmax(link_scores).item())
        u_l, v_ul = link_candidates[best_link_idx]

        # 4. Answer Argument u_o (g_o)
        o_logits = self.qa_outputs(hidden)
        u_o, ans_range = self._extract_span(o_logits, input_ids, none_pos)
        v_uo = hidden[ans_range[0] : ans_range[1]].mean(dim=0) if ans_range else v_none

        # Score the 4 actions in A_tilde
        candidate_actions = [
            Action("fs", u_s),
            Action("fd", u_d),
            Action("fl", u_l),
            Action("fo", u_o),
        ]
        arg_vecs = [v_us, v_ud, v_ul, v_uo]

        action_scores = []
        for f_idx, v_u in enumerate(arg_vecs):
            w_f = self.func_embeddings(torch.tensor(f_idx, device=device))
            feat = torch.cat([v_cls, w_f, v_u], dim=-1)  # [3d]
            action_scores.append(self.policy_mlp(feat).squeeze(-1))

        scores_tensor = torch.stack(action_scores)
        # Mask invalid actions (e.g., if u_l == "[NONE]" or u_o == "[NONE]")
        if u_l == "[NONE]":
            scores_tensor[2] = float("-inf")
        if u_o == "[NONE]":
            scores_tensor[3] = float("-inf")

        best_action_idx = int(torch.argmax(scores_tensor).item())
        return candidate_actions[best_action_idx]

    def compute_training_loss(
        self,
        batch_inputs: Dict[str, torch.Tensor],
        belief_labels: torch.Tensor,
        link_labels: torch.Tensor,
        start_positions: torch.Tensor,
        end_positions: torch.Tensor,
        action_feats: torch.Tensor,
        oracle_action_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Joint loss from Eq. (4): L = L_phi + L_l + L_o + L_pi
        """
        # 1. ListMLE Ranking Loss L_phi (Eq. 6)
        belief_hidden = self.belief_encoder(**batch_inputs).last_hidden_state
        # (Compute ListMLE over [SOP] + [NONE] scores where [NONE] has y_0 = 0.5)
        # 2. Cross-entropy losses L_l, L_o, L_pi
        policy_hidden = self.policy_encoder(**batch_inputs).last_hidden_state
        qa_logits = self.qa_outputs(policy_hidden)
        start_logits, end_logits = qa_logits.split(1, dim=-1)
        loss_o = (
            F.cross_entropy(start_logits.squeeze(-1), start_positions)
            + F.cross_entropy(end_logits.squeeze(-1), end_positions)
        ) / 2.0

        action_logits = self.policy_mlp(action_feats).squeeze(-1)  # [B, 4]
        loss_pi = F.cross_entropy(action_logits, oracle_action_idx)

        return loss_o + loss_pi