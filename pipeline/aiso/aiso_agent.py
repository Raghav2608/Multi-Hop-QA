from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from wikidump_loader.index_wikidump import WikiRecord
from pipeline.AISO.aiso_env import Action

SPECIAL_TOKENS = ["[YES]", "[NO]", "[NONE]", "[SOP]"]
FUNC_TO_IDX = {"fs": 0, "fd": 1, "fl": 2, "fo": 3}


class AISOAgent(nn.Module):
    """
    Modular Belief and Policy Agent supporting any subset of {"fs", "fd", "fl"}.
    """

    def __init__(
        self,
        active_retrievers: Sequence[str] = ("fs", "fd", "fl"),
        model_name: str = "google/electra-base-discriminator",
        max_passages: int = 3,
        max_len: int = 512,
        is_multihop: bool = True,
    ):
        super().__init__()
        self.active_retrievers = set(active_retrievers)
        if not self.active_retrievers:
            raise ValueError("active_retrievers must contain at least one of {'fs', 'fd', 'fl'}")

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

        # Belief scoring head
        self.belief_scorer = nn.Linear(d, 1)

        # Argument generation heads
        self.qa_outputs = nn.Linear(d, 2)
        self.link_scorer = nn.Linear(d, 1)
        self.sparse_query_outputs = nn.Linear(d, 2)

        # Action scoring MLP: (3d -> 4d -> 1)
        self.func_embeddings = nn.Embedding(4, d)
        self.policy_mlp = nn.Sequential(
            nn.Linear(3 * d, 4 * d),
            nn.ReLU(),
            nn.Linear(4 * d, 1),
        )

    def format_belief_input(
        self, question: str, candidates: List[WikiRecord]
    ) -> Tuple[str, List[WikiRecord]]:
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
        candidates = list(evidence_set)
        if observation is not None and all(p.id != observation.id for p in candidates):
            candidates = [observation] + candidates

        if not candidates:
            return [], {}

        text, kept = self.format_belief_input(question, candidates)
        inputs = self.tokenizer(
            text, max_length=self.max_len, truncation=True, return_tensors="pt"
        ).to(next(self.parameters()).device)

        hidden = self.belief_encoder(**inputs).last_hidden_state[0]
        input_ids = inputs["input_ids"][0]

        none_pos = (input_ids == self.none_token_id).nonzero(as_tuple=True)[0][0]
        threshold_score = self.belief_scorer(hidden[none_pos]).item()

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

        new_evidence.sort(key=lambda p: scores[p.id], reverse=True)
        return new_evidence, scores

    def _extract_span(
        self, logits: torch.Tensor, input_ids: torch.Tensor, none_pos: int
    ) -> Tuple[str, Optional[Tuple[int, int]]]:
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

    def build_candidate_actions(
        self,
        question: str,
        kept: List[WikiRecord],
        policy_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        none_pos: int,
        sop_positions: torch.Tensor,
    ) -> Tuple[List[Action], List[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Shared helper for both training and inference: generates the 4 candidate
        actions and returns (actions, arg_vectors, qa_logits, link_logits, valid_mask).
        """
        device = policy_hidden.device
        v_none = policy_hidden[none_pos]

        # 1. Sparse (fs)
        if "fs" in self.active_retrievers and self.is_multihop and kept:
            s_logits = self.sparse_query_outputs(policy_hidden)
            u_s, s_range = self._extract_span(s_logits, input_ids, none_pos)
            if u_s == "[NONE]" or s_range is None:
                u_s, v_us = question, v_none
            else:
                v_us = policy_hidden[s_range[0] : s_range[1]].mean(dim=0)
        else:
            u_s, v_us = question, v_none

        # 2. Dense (fd)
        if "fd" in self.active_retrievers and self.is_multihop and kept:
            top_p = kept[0]
            u_d = f"{question} {top_p.title} {top_p.text}"
            v_ud = policy_hidden[sop_positions[0]] if len(sop_positions) > 0 else v_none
        else:
            u_d, v_ud = question, v_none

        # 3. Link (fl)
        link_candidates: List[Tuple[str, torch.Tensor]] = [("[NONE]", v_none)]
        if "fl" in self.active_retrievers:
            for i, p in enumerate(kept):
                if i < len(sop_positions):
                    link_candidates.append((p.id, policy_hidden[sop_positions[i]]))

        link_vecs = torch.stack([vec for _, vec in link_candidates], dim=0)
        link_logits = self.link_scorer(link_vecs).squeeze(-1)
        best_link_idx = int(torch.argmax(link_logits).item())
        u_l, v_ul = link_candidates[best_link_idx]

        # 4. Answer (fo)
        qa_logits = self.qa_outputs(policy_hidden)
        u_o, ans_range = self._extract_span(qa_logits, input_ids, none_pos)
        v_uo = (
            policy_hidden[ans_range[0] : ans_range[1]].mean(dim=0)
            if ans_range is not None
            else v_none
        )

        actions = [
            Action("fs", u_s),
            Action("fd", u_d),
            Action("fl", u_l),
            Action("fo", u_o),
        ]
        arg_vecs = [v_us, v_ud, v_ul, v_uo]

        # Build boolean mask of enabled & valid actions
        valid_mask = torch.tensor(
            [
                "fs" in self.active_retrievers,
                "fd" in self.active_retrievers,
                ("fl" in self.active_retrievers) and (u_l != "[NONE]"),
                u_o != "[NONE]",
            ],
            dtype=torch.bool,
            device=device,
        )
        return actions, arg_vecs, qa_logits, link_logits, valid_mask

    @torch.no_grad()
    def select_action(
        self,
        question: str,
        evidence_set: List[WikiRecord],
        observation: Optional[WikiRecord],
    ) -> Action:
        device = next(self.parameters()).device
        candidates = list(evidence_set)
        if observation is not None and all(p.id != observation.id for p in candidates):
            candidates = [observation] + candidates

        text, kept = self.format_belief_input(question, candidates)
        inputs = self.tokenizer(
            text, max_length=self.max_len, truncation=True, return_tensors="pt"
        ).to(device)

        policy_hidden = self.policy_encoder(**inputs).last_hidden_state[0]
        input_ids = inputs["input_ids"][0]
        v_cls = policy_hidden[0]
        none_pos = int((input_ids == self.none_token_id).nonzero(as_tuple=True)[0][0].item())
        sop_positions = (input_ids == self.sop_token_id).nonzero(as_tuple=True)[0]

        actions, arg_vecs, _, _, valid_mask = self.build_candidate_actions(
            question, kept, policy_hidden, input_ids, none_pos, sop_positions
        )

        action_scores = []
        for f_idx, v_u in enumerate(arg_vecs):
            w_f = self.func_embeddings(torch.tensor(f_idx, device=device))
            feat = torch.cat([v_cls, w_f, v_u], dim=-1)
            action_scores.append(self.policy_mlp(feat).squeeze(-1))

        scores_tensor = torch.stack(action_scores)
        scores_tensor = scores_tensor.masked_fill(~valid_mask, float("-inf"))

        best_idx = int(torch.argmax(scores_tensor).item())
        return actions[best_idx]