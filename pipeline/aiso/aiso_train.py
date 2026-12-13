from __future__ import annotations
import copy
import random
from typing import Dict, List, Set, Tuple, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler
from pipeline.aiso.aiso_agent import AISOAgent, FUNC_TO_IDX
from pipeline.aiso.aiso_env import AISOEnvironment, Action
from pipeline.aiso.aiso_oracle import ModelBasedOracle
from wikidump_loader.index_wikidump import WikiIndex, WikiRecord
from tqdm import tqdm

class AISOBeliefDataset(Dataset):
    """
    Samples one belief state b = <q, C> per question each epoch (Section 3.3).
    """

    def __init__(
        self,
        examples: List[Dict],  # [{"question": str, "gold_ids": List[str], "answer": str}, ...]
        wiki_index: WikiIndex,
        env: AISOEnvironment,
        oracle: ModelBasedOracle,
    ):
        self.examples = examples
        self.wiki_index = wiki_index
        self.env = env
        self.oracle = oracle

    def __len__(self) -> int:
        return len(self.examples)

    def _sample_negatives(
        self, question: str, gold_ids: Set[str], num_neg: int
    ) -> List[WikiRecord]:
        if num_neg == 0:
            return []

        neg_pool: List[str] = [] 
        for func in self.env.active_funcs:
            if func in ("fs", "fd"):
                ranked = self.env._populate_list(Action(func, question))
                neg_pool.extend([doc_id for doc_id in ranked[:20] if doc_id not in gold_ids])

        if not neg_pool:
            return []

        chosen_ids = random.sample(list(set(neg_pool)), k=min(num_neg, len(set(neg_pool))))
        records = []
        for doc_id in chosen_ids:
            rec = self.wiki_index.get_by_id(int(doc_id))
            if rec is not None:
                records.append(rec)

        return records

    def __getitem__(self, idx: int) -> Dict:
        ex = self.examples[idx]
        question: str = ex["question"]
        gold_ids: List[str] = ex["gold_ids"]
        gold_set = set(gold_ids)
        answer: str = ex["answer"]

        # 1. Uniformly sample a subset of gold supporting passages (can be empty)
        k_gold = random.randint(0, len(gold_ids))
        sampled_gold_ids = random.sample(gold_ids, k=k_gold)

        candidates: List[WikiRecord] = []
        for gid in sampled_gold_ids:
            rec = self.wiki_index.get_by_id(int(gid))
            if rec is not None:
                candidates.append(rec)

        # 2. Inject 0~2 top-ranked negative passages
        num_neg = random.randint(0, 2)
        candidates.extend(self._sample_negatives(question, gold_set, num_neg))

        # 3. Shuffle so index 0 acts as observation o_t and rest act as E_{t-1}
        random.shuffle(candidates)

        return {
            "question": question,
            "candidates": candidates,
            "gold_set": gold_set,
            "answer": answer,
        }




def list_mle_loss(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    sorted_indices = torch.argsort(labels, descending=True)
    sorted_scores = scores[sorted_indices]
    rev_scores = torch.flip(sorted_scores, dims=[0])
    rev_logcumsumexp = torch.logcumsumexp(rev_scores, dim=0)
    logcumsumexp = torch.flip(rev_logcumsumexp, dims=[0])
    return torch.sum(logcumsumexp - sorted_scores)


def compute_batch_losses(
    agent: AISOAgent,
    batch: List[Dict[str, Any]],
    oracle: ModelBasedOracle,
    device: torch.device,
    encoders_shared: bool = True,
) -> torch.Tensor:
    """
    Tokenizes the entire batch together [B, L] and runs 1 batched forward pass
    per encoder instead of B separate [1, L] calls.
    """
    texts: List[str] = []
    kept_list: List[List[WikiRecord]] = []

    for sample in batch:
        text, kept = agent.format_belief_input(sample["question"], sample["candidates"])
        texts.append(text)
        kept_list.append(kept)

    # 1. Batched tokenization [B, L]
    inputs = agent.tokenizer(
        texts,
        max_length=agent.max_len,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    # 2. Single batched encoder forward pass (or two once encoders untie)
    belief_batch_hidden = agent.belief_encoder(**inputs).last_hidden_state  # [B, L, d]
    if encoders_shared:
        policy_batch_hidden = belief_batch_hidden
    else:
        policy_batch_hidden = agent.policy_encoder(**inputs).last_hidden_state  # [B, L, d]

    # 3. Compute per-sample head losses from the precomputed hidden states
    batch_losses: List[torch.Tensor] = []

    for b_idx, sample in enumerate(batch):
        question: str = sample["question"]
        gold_set: Set[str] = sample["gold_set"]
        gold_answer: str = sample["answer"]
        kept = kept_list[b_idx]

        input_ids = inputs["input_ids"][b_idx]
        belief_hidden = belief_batch_hidden[b_idx]
        policy_hidden = policy_batch_hidden[b_idx]

        none_pos = int((input_ids == agent.none_token_id).nonzero(as_tuple=True)[0][0].item())
        sop_positions = (input_ids == agent.sop_token_id).nonzero(as_tuple=True)[0]

        # --- Belief Loss (L_phi) ---
        none_score = agent.belief_scorer(belief_hidden[none_pos]).squeeze(-1)
        belief_scores = [none_score]
        belief_labels = [0.5]

        for i, p in enumerate(kept):
            if i >= len(sop_positions):
                break
            score = agent.belief_scorer(belief_hidden[sop_positions[i]]).squeeze(-1)
            belief_scores.append(score)
            belief_labels.append(1.0 if p.id in gold_set else 0.0)

        loss_phi = list_mle_loss(
            torch.stack(belief_scores),
            torch.tensor(belief_labels, device=device),
        )

        # --- Candidate Actions & Heads ---
        v_cls = policy_hidden[0]
        (
            candidate_actions,
            arg_vecs,
            qa_logits,
            link_logits,
            _valid_mask,
        ) = agent.build_candidate_actions(
            question, kept, policy_hidden, input_ids, none_pos, sop_positions
        )

        # --- Answer Extraction Loss (L_o) ---
        start_logits, end_logits = qa_logits[:, 0], qa_logits[:, 1]
        kept_ids = {p.id for p in kept}
        target_start, target_end = none_pos, none_pos

        if gold_set.issubset(kept_ids):
            ans_tokens = agent.tokenizer.encode(gold_answer, add_special_tokens=False)
            ids_list = input_ids.tolist()
            for idx in range(len(ids_list) - len(ans_tokens) + 1):
                if ids_list[idx : idx + len(ans_tokens)] == ans_tokens:
                    target_start = idx
                    target_end = idx + len(ans_tokens) - 1
                    break

        loss_o = 0.5 * (
            F.cross_entropy(start_logits.unsqueeze(0), torch.tensor([target_start], device=device))
            + F.cross_entropy(end_logits.unsqueeze(0), torch.tensor([target_end], device=device))
        )

        # --- Link Classifier Loss (L_l) ---
        if "fl" in agent.active_retrievers:
            target_link_idx = 0
            missing_gold = gold_set - kept_ids
            for i, p in enumerate(kept):
                if i < len(sop_positions) and missing_gold and hasattr(p, "out_links"):
                    if any(link in missing_gold for link in p.out_links):
                        target_link_idx = i + 1
            loss_l = F.cross_entropy(
                link_logits.unsqueeze(0),
                torch.tensor([target_link_idx], device=device),
            )
        else:
            loss_l = torch.tensor(0.0, device=device)

        # --- Action Policy Imitation Loss (L_pi) ---
        oracle.env.reset(question, clear_cache=False)
        oracle.env.observed_doc_ids = set(kept_ids)
        oracle_action_idx = oracle.select_oracle_action(
            evidence_set=kept,
            gold_doc_ids=gold_set,
            gold_answer=gold_answer,
            candidate_actions=candidate_actions,
        )

        raw_scores = []
        for f_idx, v_u in enumerate(arg_vecs):
            w_f = agent.func_embeddings(torch.tensor(f_idx, device=device))
            feat = torch.cat([v_cls, w_f, v_u], dim=-1)
            raw_scores.append(agent.policy_mlp(feat).squeeze(-1))

        action_logits = torch.stack(raw_scores)
        for func in ("fs", "fd", "fl"):
            if func not in agent.active_retrievers:
                action_logits[FUNC_TO_IDX[func]] = float("-inf")

        loss_pi = F.cross_entropy(
            action_logits.unsqueeze(0),
            torch.tensor([oracle_action_idx], device=device),
        )

        batch_losses.append(loss_phi + loss_l + loss_o + loss_pi)

    return torch.stack(batch_losses).mean()


def train_aiso(
    agent: AISOAgent,
    dataset,
    oracle: ModelBasedOracle,
    save_dir: str,
    total_epochs: int = 30,
    shared_epochs: int = 24,
    batch_size: int = 32,
    lr: float = 2e-5,
    samples_per_epoch: int | None = 10000,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent.to(device)

    encoders_shared = True
    agent.policy_encoder = agent.belief_encoder
    optimizer = torch.optim.Adam(agent.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    if samples_per_epoch is not None and samples_per_epoch < len(dataset):
        sampler = RandomSampler(dataset, replacement=False, num_samples=samples_per_epoch)
        loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, collate_fn=lambda x: x)
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=lambda x: x)

    for epoch in range(1, total_epochs + 1):
        if epoch == shared_epochs + 1:
            encoders_shared = False
            agent.policy_encoder = copy.deepcopy(agent.belief_encoder).to(device)
            optimizer = torch.optim.Adam(agent.parameters(), lr=lr)
            scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        agent.train()
        total_loss = 0.0

        for batch in tqdm(loader, desc=f"Epoch {epoch}/{total_epochs}"):
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = compute_batch_losses(
                    agent, batch, oracle, device, encoders_shared=encoders_shared
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(agent.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(loader))
        print(f"Epoch {epoch}/{total_epochs} | Loss: {avg_loss:.4f}")
        torch.save(agent.state_dict(), f"{save_dir}/aiso_epoch_{epoch}.pt")