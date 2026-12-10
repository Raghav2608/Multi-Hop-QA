from typing import List, Set
from pipeline.aiso_env import AISOEnvironment, Action
from wikidump_loader.index_wikidump import WikiRecord


class ModelBasedOracle:
    """
    Section 3.3 Model-based Oracle:
    Has access to gold supporting passage IDs and gold answer string.
    Selects the retrieval action that finds a missing gold passage at the highest rank,
    or emits `fo` once all gold passages are collected.
    """

    def __init__(self, env: AISOEnvironment):
        self.env = env

    def select_oracle_action(
        self,
        evidence_set: List[WikiRecord],
        gold_doc_ids: Set[str],
        gold_answer: str,
        candidate_actions: List[Action],
    ) -> int:
        collected_ids = {p.id for p in evidence_set}
        missing_ids = gold_doc_ids - collected_ids

        # If all gold evidence is collected and answer extractor found the answer, choose fo
        answer_action = candidate_actions[3]
        if not missing_ids and gold_answer.lower() in answer_action.arg.lower():
            return 3

        # Otherwise greedily pick the retrieval action (fs, fd, fl) whose next unrevealed
        # passage reaches a missing gold document in the fewest steps
        best_idx = 0
        best_steps = float("inf")

        for idx in range(3):
            act = candidate_actions[idx]
            if act.arg == "[NONE]":
                continue
            ranked_ids = self.env._populate_list(act)
            ptr = self.env.reveal_pointers[(act.func, act.arg)]

            steps = 0
            for doc_id in ranked_ids[ptr:]:
                if doc_id in self.env.observed_doc_ids:
                    continue
                steps += 1
                if doc_id in missing_ids:
                    if steps < best_steps:
                        best_steps = steps
                        best_idx = idx
                    break

        return best_idx