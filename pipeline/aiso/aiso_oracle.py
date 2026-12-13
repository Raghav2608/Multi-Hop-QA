# In pipeline/aiso_oracle.py
from typing import List, Set
from pipeline.aiso.aiso_env import AISOEnvironment, Action
from pipeline.aiso.aiso_agent import FUNC_TO_IDX
from wikidump_loader.index_wikidump import WikiRecord


class ModelBasedOracle:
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

        # Choose Answer (index 3) if all gold evidence is collected and answer is extracted
        answer_action = candidate_actions[3]
        if not missing_ids and gold_answer.lower() in answer_action.arg.lower():
            return 3

        # Default fallback to the first active retriever
        best_idx = FUNC_TO_IDX[self.env.active_funcs[0]]
        best_steps = float("inf")

        for func in self.env.active_funcs:
            idx = FUNC_TO_IDX[func]
            act = candidate_actions[idx]
            if act.arg == "[NONE]":
                continue

            ranked_ids = self.env._populate_list(act)
            ptr = self.env.reveal_pointers.get((act.func, act.arg), 0)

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