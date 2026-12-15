from pathlib import Path
from typing import Dict, List, Tuple
import torch
import datetime
import uuid
from pipeline.content_getter import ContentGetter
from pipeline.aiso.aiso_env import AISOEnvironment, Action
from pipeline.aiso.aiso_agent import AISOAgent
from retriever.base_retriever import Document
from generator.base_generator import Response
from wikidump_loader.index_wikidump import WikiIndex, WikiRecord
from pipeline.full_pipeline import BasePipeline

class AISOPipeline(BasePipeline):
    def __init__(
        self,
        root_dir: str,
        index_path: str,
        graph_dir: str,
        checkpoint_path: str | None = None,
        model_name: str = "google/electra-base-discriminator",
        max_steps: int = 100,
        is_multihop: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        # Initialize BasePipeline without generators since AISO's policy module
        # includes the extractive answer action (f_o, u_o)
        super().__init__(
            root_dir=root_dir,
            index_path=index_path,
            retrievers=["bm25"],
            generators=[],
        )

        print("Initialising wiki index")
        self.wiki_index = WikiIndex.load(root_dir=root_dir, index_path=index_path)

        print("Initialising graph retreiver")
        # Build hyperlink retriever using the shared wiki_index
        from retriever.hyperlink_retriever import HyperlinkRetriever
        link_ret = HyperlinkRetriever(
            graph_dir=Path(graph_dir),
            wiki_index=self.wiki_index,
        )
        link_ret.index()

        # Map AISO executable function names (fs, fd, fl) to retrievers
        print("Initialising environment")
        self.env = AISOEnvironment(
            retrievers={
                "fs": self.retrievers["bm25"].retriever,
                # "fd": self.retrievers["faiss"].retriever,
                "fl": link_ret,
            },
            wiki_index=self.wiki_index,
        )
        self.wiki_index.fallback_searcher = self.retrievers["bm25"].retriever._searcher
        self.max_steps = max_steps
        self.device = device

        print("Initialising agent")
        self.agent = AISOAgent(
            active_retrievers=["fl","fs"],
            model_name=model_name,
            is_multihop=is_multihop
        ).to(device)

        if checkpoint_path:
            state = torch.load(checkpoint_path, map_location=device)
            self.agent.load_state_dict(state)
        self.agent.eval()

    def strategy(self, query: str, k: int = 2) -> Tuple[List[WikiRecord], Response]:
        """
        Executes the adaptive POMDP information-seeking loop:
        1. o_0 = q, E_0 = empty
        2. At each step t < T:
           - Select action a_t = pi(b_t)
           - If a_t is Answer (f_o, u_o), terminate and return (E_t, u_o)
           - Otherwise execute retrieval f(u) in environment -> o_{t+1}
           - Update belief evidence set E_{t+1} via phi(p | b_{t+1})
        3. If budget T is exhausted, force answer extraction on E_T.
        """
        self.env.reset(query)
        evidence_set: List[WikiRecord] = []
        observation: WikiRecord | None = None
        final_answer: str = ""

        for _step in range(self.max_steps):
            action: Action = self.agent.select_action(
                question=query,
                evidence_set=evidence_set,
                observation=observation,
            )

            obs_record, done, answer = self.env.step(action)
            if done:
                final_answer = answer
                break

            observation = obs_record
            evidence_set, _scores = self.agent.update_belief(
                question=query,
                evidence_set=evidence_set,
                observation=observation,
            )

        # If max_steps exhausted without emitting f_o, force answer generation
        if not final_answer:
            text, _ = self.agent.format_belief_input(query, evidence_set)
            inputs = self.agent.tokenizer(
                text,
                max_length=self.agent.max_len,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                hidden = self.agent.policy_encoder(**inputs).last_hidden_state[0]
                input_ids = inputs["input_ids"][0]
                none_pos = int(
                    (input_ids == self.agent.none_token_id).nonzero(as_tuple=True)[0][0].item()
                )
                o_logits = self.agent.qa_outputs(hidden)
                final_answer, _ = self.agent._extract_span(o_logits, input_ids, none_pos)
                #Instead of a Span use an LLM
        
        resp = Response(
            id=str(uuid.uuid4()),
            created_at=datetime.datetime.now(),
            error=None if final_answer else "missing or empty answer in DSPy prediction",
            body={
                "answer": final_answer if final_answer else None,
                "sp": None,
            },
            metadata={
                "score": None,
                "supporting_ids": evidence_set
            }
        )
        return evidence_set, resp