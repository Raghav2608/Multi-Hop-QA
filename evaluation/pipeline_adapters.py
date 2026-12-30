"""Adapt original strategies without changing their retrieval or reasoning."""
from dataclasses import replace
from pathlib import Path

from wikidump_loader.index_wikidump import normalize_title

DSPY_PIPELINES = ("dspy", "dspy-qwen")


class StrategyAdapter:
    def __init__(self, pipeline, name):
        self.pipeline = pipeline
        self.name = name
        self.retrievers = pipeline.retrievers
        self.generators = pipeline.generators

    def strategy(self, query, k):
        if self.name == 'aiso':
            evidence, response = self.pipeline.strategy(query=query, k=k)
        else:
            evidence, response = self.pipeline.strategy(query=query)
        evidence = list(evidence)
        metadata = dict(response.metadata or {})
        if self.name in DSPY_PIPELINES:
            # the dspy strategies return supporting facts, [title, sent_id] or (title, sent_id, text),
            # rather than WikiRecords, so pass the pairs on for sp scoring and look up the cited pages as evidence
            # use supporting facts the strategy already reported, otherwise read them from the evidence
            facts = []
            for f in (metadata.get('supporting_facts') or evidence):
                try:
                    facts.append([str(f[0]), int(f[1])])
                except (TypeError, ValueError, IndexError):
                    continue   # malformed fact from the LM, skip it rather than fail the question
            metadata['supporting_facts'] = facts
            evidence = self._pages(facts)
        metadata['supporting_ids'] = [str(r.id) for r in evidence]
        metadata['retained_evidence_count'] = len(evidence)
        return [r.to_retrieval_result() for r in evidence], replace(response, metadata=metadata)

    def _pages(self, facts):
        wiki_index = self.pipeline.wiki_index
        pages, seen = [], set()
        for title, _ in facts:
            page_id = wiki_index.titles.get(normalize_title(title))
            if page_id is not None and page_id not in seen:
                seen.add(page_id)
                pages.append(wiki_index.get_by_id(int(page_id)))
        return pages


def resolve_adapter_dir(adapter_dir):
    """Local adapter folder as-is, otherwise a Hugging Face repo id that is downloaded once.

    Repos that keep the LoRA files in an adapter/ subfolder (like av1s/qwen3-8b-hotpotqa-reader)
    are pointed at that subfolder, since unsloth needs the folder holding adapter_config.json.
    """
    if Path(adapter_dir).exists():
        return str(adapter_dir)
    from huggingface_hub import snapshot_download
    local = Path(snapshot_download(repo_id=adapter_dir))
    if not (local / "adapter_config.json").is_file() and (local / "adapter" / "adapter_config.json").is_file():
        local = local / "adapter"
    return str(local)


def build_adaptive(args, root_dir, index_path):
    if args.pipeline == 'aiso':
        from pipeline.aiso.aiso_pipeline import AISOPipeline

        pipeline = AISOPipeline(
            root_dir=root_dir,
            index_path=index_path,
            graph_dir=args.graph_dir,
            checkpoint_path=args.aiso_checkpoint,
            model_name=args.aiso_model,
            max_steps=args.max_steps,
            device=args.device
        )

    else:
        import os
        import dspy
        from evaluation.api_retry import request_with_retry

        class GuardedLM(dspy.LM):
            def forward(self, *a, **kw):
                forward = super().forward

                def call(*a, **kw):
                    kw.pop("num_retries", None)
                    return forward(*a, **kw)

                return request_with_retry(
                    call, *a,
                    min_interval=args.min_interval,
                    retries=args.retries,
                    **kw
                )

        lm_kwargs = {}
        is_kcl = args.dspy_model.startswith("kcl_ai/")

        if is_kcl:
            api_key = os.getenv("KCL_API_KEY")

            if not api_key:
                raise EnvironmentError("KCL_API_KEY is missing")

            lm_kwargs = {
                "api_base": "https://ai.create.kcl.ac.uk/api/v1",
                "api_key": api_key
            }

        lm = GuardedLM(
            model=args.dspy_model,
            temperature=0.0 if args.temperature is None else args.temperature,
            max_tokens=2048,
            cache=False,
            num_retries=0,
            **lm_kwargs
        )

        # the config dict BasePipeline / DSPyPipeline expect, same keys as the kaggle notebook
        retrievers = ["fs", "fl"] + (["fd"] if args.faiss_index else [])
        config = {
            "provider": "kcl" if is_kcl else "mistral",
            "graph_dir": args.graph_dir,
            "wiki_index": None,
            "faiss_index": args.faiss_index,
        }
        common = dict(root_dir=root_dir, index_path=index_path, config=config,
                      retrievers=retrievers, max_hops=args.max_hops, k_per_hop=args.k_per_hop)

        if args.pipeline == 'dspy-qwen':
            import unsloth  # noqa: F401  (must come before transformers)
            from pipeline.dspy.dspyqwen_pipeline import QwenDspyPipeline
            config["adapter_dir"] = resolve_adapter_dir(args.adapter_dir)
            print(f"[DSPy-Qwen] Qwen reader adapter: {config['adapter_dir']}", flush=True)
            pipeline = QwenDspyPipeline(**common)
        else:
            from pipeline.dspy.dspy_pipeline import DSPyPipeline
            pipeline = DSPyPipeline(**common)

        # DSPyPipeline.__init__ configures its own LM from config["provider"], so set the guarded
        # one afterwards to keep --dspy-model, --temperature and the evaluator's retry/throttle settings
        dspy.configure(lm=lm)

        print(f"[DSPy] Using model: {args.dspy_model}", flush=True)

    return StrategyAdapter(pipeline, args.pipeline)
