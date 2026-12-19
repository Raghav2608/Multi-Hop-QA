"""Adapt original strategies without changing their retrieval or reasoning."""
from dataclasses import replace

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
        metadata['supporting_ids'] = [str(r.id) for r in evidence]
        metadata['retained_evidence_count'] = len(evidence)
        return [r.to_retrieval_result() for r in evidence], replace(response, metadata=metadata)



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
        from pipeline.dspy.dspy_pipeline import DSPyPipeline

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

        if args.dspy_model.startswith("kcl_ai/"):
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

        dspy.configure(lm=lm)

        print(f"[DSPy] Using model: {args.dspy_model}", flush=True)

        pipeline = DSPyPipeline(
            root_dir=root_dir,
            index_path=index_path,
            graph_dir=args.graph_dir,
            max_hops=args.max_hops,
            k_per_hop=args.k_per_hop
        )

    return StrategyAdapter(pipeline, args.pipeline)
