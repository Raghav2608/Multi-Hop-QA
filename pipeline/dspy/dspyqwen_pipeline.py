from .dspy_pipeline import DSPyPipeline


class QwenDspyPipeline(DSPyPipeline):
    def __init__(self, 
                 root_dir, 
                 index_path, 
                 config, 
                 retrievers = ["bm25", "link", "faiss"],
                 generators=["qwen"],
                 max_hops = 3, 
                 k_per_hop = 4):
        super().__init__(root_dir, 
                         index_path, 
                         config, 
                         retrievers,
                         generators,
                         max_hops, 
                         k_per_hop)

    def strategy(self, query):
        pred = self.agent(question=query)
        return pred.supporting_facts, self.generators["qwen"].generate(query=query,context=pred.supporting_facts)