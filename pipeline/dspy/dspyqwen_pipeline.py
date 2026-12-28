from .dspy_pipeline import DSPyPipeline
from generator.generator_factory import generator_factory
from pipeline.utils import get_supporting_fact_texts


class QwenDspyPipeline(DSPyPipeline):
    def __init__(self, 
                 root_dir, 
                 index_path, 
                 config, 
                 retrievers = ["bm25", "link", "faiss"],
                 generators=[],
                 max_hops = 3, 
                 k_per_hop = 4):
        super().__init__(root_dir=root_dir, 
                         index_path=index_path, 
                         config=config, 
                         retrievers=retrievers,
                         generators=generators,
                         max_hops=max_hops, 
                         k_per_hop=k_per_hop)

        self.generators["qwen"] = generator_factory("qwen",adapter_dir=config["adapter_dir"])

    def strategy(self, query):
        print("finding supporting facts using agent")
        pred = self.agent(question=query)
        supporting_facts = get_supporting_fact_texts(pred.supporting_facts,
                                  [self.wiki_index.get_by_id(int(page_id)) for page_id in  pred.supporting_ids],
                                  self.wiki_index)
        print("answering with the supporting facts")
        return supporting_facts, self.generators["qwen"].generate(query=query,context=supporting_facts)