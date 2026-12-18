"""Evaluation-only integration with the group's standard pipeline."""

class _ReplayableContentGetter:
    """Preserve the retrieved evidence after the generator iterates over it."""
    def __init__(self, getter):
        self.getter = getter

    def retrieve_and_get(self, query, k):
        return list(self.getter.retrieve_and_get(query=query, k=k))


def build_standard_pipeline(root_dir, index_path, prompt_version=None, temperature=None):
    from pipeline.full_pipeline import StandardBM25Pipeline
    from prompts.prompt_manager import Prompt
    pipeline = StandardBM25Pipeline(root_dir=root_dir, index_path=index_path)
    pipeline.retrievers['bm25'] = _ReplayableContentGetter(pipeline.retrievers['bm25'])
    generator = pipeline.generators['llm']
    if prompt_version is not None:
        current = generator.prompt_manager.current_prompt
        generator.prompt_manager.load_prompt(Prompt(current.prompt_name, prompt_version))
    if not isinstance(generator.prompt_manager.current_prompt_dict, dict):
        raise ValueError("Selected prompt YAML is empty or invalid")
    if temperature is not None:
        generator.temperature = temperature
    return pipeline
