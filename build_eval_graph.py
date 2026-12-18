"""Build the team's hyperlink graph once, without rebuilding the WikiIndex."""
import os
from pathlib import Path
from dotenv import load_dotenv
from wikidump_loader.index_wikidump import WikiIndex
from retriever.hyperlink_retriever import build_hyperlink_graph

if __name__ == '__main__':
    load_dotenv()
    folder = Path(os.environ['WIKI_GRAPH_DIR'])
    files = [folder / name for name in ('wiki_graph.npz', 'node_ids.npy')]
    if all(p.is_file() for p in files):
        print('Graph already exists:', folder)
    elif any(p.exists() for p in files):
        raise RuntimeError('Incomplete graph; move partial files aside before rebuilding')
    else:
        wiki = WikiIndex.load(os.environ['PP_WIKIDUMP_PATH'], os.environ['WIKIDUMP_JSON_INDEX_PATH'])
        print('Building graph; may require substantial RAM and time', flush=True)
        build_hyperlink_graph(wiki, folder)
        print('Saved graph:', folder)
