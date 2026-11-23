from dotenv import load_dotenv
load_dotenv(override=True)
from retriever.bm25 import BM25Retriever
import tarfile, bz2, json
from pipeline.full_pipeline import StandardBM25Pipeline
import os 

DATASET = os.getenv('PP_WIKIDUMP_TAR_PATH')

def traverse_dataset(dataset_path:str):
    with tarfile.open(dataset_path, "r|bz2") as tar:    # streaming mode
        for member in tar:
            if member.isfile() and member.name.endswith(".bz2"):
                f = tar.extractfile(member)
                with bz2.BZ2File(f) as bz:
                    for line in bz:
                        yield json.loads(line)
                    # process / index here

if __name__ == "__main__":
    # The path to the full wiki dump un-tared file 
    # CHANGE PER-COMPUTER
    ROOT_DIR = r"E:\dataset\hotpotqa_fullwiki_dump\enwiki-20171001-pages-meta-current-withlinks-processed"
    # The path to the json file that maps specific wiki pages to the location it's stored in in the tar file 
    # CHANGE PER COMPUTER 
    JSON_INDEX_PATH = 'wikidump_index.json'
    pipeline = StandardBM25Pipeline(ROOT_DIR,JSON_INDEX_PATH)
    query = "what is information retreival ?"
    k = 10
    retrived_docs = pipeline.strategy(query=query,k=k)
    print(retrived_docs)
