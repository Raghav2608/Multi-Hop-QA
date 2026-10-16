from dotenv import load_dotenv
load_dotenv(override=True)
from retriever.bm25 import BM25Retriever
import tarfile, bz2, json

DATASET = "D:\\Datasets\\hotpotQA\\enwiki-20171001-pages-meta-current-withlinks-processed.tar.bz2"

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
    bm25 = BM25Retriever(prebuilt=True)
    retrived_docs = bm25.retrieve("what is philosophy ?")
    print(retrived_docs)
    # print(LuceneSearcher.list_prebuilt_indexes())
    # print(LuceneIndexReader.list_prebuilt_indexes())