# Given a depth, initial list of documents d_0 ,retreive documents linked in the in these documents 
# 

from .base_retriever import BaseRetriever, Document, RetrievalResult
import bz2, glob, json, re
from urllib.parse import unquote
from collections import defaultdict
from wikidump_loader.index_wikidump import WikiIndex
LINK_RE = re.compile(r'<a href="([^"]+)">(.*?)</a>')

def norm(t):
    return unquote(t).replace("_", " ").strip().lower()

class HyperlinkRetriever(BaseRetriever):
    def get_links_from_doc(doc:Document):
        doc.text
        pass

    def index(self, documents):
        # create_hyperlink_graph()
        pass

    def _retrieve(self,query:str,k:int,depth:int):
        results = []
        for i in self._searcher:
            results.append(RetrievalResult(document=Document(i),score=0))

        for i in range(depth):
            for j in results:
                results.extend(self.index(results))

        





    