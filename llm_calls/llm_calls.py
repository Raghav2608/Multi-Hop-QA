from litellm import completion
from typing import List,Dict
import os
from dotenv import load_dotenv

load_dotenv() 

def call_llm(model:str,temperature:float,messages:List[Dict],**kwargs):
    """calls the llm on the messages generated.

    `model` uses LiteLLM's provider prefix, e.g. "mistral/mistral-small-latest".
    Extra kwargs (max_tokens, top_p, ...) are passed through to the API.
    """
    response = completion(model=model,
               messages=messages,
               temperature=temperature,
               api_key=os.getenv("MISTRAL_API_KEY"),
               **kwargs)
    return response
