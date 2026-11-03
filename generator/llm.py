from generator.base_generator import BaseGenerator, Response
from transformers import pipeline
import torch
import datetime
import uuid
import re 


class LLMGenerator(BaseGenerator):

    def __init__(self,
                 model_name: str = "LiquidAI/LFM3-1.7B",
                 ):
        super().__init__()
        self.model_name = model_name
        self.temperature = 0.1 
        self.top_k = 50 
        self.repetition_penalty = 1.0 
        self.max_new_tokens=1024
        self.enable_thinking = False
        
        self.SYSTEM_PROMPT = """
You answer multi-hop questions using only the Wikipedia passages provided.

Think briefly, in at most three short steps:
1. Bridge: name the entity that links the passages (e.g. the person, film or place the question refers to indirectly).
2. Fact: quote the one sentence from the passages that answers the question about that entity.
3. Stop: once you have that fact, stop reasoning. Do not consider alternatives unless the fact is missing.

If several candidates appear in the passages, pick the one that most directly matches the wording of the question.

Answer rules:
- Use only information stated in the passages. Do not use outside knowledge.
- Give the shortest possible answer: a name, date, number or short phrase, copied exactly from the passages. Do not write a sentence.
- If the question can be answered with yes or no, answer only "yes" or "no".

End your response with exactly one line in this format:
Answer: <answer>
"""

        self.PASSAGE_TEMPLATE = """
        Passages:

{relevant_passages} 

Question: {question}"""

        self.generator = pipeline(
            "text-generation",
            model=self.model_name,
            trust_remote_code = True,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
            dtype=torch.float16,
        )

    def _build_context(self, query, context):
        """Concatenate passages into one string, highest relevance first.

        Returns the context string and, for each passage, its (char_start, char_end, title)
        so an answer can be traced back to the passage it came from.
        """
        ranked = sorted(context, key=lambda r: r.score, reverse=True)

        passages = ""
        for i,r in enumerate(ranked):
            title = r.document.metadata.get("title") or str(r.document.id)
            passages += f"[{i+1}] Title: {title}\n{r.document.text}\n\n"

        user_message = self.PASSAGE_TEMPLATE.format(relevant_passages = passages, question = query)
        return user_message 

    def _extract_answer(self, content):
        text = re.sub(r"<think>.*?(?:</think>|$)", "", content, flags=re.DOTALL)
        # every line that starts with "Answer:"; keep the last one
        matches = re.findall(r"^\s*Answer:\s*(.+?)\s*$", text, flags=re.MULTILINE)
        if matches:
            answer = matches[-1]
        else:                                       
            lines = [l for l in text.splitlines() if l.strip()]
            answer = lines[-1] if lines else ""
        return answer.strip().strip('."\'*')
    
    def generate(self, query, context):
        if not context:
            return Response(
                id=str(uuid.uuid4()),
                created_at=datetime.datetime.now(),
                error="no passages given",
                body={"answer": ""},
                metadata={"score": None},
            ) 

        messages = [{"role" : "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": self._build_context(query,context)}]
        print(messages)
        output = self.generator(
                    messages,
                    do_sample=True,
                    temperature=self.temperature,
                    top_k=self.top_k,
                    repetition_penalty=self.repetition_penalty,
                    max_new_tokens=self.max_new_tokens,
                    tokenizer_encode_kwargs={"enable_thinking": self.enable_thinking},
                )
        # generated_text is the whole chat; the model's reply is the last message
        content = output[0]["generated_text"][-1]["content"]
        answer = self._extract_answer(content)

        return Response(
            id=str(uuid.uuid4()),
            created_at=datetime.datetime.now(),
            # no Answer: line usually means the reply hit max_new_tokens
            error=None if "Answer:" in content else "no Answer: line in model output",
            body={"answer": answer},
            metadata={"score": None,
                      "raw_output": content},
        )
