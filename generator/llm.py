from generator.base_generator import BaseGenerator, Response
from transformers import pipeline
import torch
import datetime
import uuid
import re 
from prompts.prompt_manager import Prompt_Manager, Prompt

Prompt_Manager("")
class LLMGenerator(BaseGenerator):

    def __init__(self,
                 model_name: str = "LiquidAI/LFM3-1.7B",
                 prompt_type: str = "meta",
                 prompt_version: str = "v1"
                 ):
        super().__init__()
        self.model_name = model_name
        self.temperature = 0.1 
        self.top_k = 50 
        self.repetition_penalty = 1.0 
        self.max_new_tokens=1024
        self.enable_thinking = False
        self.prompt_manager = Prompt_Manager("prompts")
        self.prompt_manager.load_prompt(Prompt(prompt_type,prompt_version))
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
        
        messages = self.prompt_manager.build_prompt_message({
            "relevant_passages" : passages,
            "question" : query
        })
        return messages 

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

        messages = self._build_context(query,context)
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
