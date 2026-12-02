from generator.base_generator import BaseGenerator, Response
import datetime
import uuid
import re
from prompts.prompt_manager import Prompt_Manager, Prompt
from llm_calls.llm_calls import call_llm

class LLMGenerator(BaseGenerator):

    def __init__(self,
                 model_name: str = "mistral/mistral-small-latest",
                 prompt_type: str = "meta",
                 prompt_version: str = "v1"
                 ):
        super().__init__()
        # LiteLLM model id: "mistral/" prefix routes the call to the Mistral API
        self.model_name = model_name
        self.temperature = 0.1
        self.max_tokens = 1024
        self.prompt_manager = Prompt_Manager("prompts")
        self.prompt_manager.load_prompt(Prompt(prompt_type,prompt_version))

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
        try:
            output = call_llm(self.model_name,
                              self.temperature,
                              messages,
                              max_tokens=self.max_tokens)
        except Exception as e:
            # API errors (rate limit, network, bad key) shouldn't kill a full run
            return Response(
                id=str(uuid.uuid4()),
                created_at=datetime.datetime.now(),
                error=f"{type(e).__name__}: {e}",
                body={"answer": ""},
                metadata={"score": None},
            )

        content = output.choices[0].message.content or ""
        answer = self._extract_answer(content)

        return Response(
            id=str(uuid.uuid4()),
            created_at=datetime.datetime.now(),
            # no Answer: line usually means the reply hit max_tokens
            error=None if "Answer:" in content else "no Answer: line in model output",
            body={"answer": answer},
            metadata={"score": None,
                      "raw_output": content},
        )
