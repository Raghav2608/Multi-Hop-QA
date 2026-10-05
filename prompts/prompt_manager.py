from dataclasses import dataclass
import yaml
from typing import Dict, List
from os import path

ROLES = ["system","user","assistant","tool"]

class PromptNotLoaded(Exception):
    def __init__(self):
        super().__init__("prompt not loaded use method load_prompt() with a valid prompt first")

@dataclass
class Prompt:
    """class for native prompts"""
    prompt_name : str
    prompt_version: int

class Prompt_Manager():
    '''Class to Version and Build Prompts'''
    def __init__(self,base_dir:str):
        self.base_dir : str = base_dir
        self.current_prompt_dict : Dict[str,str] = None
        self.current_prompt : Prompt = None 
    
    def load_prompt(self,prompt:Prompt):
        self.current_prompt = prompt
        with open(path.join(self.base_dir,
                            prompt.prompt_name,
                            prompt.prompt_version + '.yaml')
                            ) as f:
            self.current_prompt_dict = yaml.safe_load(f)
    
    def build_prompt_message(self,insertions: Dict[str,str]):
        if not self.current_prompt:
            raise PromptNotLoaded
        messages : List[Dict] = []
        for k,v in self.current_prompt_dict.items():
            if k in ROLES:
                messages.append({"role": k,"content":v.format(**insertions)})
        
        return messages
