import torch

from datasets import load_dataset
from collections.abc import Iterable, Hashable
from pathlib import Path
import json
import os

from ..config import PATH_DATA

class Task:
    def __init__(self, *, id: Hashable, query: str, answer: str, properties: dict = None):
        self.id = id
        self.query = query
        self.answer = answer
        self.properties = properties


class TaskManifest:
    bench_name: str
    data_dir: Path = PATH_DATA
    hf_path: str
    hf_name: str
    splits: tuple[str]
    query_key: str
    answer_key: str
    answer_choices: tuple[str] = None  # used by Runner in logit scoring
    
    def __init__(self, split: str, template: str, template_name: str, logit_scoring = False):
        # Ensure split is valid
        if split not in self.splits: raise ValueError(...)
        self.split = split
        
        # Load into correct json container
        data_path_jsonl = self.data_dir / f'{self.bench_name}_{split}.jsonl'
        data_path_json = self.data_dir / f'{self.bench_name}_{split}.json'
        if data_path_json.exists():
            self.data_path = data_path_json
        else:
            self.data_path = data_path_jsonl

        # Data fields
        self.tasks: list[Task] = list()
        self.template = template
        self.template_name = template_name  # this is just used for display / label
        self.logit_scoring = logit_scoring
        
        # Loaded flag contract
        self.loaded = False
    
    # For display and config saving
    def describe(self) -> dict:
        return {
            'bench_name': self.bench_name,
            'split': self.split,
            'template': self.template,
            'template_name': self.template_name,
            'task_ids': [task.id for task in self.tasks]
        }
    
    # Load the tasks into the container, refuses if already loaded
    def load(self, *, indices: Iterable = None, download: bool = False):
        if self.loaded: raise ValueError('Tasks are already loaded')
        self.loaded = True
        self.tasks = []
        if not self.data_path.is_file() and download: self.download()
        with open(self.data_path) as f:
            # Load based on if it is json or jsonl
            if self.data_path.suffix == '.jsonl':
                tasks_raw: list[dict] = [json.loads(line) for line in f if line.strip()]
            else:  # .json
                tasks_raw: list[dict] = json.load(f)
            
            # Create ids for each task
            # This MUST yield the same ids for each task every time
            if indices is None:
                pairs = list(enumerate(tasks_raw))
            else:
                pairs = [(i, tasks_raw[i]) for i in indices]  # right now stores id as the index

            # Create tasks
            for id, task_raw in pairs:
                task = Task(id=id, query=task_raw[self.query_key], answer=task_raw[self.answer_key], properties=task_raw)
                self.tasks.append(task)
    
    # Generate the prompt for a task using the assigned template
    def chat_prompt(self, task) -> str:
        raise NotImplementedError
    
    # Combines extract_normalized_answer and grade_answer -> extracted, score, feedback
    def score(self, output: str, task: Task) -> tuple[str, int, str]:
        extracted = self.extract_normalized_answer(output)
        _score, feedback = self.grade_answer(extracted, task)
        return extracted, _score, feedback
    
    # extracted -> score, feedback
    def grade_answer(self, extracted: str, task: Task) -> tuple[int, str]:
        raise NotImplementedError
    
    # output -> extracted
    def extract_normalized_answer(self, output: str) -> str:
        raise NotImplementedError
    
    def __getitem__(self, idx):
        return self.tasks[idx]
    
    def __iter__(self):
        return iter(self.tasks)
    
    def __len__(self):
        return len(self.tasks)
    
    def download(self) -> None:
        load_dataset(self.hf_path, self.hf_name, split=self.split).to_json(self.data_path)

