from dotenv import load_dotenv
import json

from .manifest import TaskManifest, Task
from ..config import *

from .._vendor.verifier import extract_final_candidate, normalize_text

load_dotenv()

# ===== Prompts

MMLU_TEMP_VANILLA = '''
You are an expert academic assistant taking a high-level multiple-choice examination.
There is only one correct option.
Write the number of the correct answer on a new line as:
\\boxed{{NUMBER}}\n
Question:\n{query}\n
0. {choices[0]}
1. {choices[1]}
2. {choices[2]}
3. {choices[3]}
Answer:
'''
MMLU_TEMP_COT = '''
You are an expert academic assistant taking a high-level multiple-choice examination.
There is only one correct option.
Write the number of the correct answer on a new line as:
\\boxed{{NUMBER}}\n
Question:\n{query}\n
0. {choices[0]}
1. {choices[1]}
2. {choices[2]}
3. {choices[3]}
Let's walk through this step by step:
'''
MMLU_TEMP_ANSWER_ONLY = '''
You are an expert academic assistant taking a high-level multiple-choice examination.
There is only one correct option.
Write the number of the correct answer on a new line as:
\\boxed{{NUMBER}}\n
Question:\n{query}\n
0. {choices[0]}
1. {choices[1]}
2. {choices[2]}
3. {choices[3]}
Reply with ONLY the correct answer. Answer:
'''
MMLU_STANDARD = '''The following are multiple choice questions (with answers) about {subject}.
{examples}

{query}
A. {choices[0]}
B. {choices[1]}
C. {choices[2]}
D. {choices[3]}
Answer:'''
MMLU_STANDARD_EXAMPLES = '''
{query}
A. {choices[0]}
B. {choices[1]}
C. {choices[2]}
D. {choices[3]}
Answer: {answer}'''

# =====

class MMLUManifest(TaskManifest):
    bench_name = 'mmlu'
    hf_path = 'cais/mmlu'
    hf_name = 'all'
    splits = ('dev', 'validation', 'test', 'auxiliary_train')
    query_key = 'question'
    answer_key = 'answer'
    
    def __init__(self, split='dev', template=MMLU_STANDARD, template_name='standard', logit_scoring=True):
        super().__init__(split, template, template_name)
        assert self.template.find('{query}') != -1, 'Could not find {query} in prompt template'
        for i in range(0,4):
            assert self.template.find(f'{{choices[{i}]}}') != -1, f'Could not find {{choices[{i}]}} in prompt template'
        self.logit_scoring = logit_scoring  # log likelihood scoring instead of rollout and grading
        if self.logit_scoring:  # we need to load the few-shot examples first, and categorize them
            with open(self.data_dir / 'mmlu_dev.jsonl') as f:
                all_examples = [json.loads(line) for line in f if line.strip()]
                self.categorized_examples = {}
                for example in all_examples:
                    subject = example['subject']
                    if subject in self.categorized_examples:
                        self.categorized_examples[subject].append(example)
                    else:
                        self.categorized_examples[subject] = [example]
    
    def chat_prompt(self, task: Task) -> str:
        if self.logit_scoring:
            subject = task.properties['subject']
            subject_examples = self.categorized_examples[subject]
            examples = '\n'.join([MMLU_STANDARD_EXAMPLES.format(query=subject_example['question'],
                                                      choices=subject_example['choices'],
                                                      answer='ABCD'[subject_example['answer']])
                        for subject_example in subject_examples])
            return self.template.format(query=task.query, choices=task.properties['choices'], 
                                        subject=subject.replace('_', ' '),  # display format is with space
                                        examples=examples)
        else:
            return self.template.format(query=task.query, choices=task.properties['choices'])

    def grade_answer(self, extracted_answer: str, task: Task) -> tuple[int, str]:
        assert not self.logit_scoring, 'MMLUManifest.grade_answer only intended for rollout-based grading'
        correct_answer: int = task.answer
        
        # Parsing
        if not extracted_answer:  # if it fellback
            feedback = 'Did not get a boxed answer'
            score = 0
        elif extracted_answer.isnumeric():
            feedback = 'Graded'
            score = int(correct_answer == int(extracted_answer))
        else:
            feedback = 'Not a valid number'
            score = 0
        return score, feedback
    
    def extract_normalized_answer(self, output: str) -> str:
        assert not self.logit_scoring, 'MMLUManifest.extract_normalized_answer only intended for rollout-based grading'
        # don't need to normalize because it's 0, 1, 2, 3
        return extract_final_candidate(output, fallback=None)  