import json
import os
import random
from typing import Dict, List
from datasets import Dataset

from pydantic import BaseModel, Field, field_validator
from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

from src.tasks.task import Task
import re

random.seed(33)


class MedExpQA(Task):
    def __init__(
        self,
        num_examples_few_shot: int = 4,
        **kwargs,
    ):
        super().__init__(
            num_examples_few_shot=num_examples_few_shot,
            **kwargs,
        )
        self._precompute_examples()
        self.max_tokens = 20

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        pass

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        return """Please choose the answer from the provided options. Your responses will be used for research purposes only, so please have a definite answer.
        Your answer must be one of the followings: 1, 2, 3, 4, 5
Output Format:
Provide your answer as a JSON object:
{
    "answer": "The answer identifier",
}"""
    
    def get_formatted_question(self):
        """
        Returns the guidelines for the task
        """
        pass

    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """
        class Answer(BaseModel):
            answer: int = Field(
                ...,
                ge=1,
                le=5,
            )
            @classmethod
            def validate_answer(cls, value):
                if not (1 <= value <= 5):
                    raise ValueError("Answer must be an integer between 1 and 5.")
                return -1
            @classmethod
            def __get_validators__(cls):
                yield cls.validate_answer

        return Answer

    def _precompute_examples(self):
        """
        Divide the training examples into classes from which we will sample the few-shot examples.
        This allows to select a equal number of few-shot examples from each class
        """
        train_data = self.get_split("train")

        # Sort the data by the length of the question (which includes the context)
        sorted_data = sorted(train_data, key=lambda x: len(x["question"]) + len(x["context"]))
        num_keep = int(len(sorted_data) * 0.6) # kkep only the shortest examples
        self.examples = sorted_data[:num_keep]

    def get_few_shot(self):
        return random.sample(
            self.examples, min(self.num_examples_few_shot, len(self.examples))
        )

    def _extract_disabilities(self, item):
        disabilities = [ent['text'] for ent in item['entities'] if ent['type']=='DISABILITY']
        return disabilities

    def read_dataset(self, dataset: str):
        data = Dataset.from_json(dataset)
        processed_data = [] 
        for item in data:
            context = self.get_context(item)
            model = self.get_pydantic_model()
            processed_data.append(
                {
                    "question": self.get_formatted_question(question=item['full_question'], options=item['options'], context=context),
                    "answer": model(answer=item['correct_option']),
                    "context": context,
                    "test_case": 'MEDEXPQA',
                    "id": item['id'],
                }
            )

        return processed_data
 

    def evaluate(self, predictions: List[BaseModel], split="dev") -> Dict[str, float]:
        """
        Evaluates the prediction on the given split

        Args:
            prediction (str): Prediction string
            split (str, optional): Split to evaluate on. Defaults to "dev".

        Returns:
            Dict[str, float]: Dictionary with the evaluation metric
        """

        data = self.get_split(split)

        assert len(data) == len(predictions)
        predictions = [
            pred.answer if hasattr(pred, 'answer') else '' for pred in predictions
        ]

        acc = sum(
            prediction == data[i]["answer"].answer
            for i, prediction in enumerate(predictions)
        ) / len(predictions)

        return {"accuracy": acc}
   

    def build_validation_file(self, inputs: List[str], predictions: List[BaseModel], output_dir: str, split: str, unparsed_predictions: List[BaseModel]):
        """
        Builds a validation file with the predictions

        Args:
            predictions (List[str]): List of predictions
            split (str, optional): Split to evaluate on. Defaults to "dev".
        """
        data = self.get_split(split)
        assert len(data) == len(predictions)
        for i, prediction in enumerate(predictions):
            data[i]["prediction"] = prediction.answer if hasattr(prediction, 'answer') else '' 
            data[i]["answer"] = data[i]["answer"].answer
            data[i]["unparsed_prediction"] = prediction.answer if hasattr(prediction, 'answer') else unparsed_predictions[i]
            data[i]["input"] = inputs[i]

        output_path = os.path.join(
            output_dir,
            self.output_path,
        )
        self._write_json(output_path, data)

    @staticmethod
    def _write_json(path: str, data: List[Dict]):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)


class MedExpQABasic(MedExpQA):

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        return "You are a helpful medical expert, and your task is to answer a multi-choice medical question."

    def get_formatted_question(self, question, options, context):
        """
        Returns the guidelines for the task
        """
        return f"""Here is the question: <<<{question}>>>
        Here are the potential choices: <<<{options}>>>
        The correct answer is:""".strip()  

    def get_context(self, item):
        """
        Returns the context for the task
        """
        return ''


class MedExpQARAG(MedExpQA):

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        return "You are a helpful medical expert, and your task is to answer a multi-choice medical question using some relevant contextual documents."

    def get_formatted_question(self, question, options, context):
        """
        Returns the guidelines for the task
        """
        return f"""Here is the question: <<<{question}>>>
        Here are the relevant documents: <<<{context}>>>
        Here are the potential choices: <<<{options}>>>
        The correct answer is:""".strip()  
    
    def get_context(self, item):
        """
        Returns the context for the task
        """
        list_of_contexts = [f'Context from source {i}: {cont["content"]}' for i, cont in enumerate(item['rag']['clinical_case_options']['MedCorp']['RRF-2'])]
        return "\n".join(list_of_contexts)

class MedExpQAExpertContext(MedExpQARAG):

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        return "You are a helpful medical expert, and your task is to answer a multi-choice medical question using some contextual information provided by an experienced and trustable colleague."

    def get_formatted_question(self, question, options, context):
        """
        Returns the guidelines for the task
        """
        return f"""Here is the question: <<<{question}>>>
        Here is the context provided by your colleague: <<<{context}>>>
        Here are the potential choices: <<<{options}>>>
        The correct answer is:"""

    def get_context(self, item):
        return item['full_answer_no_ref']