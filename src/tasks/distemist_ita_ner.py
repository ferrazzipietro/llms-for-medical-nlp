import json
import os
import random
from typing import Dict, List
from datasets import Dataset

from pydantic import BaseModel
from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

from src.tasks.task import Task
import re

from .cardioccc_2024_ner import CardioCCC

random.seed(33)


class DistemistITA(CardioCCC):
    def __init__(
        self,
        num_examples_few_shot: int = 2,
        **kwargs,
    ):
        super().__init__(
            num_examples_few_shot=num_examples_few_shot,
            **kwargs,
        )

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        if self.is_instructed_model:
            return "You are an AI assistant trained for named disease recognition. You are given a text and you need to extract diseases mentioned in the text."
        else:
            return "Process this text: "

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        if self.is_instructed_model:
            return """
Analyze the given text and extract all named diseases.

A disease is an abnormal condition that affects the structure or function of part or all of the body and is usually associated with specific signs and symptoms.

Rules:
- Extract diseases exactly as they appear in the text.
- Do not include diseases not mentioned in the text.
- If no diseases are mentioned, return an empty list.

Output Format:
Provide your answer as a JSON object. ONLY the JSON object, without any additional text:
{
    "diseases": ["disease1", "disease2", ...]
}
""".strip()
        else:
            return ""
        
    
    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class SequenceLabelling(BaseModel):
            diseases: List[str]

        return SequenceLabelling

    def _precompute_examples(self):
        """
        Divide the training examples into classes from which we will sample the few-shot examples.
        This allows to select a equal number of few-shot examples from each class
        """
        train_data = self.get_split("train")

        # Sort the data by the length of the question (which includes the context)
        sorted_data = sorted(train_data, key=lambda x: len(x["question"]))

        # Calculate the number of examples to keep (80% of the total)
        num_keep = int(len(sorted_data) * 0.6)

        # Keep only the shortest 80% of examples
        self.examples = sorted_data[:num_keep]

    def get_few_shot(self):
        return random.sample(
            self.examples, min(self.num_examples_few_shot, len(self.examples))
        )

    def _extract_diseases(self, item):
        diseases = [ent['text'] for ent in item['entities']]
        return diseases

    def read_dataset(self, dataset: str):
        data = Dataset.from_json(dataset)
        processed_data = [] 
        self.verbose = True if 'test' in dataset else False
        for item in data:
            diseases = (
                self._extract_diseases(item)
            )
            processed_data.append(
                {
                    "question": item['text'],
                    "answer": self.get_pydantic_model()(diseases=diseases)
                    if diseases is not None
                    else None,
                    "test_case": 'PSYNIT_2024',
                    "id": item['id'],
                    "tokens": re.findall(r'\w+|[^\w\s]', item['text'], re.UNICODE),
                }
            )
        length_longest_example = max(
            [len(item["question"].split()) for item in processed_data]
        )
        if self.max_tokens < length_longest_example / 0.7:
            self.max_tokens = int(length_longest_example / 0.7) + 10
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

        true_labels = []
        pred_labels = []
        model = self.get_pydantic_model()

        for i, prediction in enumerate(predictions):
            if not hasattr(prediction, 'diseases'):
                pred_diseases = []
            else:
                pred_diseases = prediction.diseases
            true_diseases = data[i]["answer"].diseases

            true_iob = self._convert_to_iob(data[i]["tokens"], true_diseases)
            pred_iob = self._convert_to_iob(data[i]["tokens"], pred_diseases)

            true_labels.append(true_iob)
            pred_labels.append(pred_iob)
        precision = precision_score(true_labels, pred_labels, scheme=IOB2)
        recall = recall_score(true_labels, pred_labels, scheme=IOB2)
        f1 = f1_score(true_labels, pred_labels, scheme=IOB2)
        # print({"precision": precision, "recall": recall, "f1": f1})
        return {"precision": precision, "recall": recall, "f1": f1}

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
            if not hasattr(prediction, 'diseases'):
                data[i]["prediction"] = []
                data[i]["unparsed_prediction"] = unparsed_predictions[i]
            else:
                data[i]["prediction"] = prediction.diseases
                data[i]["unparsed_prediction"] = prediction.diseases
            data[i]["answer"] = data[i]["answer"].diseases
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

