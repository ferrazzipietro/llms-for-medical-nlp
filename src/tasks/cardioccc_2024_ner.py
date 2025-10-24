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

random.seed(33)


class CardioCCC(Task):
    def __init__(
        self,
        num_examples_few_shot: int = 2,
        **kwargs,
    ):
        super().__init__(
            num_examples_few_shot=num_examples_few_shot,
            **kwargs,
        )
        self._precompute_examples()

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        if self.is_instructed_model:
            return "You are an AI assistant trained for named entity recognition. You are given a text and you need to extract medications mentioned in the text."
        else:
            return "Process this text: "

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        if self.is_instructed_model:
            return """
Analyze the given text and extract all named entities that are medications.

Any specific product, compound or substance with a defined molecular composition and a therapeutic or preventive purpose.
It excludes general families and groups of drugs (e.g. statins, antibiotics).

Rules:
- Extract medications exactly as they appear in the text.
- Do not include medications not mentioned in the text.
- If no medications are mentioned, return an empty list.

Output Format:
Provide your answer as a JSON object. ONLY the JSON object, without any additional text:
{
    "medications": ["medication1", "medication2", ...]
}
""".strip()
        else:
            return ""

    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class SequenceLabelling(BaseModel):
            medications: List[str]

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

    def _extract_medications(self, item):
        medications = [ent['text'] for ent in item['entities'] if ent['type']=='FARMACO']
        return medications

    def read_dataset(self, dataset: str):
        data = Dataset.from_json(dataset)
        processed_data = [] 
        self.verbose = True if 'test' in dataset else False
        for item in data:
            medications = (
                self._extract_medications(item)
            )
            processed_data.append(
                {
                    "question": item['text'],
                    "answer": self.get_pydantic_model()(medications=medications)
                    if medications is not None
                    else None,
                    "test_case": 'CARDIOCCC_2024',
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

    def _convert_to_iob(self, tokens: List[str], medications: List[str]) -> List[str]:
        """
        Convert tokens and medications to IOB2 format, handling multiple occurrences
        """
        # if self.verbose: print("\nConverting string to IOB")
        # if self.verbose: print("  ", tokens)
        # if self.verbose: print("  ", medications)
        iob_tags = ["O"] * len(tokens)
        # if self.verbose: print('  len(tokens): ', len(tokens))
        for medication in medications:
            medication_tokens = re.findall(r'\w+|[^\w\s]', medication, re.UNICODE) # medication.split()
            # if self.verbose: print('  len(medication_tokens): ', len(medication_tokens))
            # if self.verbose: print('  medication_tokens: ', medication_tokens)
            for i in range(len(tokens) - len(medication_tokens) + 1):
                # print('  tokens[i : i + len(medication_tokens)]: ', tokens[i : i + len(medication_tokens)])
                if medication_tokens and tokens[i : i + len(medication_tokens)] == medication_tokens:
                    if iob_tags[i] == "O":  # Only change if not already tagged
                        iob_tags[i] = "B-MED"
                        for j in range(1, len(medication_tokens)):
                            if iob_tags[i + j] == "O":
                                iob_tags[i + j] = "I-MED"
                            else:
                                break

        # Ensure valid IOB2 annotation
        for i in range(1, len(iob_tags)):
            if iob_tags[i] == "I-MED" and iob_tags[i - 1] == "O":
                iob_tags[i] = "B-MED"
        # print('iob_tags: ', iob_tags)
        return iob_tags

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
            if not hasattr(prediction, 'medications'):
                pred_medications = []
            else:
                pred_medications = prediction.medications
            true_medications = data[i]["answer"].medications

            true_iob = self._convert_to_iob(data[i]["tokens"], true_medications)
            pred_iob = self._convert_to_iob(data[i]["tokens"], pred_medications)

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
            if not hasattr(prediction, 'medications'):
                data[i]["prediction"] = []
                data[i]["unparsed_prediction"] = unparsed_predictions[i]
            else:
                data[i]["prediction"] = prediction.medications
                data[i]["unparsed_prediction"] = prediction.medications
            data[i]["answer"] = data[i]["answer"].medications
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
