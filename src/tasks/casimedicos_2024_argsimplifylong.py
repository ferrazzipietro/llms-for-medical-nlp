import json
import os
import random
from typing import Dict, List
from datasets import Dataset
import pandas as pd

from pydantic import BaseModel
from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

from src.tasks.task import Task
import re

random.seed(33)


class Casimedicos2024(Task):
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

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        return "You are an AI assistant trained for named argument mining. You are given a text and you need to extract the arguments discussed in the text."

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        return """
Analyze the given text and extract all argument components. The components are composed by one or multiple words. They are defined as follows:
- Claims: a concluding statement made by the author about the outcome of the study
- Premises: corresponds to an observation or measurement in the study, which supports or attacks another argument component. It is important that they are observed facts, therefore, credible without further evidence

Rules:
- Extract arguments exactly as they appear in the text.
- Do not include arguments not mentioned in the text.
- If no arguments are mentioned, return an empty list.

Output Format:
Provide your answer as a JSON object. ONLY the JSON object, without any additional text:
{
    "claims": ["claim1", "claim2", ...],
    "premises": ["premise1", "premise2", ...]
}
""".strip()

    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class SequenceLabelling(BaseModel):
            claims: List[str]
            premises: List[str]

        return SequenceLabelling

    def _precompute_examples(self):
        """
        Divide the training examples into classes from which we will sample the few-shot examples.
        This allows to select a equal number of few-shot examples from each class
        """
        train_data = self.get_split("train")
        self.examples = {
            "with_claim": [],
            "with_premise": [],
            "without_anything": [],
        }
        for example in train_data:
            if example["answer"].dict()['claims'] != []:
                self.examples["with_claim"].append(example)
            elif example["answer"].dict()['premises'] != []:
                self.examples["with_premise"].append(example)
            else:
                self.examples["without_anything"].append(example)

    def get_few_shot(self):
        num_examples = self.num_examples_few_shot
        examples_per_class = num_examples // 3
        remaining = num_examples % 3

        few_shot_examples = []
        for label in self.examples:
            samples = random.sample(
                self.examples[label],
                min(examples_per_class, len(self.examples[label])),
            )
            few_shot_examples.extend(samples)

        # Add remaining examples randomly
        all_examples = [ex for examples in self.examples.values() for ex in examples]
        few_shot_examples.extend(random.sample(all_examples, remaining))

        random.shuffle(few_shot_examples)
        return few_shot_examples
    
    def _extract_arguments(self, tokens, labels):
        out = {            
            "claims": [],
            "premises": []
            }
        types = {
            "B-Claim": "claims",
            "I-Claim": "claims",
            "B-Premise": "premises",
            "I-Premise": "premises"
        }    
        current_type = None   
        current_argument = []
        for token, label in zip(tokens, labels):
            if label.startswith("B-"):
                if current_argument:
                    out[current_type].append(" ".join(current_argument))
                    current_argument = []
                current_type = types.get(label, None)
                if current_type:
                    current_argument.append(token)
            elif label.startswith("I-") and current_type:
                current_argument.append(token)
            elif current_argument:
                out[current_type].append(" ".join(current_argument))
                current_argument = []
        if current_argument:
            out[current_type].append(" ".join(current_argument))
        return out

    def read_dataset(self, dataset: str):
        data = Dataset.from_json(dataset)
        processed_data = [] 
        for item in data:
            text = " ".join(item["text_unfolded"])
            answer = (
                self._extract_arguments(item["text_unfolded"], item["labels_unfolded"])
            )
            processed_data.append(
                {
                    "question": text,
                    "answer": self.get_pydantic_model()(**answer)
                    if answer is not None
                    else None,
                    "test_case": 'CASIMEDICOS_ARG',
                    "id": item["id"],
                    "tokens": item["text_unfolded"],
                }
            )
        length_longest_example = max(
            [len(item["question"].split()) for item in processed_data]
        )
        if self.max_tokens < length_longest_example / 0.7:
            self.max_tokens = int(length_longest_example / 0.7) + 10

        return processed_data

    def _convert_to_iob(self, tokens: List[str], answer: Dict) -> List[str]:
        """
        Convert tokens and answer to IOB2 format, handling multiple occurrences
        """
        iob_tags = ["O"] * len(tokens)
        for key, values in answer.items():
            for value in values:
                value_tokens = value.split()
                for i in range(len(tokens) - len(value_tokens) + 1):
                    if tokens[i : i + len(value_tokens)] == value_tokens:
                        try:
                            iob_tags[i]
                        except IndexError:
                            break
                        if iob_tags[i] == "O":
                            iob_tags[i] = f"B-{key.upper()}"
                            for j in range(1, len(value_tokens)):
                                if iob_tags[i + j] == "O":
                                    iob_tags[i + j] = f"I-{key.upper()}"
                                else:
                                    break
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

        for i, prediction in enumerate(predictions):
            true_arguments = data[i]["answer"].dict()
            if not hasattr(prediction, 'claims'):
                pred_arguments = {
                    "claims": [],
                    "premises": []
                }
            else: 
                pred_arguments = prediction.dict()
            true_iob = self._convert_to_iob(data[i]["tokens"], true_arguments)
            pred_iob = self._convert_to_iob(data[i]["tokens"], pred_arguments)

            true_labels.append(true_iob)
            pred_labels.append(pred_iob)
        precision = precision_score(true_labels, pred_labels, scheme=IOB2)
        recall = recall_score(true_labels, pred_labels, scheme=IOB2)
        f1 = f1_score(true_labels, pred_labels, scheme=IOB2)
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
            data[i]["prediction"] = prediction.dict() if hasattr(prediction, 'claims') else [] 
            data[i]["answer"] = data[i]["answer"].dict()
            data[i]["unparsed_prediction"] = prediction.dict() if hasattr(prediction, 'claims') else unparsed_predictions[i]
            data[i]["input"] = inputs[i]
        df = pd.DataFrame({
            'id': [item['id'] for item in data],
            'Prediction (correct option)': [item['prediction'] for item in data]
            })
        df = df.rename(columns={"id": "input", "answer": "output"})        
        df.to_csv(os.path.join(output_dir,self.output_path.replace(".json", f"_{split}.csv"),), index=False)
        output_path = os.path.join(
            output_dir,
            self.output_path.replace(".json", f"_{split}.json"),
        )
        output_path = os.path.join(
            output_dir,
            self.output_path,
        )
        self._write_json(output_path, data)

    @staticmethod
    def _write_json(path: str, data: List[Dict]):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)
