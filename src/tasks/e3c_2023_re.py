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


class E3CREPertainsTo(Task):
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
        return """You are an expert medical doctor. You need to extract all relations between laboratory tests and their related results and measurements fro a clinical note.
        You need to return the result or the measurement of a test, then the test itself."""

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        return """The objective is to extract the information about relations between laboratory tests and their related results and measurements from a clinical note.
        Each relation is composed by 2 items: the result or the measurement of a test, and the test itself. The result or the measurement of a test is the first item, and the test itself is the second item.
Rules:
- The extracted items must appear in the text.
- Do not include any words or chars that are not mentioned in the text.
- If no relation is mentioned, return an empty list.
- One result can refer to multiple tests
- One test can refer to multiple results.

Output Format:
Provide your answer as a JSON object. ONLY the JSON object, without any additional text:
{
    "relations": [ 
                    ["result_measurment1", "reference_test1"],
                    ["result_measurment2", "reference_test2"] 
                    ...
                ]
}
""".strip()

    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class RelationExtraction(BaseModel):
            relations: List[List[str]]

        return RelationExtraction

    def _precompute_examples(self):
        """
        Divide the training examples into classes from which we will sample the few-shot examples.
        This allows to select a equal number of few-shot examples from each class
        """
        train_data = self.get_split("train")
        self.examples = {
            "empty": [],
            "not_empty": []
        }
        for example in train_data:
            for value in example["answer"].__dict__.values():
                if value == []:
                    self.examples["empty"].append(example)
                else:
                    self.examples["not_empty"].append(example)

    # def get_few_shot(self):
    #     return random.sample(
    #         self.examples, min(self.num_examples_few_shot, len(self.examples))
    #     )
    def get_few_shot(self):
        num_examples = self.num_examples_few_shot
        examples_per_class = num_examples // len(self.examples)
        remaining = num_examples % len(self.examples)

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

    def read_dataset(self, dataset: str):
        data = Dataset.from_json(dataset)
        processed_data = [] 
        for item in data:
            processed_data.append(
                {
                    "question": item['sentence'],
                    "answer": self.get_pydantic_model()(relations=item['RMLPERTAINSTOLink_relations']),
                    "test_case": 'E3C_RE',
                    "id": '',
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
        def get_TN_TP_FN_FP(pred_one_sentence:list[list], gt_one_sentence:list[list]):
            metrics = {"TP": 0,"FP": 0,"FN": 0}
            pred_set = set(tuple(item) for item in pred_one_sentence)
            gt_set = set(tuple(item) for item in gt_one_sentence)
            metrics["TP"] = len(pred_set.intersection(gt_set))
            metrics["FP"] = len(pred_set - gt_set)
            metrics["FN"] = len(gt_set - pred_set)
            return metrics
            
        metrics = {"TP": 0,"FP": 0,"FN": 0}
        for i, prediction in enumerate(predictions):
            pred_relations = prediction.relations if hasattr(prediction, 'relations') else []
            true_relations = data[i]["answer"].relations
            one_sentence_metrics = get_TN_TP_FN_FP(pred_relations, true_relations)
            metrics["TP"] += one_sentence_metrics["TP"]
            metrics["FP"] += one_sentence_metrics["FP"]
            metrics["FN"] += one_sentence_metrics["FN"]
        precision = metrics["TP"] / (metrics["TP"] + metrics["FP"]) if (metrics["TP"] + metrics["FP"]) > 0 else 0
        recall = metrics["TP"] / (metrics["TP"] + metrics["FN"]) if (metrics["TP"] + metrics["FN"]) > 0 else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0
        ) 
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
            data[i]["prediction"] = prediction.relations if hasattr(prediction, 'relations') else []
            data[i]["answer"] = data[i]["answer"].relations
            data[i]["unparsed_prediction"] = prediction.relations if hasattr(prediction, 'relations') else unparsed_predictions[i]
            data[i]["input"] = inputs[i]

        output_path = os.path.join(
            output_dir,
            self.output_path.replace(".json", f"_{split}.json"),
        )
        self._write_json(output_path, data)

    @staticmethod
    def _write_json(path: str, data: List[Dict]):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)