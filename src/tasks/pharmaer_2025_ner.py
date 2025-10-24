import json
import os
import random
from typing import Dict, List

from pydantic import BaseModel
from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

from src.tasks.task import Task
from datasets import Dataset

random.seed(33)


class PharmaER(Task):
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
        return "You are an AI assistant trained for named entity recognition. You are given a text and you need to extract {entity_type} mentioned in the text."

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        return """
Analyze the given text and extract all named entities that are {entity_type}.

{entity_type_description}

Rules:
- Extract {entity_type} exactly as they appear in the text.
- Do not include {entity_type} not mentioned in the text.
- If no {entity_type} are mentioned, return an empty list.

Output Format:
Provide your answer as a JSON object:
{{
    "{entity_type}": ["{entity_type}1", "{entity_type}2", ...]
}}
""".strip()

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

    def _extract_entities(self, tokens, labels, task_acronim:str):
        entities = []
        current_entity = []
        for token, label in zip(tokens, labels):
            if label.startswith(f"B-{task_acronim}"):
                if current_entity:
                    entities.append(" ".join(current_entity))
                    current_entity = []
                current_entity.append(token)
            elif label.startswith(f"I-{task_acronim}"):
                current_entity.append(token)
            elif current_entity:
                entities.append(" ".join(current_entity))
                current_entity = []
        if current_entity:
            entities.append(" ".join(current_entity))
        return entities

    def read_dataset(self, dataset: str):
        data = Dataset.from_json(dataset)
        # data = data.select(range(2))

        processed_data = []
        for item in data:
            text = " ".join(item["tokens"])
            entities = (
                self._extract_entities(item["tokens"], item["ner_tags"])
            )
            field_name = list(self.get_pydantic_model().__annotations__.keys())[0]
            answer_dict = {field_name: entities}
            processed_data.append(
                {
                    "question": text,
                    "answer": self.get_pydantic_model()(**answer_dict),
                    "test_case": 'PHARMAER',
                    "id": item["id"],
                    "tokens": item["tokens"],
                }
            )
        length_longest_example = max(
            [len(item["question"].split()) for item in processed_data]
        )
        if self.max_tokens < length_longest_example / 0.7:
            self.max_tokens = int(length_longest_example / 0.7) + 10

        return processed_data

    def _convert_to_iob(self, tokens: List[str], entities: List[str], task_acronim:str) -> List[str]:
        """
        Convert tokens and entities to IOB2 format, handling multiple occurrences
        """
        iob_tags = ["O"] * len(tokens)
        for entity in entities:
            entity_tokens = entity.split()
            for i in range(len(tokens) - len(entity_tokens) + 1):
                if tokens[i : i + len(entity_tokens)] == entity_tokens:
                    if iob_tags[i] == "O":  # Only change if not already tagged
                        iob_tags[i] = f"B-{task_acronim}"
                        for j in range(1, len(entity_tokens)):
                            if iob_tags[i + j] == "O":
                                iob_tags[i + j] = f"I-{task_acronim}"
                            else:
                                break

        # Ensure valid IOB2 annotation
        for i in range(1, len(iob_tags)):
            if iob_tags[i] == f"I-{task_acronim}" and iob_tags[i - 1] == "O":
                iob_tags[i] = f"B-{task_acronim}"

        return iob_tags

    def evaluate(self, predictions: List[BaseModel], split="dev", entity_type:str='') -> Dict[str, float]:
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
        print(f"Predictions start: {predictions}")
        print(f"Evaluating {len(predictions)} predictions for split {split} on entity type {entity_type}")
        print(f"entity_type: {entity_type}")
        print(f"predictions[0].dict(): {predictions[0].dict()}")
        print(f"hasattr(pred.dict(), entity_type): {hasattr(predictions[0].dict(), entity_type)}")
        predictions = [
            pred.dict().get(entity_type, []) for pred in predictions
        ]
        print(f"Predictions: {predictions}")

        for i, prediction in enumerate(predictions):
            print(f"Processing prediction {i+1}/{len(predictions)}")
            # true_entities = data[i]["answer"].entities
            # pred_entities = prediction.entities if hasattr(prediction, 'entities') else []

            # true_iob = self._convert_to_iob(data[i]["tokens"], true_entities)
            # pred_iob = self._convert_to_iob(data[i]["tokens"], pred_entities)

            # true_labels.append(true_iob)
            # pred_labels.append(pred_iob)
            true_entities = data[i]["answer"].dict()[entity_type]
            pred_entities = prediction
            print(f"True entities: {true_entities}")
            print(f"Predicted entities: {pred_entities}")

            true_iob = self._convert_to_iob(data[i]["tokens"], true_entities)
            pred_iob = self._convert_to_iob(data[i]["tokens"], pred_entities)
            print(f"True IOB: {true_iob}")
            print(f"Predicted IOB: {pred_iob}")
            print("")

            true_labels.append(true_iob)
            pred_labels.append(pred_iob)

        precision = precision_score(true_labels, pred_labels, scheme=IOB2)
        recall = recall_score(true_labels, pred_labels, scheme=IOB2)
        f1 = f1_score(true_labels, pred_labels, scheme=IOB2)

        return {"precision": precision, "recall": recall, "f1": f1}

    def build_validation_file(self, inputs: List[str], predictions: List[BaseModel], output_dir: str, split: str, unparsed_predictions: List[BaseModel], entity_type:str=''):
        """
        Builds a validation file with the predictions

        Args:
            predictions (List[str]): List of predictions
            split (str, optional): Split to evaluate on. Defaults to "dev".
        """

        data = self.get_split(split)
        assert len(data) == len(predictions)
        predictions = [
            pred.dict()[entity_type] if hasattr(pred, entity_type) else [] for pred in predictions
        ]
        for i, prediction in enumerate(predictions):
            data[i]["prediction"] = prediction
            data[i]["answer"] = data[i]["answer"].dict()[entity_type]
            data[i]["unparsed_prediction"] = prediction if hasattr(unparsed_predictions[i], entity_type) else unparsed_predictions[i]
            data[i]["input"] = inputs[i]

        output_path = os.path.join(
            output_dir,
            self.output_path.replace(".json", "_val.json"),
        )
        self._write_json(output_path, data)

    @staticmethod
    def _write_json(path: str, data: List[Dict]):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)


class PharmaERDrug(PharmaER):
    def get_system_prompt(self):
        return super().get_system_prompt().format(entity_type="drugs")
    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        return super().get_instruction().format(
            entity_type="drugs",
            entity_type_description="A drug is any substance (other than food) that is used to prevent, diagnose, treat, or relieve symptoms of a disease or abnormal condition.",
        )
    def _convert_to_iob(self, tokens: List[str], entities: List[str], task_acronim:str='DRUG') -> List[str]:
        return super()._convert_to_iob(tokens=tokens, entities=entities, task_acronim='DRUG')
    def _extract_entities(self, tokens, labels, task_acronim:str='DRUG'):
        return super()._extract_entities(tokens=tokens, labels=labels, task_acronim='DRUG')
    
    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class SequenceLabelling(BaseModel):
            drugs: List[str]

        return SequenceLabelling

    def evaluate(self, predictions: List[BaseModel], split="dev") -> Dict[str, float]:
        """
        Evaluates the prediction on the given split

        Args:
            prediction (str): Prediction string
            split (str, optional): Split to evaluate on. Defaults to "dev".

        Returns:
            Dict[str, float]: Dictionary with the evaluation metric
        """
        return super().evaluate(predictions=predictions, split=split, entity_type='drugs')  
    def build_validation_file(self, inputs: List[str], predictions: List[BaseModel], output_dir: str, split: str, unparsed_predictions: List[BaseModel], entity_type:str=''):
        return super().build_validation_file(inputs=inputs, predictions=predictions, output_dir=output_dir, split=split, unparsed_predictions=unparsed_predictions, entity_type='drugs')

class PharmaERDisease(PharmaER):
    def get_system_prompt(self):
        return super().get_system_prompt().format(entity_type="diseases")
    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        return super().get_instruction().format(
            entity_type="diseases",
            entity_type_description="A disease is an abnormal condition that affects the structure or function of part or all of the body and is usually associated with specific signs and symptoms.",
        )
    def _convert_to_iob(self, tokens: List[str], entities: List[str], task_acronim:str='DISEASE') -> List[str]:
        return super()._convert_to_iob(tokens=tokens, entities=entities, task_acronim='DISEASE')
    def _extract_entities(self, tokens, labels, task_acronim:str='DISEASE'):
        return super()._extract_entities(tokens=tokens, labels=labels, task_acronim='DISEASE')
    
    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class SequenceLabelling(BaseModel):
            diseases: List[str]

        return SequenceLabelling
    def evaluate(self, predictions: List[BaseModel], split="dev") -> Dict[str, float]:
        return super().evaluate(predictions=predictions, split=split, entity_type='diseases')
    def build_validation_file(self, inputs: List[str], predictions: List[BaseModel], output_dir: str, split: str, unparsed_predictions: List[BaseModel], entity_type:str=''):
        return super().build_validation_file(inputs=inputs, predictions=predictions, output_dir=output_dir, split=split, unparsed_predictions=unparsed_predictions, entity_type='diseases')

class PharmaERSymptom(PharmaER):
    def get_system_prompt(self):
        return super().get_system_prompt().format(entity_type="symptoms")
    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        return super().get_instruction().format(
            entity_type="symptoms",
            entity_type_description="a symptom is something that a person feels or experiences that may indicate that they have a disease or condition.",
        )
    def _convert_to_iob(self, tokens: List[str], entities: List[str], task_acronim:str='SYMPTOM') -> List[str]:
        return super()._convert_to_iob(tokens=tokens, entities=entities, task_acronim='SYMPTOM')
    def _extract_entities(self, tokens, labels, task_acronim:str='SYMPTOM'):
        return super()._extract_entities(tokens=tokens, labels=labels, task_acronim='SYMPTOM')
    
    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class SequenceLabelling(BaseModel):
            symptoms: List[str]

        return SequenceLabelling
    def evaluate(self, predictions: List[BaseModel], split="dev") -> Dict[str, float]:
        return super().evaluate(predictions=predictions, split=split, entity_type='symptoms')
    def build_validation_file(self, inputs: List[str], predictions: List[BaseModel], output_dir: str, split: str, unparsed_predictions: List[BaseModel], entity_type:str=''):
        return super().build_validation_file(inputs=inputs, predictions=predictions, output_dir=output_dir, split=split, unparsed_predictions=unparsed_predictions, entity_type='symptoms')

class PharmaERAnatomical_parts(PharmaER):
    def get_system_prompt(self):
        return super().get_system_prompt().format(entity_type="anatomical_parts")
    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        return super().get_instruction().format(
            entity_type="anatomical_parts",
            entity_type_description="An anatomical part is a specific region or structure of the body, such as an organ, limb, or tissue.",
        )
    def _convert_to_iob(self, tokens: List[str], entities: List[str], task_acronim:str='ANATOMICAL_PART') -> List[str]:
        return super()._convert_to_iob(tokens=tokens, entities=entities, task_acronim='ANATOMICAL_PART')
    def _extract_entities(self, tokens, labels, task_acronim:str='ANATOMICAL_PART'):
        return super()._extract_entities(tokens=tokens, labels=labels, task_acronim='ANATOMICAL_PART')
    def get_pydantic_model(self):
        class SequenceLabelling(BaseModel):
            anatomical_parts: List[str]
        return SequenceLabelling
    def evaluate(self, predictions: List[BaseModel], split="dev") -> Dict[str, float]:
        return super().evaluate(predictions=predictions, split=split, entity_type='anatomical_parts')
    def build_validation_file(self, inputs: List[str], predictions: List[BaseModel], output_dir: str, split: str, unparsed_predictions: List[BaseModel], entity_type:str=''):
        return super().build_validation_file(inputs=inputs, predictions=predictions, output_dir=output_dir, split=split, unparsed_predictions=unparsed_predictions, entity_type='anatomical_parts')