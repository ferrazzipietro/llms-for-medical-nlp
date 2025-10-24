import json
import os
import random
from typing import Dict, List, Annotated
from datasets import Dataset

from pydantic import BaseModel, Field
from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

from src.tasks.task import Task
import re

random.seed(33)


class E3CNER(Task):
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
        pass

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        pass

    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class SequenceLabelling(BaseModel):
            entities: List[str] = Field(max_length=14)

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

    def _extract_entities(self, item, entity_type=str):
        entities = [ent['text'] for ent in item['entities'] if ent['type']==entity_type]
        return entities

    def read_dataset(self, dataset: str):
        data = Dataset.from_json(dataset)

        processed_data = [] 
        # self.verbose = True if 'test' in dataset else False
        for item in data:
            entities = (
                self._extract_entities(item)
                # if "test" not in dataset
                # else None
            )
            processed_data.append(
                {
                    "question": item['sentence'],
                    "answer": self.get_pydantic_model()(entities=entities)
                    if entities is not None
                    else None,
                    "test_case": 'E3C_2023',
                    "id": '',
                    "tokens": re.findall(r'\w+|[^\w\s]', item['sentence'], re.UNICODE),
                }
            )
        length_longest_example = max(
            [len(item["question"].split()) for item in processed_data]
        )
        if self.max_tokens < length_longest_example / 0.7:
            self.max_tokens = int(length_longest_example / 0.7) + 10
        # self.max_tokens = 15
        print(f"Max tokens for {self.__class__.__name__}: {self.max_tokens}")

        #Duplicate the data to have more examples
        #processed_data = processed_data * 4

        return processed_data

    def _convert_to_iob(self, tokens: List[str], entities: List[str], task_acronim:str) -> List[str]:
        """
        Convert tokens and entities to IOB2 format, handling multiple occurrences
        """
        iob_tags = ["O"] * len(tokens)
        for entity in entities:
            entity_tokens = re.findall(r'\w+|[^\w\s]', entity, re.UNICODE) # entity.split()
            for i in range(len(tokens) - len(entity_tokens) + 1):
                if entity_tokens and tokens[i : i + len(entity_tokens)] == entity_tokens:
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
            true_entities = data[i]["answer"].entities
            pred_entities = prediction.entities if hasattr(prediction, 'entities') else []

            true_iob = self._convert_to_iob(data[i]["tokens"], true_entities)
            pred_iob = self._convert_to_iob(data[i]["tokens"], pred_entities)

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
            data[i]["prediction"] = prediction.entities if hasattr(prediction, 'entities') else []
            data[i]["answer"] = data[i]["answer"].entities
            data[i]["unparsed_prediction"] = prediction.entities if hasattr(prediction, 'entities') else unparsed_predictions[i]
            data[i]["input"] = inputs[i]

        output_path = os.path.join(
            output_dir,
            self.output_path.replace(".json", f"_{split}.json"),
        )
        print("THIS IS THE DATA TO BE SAVED: ", data[0])
        self._write_json(output_path, data)

    @staticmethod
    def _write_json(path: str, data: List[Dict]):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)


class E3CNERClinicalEntities(E3CNER):
    """
    E3C Clinical Entities task
    """

    def __init__(self, **kwargs):
        super().__init__(
            **kwargs,
        )

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        if self.is_instructed_model:
            return "You are an AI assistant trained for named entity recognition. You are given a text and you need to extract clinical entitites mentioned in the text."
        else:
            return "Process this text:"

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        if self.is_instructed_model:
            return """
Analyze the given text and extract all named entities that are clinical entities.

Clinical entities encompass disorders, pathologies, and symptoms.

Rules:
- Extract clinical entities exactly as they appear in the text.
- Do not include entities not mentioned in the text.
- If no entities are mentioned, return an empty list.

Output Format:
Provide your answer as a JSON object. ONLY the JSON object, without any additional text:
{
    "entities": ["entity1", "entity2", ...]
}
""".strip()
        else:
            return ""
    
    def _convert_to_iob(self, tokens, entities):
        return super()._convert_to_iob(tokens, entities, task_acronim="CLENT")
    
    def _extract_entities(self, item):
        return super()._extract_entities(item, entity_type='CLINENTITY')
    

class E3CNERBodyParts(E3CNER):
    """
    E3C Clinical Entities task
    """

    def __init__(self, **kwargs):
        super().__init__(
            **kwargs,
        )

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        if self.is_instructed_model:
            return "You are an AI assistant trained for named entity recognition. You are given a text and you need to extractbody parts mentioned in the text."
        else:
            return "Process this text:"

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        if self.is_instructed_model:
            return """
Analyze the given text and extract all named entities that are bodyparts.


Rules:
- Extract clinical entities exactly as they appear in the text.
- Do not include entities not mentioned in the text.
- If no entities are mentioned, return an empty list.

Output Format:
Provide your answer as a JSON object. ONLY the JSON object, without any additional text:
{
    "entities": ["entity1", "entity2", ...]
}
""".strip()
        else:
            return ""
    
    def _convert_to_iob(self, tokens, entities):
        return super()._convert_to_iob(tokens, entities, task_acronim="BODYPART")
    
    def _extract_entities(self, item):
        return super()._extract_entities(item, entity_type='BODYPART')
    


