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


class PsyNitCognitiveSymptoms(CardioCCC):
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
            return "You are an AI assistant trained for named entity recognition. You are given a text and you need to extract Cognitive symptoms mentioned in the text."
        else:
            return "Process this text: "

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        if self.is_instructed_model:
            return """
Analyze the given text and extract all named entities that are cognitive symptoms.

Cognitive symptoms reflect the individual’s abilities in different cognitive domains. These are various aspects of high-level intellectual functioning, such as processing speed, reasoning, judgment, attention, memory, knowledge, decision-making, planning, language production and comprehension and visuospatial abilities.
In neuropsychiatric or cognitive disorders, various cognitive symptoms can be observed, showing the cognitive impairment of patients in different cognitive domains. Examples include: “Anomia” (anomie), “Capacità introspettiva” (introspective ability), “Organizzazione e pianificazione visuospaziale” (visuospatial organization and planning).

Rules:
- Extract cognitive symptoms exactly as they appear in the text.
- Do not include cognitive symptoms not mentioned in the text.
- If no cognitive symptoms are mentioned, return an empty list.

Output Format:
Provide your answer as a JSON object. ONLY the JSON object, without any additional text:
{
    "cognitive_symptoms": ["symptom1", "symptom2", ...]
}
""".strip()
        else:
            return ""
        
    
    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class SequenceLabelling(BaseModel):
            cognitive_symptoms: List[str]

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

    def _extract_cognitive_symptoms(self, item):
        cognitive_symptoms = [ent['text'] for ent in item['entities'] if ent['type']=='SINTOMI COGNITIVI']
        return cognitive_symptoms

    def read_dataset(self, dataset: str):
        data = Dataset.from_json(dataset)
        processed_data = [] 
        self.verbose = True if 'test' in dataset else False
        for item in data:
            cognitive_symptoms = (
                self._extract_cognitive_symptoms(item)
            )
            processed_data.append(
                {
                    "question": item['text'],
                    "answer": self.get_pydantic_model()(cognitive_symptoms=cognitive_symptoms)
                    if cognitive_symptoms is not None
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
            if not hasattr(prediction, 'cognitive_symptoms'):
                pred_cognitive_symptoms = []
            else:
                pred_cognitive_symptoms = prediction.cognitive_symptoms
            true_cognitive_symptoms = data[i]["answer"].cognitive_symptoms

            true_iob = self._convert_to_iob(data[i]["tokens"], true_cognitive_symptoms)
            pred_iob = self._convert_to_iob(data[i]["tokens"], pred_cognitive_symptoms)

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
            if not hasattr(prediction, 'cognitive_symptoms'):
                data[i]["prediction"] = []
                data[i]["unparsed_prediction"] = unparsed_predictions[i]
            else:
                data[i]["prediction"] = prediction.cognitive_symptoms
                data[i]["unparsed_prediction"] = prediction.cognitive_symptoms
            data[i]["answer"] = data[i]["answer"].cognitive_symptoms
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




class PsyNitNeuropsychiatricSymptoms(CardioCCC):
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
            return "You are an AI assistant trained for named entity recognition. You are given a text and you need to extract Neuropsychiatric symptoms mentioned in the text."
        else:
            return "Process this text: "

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        if self.is_instructed_model:
            return """
Analyze the given text and extract all named entities that are neuropsychiatric symptoms.

Refer to a set of non-cognitive symptoms that occur in the majority of patients with dementia during the course of the disease. 
These symptoms are referred to behavioral changes (such as mood disorders, anxiety, sleep problems, apathy, delusions, hallucinations), behavioral problems (like disinhibition, irritability or aggression), aberrant motor behavior and changes in eating behavior. 
Examples include: “Apatico” (apathetic), “Sintomi depressivi” (depressive symptoms), “Irritabile” (irritable).

Rules:
- Extract neuropsychiatric symptoms exactly as they appear in the text.
- Do not include neuropsychiatric symptoms not mentioned in the text.
- If no neuropsychiatric symptoms are mentioned, return an empty list.

Output Format:
Provide your answer as a JSON object. ONLY the JSON object, without any additional text:
{
    "neuropsychiatric_symptoms": ["symptom1", "symptom2", ...]
}
""".strip()
        else:
            return ""

    
    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class SequenceLabelling(BaseModel):
            neuropsychiatric_symptoms: List[str]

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

    def _extract_neuropsychiatric_symptoms(self, item):
        neuropsychiatric_symptoms = [ent['text'] for ent in item['entities'] if ent['type']=='SINTOMI NEUROPSICHIATRICI']
        return neuropsychiatric_symptoms

    def read_dataset(self, dataset: str):
        data = Dataset.from_json(dataset)
        processed_data = [] 
        self.verbose = True if 'test' in dataset else False
        for item in data:
            neuropsychiatric_symptoms = (
                self._extract_neuropsychiatric_symptoms(item)
            )
            processed_data.append(
                {
                    "question": item['text'],
                    "answer": self.get_pydantic_model()(neuropsychiatric_symptoms=neuropsychiatric_symptoms)
                    if neuropsychiatric_symptoms is not None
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
            if not hasattr(prediction, 'neuropsychiatric_symptoms'):
                pred_neuropsychiatric_symptoms = []
            else:
                pred_neuropsychiatric_symptoms = prediction.neuropsychiatric_symptoms
            true_neuropsychiatric_symptoms = data[i]["answer"].neuropsychiatric_symptoms

            true_iob = self._convert_to_iob(data[i]["tokens"], true_neuropsychiatric_symptoms)
            pred_iob = self._convert_to_iob(data[i]["tokens"], pred_neuropsychiatric_symptoms)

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
            if not hasattr(prediction, 'neuropsychiatric_symptoms'):
                data[i]["prediction"] = []
                data[i]["unparsed_prediction"] = unparsed_predictions[i]
            else:
                data[i]["prediction"] = prediction.neuropsychiatric_symptoms
                data[i]["unparsed_prediction"] = prediction.neuropsychiatric_symptoms
            data[i]["answer"] = data[i]["answer"].neuropsychiatric_symptoms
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

