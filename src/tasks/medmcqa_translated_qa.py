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

from .medqa_translated_qa import MedQATranslated

random.seed(33)


class MedMCQATranslated(MedQATranslated):
    def __init__(
        self,
        num_examples_few_shot: int = 4,
        **kwargs,
    ):
        super().__init__(
            num_examples_few_shot=num_examples_few_shot,
            **kwargs,
        )

    def read_dataset(self, dataset: str):
        data = Dataset.from_json(dataset)
        processed_data = [] 
        for item in data:
            model = self.get_pydantic_model()
            processed_data.append(
                {
                    "question": self.get_formatted_question(question=item['full_question'], options=item['options']),
                    "answer": model(answer=item['correct_option']),
                    "test_case": 'MEDMCQA_TRANSLATED',
                    "id": item['id'],
                }
            )

        return processed_data
