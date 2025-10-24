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

from .e3c_2023_ner import E3CNERClinicalEntities, E3CNERBodyParts

random.seed(33)

class E3CNERClinicalEntitiesRevised(E3CNERClinicalEntities):
    """
    E3C Clinical Entities task
    """

    def __init__(self, **kwargs):
        super().__init__(
            **kwargs,
        )

class E3CNERBodyPartsRevised(E3CNERBodyParts):
    """
    E3C Body Parts task
    """

    def __init__(self, **kwargs):
        super().__init__(
            **kwargs,
        )
