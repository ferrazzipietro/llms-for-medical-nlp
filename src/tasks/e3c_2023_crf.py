import json
import os
import random
from typing import Dict, List
from datasets import Dataset

from pydantic import BaseModel, Field
from enum import Enum

from seqeval.metrics import f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

from src.tasks.task import Task
import re
import string

random.seed(33)


class E3CCRF(Task):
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
        self.subtask = None

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        return """You are an expert clinical doctor. You have to answer a question on "{task_description}" about a patient. To do it, you are given the patient clinical history."""
        
    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        raise NotImplementedError
        
    def get_formatted_question(self):
        """
        Returns the guidelines for the task
        """
        return """Here is the patient clinical history: <<<{clinical_note}>>>
        Answer this question based on the patient clinical history: <<<{question}>>> """.strip()   

    def get_answer(self):
        """
        Returns the answer for the task
        """
        raise NotImplementedError
    
    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """
        raise NotImplementedError

    # def _precompute_examples(self):
    #     """
    #     Divide the training examples into classes from which we will sample the few-shot examples.
    #     This allows to select a equal number of few-shot examples from each class
    #     """
    #     train_data = self.get_split("train")

    #     # Sort the data by the length of the question (which includes the context)
    #     sorted_data = sorted(train_data, key=lambda x: len(x["question"]))

    #     # Calculate the number of examples to keep (80% of the total)
    #     num_keep = int(len(sorted_data) * 0.6)

    #     # Keep only the shortest 80% of examples
    #     self.examples = sorted_data[:num_keep]

    def _precompute_examples(self):
        """
        Divide the training examples into classes from which we will sample the few-shot examples.
        This allows to select a equal number of few-shot examples from each class
        """
        train_data = self.get_split("train")
        self.examples = {
            "not_available": [],
            "anything_else": []
        }
        for example in train_data:
            for value in example["answer"].__dict__.values():
                if self.not_available_answer in value:
                    self.examples["not_available"].append(example)
                else:
                    self.examples["anything_else"].append(example)

    # def get_few_shot(self):
    #     return random.sample(
    #         self.examples, min(self.num_examples_few_shot, len(self.examples))
    #     )
    def get_few_shot(self):
        num_examples = self.num_examples_few_shot
        examples_per_class = num_examples // 2
        remaining = num_examples % 2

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
        data = data.filter(lambda x: x['task'] == self.subtask)
        processed_data = [] 
        for item in data:
            processed_data.append(
                {
                    "question": self.get_formatted_question(crf_item=item['item'], clinical_note=item['clinical_note']),
                    "answer": self.get_pydantic_model()(answer=item['ground_truth']),
                    "test_case": 'E3C_CRF_2023',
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
        raise NotImplementedError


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
            self.output_path.replace(".json", f"_{split}.json"),
        )
        self._write_json(output_path, data)

    @staticmethod
    def _write_json(path: str, data: List[Dict]):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)


class E3CCRFDiagnosis(E3CCRF):
    """
    E3C Clinical Entities task
    """

    def __init__(self, **kwargs):
        self.subtask = "diagnosis"
        # self.not_available_answer = None
        # self.positive_answer = None
        # self.equivalent_to_not_available_answer = None
        super().__init__(
            **kwargs,
        )

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        template = super().get_system_prompt()
        return template.format(
            task_description="diagnosis",
        )

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """        
        return f"""Answer {self.positive_answer} if the patient's definitive diagnosis is the one indicated. If the information is not contained in the clinical history, answer with {self.not_available_answer}.
Output Format:
Provide your answer as a JSON object. ONLY the JSON object, without any additional text:
{{"answer": "The answer to the question"}}"""

    def get_formatted_question(self, crf_item:str, clinical_note:str):
        prompt = super().get_formatted_question().format(question=f"Is the definitive diagnosis {crf_item}?", clinical_note=f"{clinical_note}")
        return prompt.strip()    
    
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

        def get_TN_TP_FN_FP(pred, gt):
            gt =  gt.translate(str.maketrans('', '', string.punctuation))
            pred =  pred.translate(str.maketrans('', '', string.punctuation))
            if pred not in self.equivalent_to_not_available_answer and pred != self.positive_answer.lower().strip():
                return 'BAD_PRED'
            gt_is_not_available = gt.startswith(self.not_available_answer.lower().strip())
            if gt_is_not_available:
                if any([pred in el for el in self.equivalent_to_not_available_answer]):
                    return 'TN'
                else:
                    return 'FP'
            else:
                if pred == self.positive_answer.lower().strip():
                    return 'TP'
                else:
                    return 'FN'
        res = {'TP':0, 'FP':0, 'TN':0, 'FN':0, 'BAD_PRED':0, 'SKIP':0}
        for i, prediction in enumerate(predictions):
            pred = prediction.answer.lower().strip() if hasattr(prediction, 'answer') else ''
            gt = data[i]["answer"].answer.lower().strip()
            k = get_TN_TP_FN_FP(gt=gt, pred=pred)
            res[k] += 1
        FP = res['FP'] + res['BAD_PRED']
        metrics = {
            'precision': res['TP'] / (res['TP'] + FP       ) if (res['TP'] +       FP) > 0 else 0,
            'recall':    res['TP'] / (res['TP'] + res['FN']) if (res['TP'] + res['FN']) > 0 else 0,
            'bad_format_ratio': res['BAD_PRED'] / len(predictions) if len(predictions) > 0 else 0,
        }
        metrics['f1'] = 2 * metrics['precision'] * metrics['recall'] / (metrics['precision'] + metrics['recall']) if (metrics['precision'] + metrics['recall']) > 0 else 0
        return metrics
    
    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class LabelEnum(str, Enum):
            not_available = self.not_available_answer
            yes =  self.positive_answer
            no = 'No'

        class Identification(BaseModel):
            answer: LabelEnum

        return Identification
    
class E3CCRFDiagnosisItalian(E3CCRFDiagnosis):

    def __init__(self, **kwargs):
        self.not_available_answer = "non disponibile"
        self.equivalent_to_not_available_answer= ["non disponibile", "no"]
        self.positive_answer = "Sì"
        super().__init__(
            **kwargs,
        ) 
        self.max_tokens = len(self.not_available_answer.split()) + 50

class E3CCRFDiagnosisEnglish(E3CCRFDiagnosis):

    def __init__(self, **kwargs):
        self.not_available_answer = "not available"
        self.equivalent_to_not_available_answer= ["not available", "no"]
        self.positive_answer = "Yes"
        super().__init__(
            **kwargs,
        )
        self.max_tokens = len(self.not_available_answer.split()) + 50



class E3CCRFRml(E3CCRF):
    """
    E3C CRF RML task
    """

    def __init__(self, **kwargs):
        self.subtask = "rml"
        super().__init__(
            **kwargs,
        )
        self.max_tokens = 100

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        template = super().get_system_prompt()
        return template.format(
            task_description="lab test results and measures",
        )

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """        
        return f"""The answer can assume three different formats.
-if the test/exam has been performed only once, answer with the results of the test/exam.
-if the test/exam has been performed more than once, report all the results separated by the special token  [\MULTI_ANSWER]  (for example "RESULT_1 [\MULTI_ANSWER] RESULT_2").
-if the information is not contained in the clinical history, answer with '{self.not_available_answer}'
Output Format:
Provide your answer as a JSON object. ONLY the JSON object, without any additional text:
{{"answer": "The answer to the question"}}
 """.strip()

    def get_formatted_question(self, crf_item:str, clinical_note:str):
        prompt = super().get_formatted_question().format(question=f"What are the results and measures of {crf_item}?", clinical_note=f"{clinical_note}")
        return prompt.strip()    
    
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

        def get_TN_TP_FN_FP(pred, gt):
            def quick_clean(s):
                while True and len(s) > 1:
                    if s[-1] in string.punctuation:
                        s = s[:-1]
                    else:
                        return s
                return s
            pred = quick_clean(pred)
            gt = quick_clean(gt)
            if '[\multi_answer]' in gt:
                gt_rml_list = [quick_clean(el.split(':')[-1].strip()) for el in gt.split('[\multi_answer]')]
                pred_rml_list = [quick_clean(el.split(':')[-1].strip()) for el in pred.split('[\multi_answer]')]
                if len(gt_rml_list) > len(pred_rml_list):
                    return 'FN'
                elif len(gt_rml_list) < len(pred_rml_list):
                    return "FP"
                else:
                    for pred_item in pred_rml_list:
                        if pred_item not in gt_rml_list:
                            return 'FP'
                    return 'TP'
            gt_is_not_available = self.not_available_answer  in gt
            if gt_is_not_available:
                if self.not_available_answer in pred:
                    return 'TN'
                else:
                    return 'FP'
            else:
                if gt == pred:
                    return 'TP'
                if self.not_available_answer in pred:
                    return 'FN'
                else:
                    return 'BAD_PRED'

        res = {'TP':0, 'FP':0, 'TN':0, 'FN':0, 'BAD_PRED':0, 'SKIP':0}
        for i, prediction in enumerate(predictions):
            pred = prediction.answer.lower().strip() if hasattr(prediction, 'answer') else ''
            gt = data[i]["answer"].answer.lower().strip()
            k = get_TN_TP_FN_FP(gt=gt, pred=pred)
            res[k] += 1
        metrics = {
            'precision': res['TP'] / (res['TP'] + res['FP']) if (res['TP'] + res['FP']) > 0 else 0,
            'recall':    res['TP'] / (res['TP'] + res['FN']) if (res['TP'] + res['FN']) > 0 else 0,
            'bad_format_ratio': res['BAD_PRED'] / len(predictions) if len(predictions) > 0 else 0,
        }
        metrics['f1'] = 2 * metrics['precision'] * metrics['recall'] / (metrics['precision'] + metrics['recall']) if (metrics['precision'] + metrics['recall']) > 0 else 0
        return metrics
    
    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class QuestionAnwering(BaseModel):
            answer: str = Field(...,  min_lenght=1, max_lenght=100, description="The answer to the question")

        return QuestionAnwering
    
class E3CCRFRmlItalian(E3CCRFRml):
    def __init__(self, **kwargs):
        self.not_available_answer = "non disponibile"
        super().__init__(
            **kwargs,
        )

class E3CCRFRmlEnglish(E3CCRFRml):
    def __init__(self, **kwargs):
        self.not_available_answer = "not available"
        super().__init__(
            **kwargs,
        )
    
class E3CCRFHistory(E3CCRF):
    """
    E3C CRF History task
    """

    def __init__(self, use_simplification_of_answers:bool=True, **kwargs):
        self.subtask = "history"

        def _create_list_of_accepted_answers_history(history_answers_available):
            all = list(history_answers_available.keys())
            classes = ['polarity', 'contextualModality', 'permanence']
            levels_for_classes = {c: [l for l in all if l.startswith(c)] for c in classes}
            list_of_answers = ['non disponibile']
            for mod_cont in levels_for_classes['contextualModality']:
                for pol in levels_for_classes['polarity']:
                    for perm in levels_for_classes['permanence']:
                        if 'negative' in pol and 'non' not in mod_cont and 'not' not in mod_cont: 
                            a = f"{history_answers_available [pol]}"
                        else:
                            a = f"{history_answers_available [mod_cont]} {history_answers_available [pol]}, {history_answers_available [perm]}"
                        a = a.translate(str.maketrans('', '', string.punctuation))
                        list_of_answers.append(a.lower().strip())
            return list_of_answers
        history_answers_available = {k.replace('history_a_', ''):v for k,v in self.base_responses.items() if k.startswith('history_a')}
        for k_to_ignore in ['contextualModality_actual','contextualModality_hypotetical','contextualModality_hedged','contextualModality_missing','permanence_permanent','permanence_finite', 'permanence_missing']:
            history_answers_available[k_to_ignore] = ''
        self.list_of_accepted_answers_history = _create_list_of_accepted_answers_history(history_answers_available)
            
        self.use_simplification_of_answers = use_simplification_of_answers
        super().__init__(
            **kwargs,
        )
        self.max_tokens = max(
            [len(item.split()) for item in self.list_of_accepted_answers_history]
        ) + 50

    def get_system_prompt(self):
        """
        Returns the system prompt for the task
        """
        template = super().get_system_prompt()
        return template.format(
            task_description="patient history",
        )

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        
        return f"""
The answer is composed by three components: polarity, contextual modality, and permanence. You must combine these three components together to answer the question.
- contextual modality can be: a)'{self.base_responses['history_a_contextualModality_actual']}' if the answer is certain, b)'{self.base_responses['history_a_contextualModality_hypotetical']}' if the answer is hypothetical, c)'{self.base_responses['history_a_contextualModality_hedged']}' if the answer is probable.
- polarity can be: a)'{self.base_responses['history_a_polarity_positive']}' if the answer is affirmative, b) '{self.base_responses['history_a_polarity_negative']}' if the answer is negative.
- permanence can be: a)'{self.base_responses['history_a_permanence_permanent']}' if the object of the question is certainly permanent forever, b)'{self.base_responses['history_a_permanence_finite']}' if the object of the question is temporary or transitory, c)'{self.base_responses['history_a_permanence_missing']}' otherwise.

These three components must be combined in order: "contextual modality polarity, permanence". For example, if the question is "Does the patient have a history of diabetes?", the answer could be: "{self.base_responses['history_a_contextualModality_actual']} {self.base_responses['history_a_polarity_positive']}, {self.base_responses['history_a_permanence_finite']}", or "{self.base_responses['history_a_contextualModality_hedged']} {self.base_responses['history_a_polarity_missing']}, {self.base_responses['history_a_permanence_missing']}".

If the information is not contained in the clinical history, answer with '{self.base_responses['not_available']}'.
Do not add any preamble to the answer.

Output Format:
Provide your answer as a JSON object. ONLY the JSON object, without any additional text:
{{"answer": "The answer to the question"}}"""

    def get_formatted_question(self, crf_item:str, clinical_note:str):
        prompt = super().get_formatted_question().format(question=f"Does the patient have a history of {crf_item}?", clinical_note=f"{clinical_note}")
        return prompt.strip()    
    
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

        def get_TN_TP_FN_FP(pred, gt):
            def quick_clean(s):
                if self.use_simplification_of_answers:
                    s = s.replace(',', '')
                    s = self.mapping_all_answers_to_simplified.get(s, s)
                return s
            pred = quick_clean(pred)
            gt = quick_clean(gt)
            gt_is_not_available = self.base_responses['not_available']  in gt
            gt =  gt.translate(str.maketrans('', '', string.punctuation))
            pred =  pred.translate(str.maketrans('', '', string.punctuation))
            if (pred not in self.list_of_accepted_answers_history) and (self.base_responses['not_available'] not in pred):
                return 'BAD_PRED'
            if gt_is_not_available:
                if self.base_responses['not_available'] in pred:
                    return 'TN'
                else:
                    return 'FP'
            else:
                if gt == pred:
                    return 'TP'
                else:
                    return 'FN'

        res = {'TP':0, 'FP':0, 'TN':0, 'FN':0, 'BAD_PRED':0, 'SKIP':0}
        for i, prediction in enumerate(predictions):
            pred = prediction.answer.lower().strip() if hasattr(prediction, 'answer') else ''
            gt = data[i]["answer"].answer.lower().strip()
            k = get_TN_TP_FN_FP(gt=gt, pred=pred)
            res[k] += 1
        metrics = {
            'precision': res['TP'] / (res['TP'] + res['FP']) if (res['TP'] + res['FP']) > 0 else 0,
            'recall':    res['TP'] / (res['TP'] + res['FN']) if (res['TP'] + res['FN']) > 0 else 0,
            'bad_format_ratio': res['BAD_PRED'] / len(predictions) if len(predictions) > 0 else 0,
        }
        metrics['f1'] = 2 * metrics['precision'] * metrics['recall'] / (metrics['precision'] + metrics['recall']) if (metrics['precision'] + metrics['recall']) > 0 else 0
        return metrics
    
    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """

        class QuestionAnwering(BaseModel):
            answer: str = Field(..., max_lenght=100, description="The answer to the question")

        return QuestionAnwering
    
class E3CCRFHistoryEnglish(E3CCRFHistory):
    def __init__(self, **kwargs):
        self.not_available_answer = "not available"
        self.base_responses = { 'not_available': self.not_available_answer,
                        'history_a_polarity_positive':'yes',
                        'history_a_polarity_negative':'no',
                        'history_a_polarity_missing':'yes',
                        'history_a_contextualModality_actual':'Certainly',
                        'history_a_contextualModality_hypotetical':'Possibly',
                        'history_a_contextualModality_hedged':'Probably',
                        'history_a_contextualModality_missing':'',
                        'history_a_permanence_permanent':'chronic',
                        'history_a_permanence_finite':'certainly not chronic',
                        'history_a_permanence_missing':'possibly chronic'}    
        self.mapping_all_answers_to_simplified = {
                    'possibly yes certainly not chronic':'yes', 
                    'possibly yes possibly chronic':'yes', 
                    'no':'no', 
                    'yes certainly not chronic':'yes',
                    'probably yes certainly not chronic':'yes',
                    'yes chronic':'yes', 
                    'not available':'not available',
                    'probably yes possibly chronic':'yes',
                    'yes possibly chronic':'yes',
                    'certainly yes chronic':'yes',
                    'possibly yes chronic':'yes',
                    'probably yes chronic':'yes',
                    'certainly yes certainly not chronic':'yes',
                    'certainly yes possibly chronic':'yes',
                    'possibly no possibly chronic':'no',
                    'certainly no certainly not chronic':'no',
                    'possibly no certainly not chronic':'no',
                    'certainly no chronic':'no',
                    'possibly no chronic':'no',
                    'probably no chronic':'no',
                    'probably no possibly chronic':'no',
                    'certainly no':'no',
                    'probably no':'no',
                    'possibly no':'no',
                    'probably no certainly not chronic':'no',
                    'certainly no possibly chronic':'no',
                    'possibly no certainly not chronic':'no',
                    'probably no certainly not chronic':'no'
                    }
        super().__init__(
            **kwargs,
        )
       
class E3CCRFHistoryItalian(E3CCRFHistory):
    def __init__(self, **kwargs):
        self.not_available_answer = "non disponibile"
        self.base_responses = { 'not_available': self.not_available_answer,
                        'history_a_polarity_positive':'sì',
                        'history_a_polarity_negative':'no',
                        'history_a_polarity_missing':'sì',
                        'history_a_contextualModality_actual':'Certamente',
                        'history_a_contextualModality_hypotetical':'Possibilmente',
                        'history_a_contextualModality_hedged':'Probabilmente',
                        'history_a_contextualModality_missing':'',
                        'history_a_permanence_permanent':'cronico',
                        'history_a_permanence_finite':'certamente non cronico',
                        'history_a_permanence_missing':'possibilmente cronico'
        }  
        self.mapping_all_answers_to_simplified = {
                    'no':'no', 
                    'sì possibilmente cronico': 'sì', 
                    'certamente sì certamente non cronico': 'sì', 
                    'probabilmente sì possibilmente cronico': 'sì', 
                    'possibilmente sì cronico': 'sì', 
                    'certamente sì cronico': 'sì', 
                    'possibilmente sì possibilmente cronico': 'sì', 
                    'probabilmente sì cronico': 'sì', 
                    'sì cronico': 'sì', 
                    'sì certamente non cronico': 'sì', 
                    'probabilmente sì certamente non cronico': 'sì', 
                    'certamente sì possibilmente cronico': 'sì', 
                    'possibilmente sì certamente non cronico': 'sì', 
                    'non disponibile':'non disponibile',
                    'probabilmente no cronico': 'no',
                    'certamente no cronico': 'no',
                    'possibilmente no cronico': 'no',
                    'probabilmente no possibilmente cronico': 'no',
                    'certamente no possibilmente cronico': 'no',
                    'possibilmente no possibilmente cronico': 'no',
                    'certamente no certamente non cronico': 'no',
                    'probabilmente no certamente non cronico': 'no',
                    'possibilmente no certamente non cronico': 'no',
                    'probabilmente no': 'no',
                    'certamente no': 'no',
                    'possibilmente no': 'no',
                    'probabilmente no certamente non cronico': 'no',
                    'certamente no possibilmente cronico': 'no',
                    'possibilmente no certamente non cronico': 'no',
                    'probabilmente no possibilmente cronico': 'no',
                    'certamente no certamente non cronico': 'no'
                }
        super().__init__(
            **kwargs,
        )