from typing import Dict, List

import jinja2
from pydantic import BaseModel
from transformers import PreTrainedTokenizer


class Task:
    def __init__(
        self,
        train_dataset: str,
        dev_dataset: str,
        test_dataset: str,
        output_path: str,
        tokenizer: PreTrainedTokenizer,
        num_examples_few_shot: int = 20,
        is_instructed_model: bool = True,
    ):
        self.train_dataset = train_dataset
        self.dev_dataset = dev_dataset
        self.test_dataset = test_dataset
        self.output_path = output_path
        self.num_examples_few_shot = num_examples_few_shot
        self.max_tokens = 0
        self.is_instructed_model = is_instructed_model

        # Read all datasets during initialization
        self.train_data = self.read_dataset(self.train_dataset)
        self.dev_data = self.read_dataset(self.dev_dataset)
        self.test_data = self.read_dataset(self.test_dataset)

        # Pre-compile the Jinja2 template and instruction
        self.system_prompt = self.get_system_prompt()
        self.instruction = self.get_instruction()
        self.pydantic_model = self.get_pydantic_model()
        self.tokenizer = tokenizer
        print(
            f"Loaded {len(self.train_data)} training examples, {len(self.dev_data)} dev examples, and {len(self.test_data)} test examples"
        )

    def get_system_prompt() -> str:
        """
        Returns the system prompt for the task
        """
        raise NotImplementedError

    def get_instruction(self):
        """
        Returns the guidelines for the task
        """
        raise NotImplementedError

    def get_pydantic_model(self):
        """
        Returns the Pydantic model for the task output
        """
        raise NotImplementedError

    def build_prompt(self, question: str, examples: List[Dict[str, str]], answer=None):
        """
        Builds the chat prompt for the given question and examples based on the tokenizer chat template

        Args:
            question (str): Question to ask
            examples (List[Dict[str, str]]): List of examples
            answer (str, optional): Answer to include. Defaults to None.

        Returns:
            str: Chat prompt
        """
        conversation = self.get_conversation(question, examples)
        if answer is not None:
            conversation.append({"role": "assistant", "content": answer})

        try:
            more_params = {'enable_thinking': False} if 'qwen' in self.tokenizer.name_or_path.lower() else {}
            prompt = self.tokenizer.apply_chat_template(
                conversation=conversation,
                add_generation_prompt=answer is None,
                tokenize=False,
                **more_params,
            )
            
        except ValueError:
            print(
                "ValueError: The tokenizer does not support chat templates. "
                "Using the default simplified template instead."
            )
            self.tokenizer.chat_template ="""{% for message in messages %}
{% if message['role'] == 'user' %}
{{ message['content'] }}
{% elif message['role'] == 'assistant' %}
{{ message['content'] }}{% if not loop.last or add_generation_prompt == false %}{{ eos_token }}{% endif %}
{% elif message['role'] == 'system' %}
{{ message['content'] }}
{% endif %}
{% endfor %}{% if add_generation_prompt %}
{% endif %}"""   
            prompt = self.tokenizer.apply_chat_template(
                conversation=conversation,
                add_generation_prompt=answer is None,
                tokenize=False,
            )
        except jinja2.exceptions.TemplateError:
            conversation = conversation[1:]
            prompt = self.tokenizer.apply_chat_template(
                conversation=conversation,
                add_generation_prompt=answer is None,
                tokenize=False,
                **more_params,
            )
        return prompt

    def get_conversation(
        self, question: str, examples: List[Dict[str, str]], answer=None
    ) -> List[Dict[str, str]]:
        """
        Builds the chat prompt for the given question and examples based on the tokenizer chat template

        Args:
            question (str): Question to ask
            examples (List[Dict[str, str]]): List of examples
            answer (str, optional): Answer to include. Defaults to None.

        Returns:
            List[Dict[str, str]]: Chat conversation
        """
        instr = self.instruction if self.is_instructed_model else ""
        conversation = [{"role": "system", "content": self.system_prompt + instr}]
        if examples:
            for example in examples:
                conversation.append({"role": "user", "content": example['question']}) 
                conversation.append({"role": "assistant", "content": example['answer'].model_dump_json()})
        conversation.append({"role": "user", "content": question})
        if answer is not None:
            conversation.append({"role": "assistant", "content": answer})

        return conversation

    def read_dataset(self, dataset: str) -> List[Dict[str, str]]:
        """
        Reads the dataset and returns a dictionary with the fields question and answer

        Args:
            dataset (str): Path to the dataset

        Returns:
            List[Dict[str,str]]: List of dictionaries with the fields question, answer, test_case and id.
            If there are no answers, the value of the key Answer should be None
        """
        raise NotImplementedError

    def get_split(self, split="train"):
        if split == "train":
            return self.train_data
        elif split == "dev":
            return self.dev_data
        elif split == "test":
            return self.test_data
        else:
            raise ValueError(f"Split must be one of 'train', 'dev', or 'test'. Got {split}")

    def get_few_shot(self):
        """
        Gets random few-shot examples from the training data
        """
        raise NotImplementedError

    def get_dataset(self, split="train") -> List[Dict[str, str]]:
        """
        Returns the dataset for the given split. This dataset is ready for evaluation
        The prompt will not include the answer
        Args:
            split (str, optional): Split to return. Defaults to "train".
        Returns:
            List[Dict[str, str]]: List of dictionaries with the fields prompt, answer, test_case and id
        """
        data = self.get_split(split)
        dataset = []

        for i, example in enumerate(data):
            question = example["question"]
            answer = example["answer"]
            if answer is not None:
                answer = answer.model_dump_json()

            test_case = example["test_case"]
            id = example["id"]

            few_shot_examples = self.get_few_shot()

            few_shot_examples = [
                x for x in few_shot_examples if x["question"] != question
            ]

            # Use pre-compiled instruction
            prompt = self.build_prompt(
                question=question,
                examples=few_shot_examples,
            )

            dataset.append(
                {"prompt": prompt, "answer": answer, "test_case": test_case, "id": id}
            )

        return dataset

    def get_dataset_training(self, split="train") -> List[Dict[str, str]]:
        """
        Returns the dataset for the given split. This dataset is ready for training
        The prompt will include the answer
        Args:
            split (str, optional): Split to return. Defaults to "train".
        Returns:
            List[Dict[str, str]]: List of conversations
        """
        data = self.get_split(split)
        dataset = []

        for i, example in enumerate(data):
            question = example["question"]
            answer = example["answer"]
            if answer is not None:
                answer = answer.model_dump_json()

            few_shot_examples = self.get_few_shot()

            few_shot_examples = [
                x for x in few_shot_examples if x["question"] != question
            ]

            # Use pre-compiled instruction
            prompt = self.get_conversation(
                question=question,
                examples=few_shot_examples,
                answer=answer,
            )

            dataset.append({"messages": prompt})
        print(f"Returning {len(dataset)} examples for {split} in {self.train_dataset}")
        return dataset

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

    def build_test_file(self, predictions: List[BaseModel], split="dev"):
        """
        Builds a test file with the predictions

        Args:
            predictions (List[str]): List of predictions
            split (str, optional): Split to evaluate on. Defaults to "dev".
        """
        raise NotImplementedError

    def build_validation_file(self, inputs: List[str], predictions: List[BaseModel], output_dir: str, split: str):
        """
        Builds a validation file with the predictions

        Args:
            predictions (List[str]): List of predictions
            split (str, optional): Split to evaluate on. Defaults to "dev".
        """

        raise NotImplementedError
