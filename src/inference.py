import argparse
import logging
import os
import time
from typing import List

import outlines
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.evaluate import evaluate_task
from src.tasks import get_tasks

from vllm import LLM


def inference(
    tasks: List[str],
    model_name: str,
    output_dir: str = "results",
    quantization: bool = False,
    cache_dir: str = None,
):
    """
    Evaluates the model on the given tasks

    Args:
        tasks (List[str]): List of tasks to evaluate the model on
        model_name (str): Name of the model
    """
    os.makedirs(output_dir, exist_ok=True)
    logging.info(f"Loading model {model_name}")
    start = time.time()

    if quantization:
        raise NotImplementedError("Quantization not implemented for vLLM models")

    model = outlines.from_vllm_offline(LLM(model=model_name, dtype=torch.bfloat16, download_dir=cache_dir))

    logging.info(f"Model loaded in {time.time() - start:.2f} seconds")

    tasks_dict = get_tasks(
        tasks=tasks, tokenizer=AutoTokenizer.from_pretrained(model_name)
    )
    print(tasks_dict)
    for task_name in tasks_dict.keys():
        logging.info(f"\n\n--- Inference task {task_name} ---")
        task = tasks_dict[task_name]

        # Evaluate the task
        _ = evaluate_task(task=task, model=model, output_dir=output_dir, split="test")


if __name__ == "__main__":
    # Set logging level to INFO
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["all"],
        help="List of tasks to evaluate the model on",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="meta-llama/Meta-Llama-3.1-8B-Instruct",
        help="Name of the model",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/Llama-3.1-8B-Instruct/test",
        help="Output directory for the predictions",
    )

    parser.add_argument(
        "--quantization",
        action="store_true",
        help="Whether to use quantization",
    )

    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Cache directory for the model",
    )

    args = parser.parse_args()

    inference(args.tasks, args.model_name, args.output_dir, args.quantization, args.cache_dir)
