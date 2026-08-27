import argparse
import json
import logging
import os
import time
from typing import List
import time

    
import outlines
import torch
from accelerate import find_executable_batch_size
from tqdm import tqdm
from transformers import AutoTokenizer
from dotenv import dotenv_values
from huggingface_hub import login
from datasets import Dataset

from src.tasks import get_tasks
from src.tasks.task import Task
from src.parse_llm_output import parse_llm_output

from vllm import LLM, SamplingParams

@torch.no_grad()
@find_executable_batch_size(starting_batch_size=4196)
def evaluate_task(
    batch_size: int,
    task: Task,
    model: outlines.models.transformers,
    split="dev",
    output_dir: str = "results",
    force_json_structure:bool=False,
    recover_from_previous_run:bool=False,
    # Sampling controls to mirror notebook behavior
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    stop: List[str] | None = None,
    seed: int | None = None,
    max_tokens_override: int | None = None,
    repetition_penalty: float | None = None,
):
    """
    Runs the model on the given task
    Args:
        task (Task): Task object
        model (outlines.models.transformers): Model object
        batch_size (int): Batch size
    """
    logging.info(f"Evaluating on {split} set with batch size {batch_size}")
    # Get the dev dataset
    # dev_data = task.get_dataset(split)
    dev_data = task.get_dataset(split)
    print('dev_data[0]: ', dev_data[0])
    # print(f'\n\ndev_data {split}: ', dev_data[:3], '\n\n')
    num_batches = len(dev_data) // batch_size
    # if recover_from_previous_run:
    #     # Load the predictions from the previous run
    #     d = Dataset.from_json(task.output_path)
    #     predictions = d['prediction']
    #     model = task.get_pydantic_model()

    predictions = []
    unparsed_predictions = []
    first = batch_size == 64
    with tqdm(
        total=num_batches, desc="Evaluating"
    ) as pbar:
        for i in range(0, len(dev_data), batch_size):
            batch = dev_data[i : i + batch_size]
            inputs = [item["prompt"] for item in batch]
            if first:
                logging.info("Prompt sample:")
                logging.info(inputs[0])
                first = False
            # Build SamplingParams similar to the notebook setup but configurable
            sp = SamplingParams(
                max_tokens=int(max_tokens_override or task.max_tokens),
                temperature=float(temperature),
                **({"top_p": float(top_p)} if top_p is not None else {}),
                **({"top_k": int(top_k)} if top_k is not None else {}),
                **({"stop": stop} if stop else {}),
                **({"seed": int(seed)} if seed is not None else {}),
                **({"repetition_penalty": float(repetition_penalty)} if repetition_penalty is not None else {}),
            )
            print('inputs[0]: ', inputs[0])
            print('force_json_structure: ', force_json_structure)
            if args.disruptive_think_removal:
                inputs = [inp.replace('<think>\n\n</think>\n\n','') for inp in inputs]
                print('inputs[0] after disruptive think removal: ', inputs[0])
            if force_json_structure:
                # model.generate_batch(inputs, sampling_params=SamplingParams(max_tokens=100))
                outputs = model.generate_batch(inputs, sampling_params=sp, output_type=task.get_pydantic_model() )
            else:
                outputs = model.generate_batch(inputs, sampling_params=sp)
            print('raw outputs[0]: ', outputs[0])

            unparsed_outputs = outputs
            outputs = [
                parse_llm_output(output[0], task.get_pydantic_model())
                for output in outputs
            ]
            print('outputs after parsing: ', outputs)
            predictions.extend(outputs)
            unparsed_predictions.extend(unparsed_outputs)
            pbar.update(1)

    metric = task.evaluate(predictions, split)
    logging.warning(f"Dev metric: {metric}")
    task.build_validation_file([el['prompt'] for el in dev_data], predictions, output_dir=output_dir, split=split, unparsed_predictions=unparsed_predictions)
    return metric


def evaluate(
    tasks: List[str],
    model_name: str,
    split:str,
    output_dir: str = "results",
    quantization: bool = False,
    cache_dir: str = None,
    force_json_structure:bool = True,
    num_examples_few_shot:int = 0,
    is_instructed_model:bool = True,
    recover_from_previous_run:bool = False,
    tensor_parallel_size:int = 1,
    use_flash_attention_2:bool = True,
    # Sampling controls to mirror notebook behavior
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    stop: List[str] | None = None,
    seed: int | None = None,
    max_tokens_override: int | None = None,
    # Precision control for vLLM
    dtype: str = "auto",
    repetition_penalty: float | None = None,
    max_model_len: int = 8192,
):
    """
    Evaluates the model on the given tasks

    Args:
        tasks (List[str]): List of tasks to evaluate the model on
        model_name (str): Name of the model
        output_dir (str): Output directory for the predictions
        quantization (bool): Whether to use quantization
        cache_dir (str): Cache directory for the model
    """
    appendix_split = f"/{split}"
    appendix_quantization = "/quantization" if quantization else ""
    appendx_model_name = f"/{model_name.split('/')[-1]}"
    path_end = f"{appendx_model_name}{appendix_quantization}{appendix_split}"
    output_dir = os.path.join(
        output_dir, 
        path_end[1:] if path_end.startswith('/') else path_end
        )
    print(f'output_dir: {output_dir}')
    print(f'cache_dir: {cache_dir}')
    os.makedirs(output_dir, exist_ok=True)
    logging.info(f"Loading model {model_name}")
    start = time.time()

    if quantization:
        raise NotImplementedError("Quantization not implemented for vLLM models")

    # Configure dtype flexibly to avoid precision-related degeneration
    llm_kwargs = dict(
        model=model_name,
        download_dir=cache_dir,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        disable_log_stats=True,
        enforce_eager=True,  # Disable compilation to avoid torch compile errors
    )
    # Only set dtype if explicitly requested; let vLLM pick otherwise
    if dtype and dtype.lower() != "auto":
        # Map to torch dtypes or strings accepted by vLLM
        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        llm_kwargs["dtype"] = dtype_map.get(dtype.lower(), dtype)
    print("llm_kwargs: ", llm_kwargs)
    model = outlines.from_vllm_offline(LLM(**llm_kwargs))
    
    print('\n\n\nEVALUATE MODEL: ', model)

    logging.info(f"Model {model.model} loaded in {time.time() - start:.2f} seconds")
    metric_dict = {}
    tasks_dict = get_tasks(
        tasks=tasks, 
        tokenizer=AutoTokenizer.from_pretrained(model_name),
        num_examples_few_shot=num_examples_few_shot,
        is_instructed_model=is_instructed_model
    )
    print('tasks_dict: ', tasks_dict)
    for task_name in tasks_dict.keys():
        try:
            logging.info(f"\n\n--- Evaluating task {task_name} ---")
            task = tasks_dict[task_name]

            # Evaluate the task
            metric = evaluate_task(
                task=task,
                model=model,
                output_dir=output_dir,
                split=split,
                force_json_structure=force_json_structure,
                recover_from_previous_run=recover_from_previous_run,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop=stop,
                seed=seed,
                max_tokens_override=max_tokens_override,
                repetition_penalty=repetition_penalty,
            )
            metric_dict[task_name] = metric
            with open(os.path.join(output_dir, f"{split}_metrics_in_progress.json"), "w") as f:
                json.dump(metric_dict, f, indent=4, ensure_ascii=False)
        except Exception as e:
            import traceback
            error_trace = traceback.format_exc()
            logging.error(f"Error evaluating task {task_name}: {e}\n{error_trace}")
            metric_dict[task_name] = {"state": "failed", "error": str(e), "traceback": error_trace}

    with open(os.path.join(output_dir, f"{split}_metrics.json"), "w") as f:
        json.dump(metric_dict, f, indent=4, ensure_ascii=False)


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
        default="meta-llama/Llama-3.2-1B-Instruct",
        help="Name of the model",
    )
    parser.add_argument(
        "--split",
        type=str,
        default='test',
        help="Split over which to perform the evaluation (dev/test)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/Llama-3.1-8B-Instruct",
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

    parser.add_argument(
        "--force_json_structure",
        type=lambda x: x.lower() == "true",
        default=True,
        help="Whether to force the json structure using the outlines package",
    )

    parser.add_argument(
        "--num_examples_few_shot",
        type=int,
        default=0,
        help="Number of few shots examples to use",
    )

    parser.add_argument(
        "--recover_from_previous_run",
        type=lambda x: x.lower() == "true",
        default=True,
        help="Whether to recover from previous run",
    )

    parser.add_argument(
        "--use_flash_attention_2",
        type=lambda x: x.lower() == "true",
        default=False,
        help="Whether to use flash attention 2",
    )

    parser.add_argument(
        "--is_instructed_model",
        type=lambda x: x.lower() == "true",
        default=True,
        help="Whether the model is an instructed model",
    )

    parser.add_argument(
        '--tensor_parallel_size', type=int, default=1, help='Tensor parallel size (for vLLm)'
    )

    # Sampling params to reproduce notebook runs
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (set to 1.0 to mirror notebook default).",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=None,
        help="Nucleus sampling top_p (optional).",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=None,
        help="Top-k sampling (optional).",
    )
    parser.add_argument(
        "--stop",
        nargs="*",
        default=None,
        help="Stop sequences (space-separated).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for sampling (optional).",
    )
    parser.add_argument(
        "--max_tokens_override",
        type=int,
        default=None,
        help="Override task.max_tokens (e.g., set 100 to mirror notebook).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32", "fp16", "bf16", "fp32"],
        help="Model precision for vLLM. Use 'auto' (default) to let vLLM decide; set 'float16' if bfloat16 causes instability.",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=None,
        help="Penalty for repeated tokens (e.g., 1.05) to reduce degenerate loops.",
    )
    parser.add_argument(
        "--debug_single_prompt_file",
        type=str,
        default=None,
        help="Path to a text file containing a single prompt to generate on and exit (bypasses tasks).",
    )
    parser.add_argument(
        "--disruptive_think_removal",
        action="store_true",
        help="Whether to remove disruptive 'think' tokens from the prompts.",
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=16384,
        help="Maximum model length (context window size) for vLLM.",
    )

    args = parser.parse_args()
    login(dotenv_values(".env")['HF_TOKEN'])
    start_time = time.time()
    evaluate(
        tasks=args.tasks,
        model_name=args.model_name,
        split=args.split,
        output_dir=args.output_dir,
        quantization=args.quantization,
        cache_dir=args.cache_dir,
        force_json_structure=args.force_json_structure,
        num_examples_few_shot=args.num_examples_few_shot,
        is_instructed_model=args.is_instructed_model,
        recover_from_previous_run=args.recover_from_previous_run,
        use_flash_attention_2=args.use_flash_attention_2,
        tensor_parallel_size=args.tensor_parallel_size,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        stop=args.stop,
        seed=args.seed,
        max_tokens_override=args.max_tokens_override,
        dtype=args.dtype,
        repetition_penalty=args.repetition_penalty,
    )
    end_time = time.time()
    logging.info(f"Total time taken: {end_time - start_time:.2f} seconds")
    logging.info(f"Evaluation completed. Results saved to {args.output_dir}")
    # Evaluate the model on the given tasks