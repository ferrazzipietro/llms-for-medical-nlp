import logging
import os
import sys
import torch

import torch.distributed as dist
from transformers import HfArgumentParser, AutoTokenizer, AutoModelForCausalLM, Seq2SeqTrainingArguments
from huggingface_hub import login 
from peft import PeftModel
from dotenv import dotenv_values

from src.training.config import ModelArguments
from src.training.dataset import DataCollatorForMedLlm, MedLlmDataset
from src.training.load_model import load_model, merge_lora_model
from src.training.trainer import MedLlmTrainer


HF_TOKEN=dotenv_values('.env')['HF_TOKEN']
login(HF_TOKEN)

def train(training_args: Seq2SeqTrainingArguments, model_args: ModelArguments, force_instructed_tokenizer):
    """
    Train the model

    Args:
        training_args (Seq2SeqTrainingArguments): Training arguments
        model_args (ModelArguments): Model arguments
    """
    os.makedirs(training_args.output_dir, exist_ok=True)

    # Load model only on the main process
    print("READY TO LOAD MODEL")
    model, tokenizer = load_model(
        inference=False,
        model_weights_name_or_path=model_args.model_name_or_path,
        quantization=model_args.quantization,
        use_lora=model_args.use_lora,
        lora_r=model_args.lora_r,
        lora_target_modules=model_args.lora_target_modules,
        torch_dtype=model_args.torch_dtype,
        force_auto_device_map=model_args.force_auto_device_map,
        use_gradient_checkpointing=training_args.gradient_checkpointing,
        trust_remote_code=model_args.trust_remote_code,
        use_flash_attention=model_args.use_flash_attention,
        fsdp_training=len(training_args.fsdp) > 1
        or training_args.fsdp_config is not None,
        max_memory_MB=model_args.max_memory_MB,
        rope_scaling_factor=model_args.rope_scaling_factor,
        force_different_tokenizer=force_instructed_tokenizer,
        different_tokenizer_name_or_path=instructed_tokenizers.get(model_args.model_name_or_path, None)
        #use_liger_kernel=training_args.use_liger_kernel,
    )
    print("MODEL LOADED ON DEVICE", model.device)
    print(f"Tokenizer: {tokenizer}")
    print(f"Model: {model}")


    print(f"Model_max_length: {tokenizer.model_max_length}")

    # Load dataset only on the main process
    if training_args.local_rank == 0:
        train_dataset = MedLlmDataset(tokenizer=tokenizer, split="train",tasks=model_args.tasks)
        validation_dataset = MedLlmDataset(tokenizer=tokenizer, split="dev",tasks=model_args.tasks)
    else:
        train_dataset = None
        validation_dataset = None

    # Broadcast the datasets to all processes
    if dist.is_initialized():
        object_list = [train_dataset, validation_dataset]
        dist.broadcast_object_list(object_list, src=0)
        train_dataset, validation_dataset = object_list

    trainer = MedLlmTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=DataCollatorForMedLlm(tokenizer=tokenizer),
    )

    trainer.train()

    if trainer.is_fsdp_enabled:
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")

    trainer.save_model()


def merge_lora(training_args: Seq2SeqTrainingArguments, model_args: ModelArguments):
    merge_lora_model(
        weights_path=model_args.model_name_or_path,
        lora_weights_name_or_path=training_args.output_dir,
        output_path=training_args.output_dir,
        torch_dtype=model_args.torch_dtype,
    )

def manual_merge_lora(base_model_path, lora_path, output_path):
    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    
    # Load LoRA model
    model = PeftModel.from_pretrained(model, lora_path)
    
    # Merge with safe_merge=True to handle dimension mismatches
    try:
        merged_model = model.merge_and_unload(safe_merge=True)
        merged_model.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
        print(f"Successfully merged and saved to {output_path}")
    except Exception as e:
        print(f"Merge failed: {e}")
        # Save unmerged model instead
        model.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
        print(f"Saved unmerged LoRA model to {output_path}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # extra args: force_instructed_tokenizer, different_tokenizer_name_or_path
    force_instructed_tokenizer = True
    instructed_tokenizers = {
        'meta-llama/Llama-3.2-1B': 'meta-llama/Llama-3.2-1B-Instruct',
        'Pretrain-FBK-NLP/Llama-3.2-1B_AllDataSourcesClinical_0.0002_cosine_1024_paper': 'meta-llama/Llama-3.2-1B-Instruct',
        'google/gemma-3-1b-pt': 'google/gemma-3-1b-it',
        'Pretrain-FBK-NLP/gemma-3-1b-pt_AllDataSourcesClinical_0.0002_cosine_1024_paper': 'google/gemma-3-1b-it'
    }
    

    parser = HfArgumentParser((ModelArguments, Seq2SeqTrainingArguments))
    logging.info(f"Sys args {sys.argv}")

    if len(sys.argv) > 0 and sys.argv[-1].endswith(".json"):
        # If we pass only one argument to the script, and it's the path to a json file,
        # let's parse it to get our arguments.
        logging.info(f"Loading json config {sys.argv[-1]}")
        model_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[-1])
        )

    elif len(sys.argv) > 0 and sys.argv[-1].endswith(".yaml"):
        # If we pass only one argument to the script, and it's the path to a yaml file,
        # let's parse it to get our arguments.
        logging.info(f"Loading yaml config {sys.argv[-1]}")
        model_args, training_args = parser.parse_yaml_file(
            yaml_file=os.path.abspath(sys.argv[-1])
        )
    else:
        logging.info("No config file passed, using command line arguments.")
        model_args, training_args = parser.parse_args_into_dataclasses()
    if "wandb" in training_args.report_to:
        import wandb
        wandb.login(key=dotenv_values('.env')['WANDB_KEY'])
        wandb.init(
            project="medllm",
            name=model_args.model_name_or_path,
            config=training_args.to_dict()
        )
    login(dotenv_values('.env')['HF_TOKEN'])
    print("VISIBLE gpus", os.environ["CUDA_VISIBLE_DEVICES"])
    print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
    print(f"Number of CUDA devices: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"CUDA Device {i}: {torch.cuda.get_device_name(i)}")
    train(training_args, model_args, force_instructed_tokenizer)

    if model_args.use_lora:
        print("SKIP LORA MERGE")
        # Check if this is the main process (rank 0)
        # if not dist.is_initialized() or dist.get_rank() == 0:
        #     try:
        #         merge_lora(training_args, model_args)
        #     except Exception as e:
        #         logging.error(f"Error during LoRA merging: {e}")
        #         # Attempt manual merge as a fallback
        #         print("Attempting manual LoRA merge...")
        #         manual_merge_lora(
        #             base_model_path=model_args.model_name_or_path,
        #             lora_path=training_args.output_dir,
        #             output_path=training_args.output_dir + '_merged'
        #         )

        # If using distributed training, wait for all processes to finish
        if dist.is_initialized():
            dist.barrier()
