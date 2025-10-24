import torch
from peft import PeftModel, PeftConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from dotenv import dotenv_values
def manual_merge_lora(base_model_path, lora_path, output_path, tokenizer_path):
    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        cache_dir='/workspace/.cache',
        token=dotenv_values('.env').get('HF_TOKEN', None)  # Load token from .env file if available
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path,
        token=dotenv_values('.env').get('HF_TOKEN', None)  )
    
    # Load LoRA model
    model = PeftModel.from_pretrained(model, lora_path)
    
    # Merge with safe_merge=True to handle dimension mismatches
    try:
        merged_model = model.merge_and_unload(safe_merge=True)
        # merged_model.save_pretrained(output_path)
        # tokenizer.save_pretrained(output_path)
        tokenizer.push_to_hub(output_path, token=dotenv_values('.env').get('HF_TOKEN', None))
        merged_model.push_to_hub(output_path, token=dotenv_values('.env').get('HF_TOKEN', None))
        print(f"Successfully merged and saved to {output_path}")
    except Exception as e:
        print(f"Merge failed: {e}")
        # Save unmerged model instead
        # model.save_pretrained(output_path)
        # tokenizer.save_pretrained(output_path)
        tokenizer.push_to_hub(output_path, token=dotenv_values('.env').get('HF_TOKEN', None))
        model.push_to_hub(output_path, token=dotenv_values('.env').get('HF_TOKEN', None))
        print(f"Saved unmerged LoRA model to {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Merge LoRA model with base model")
    parser.add_argument("--base_model_path", type=str, default="Pretrain-FBK-NLP/Llama-3.2-1B_AllDataSourcesClinical_0.0002_cosine_1024_paper", help="Path to the base model")   # Qwen/Qwen3-1.7B-Base google/gemma-3-1b-pt meta-llama/Llama-3.2-1B
    parser.add_argument("--tokenizer", type=str, default="meta-llama/Llama-3.2-1B-Instruct", help="Path to save the merged model") # meta-llama/Llama-3.2-1B-Instruct
    parser.add_argument("--lora_path", type=str, default="models/Llama-3.2-1B_AllDataSourcesClinical_0.0002_cosine_1024_paper_10epochs_it", help="Path to the LoRA model")
    parser.add_argument("--output_path", type=str, default="Pretrain-FBK-NLP/Llama-3.2-1B_AllDataSourcesClinical_0.0002_cosine_1024_paper_10epochs_it", help="Path to save the merged model")
    args = parser.parse_args()
    manual_merge_lora(
        base_model_path=args.base_model_path,
        lora_path=args.lora_path,
        output_path=args.output_path,
        tokenizer_path=args.tokenizer
    )