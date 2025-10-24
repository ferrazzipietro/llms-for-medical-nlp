export PYTHONPATH="$PYTHONPATH:$PWD"

CACHE_DIR='/workspace/.cache'
model_path=YOUR_MODEL_PATH

tensor_parallel_size=1
            
for few_shot in '0' '4'; do
  for FORCE_JSON_STRUCTURE in true false; do
    MODEL_NAME=$(basename $model_path)
    echo "Evaluating model: $MODEL_NAME with $few_shot shots"
    if [[ "$model_path" == *"gemma-3-1b-pt"*  ||  "$model_path" == *"Qwen3-1.7B-Base"* || "$model_path" == *"Llama-3.2-1B_AllD"* ]]; then
      is_instructed_model=false
    else
      echo "Instruct model detected."
      is_instructed_model=true
    fi
 nohup python src/evaluate.py \
      --tasks 'e3c_2023_ner_it_clinicalentites'  'e3c_2023_ner_it_bodyparts' "pharmaer_2025_ner_it_drugs" "pharmaer_2025_ner_it_diseases" "pharmaer_2025_ner_it_anatomicalparts" "pharmaer_2025_ner_it_symptoms" "cardioccc_2024_ner_it_medications" 'e3c_2023_crf_it_diagnosis' 'e3c_2023_crf_it_history' 'e3c_2023_crf_it_rml' 'medexpqa_2024_qa_it_basic' 'medexpqa_2024_qa_it_expertcontext' 'e3c_2023_re_it_pertainsto' 'casimedicos_2024_arglong_it_simply' \
      --model_name $model_path \
      --output_dir results/shots_${few_shot}/json_${FORCE_JSON_STRUCTURE}/\
      --cache_dir $CACHE_DIR \
      --split test \
      --force_json_structure $FORCE_JSON_STRUCTURE \
      --tensor_parallel_size $tensor_parallel_size \
      --is_instructed_model $is_instructed_model \
      --disruptive_think_removal \
      --num_examples_few_shot $few_shot \
      &> pretrain/nohup_inference/nohup_all_${MODEL_NAME}_${few_shot}shots_json${FORCE_JSON_STRUCTURE}
  done
done

pip install openpyxl
python scripts/e_results_to_table.py