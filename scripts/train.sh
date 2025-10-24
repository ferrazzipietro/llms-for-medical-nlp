

CACHE_DIR="/workspace/.cache"
ACCELERATE_CONFIG_FILE="train_configs/deepspeed_2.json"
CUSTOM_CONFIG_FILE="pretrain/qwen1B_LoRa_base.yaml"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --accelerate_config_file)
      ACCELERATE_CONFIG_FILE="$2"
      shift 2
      ;;
    --custom_config_file)
      CUSTOM_CONFIG_FILE="$2"
      shift 2
      ;;
    --devices)
      DEVICE_ID="$2"
      shift 2
      ;;
    --cache_dir)
      CACHE_DIR="$2"
      shift 2
      ;;
    --help)
      echo "Usage: $0 [options]"
      echo "Options:"
      echo "  --accelerate_config_file CONFIG    Path to configuration file for accelerate (required)"
      echo "  --custom_config_file CONFIG        Path to configuration file for the custom training run (required)"
      echo "  --devices ID                       GPU devices ID )"
      echo "  --cache_dir DIR                    Cache directory (default: ${CACHE_DIR})"
      exit 0
      ;;
    *)
      echo "Unknown option: $1"
      echo "Use --help for usage information"
      exit 1
      ;;
  esac
done

export HF_HOME=${CACHE_DIR}
RUN_NAME=$(basename ${CUSTOM_CONFIG_FILE} .yaml)

echo "saving output at pretrain/nohup/TRAIN_${RUN_NAME}"
# WARNING: main_process_port to 0 breaks everything
# CUDA_VISIBLE_DEVICES=3,4,5,6  nohup accelerate launch \
nohup accelerate launch \
 --config_file ${ACCELERATE_CONFIG_FILE}\
 --main_process_port 29502\
  src/train.py \
 --custom_config_file ${CUSTOM_CONFIG_FILE} \
&> pretrain/nohup/TRAIN_${RUN_NAME} 

# se non va, runna direttamente da coomand line
# CUDA_VISIBLE_DEVICES=6 nohup accelerate launch --main_process_port 29502 --config_file train_configs/deepspeed_1.json src/train.py --custom_config_file pretrain/qwen1B_LoRa.yaml &> pretrain/nohup_TRAIN_qwen1B_LoRa
