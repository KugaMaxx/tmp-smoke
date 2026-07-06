export MODEL_NAME="../../../models/3d-smore-6ch"
export DATASET_NAME="../../../data/workshop"
export OUTPUT_DIR="../../../3d-smore-6ch-workshop"

python3 ./train_vq.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --dataset_name_or_path=$DATASET_NAME \
  --output_dir=$OUTPUT_DIR \
  --train_batch_size=512 \
  --num_train_epochs=250 \
  --learning_rate=1e-4 \
  --validation_ids 400 1600 2800 \
  --dataloader_num_workers=8 \
  --trust_remote_code

python3 ./train_clip.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --tokenizer_name_or_path=$OUTPUT_DIR \
  --dataset_name_or_path=$DATASET_NAME \
  --output_dir=$OUTPUT_DIR \
  --train_batch_size=128 \
  --num_train_epochs=750 \
  --learning_rate=5e-5 \
  --freeze_vision_model \
  --validation_ids 400 1600 2800 \
  --dataloader_num_workers=8 \
  --trust_remote_code

accelerate launch --mixed_precision="fp16"  train_sd.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --tokenizer_name_or_path=$OUTPUT_DIR \
  --text_encoder_name_or_path=$OUTPUT_DIR \
  --dataset_name_or_path=$DATASET_NAME \
  --output_dir=$OUTPUT_DIR \
  --train_batch_size=8 \
  --num_train_epochs=15 \
  --learning_rate=1e-5 \
  --gradient_checkpointing \
  --gradient_accumulation_steps=4 \
  --validation_ids 400 1600 2800 \
  --dataloader_num_workers=8 \
  --trust_remote_code