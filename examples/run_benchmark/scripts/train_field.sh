export SCENE="workshop"

python3 train.py \
    --model_name "field" \
    --config_path "./configs/field/$SCENE.json" \
    --dataset_name_or_path "../../data/$SCENE" \
    --output_dir "./outputs/field-$SCENE-3d" \
    --image_column "image" \
    --tracker_project_name "field" \
    --train_batch_size=48 \
    --num_train_epochs=150 \
    --learning_rate=1e-5 \
    --validation_ids 400 1600 2800 \
    --dataloader_num_workers 8 \
    --trust_remote_code