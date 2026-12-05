export SCENE="workshop"

python3 train.py \
    --model_name "dalle" \
    --config_path "./configs/dalle/$SCENE.json" \
    --dataset_name_or_path "../../data/$SCENE" \
    --output_dir "./outputs/dalle-$SCENE-3d" \
    --image_column "3d_image" \
    --tracker_project_name "dalle" \
    --train_batch_size=12 \
    --num_train_epochs=8 \
    --learning_rate=1e-3 \
    --validation_ids 1500 5500 8500 \
    --dataloader_num_workers=8 \
    --trust_remote_code
