export SCENE="workshop"

python3 train.py \
    --model_name "adlstm" \
    --config_path "./configs/adlstm/$SCENE.json" \
    --dataset_name_or_path "../../data/$SCENE" \
    --output_dir "./outputs/adlstm-$SCENE-3d" \
    --image_column "3d_image" \
    --tracker_project_name "adlstm" \
    --train_batch_size=128 \
    --num_train_epochs=300 \
    --learning_rate=1e-5 \
    --validation_ids 400 1600 2800 \
    --dataloader_num_workers 8 \
    --trust_remote_code