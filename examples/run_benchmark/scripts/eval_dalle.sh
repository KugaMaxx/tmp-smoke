export SCENE="workshop"

python3 eval.py \
    --model_name "dalle" \
    --pretrained_path "../outputs/adlstm-${SCENE}-3d" \
    --dataset_name_or_path "../../../../plum-rasdiff/data/smore/${SCENE}" \
    --output_dir "./eval/adlstm-${SCENE}-3d"
