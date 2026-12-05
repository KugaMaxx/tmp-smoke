export SCENE="corridor"

python3 ../eval.py \
    --model_name "field" \
    --pretrained_path "../outputs/field-${SCENE}-3d" \
    --dataset_name_or_path "../../../../plum-rasdiff/data/smore/${SCENE}" \
    --output_dir "./eval/field-${SCENE}-3d"
