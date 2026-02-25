import io
import re
import argparse
import datasets
import numpy as np
import pandas as pd

from PIL import Image
from pathlib import Path

from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial


def convert_texture_to_heatmap(image, min_value, max_value, num_rows, num_cols):
    """
    Convert image dictionary from parquet to volume and back to image dict format.
    """
    # Load image from bytes
    image = Image.open(io.BytesIO(image['bytes']))
    np_texture = np.array(image.convert('L'))
    
    # Get dimensions of the flipbook texture
    texture_height, texture_width = np_texture.shape
    
    # Calculate dimensions of each individual slice
    slice_height = texture_height // num_cols
    slice_width = texture_width // num_rows
    
    # Extract individual slices from the flipbook
    slices = []
    for col in range(num_cols):
        for row in range(num_rows):
            # Calculate the position of this slice in the flipbook
            y_start = col * slice_height
            y_end = y_start + slice_height
            x_start = row * slice_width
            x_end = x_start + slice_width
            
            # Extract the slice
            slice_data = np_texture[y_start:y_end, x_start:x_end]
            slices.append(slice_data)
    
    # Stack slices to form 3D volume [height, width, depth]
    volume = np.stack(slices, axis=2)
    volume = volume.astype(np.float32) / 255.0
    volume = volume * (max_value - min_value) + min_value

    num_slices = volume.shape[2]
    min_value = min_value * num_slices
    max_value = max_value * num_slices
    
    volume = volume.sum(axis=2)
    volume = (volume - min_value) / (max_value - min_value) * 255.0
    volume = volume.astype(np.uint8)
    
    # Convert back to PIL Image and then to bytes
    result_image = Image.fromarray(volume, mode='L').convert('RGB')
    output_bytes = io.BytesIO()
    result_image.save(output_bytes, format='PNG')
    
    return {'bytes': output_bytes.getvalue()}


def process_subdir(subdir, output_dir, split_type):
    """
    Process a single subdirectory for either training or validation.
    
    Args:
        subdir: Path to the subdirectory to process
        output_dir: Output directory path
        split_type: Either 'train' or 'validation'
    """
    try:
        parquet_file = subdir / (subdir.name + '.parquet')
        df = pd.read_parquet(parquet_file)

        # Convert images
        df['2d_image'] = df.apply(
            lambda row: convert_texture_to_heatmap(
                row['image'], 
                row['min_value'], 
                row['max_value'], 
                row['num_rows'], 
                row['num_cols']
            ), 
            axis=1
        )
        df['3d_image'] = df['image']
        df.drop(columns=['image'], inplace=True)

        # Return back to list of dicts for Hugging Face Dataset
        data_list = df.to_dict('records')
        
        sub_output_path = output_dir / split_type / subdir.name
        sub_output_path.mkdir(parents=True, exist_ok=True)
        
        dataset = datasets.Dataset.from_list(
            data_list,
            features=datasets.Features({
                'case': datasets.Value("string"),
                'text': datasets.Value("string"),
                '2d_image': datasets.Image(),
                '3d_image': datasets.Image(),
                'min_value': datasets.Value("float32"),
                'max_value': datasets.Value("float32"),
                'num_rows': datasets.Value("int32"),
                'num_cols': datasets.Value("int32"),
            }),
        )
        dataset.to_parquet(sub_output_path / f'{sub_output_path.stem}.parquet')
        return f"Success: {subdir.name}"
    
    except Exception as e:
        return f"Error processing {subdir.name}: {str(e)}"


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert texture to conditioning images for ControlNet training.')
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="Directory containing the dataset.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the converted dataset.",
    )
    parser.add_argument(
        "--max_workers",
        default=1,
        type=int,
        help="Maximum number of parallel workers.",
    )
    args = parser.parse_args()

    # Convert to Path objects
    args.dataset_dir = Path(args.dataset_dir)
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Process training set
    train_path = args.dataset_dir / "train"

    print("Processing training set...")
    subdirs = sorted([d for d in train_path.iterdir() if d.is_dir()])

    process_func = partial(process_subdir, output_dir=args.output_dir, split_type="train")
    
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {executor.submit(process_func, subdir): subdir for subdir in subdirs}
        
        for future in tqdm(as_completed(futures), total=len(subdirs), desc="Training set"):
            result = future.result()
            if result.startswith("Error"):
                print(f"\n{result}")

    # Process validation set
    validation_path = args.dataset_dir / "validation"

    print("Processing validation set...")
    subdirs = sorted([d for d in validation_path.iterdir() if d.is_dir()])

    process_func = partial(process_subdir, output_dir=args.output_dir, split_type="validation")
    
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {executor.submit(process_func, subdir): subdir for subdir in subdirs}
        
        for future in tqdm(as_completed(futures), total=len(subdirs), desc="Validation set"):
            result = future.result()
            if result.startswith("Error"):
                print(f"\n{result}")
