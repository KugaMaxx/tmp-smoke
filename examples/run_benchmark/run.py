
#!/usr/bin/env python
# 
# Evaluation script for benchmark models

import re
import argparse
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm.auto import tqdm

import torch
from torchvision import transforms

from datasets import load_dataset

from transformers import set_seed

from models import prepare_model
from lychee_smore.utils import Metrics

import pyvista as pv


def texture_to_volume(texture, min_value, max_value, num_rows, num_cols):
    """
    Convert a texture image to a 3D volume representation.
    """
    # Convert PIL Image to numpy array if needed
    if isinstance(texture, Image.Image):
        np_texture = np.array(texture.convert('L'))  # Convert to grayscale
    else:
        np_texture = np.array(texture)
        if np_texture.ndim == 3:
            np_texture = np_texture[:, :, 0]  # Take first channel if RGB
    
    # Get dimensions of the flipbook texture
    texture_height, texture_width = np_texture.shape
    
    # Calculate dimensions of each individual slice
    slice_height = texture_height // num_rows
    slice_width = texture_width // num_cols
    
    # Extract individual slices from the flipbook
    slices = []
    for row in range(num_rows):
        for col in range(num_cols):
            # Calculate the position of this slice in the flipbook
            r_start = row * slice_height
            r_end = r_start + slice_height
            c_start = col * slice_width
            c_end = c_start + slice_width
            
            # Extract the slice
            slice_data = np_texture[r_start:r_end, c_start:c_end]
            slice_data = np.flip(slice_data, axis=0)
            slices.append(slice_data)
    
    # Stack slices to form 3D volume [height, width, depth]
    volume = np.stack(slices, axis=2)
    
    # Convert to match original data range
    volume = volume.astype(np.float32) / 255.0
    volume = volume * (max_value - min_value) + min_value
    
    return volume


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate benchmark models on validation dataset.")

    # pretrained model
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        choices=["adlstm", "field", "dalle"],
        help="Select the specific model to evaluate."
    )   
    parser.add_argument(
        "--pretrained_path",
        type=str,
        required=True,
        help="Path to the pretrained model directory (output from train.py).",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        default=True,
        help="Whether to trust the execution of code from datasets/models defined on the Huggingface.",
    )

    # dataset
    parser.add_argument(
        '--dataset_name_or_path',
        type=str,
        required=True,
        help="Path to dataset or dataset identifier from huggingface.co/datasets.",
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=8,
        help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.",
    )

    # image processing
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help=(
            "The resolution for input images, all the images in the dataset will be resized to this resolution."
        ),
    )
    
    # directories
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results",
        help="The output directory where the evaluation results will be written.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )

    # device and seed
    parser.add_argument(
        "--seed", 
        type=int, 
        default=None, 
        help="A seed for reproducible evaluation."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use for evaluation.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Create output directory if it doesn't exist
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # If passed along, set the evaluation seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Load the trained model
    model = prepare_model(args.model_name, pretrained_path=args.pretrained_path)
    model = model.to(args.device)
    model.eval()

    # Prepare the dataset
    dataset = load_dataset(
        args.dataset_name_or_path,
        args.dataset_config_name,
        cache_dir=args.cache_dir
    )

    # Create a DataLoader for the dataset
    image_transforms = transforms.Compose(
        [
            transforms.Resize((args.resolution, args.resolution), interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(args.resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    dataloader = torch.utils.data.DataLoader(
        dataset['train'],
        shuffle=False,
        collate_fn=lambda batch: {
            'case': [item['case'] for item in batch],
            'text': [item['text'] for item in batch],
            'image': [item['image'].convert('RGB') for item in batch],
            'inputs': torch.tensor(
                [
                    [
                        [(float(num) - 0.0) / (100.0 - 0.0 + 1e-8) for num in re.findall(r'[-+]?(?:\d+\.?\d*|\.\d+)', dim)]
                        for dim in re.split(r'\s*;\s*', item['text'].strip())
                    ]
                    for item in batch
                ],
                dtype=torch.float32
            ),
            'pixel_values': torch.stack([image_transforms(item['image'].convert('RGB')) for item in batch]),
            'num_rows': [item['num_rows'] for item in batch],
            'num_cols': [item['num_cols'] for item in batch],
            'min_value': [item['min_value'] for item in batch],
            'max_value': [item['max_value'] for item in batch],
        },
        batch_size=1
    )

    # Final validation after all epochs
    frames = []
    plotter = pv.Plotter(off_screen=True)
    print("Start inference...")
    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc="Running Inference")
        
        for i, batch in enumerate(progress_bar):
            # Move batch to device
            batch = {
                k: v.to(args.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }

            # Forward to model (no gradient computation)
            result = model(
                pixel_values=batch["pixel_values"],
                inputs=batch["inputs"],
            )

            # Convert to PIL Image
            to_pil = transforms.ToPILImage()
            pred_texture = result['outputs'][0].cpu()
            pred_texture = pred_texture * 0.5 + 0.5
            pred_texture = to_pil(pred_texture).resize(batch['image'][0].size)

            # Convert textures to volumes
            pred_volume = texture_to_volume(
                pred_texture,
                batch["min_value"][0],
                batch["max_value"][0],
                batch["num_rows"][0],
                batch["num_cols"][0],
            )

            # Define the image path
            image_path = Path(args.output_dir) / "images" / f"frame_{i:06d}.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)

            # Create a grid
            grid = pv.ImageData(dimensions=pred_volume.shape)
            opacity = pred_volume.transpose(2, 1, 0).flatten().reshape(-1, 1) / 10
            scalars = np.zeros_like(grid.points)
            if np.all(opacity == 0): opacity[0] = 1.0  # in case of empty volume
            scalars = 255 * np.hstack((scalars, opacity))

            # Volume rendering
            plotter.add_volume(grid, scalars=scalars.astype(np.uint8), cmap='gray', opacity='linear')
            plotter.screenshot(image_path)
            plotter.clear_actors()

            # # Evaluation if needed
            # metrics = Metrics(device=args.device)
            # metrics.update(result['outputs'], batch['pixel_values'])
            # metrics.compute()
            # print(metrics.summarize())

            # Append the image to frames
            frames.append(Image.open(image_path))

    # Save the frames as a GIF
    print("Saving animation...")

    if len(frames) != 0:
        frames[0].save(
            Path(args.output_dir) / "annimation.gif",
            save_all=True,
            append_images=frames[1:],
            duration=200,
            loop=0
        )
