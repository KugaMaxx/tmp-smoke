import logging
import argparse
import datetime
from tqdm import tqdm
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from datasets import load_dataset
from diffusers import StableDiffusionPipeline

from lychee_smore.utils import StandardMetrics, PhysicsMetrics


# Setup logging
logger = logging.getLogger(__name__)


def texture_to_projection(texture, min_value, max_value, num_rows, num_cols):
    """
    Convert a flipbook texture image to a 2D projection.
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
            slices.append(np_texture[r_start:r_end, c_start:c_end])

    # Stack slices into [height, width, depth] and restore the physical value range
    slices = np.stack(slices, axis=2).astype(np.float32) / 255.0
    slices = slices * (max_value - min_value) + min_value

    # Integrate along depth; the projection range scales with the number of slices
    num_slices = slices.shape[2]
    min_projection = min_value * num_slices
    max_projection = max_value * num_slices

    projection = slices.sum(axis=2)
    projection = (projection - min_projection) / (max_projection - min_projection)

    # Back to an 8-bit grayscale image (rounded, not truncated)
    projection = np.clip(np.round(projection * 255.0), 0, 255).astype(np.uint8)

    return Image.fromarray(projection)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run evaluation for smoke reconstruction.')

    # pipeline
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        required=True,
        help="Path to the pretrained Stable Diffusion model.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Revision of the pretrained model to use.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the pretrained model to use.",
    )

    # dataset
    parser.add_argument(
        "--dataset_name_or_path",
        type=str,
        required=True,
        help="Path to the retrieval database.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Whether to trust remote code when loading the dataset.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=1,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )

    # others
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./eval",
        help="The output directory where the evaluation results will be written.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Directory to cache the data.",
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=1.0,
        help="Guidance scale for the Stable Diffusion pipeline.",
    )
    parser.add_argument(
        "--seed", 
        type=int,
        default=42,
        help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help='Device to run the pipeline on (e.g., "cuda" or "cpu").',
    )
    args = parser.parse_args()

    # Create output directory if it doesn't exist
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[
            logging.FileHandler(Path(args.output_dir) / f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
            logging.StreamHandler()  # Also output to console
        ]
    )
    logger.info(f"Starting evaluation script: {Path(__file__).name}")

    # Initialize the Stable Diffusion pipeline
    pipeline = StableDiffusionPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        torch_dtype=torch.float16,
        revision=args.revision,
        variant=args.variant,
        safety_checker=None,
    ).to(args.device)
    pipeline.set_progress_bar_config(disable=True)
    # pipeline.enable_xformers_memory_efficient_attention()

    # Prepare the dataset
    dataset = load_dataset(
        args.dataset_name_or_path,
        cache_dir=args.cache_dir,
    )

    # Create a DataLoader
    dataloader = {}
    for split in dataset.keys():
        dataloader[split] = torch.utils.data.DataLoader(
            dataset[split],
            shuffle=False,
            collate_fn=lambda batch: {
                'case': [item['case'] for item in batch],
                'pixel_values': [item['image'].convert('RGB') for item in batch],
                'texts': [item['text'] for item in batch],
                'num_rows': [item['num_rows'] for item in batch],
                'num_cols': [item['num_cols'] for item in batch],
                'min_value': [item['min_value'] for item in batch],
                'max_value': [item['max_value'] for item in batch],
            },
            batch_size=1,
            num_workers=args.dataloader_num_workers,
        )

    # Log information
    logger.info(f"Evaluation Arguments: \n {'\n '.join([f'{arg}: {value}' for arg, value in vars(args).items()])} \n")
    logger.info(f"Total validation samples: {len(dataloader['validation'].dataset)}")

    # Initialize metrics
    standard_metrics = StandardMetrics(device=args.device)
    physics_metrics = PhysicsMetrics(device=args.device)

    # Iterate through the validation and calculate metrics
    logger.info("============ Model Evaluation ============")
    for i, batch in tqdm(enumerate(dataloader['validation']), total=len(dataloader['validation'])):        
        # Get the ground truth texture
        gt_texture = batch['pixel_values'][0]
        
        # Get the predicted texture from the pipeline
        pred_texture = pipeline(
            batch["texts"][0],
            generator=torch.manual_seed(args.seed) if args.seed is not None else None,
            guidance_scale=args.guidance_scale,
        ).images[0]
        pred_texture = pred_texture.resize(gt_texture.size, resample=Image.Resampling.BICUBIC)

        # Calculate standard image reconstruction metrics
        standard_metrics.update(pred_texture, gt_texture)

        # Calculate physics-based metrics
        layout = (batch["min_value"][0], batch["max_value"][0], batch["num_rows"][0], batch["num_cols"][0])
        gt_projection = texture_to_projection(gt_texture, *layout)
        pred_projection = texture_to_projection(pred_texture, *layout)
        physics_metrics.update(pred_projection, gt_projection)
    
    # Log final metrics
    logger.info("Evaluation completed.")
    logger.info(f"Standard metrics:\n{standard_metrics.summarize()}")
    logger.info(f"Physics metrics:\n{physics_metrics.summarize()}")
