#! /usr/bin/env python3

import io
import re
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool

import datasets


def calculate_optimal_layout(num_slices, slice_height, slice_width):
    """
    Calculate optimal num_rows and num_cols to achieve aspect ratio close to 1:1.
    
    :param num_slices: Total number of slices (NZP)
    :param slice_height: Height of each slice (NYP)
    :param slice_width: Width of each slice (NXP)
    :return: Tuple of (optimal_num_rows, optimal_num_cols)
    """
    import math
    
    best_ratio_diff = float('inf')
    best_rows, best_cols = 1, num_slices
    
    # Try different combinations of rows and cols
    for rows in range(1, num_slices + 1):
        if num_slices % rows == 0:  # Ensure exact division
            cols = num_slices // rows
        else:
            cols = math.ceil(num_slices / rows)  # Allow padding if necessary
        
        # Calculate the total dimensions of the final image
        total_height = rows * slice_height
        total_width = cols * slice_width
        
        # Calculate aspect ratio (width/height)
        aspect_ratio = total_width / total_height
        
        # Calculate how far this is from 1:1 ratio
        ratio_diff = abs(aspect_ratio - 1.0)
        
        # Update best configuration if this is closer to 1:1
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_rows, best_cols = rows, cols
    
    return best_rows, best_cols


def extract_time(file_name):
    # extract time using regular expressions 
    match = re.match(r".*_(\d+)_(\d+)p(\d+)", file_name)
    if match:
        meshes = int(match.group(1))
        seconds = int(match.group(2))
        milliseconds = int(match.group(3))
        return (meshes, seconds, milliseconds)
    return (0, 0, 0)  # defualt case if no match is found


def get_history_data(args, devc_data, current_file_id):
    """
    Get historical sensor data with padding if necessary.
    
    :param devc_data: DataFrame containing the sensor data
    :param current_file_id: Current time step index
    :return: DataFrame with historical data, padded if necessary
    """
    # Filter data by sensor type
    sensor_data = devc_data.filter(like=args.selected_sensor_type)
    
    # Calculate the start index for historical data
    start_id = max(0, current_file_id - args.history_length)
    end_id = current_file_id
    
    # Get the historical data
    history_data = sensor_data.iloc[start_id:end_id]
    
    # If we don't have enough historical data, pad with the earliest available data
    if len(history_data) < args.history_length:
        needed_rows = args.history_length - len(history_data)
        # Use the first row for padding
        first_row = sensor_data.iloc[0:1]
        # Repeat the first row to fill the gap
        padding_data = pd.concat([first_row] * needed_rows, ignore_index=True)
        # Concatenate padding data with actual historical data
        history_data = pd.concat([padding_data, history_data], ignore_index=True)
    
    return history_data


def plot3d_to_flipbook(
    args,
    qfile,
    plot3d_quantity=[
        'OPTICAL DENSITY',
        'U-VELOCITY',
        'V-VELOCITY',
        'W-VELOCITY',
        'TEMPERATURE'
    ]
):
    """
    Read data from plot3d file.

    :param qfile: File path
    :param plot3d_quantity: List of quantities to extract from the plot3d file.
    :return: A dictionary with quantities as keys and flipbook images as values.
    """
    idx = 0
    with open(qfile, 'rb') as file:
        hex_data = file.read()

    # Read basic info
    TMP, NXP, NYP, NZP = np.frombuffer(hex_data[idx:idx + 4 * 4], dtype='i4')
    idx += 4 * 4

    D1, D2, D3, D4 = np.frombuffer(hex_data[idx:idx + 4 * 4], dtype='S4')
    idx += 4 * 4

    D5, D6, D7, D8 = np.frombuffer(hex_data[idx:idx + 4 * 4], dtype='S4')
    idx += 4 * 4

    # Read the quantity data
    plot3d_data = {}
    for quantity in plot3d_quantity:
        # update data
        plot3d_data[quantity] = np.frombuffer(
            hex_data[idx:idx + 4 * NXP * NYP * NZP],
            dtype='f4'
        ).reshape(NZP, NYP, NXP).transpose(1, 2, 0)  # [z, y, x] -> [x, y, z]

        # update the index
        idx += 4 * NXP * NYP * NZP

    # Select the specified quantity
    if args.selected_quantity not in plot3d_data:
        raise ValueError(f"Selected quantity '{args.selected_quantity}' not found in plot3d data.")

    # Convert to a 2D image
    image_data = np.clip(plot3d_data[args.selected_quantity], args.min_value, args.max_value)
    image_data = ((image_data - args.min_value) / (args.max_value - args.min_value) * 255.0).astype(np.uint8)

    # padding images
    # plot 3d store cell corner, however, we want cell centered data for better visualization
    # here we simply remove the last slice in each dimension
    images = [image_data[:-1, :-1, i] for i in range(NZP - 1)]

    # Auto-calculate optimal num_rows and num_cols if not explicitly set
    best_num_rows, best_num_cols = calculate_optimal_layout(NZP - 1, NYP - 1, NXP - 1)
    if args.num_rows is None and args.num_cols is None:
        args.num_rows, args.num_cols = best_num_rows, best_num_cols
        # print(f"Auto-calculated layout: {args.num_rows} rows x {args.num_cols} cols")
    elif args.num_rows != best_num_rows or args.num_cols != best_num_cols:
        print(f"The best layout: {best_num_rows} rows x {best_num_cols} cols, "
              f"however, current settings are: {args.num_rows} rows x {args.num_cols} cols")

    num_images = args.num_rows * args.num_cols
    if len(images) < num_images:
        print(f"Warning: num_rows * num_cols ({args.num_rows * args.num_cols}) is greater than NZP ({NZP - 1}). "
              "Will add empty slices to fit.")
        # Add empty slices to fit the required number of images
        images += [np.zeros_like(images[0])] * (num_images - len(images))

    elif len(images) > num_images:
        print(f"Warning: num_rows * num_cols ({args.num_rows * args.num_cols}) is less than NZP ({NZP - 1}). "
              "Will delete some slices to fit.")
        # Truncate the list to fit the required number of images
        images = images[:num_images]

    # convert to flipbook image
    rows = []
    for i in range(0, num_images, args.num_cols):
        row = np.hstack(images[i:i + args.num_cols])
        rows.append(row)

    return np.vstack(rows)


def process_single_case(case_info):
    """
    Process a single case (train or validation) and return captions.
    
    :param case_info: Tuple containing (args, case_path, output_path, split_type)
    :return: List of caption dictionaries
    """
    args, case_path, output_path, split_type = case_info
    
    if not case_path.is_dir():
        return []
    
    # Extract case info
    case_name = case_path.stem
    devc_data = pd.read_csv(f'{case_path / (case_name + "_devc.csv")}', skiprows=1)
    q_files = sorted(case_path.glob('*.q'), key=lambda x: extract_time(x.name))
    
    # Prepare image folder
    output_path = output_path / case_name
    output_path.mkdir(parents=True, exist_ok=True)

    captions = []
    for file_id, q_file in enumerate(q_files):
        # Skip files that are not in the specified interval
        if file_id % args.interval != 0:
            continue
        
        # Save image
        plot3d_img = plot3d_to_flipbook(args, q_file)
        plot3d_img = Image.fromarray(plot3d_img)

        # Convert image to bytes
        img_buffer = io.BytesIO()
        plot3d_img.save(img_buffer, format='PNG')
        
        # Get history data
        history_devc = get_history_data(args, devc_data, file_id)

        # Extract time info
        _, seconds, milliseconds  = extract_time(q_file.stem)
        milliseconds = int(milliseconds / 10) * 10

        # Concert to caption
        captions.append({
            'case': f"{case_name}_{seconds:05d}p{milliseconds:02d}",
            'image': {'bytes': img_buffer.getvalue()},
            'text': "; ".join([", ".join([f"{val:07.2f}" for val in row]) for row in history_devc.T.values]),
            'min_value': args.min_value,
            'max_value': args.max_value,
            'num_rows': args.num_rows,
            'num_cols': args.num_cols
        })

    # Save as parquet format
    # More information please check https://huggingface.co/docs/dataset-viewer/en/parquet
    datasets.disable_progress_bar()
    dataset = datasets.Dataset.from_list(
        captions,
        features=datasets.Features({
            'image': datasets.Image(),
            'case': datasets.Value("string"),
            'text': datasets.Value("string"),
            'min_value': datasets.Value("float32"),
            'max_value': datasets.Value("float32"),
            'num_rows': datasets.Value("int32"),
            'num_cols': datasets.Value("int32"),
        }),
    )
    dataset.to_parquet(output_path / f'{output_path.stem}.parquet')

    return captions


def process_cases_parallel(args, cases, output_path, split_type):
    """
    Process multiple cases in parallel.
    
    :param args: Arguments object
    :param cases: List of case paths
    :param output_path: Output directory path
    :param split_type: 'train' or 'validation'
    :return: List of all captions
    """
    # Prepare case info for multiprocessing
    case_infos = [(args, case, output_path, split_type) for case in cases]
    
    # Process cases in parallel
    all_captions = []
    if args.num_workers <= 1:
        # Sequential processing for debugging
        for case_info in tqdm(case_infos, desc=f"Processing {split_type} cases"):
            captions = process_single_case(case_info)
            all_captions.extend(captions)
    else:
        # Parallel processing
        with Pool(processes=args.num_workers) as pool:
            results = list(tqdm(
                pool.imap(process_single_case, case_infos),
                total=len(case_infos),
                desc=f"Processing {split_type} cases"
            ))
        
        # Flatten results
        for captions in results:
            all_captions.extend(captions)
    
    return all_captions


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert FDS data to LoRa format.')
    parser.add_argument(
        "--input_fds_dir",
        default=None,
        type=str,
        required=True,
        help="Path to the FDS simulation data directory containing train and validation subfolders."
    )
    parser.add_argument(
        "--output_dataset_dir",
        default=None,
        type=str,
        required=True,
        help="Path to the output directory where texture data will be saved."
    )
    parser.add_argument(
        "--plot3d_quantity",
        default=[
            'OPTICAL DENSITY',
            'U-VELOCITY',
            'V-VELOCITY',
            'W-VELOCITY',
            'TEMPERATURE'
        ],
        nargs='+',
        help=(
            "List of quantities to extract from the plot3d data. "
            "Please check &DUMP PLOT3D_QUANTITY in fds file to find the corresponding list."
        )
    )
    parser.add_argument(
        "--selected_quantity",
        default="OPTICAL DENSITY",
        type=str,
        help=(
            "Specific quantity to extract from the plot3d_quantity list for visualization."
        ),
    )
    parser.add_argument(
        "--selected_sensor_type",
        default="SD",
        type=str,
        help=(
            "which sensor's data will be extracted. "
            "HD for temperature sensors, SD for smoke sensors.",
        )
    )
    parser.add_argument(
        "--history_length",
        default=128,
        type=int,
        help="Length of historical sensor data to use.",
    )
    parser.add_argument(
        "--interval",
        default=1,
        type=int,
        help="Interval for extracting data from the plot3d file.",
    )

    # flipbook parameters
    parser.add_argument(
        "--num_rows",
        default=None,
        type=int,
        help="Number of x-axis slice data in the flipbook.",
    )
    parser.add_argument(
        "--num_cols",
        default=None,
        type=int,
        help="Number of y-axis slice data in the flipbook.",
    )
    parser.add_argument(
        "--min_value",
        default=0.0,
        type=float,
        help="Minimum value for the texture data.",
    )
    parser.add_argument(
        "--max_value",
        default=1.5,
        type=float,
        help="Maximum value for the texture data.",
    )
    parser.add_argument(
        "--num_workers",
        default=0,
        type=int,
        help="Number of CPU cores to use for parallel processing. Set 0 will be sequential processing.",
    )
    args = parser.parse_args()

    # fds simulation data directory
    args.input_fds_dir = Path(args.input_fds_dir)

    # create output directory
    args.output_dataset_dir = Path(args.output_dataset_dir)
    args.output_dataset_dir.mkdir(parents=True, exist_ok=True)

    # create train subfolder
    dataset_train_path = args.output_dataset_dir / 'train'
    dataset_train_path.mkdir(parents=True, exist_ok=True)
    dataset_validation_path = args.output_dataset_dir / 'validation'
    dataset_validation_path.mkdir(parents=True, exist_ok=True)

    # make train subfolder
    print("Making train subfolder...")
    train_cases = list(sorted((args.input_fds_dir / 'train').glob('*')))
    train_captions = process_cases_parallel(args, train_cases, dataset_train_path, 'train')


    # make validation subfolder
    print("Making validation subfolder...")
    validation_cases = list(sorted((args.input_fds_dir / 'validation').glob('*')))
    validation_captions = process_cases_parallel(args, validation_cases, dataset_validation_path, 'validation')

    # Create README.md
    with open(args.output_dataset_dir / "README.md", 'w') as f:
        f.write(f"""---
data_files:
- split: train
  path: "train/*/*.parquet"
- split: validation
  path: "validation/*/*.parquet"
dataset_info:
  features:
  - name: case
    dtype: string
  - name: image
    dtype: image
  - name: text
    dtype: string
  - name: min_value
    dtype: float32
  - name: max_value
    dtype: float32
  - name: num_rows
    dtype: int32
  - name: num_cols
    dtype: int32
---
# {args.output_dataset_dir.name}

This dataset was generated by converting FDS simulation data into volume texture format.
      """)
        
    print("All done!")
