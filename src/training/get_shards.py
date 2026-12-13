import re
from pathlib import Path
from collections import defaultdict

def get_shards_tar_paths(base_dir):
    base_path = Path(base_dir)
    tar_paths = defaultdict(list)

    # Iterate through all subdirectories under base_path
    for shard_dir in base_path.glob('shards*/'):
        # Ensure it's a directory
        if shard_dir.is_dir():
            # Iterate through all .tar files in the directory
            for file in shard_dir.glob('*.tar'):
                tar_paths[shard_dir.name].append(file)

    return tar_paths

def format_shard_paths(shard_paths, base_dir):
    formatted_paths = []

    # Define a regular expression to extract numbers
    number_pattern = re.compile(r'(\d+)')

    for shard, files in shard_paths.items():
        # Extract file numbers and sort them
        file_numbers = sorted(int(number_pattern.search(file.stem).group()) for file in files)
        min_number = file_numbers[0]
        max_number = file_numbers[-1]

        # Calculate uniform number width
        fixed_width = 8
        path_pattern = f"{{{min_number:0{fixed_width}d}..{max_number:0{fixed_width}d}}}.tar"
        formatted_path = f"{shard}/{path_pattern}"
        formatted_paths.append(f"{base_dir}/{formatted_path}")

    return formatted_paths

def get_shards(base_dir):
        # Get .tar file paths organized by shards
    shard_paths = get_shards_tar_paths(base_dir)

    # Format and output paths
    formatted_paths = format_shard_paths(shard_paths, base_dir)


    return  "::".join(formatted_paths)