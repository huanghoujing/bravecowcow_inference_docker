"""Load label files and convert them to uint8.
Save the converted label files to a new directory.
Using multiprocessing to speed up the conversion.

Example usage:

python troubleshooting/convert_label_to_uint8.py \
    --input_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/labelsTr_seg_task2_backup \
    --output_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/labelsTr_seg_task2 \
    --max_workers 24
"""

import os
import glob
import numpy as np
import nibabel as nib
import concurrent.futures
from tqdm import tqdm
import traceback
import argparse

def convert_label_to_uint8(label_file, out_file):
    label_nib_img = nib.load(label_file)
    label_np_img = label_nib_img.get_fdata().astype(np.uint8)
    label_nib_img = nib.Nifti1Image(label_np_img, label_nib_img.affine)
    label_nib_img.set_data_dtype(np.uint8)
    nib.save(label_nib_img, out_file)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Input directory")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--max_workers", type=int, default=20, help="Maximum number of workers")
    args = parser.parse_args()
    print(f"Arguments: {args}")

    input_dir = args.input_dir
    output_dir = args.output_dir
    max_workers = args.max_workers
    os.makedirs(output_dir, exist_ok=True)
    label_files = glob.glob(os.path.join(input_dir, '*.nii.gz'))
    label_files.sort()
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for label_file in label_files:
            out_file = os.path.join(output_dir, os.path.basename(label_file))
            futures.append(executor.submit(convert_label_to_uint8, label_file, out_file))
        for future in tqdm(futures, desc="Convert To uint8"):
            future.result()
    print(f"Processed {len(futures)} label files")

