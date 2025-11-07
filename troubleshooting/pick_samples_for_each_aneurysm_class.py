"""For each aneurysm class, according to a json file of case names, pick a number of samples and save them to a new directory.

Example usage:

##########################################
# Pick 1 sample for each aneurysm class
##########################################

python troubleshooting/pick_samples_for_each_aneurysm_class.py \
    --input_json_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/cases_of_each_aneurysm_class_26fgCls \
    --input_dir /mnt/x/data2/RSNA/Dataset635_vessel_anatomy_aneurysm_26classes_4595/imagesTr \
    --out_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_15/imagesTr \
    --n_samples 1 \
    --suffix _0000.nii.gz

python troubleshooting/pick_samples_for_each_aneurysm_class.py \
    --input_json_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/cases_of_each_aneurysm_class_26fgCls \
    --input_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/labelsTr_26fgCls \
    --out_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_15/labelsTr_26fgCls \
    --n_samples 1 \
    --suffix .nii.gz

python troubleshooting/pick_samples_for_each_aneurysm_class.py \
    --input_json_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/cases_of_each_aneurysm_class_26fgCls \
    --input_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/labelsTr_seg_task1 \
    --out_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_15/labelsTr_seg_task1 \
    --n_samples 1 \
    --suffix .nii.gz

python troubleshooting/pick_samples_for_each_aneurysm_class.py \
    --input_json_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/cases_of_each_aneurysm_class_26fgCls \
    --input_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/labelsTr_seg_task2 \
    --out_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_15/labelsTr_seg_task2 \
    --n_samples 1 \
    --suffix .nii.gz

##########################################
# Pick 2 samples for cases without aneurysm
##########################################

python troubleshooting/pick_samples_for_each_aneurysm_class.py \
    --input_json_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/cases_without_aneurysm \
    --input_dir /mnt/x/data2/RSNA/Dataset635_vessel_anatomy_aneurysm_26classes_4595/imagesTr \
    --out_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_15/imagesTr \
    --n_samples 2 \
    --suffix _0000.nii.gz

python troubleshooting/pick_samples_for_each_aneurysm_class.py \
    --input_json_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/cases_without_aneurysm \
    --input_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/labelsTr_26fgCls \
    --out_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_15/labelsTr_26fgCls \
    --n_samples 2 \
    --suffix .nii.gz

python troubleshooting/pick_samples_for_each_aneurysm_class.py \
    --input_json_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/cases_without_aneurysm \
    --input_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/labelsTr_seg_task1 \
    --out_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_15/labelsTr_seg_task1 \
    --n_samples 2 \
    --suffix .nii.gz

python troubleshooting/pick_samples_for_each_aneurysm_class.py \
    --input_json_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/cases_without_aneurysm \
    --input_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/labelsTr_seg_task2 \
    --out_dir /mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_15/labelsTr_seg_task2 \
    --n_samples 2 \
    --suffix .nii.gz
"""

import os
import glob
import numpy as np
import nibabel as nib
import concurrent.futures
from tqdm import tqdm
import traceback
import json
import random
import shutil
import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_json_dir", required=True, help="Input JSON directory")
    parser.add_argument("--input_dir", required=True, help="Input directory")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--n_samples", type=int, default=100, help="Number of samples to pick")
    parser.add_argument("--suffix", type=str, default='.nii.gz', help="Suffix of the files")
    args = parser.parse_args()
    return args

def pick_samples_for_one_aneurysm_class(json_file, input_dir, out_dir, n_samples, suffix='.nii.gz'):
    with open(json_file, 'r') as f:
        case_names = json.load(f)
    random.seed(42)
    random.shuffle(case_names)
    case_names = case_names[:n_samples]
    for case_name in case_names:
        out_file = os.path.join(out_dir, case_name + suffix)
        input_file = os.path.join(input_dir, case_name + suffix)
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        shutil.copy(input_file, out_file)
    print(f"Picked {len(case_names)} samples for {json_file} and saved to {out_dir}")
    return len(case_names)

if __name__ == '__main__':
    args = parse_args()
    print(f"Arguments: {args}")
    input_json_dir = args.input_json_dir
    input_dir = args.input_dir
    out_dir = args.out_dir
    n_samples = args.n_samples
    suffix = args.suffix
    json_files = glob.glob(os.path.join(input_json_dir, '*.json'))
    json_files.sort()
    n_picked = 0
    for json_file in json_files:
        n_picked += pick_samples_for_one_aneurysm_class(json_file, input_dir, out_dir, n_samples, suffix)
    print(f"Picked {n_picked} samples in total")
