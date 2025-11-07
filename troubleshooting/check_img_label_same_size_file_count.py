"""Given a directory of images and a directory of labels, first check the number of files with common names.
Then within the same-name files, check the number of files with the same shape."""

import os
import glob
import numpy as np
import nibabel as nib
from tqdm import tqdm
import json

def check_img_label_same_size_file_count(img_dir, label_dir, out_json_file, img_suffix='_0000.nii.gz', label_suffix='.nii.gz'):
    img_files = glob.glob(os.path.join(img_dir, '*.nii.gz'))
    label_files = glob.glob(os.path.join(label_dir, '*.nii.gz'))
    img_files.sort()
    label_files.sort()
    print(f"Found {len(img_files)} image files and {len(label_files)} label files")

    img_casenames = []
    for img_file in img_files:
        casename = os.path.basename(img_file).replace(img_suffix, '')
        img_casenames.append(casename)
    label_casenames = []
    for label_file in label_files:
        casename = os.path.basename(label_file).replace(label_suffix, '')
        label_casenames.append(casename)
    print(f"Found {len(img_casenames)} image casenames and {len(label_casenames)} label casenames")

    common_casenames = list(set(img_casenames) & set(label_casenames))
    print(f"Found {len(common_casenames)} common casenames")

    n_same_size = 0
    n_different_size = 0
    same_name_same_size_casenames = []
    for casename in tqdm(common_casenames, desc="Checking files"):
        img_file = os.path.join(img_dir, casename + img_suffix)
        label_file = os.path.join(label_dir, casename + label_suffix)
        img_nib_img = nib.load(img_file)
        label_nib_img = nib.load(label_file)
        if img_nib_img.shape == label_nib_img.shape:
            n_same_size += 1
            same_name_same_size_casenames.append(casename)
        else:
            n_different_size += 1
    print(f"Found {n_same_size} files with the same shape and {n_different_size} files with different shapes")
    with open(out_json_file, 'w') as f:
        json.dump(same_name_same_size_casenames, f)
    print(f"Saved to {out_json_file}")


if __name__ == "__main__":
    if False:
        # Found 4594 image files and 4661 label files
        # Found 4506 common casenames
        # Found 4506 files with the same shape and 0 files with different shapes
        # Saved to /mnt/x/data2/RSNA/images_add_and_new_labels_20251012/img_label_same_name_same_size_casenames.json
        img_dir = '/mnt/x/data2/RSNA/Dataset635_vessel_anatomy_aneurysm_26classes_4595/imagesTr'
        label_dir = '/mnt/x/data2/RSNA/images_add_and_new_labels_20251012/labelsTr'
        out_json_file = '/mnt/x/data2/RSNA/images_add_and_new_labels_20251012/img_label_same_name_same_size_casenames.json'
        check_img_label_same_size_file_count(img_dir, label_dir, out_json_file)

    if True:
        img_dir = '/mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/seg_pred_26fgCls_CopiedToOnePlace'
        label_dir = '/mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/labelsTr_26fgCls'
        out_json_file = '/mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/img_label_same_name_same_size_casenames_26fgCls.json'
        check_img_label_same_size_file_count(img_dir, label_dir, out_json_file, img_suffix='.nii.gz', label_suffix='.nii.gz')
        
        