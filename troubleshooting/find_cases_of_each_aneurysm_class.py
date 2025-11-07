"""According to label 26fgCls, find the cases of each aneurysm class.
Save case names of each aneurysm class to a JSON file."""

import os
import glob
import numpy as np
import nibabel as nib
import concurrent.futures
from tqdm import tqdm
import traceback
import json

def find_cases_of_one_aneurysm_class(label_files, aneurysm_class, out_json_file):
    case_names = []
    for label_file in label_files:
        case_name = os.path.basename(label_file).replace('.nii.gz', '')
        label_nib_img = nib.load(label_file)
        label_np_img = label_nib_img.get_fdata()
        subclass_mask = label_np_img == aneurysm_class
        if subclass_mask.sum() > 0:
            case_names.append(case_name)
    with open(out_json_file, 'w') as f:
        json.dump(case_names, f, indent=4)
    print(f"Saved to {out_json_file}")

if __name__ == "__main__":
    label_dir = '/mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/labelsTr_26fgCls'
    output_dir = '/mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/cases_of_each_aneurysm_class_26fgCls'
    os.makedirs(output_dir, exist_ok=True)
    # use multiprocessing to speed up
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as executor:
        futures = []
        for aneurysm_class in range(14, 27):
            label_files = glob.glob(os.path.join(label_dir, f'*{aneurysm_class}*.nii.gz'))
            label_files.sort()
            out_json_file = os.path.join(output_dir, f'cases_of_aneurysm_class_{aneurysm_class}.json')
            futures.append(executor.submit(find_cases_of_one_aneurysm_class, label_files, aneurysm_class, out_json_file))
        for future in tqdm(futures, desc="Finding cases of each aneurysm class"):
            future.result()
    print(f"Processed {len(futures)} aneurysm classes")