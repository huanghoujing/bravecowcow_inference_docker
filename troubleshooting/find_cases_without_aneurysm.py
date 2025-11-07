"""According to label 26fgCls, find the cases without aneurysm.
Save case names to a JSON file."""

import os
import glob
import numpy as np
import nibabel as nib
import concurrent.futures
from tqdm import tqdm
import traceback
import json

def no_aneurysm(label_file):
    label_nib_img = nib.load(label_file)
    label_np_img = label_nib_img.get_fdata()
    aneurysm_labels = list(range(14, 27))
    if np.isin(label_np_img, aneurysm_labels).sum() == 0:
        return True
    else:
        return False

if __name__ == "__main__":
    label_dir = '/mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/labelsTr_26fgCls'
    output_dir = '/mnt/x/rsna_aneurysm_25_docker/tmp/rsna_cropped_nifti_files_for_testing/cases_without_aneurysm'
    os.makedirs(output_dir, exist_ok=True)
    case_names = []
    # use multiprocessing to speed up
    with concurrent.futures.ProcessPoolExecutor(max_workers=14) as executor:
        futures = []
        label_files = glob.glob(os.path.join(label_dir, '*.nii.gz'))
        label_files.sort()
        out_json_file = os.path.join(output_dir, 'cases_without_aneurysm.json')
        for label_file in label_files:
            futures.append(executor.submit(no_aneurysm, label_file))
        for i, future in enumerate(tqdm(futures, desc="Finding cases without aneurysm")):
            if future.result():
                case_name = os.path.basename(label_files[i]).replace('.nii.gz', '')
                case_names.append(case_name)
    with open(out_json_file, 'w') as f:
        json.dump(case_names, f, indent=4)
    print(f"Saved to {out_json_file}")