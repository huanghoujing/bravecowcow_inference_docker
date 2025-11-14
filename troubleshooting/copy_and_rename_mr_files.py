"""
Copy files `MR/*/CASENAME/defaced.nii.gz` to a new place `MR_all_cases/CASENAME.nii.gz`.
"""

import os
import glob
import shutil

def main():
    input_dir = 'tmp/Katya_OneDrive_1_11-7-2025/MR'
    output_dir = 'tmp/Katya_OneDrive_1_11-7-2025/MR_all_cases'
    os.makedirs(output_dir, exist_ok=True)
    input_files = glob.glob(os.path.join(input_dir, '*', '*', 'defaced.nii.gz'))
    for input_file in input_files:
        case_name = os.path.basename(os.path.dirname(input_file))
        output_file = os.path.join(output_dir, case_name + '.nii.gz')
        shutil.copy(input_file, output_file)
        print(f"Copied\n\t{input_file}\n\tto\n\t{output_file}")

if __name__ == '__main__':
    main()