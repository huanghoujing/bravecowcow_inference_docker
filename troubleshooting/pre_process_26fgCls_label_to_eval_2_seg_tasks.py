"""
Full labels have 26 foreground classes, i.e. 1~13 are vessel labels, 14~26 are aneurysm labels.
We create labels for two segmentation tasks.

The first segmentation head is 14 fgCls, i.e. 1~13 are vessel labels, 14 is aneurysm label.
The second segmentation head is 13 fgCls, i.e. 1~13 are labels of Union(vessel, aneurysm).
"""

import enum
import os
import glob
import numpy as np
import nibabel as nib
import concurrent.futures
from tqdm import tqdm
import traceback

seg_index_1 = [
    [
        1
    ],
    [
        2
    ],
    [
        3
    ],
    [
        4
    ],
    [
        5
    ],
    [
        6
    ],
    [
        7
    ],
    [
        8
    ],
    [
        9
    ],
    [
        10
    ],
    [
        11
    ],
    [
        12
    ],
    [
        13
    ],
    [
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26
    ]
]

seg_index_2 = [
    [
        1,
        26
    ],
    [
        2,
        25
    ],
    [
        3,
        24
    ],
    [
        4,
        23
    ],
    [
        5,
        15
    ],
    [
        6,
        14
    ],
    [
        7,
        17
    ],
    [
        8,
        16
    ],
    [
        9,
        19
    ],
    [
        10,
        18
    ],
    [
        11,
        22
    ],
    [
        12,
        21
    ],
    [
        13,
        20
    ]
]

def convert_26fgCls_for_one_seg_task(input_file, output_file, seg_index):
    input_nib_img = nib.load(input_file)
    input_np_img = input_nib_img.get_fdata().astype(np.uint8)
    output_np_img = np.zeros_like(input_np_img)
    for i, src_labels in enumerate(seg_index):
        output_np_img[np.isin(input_np_img, src_labels)] = i + 1
    output_nib_img = nib.Nifti1Image(output_np_img, input_nib_img.affine)
    nib.save(output_nib_img, output_file)

if __name__ == '__main__':
    # 4594 cases, 33min using 20 workers
    input_dir = '/mnt/x/data2/RSNA/images_add_and_new_labels_20251012/labelsTr'
    output_dir_seg_task1 = '/mnt/x/data2/RSNA/images_add_and_new_labels_20251012/labelsTr_seg_task1'
    output_dir_seg_task2 = '/mnt/x/data2/RSNA/images_add_and_new_labels_20251012/labelsTr_seg_task2'
    os.makedirs(output_dir_seg_task1, exist_ok=True)
    os.makedirs(output_dir_seg_task2, exist_ok=True)
    input_files = glob.glob(os.path.join(input_dir, '*.nii.gz'))
    input_files.sort()
    seg_task1_files = []
    seg_task2_files = []
    for input_file in input_files:
        case_name = os.path.basename(input_file).replace('.nii.gz', '')
        seg_task1_files.append(os.path.join(output_dir_seg_task1, case_name + '.nii.gz'))
        seg_task2_files.append(os.path.join(output_dir_seg_task2, case_name + '.nii.gz'))
    # parallelize the processing
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as executor:
        futures = []
        for input_file, seg_task1_file, seg_task2_file in zip(input_files, seg_task1_files, seg_task2_files):
            futures.append(executor.submit(convert_26fgCls_for_one_seg_task, input_file, seg_task1_file, seg_index_1))
            futures.append(executor.submit(convert_26fgCls_for_one_seg_task, input_file, seg_task2_file, seg_index_2))
        for i, future in enumerate(tqdm(futures, desc="Process Files")):
            try:
                res = future.result()
            except Exception as exc:
                case_name = os.path.basename(input_files[i//2]).replace('.nii.gz', '')
                print(f"Error processing {case_name}: {traceback.format_exc()}")
    print(f"Processed {len(futures)} files")
