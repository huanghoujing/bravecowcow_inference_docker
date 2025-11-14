"""HOUJING:
Post-process the 2-task segmentation output to 26-class foreground segmentation output.
The first segmentation head is 14 fgCls, i.e. 1~13 are vessel labels, 14 is aneurysm label.
The second segmentation head is 13 fgCls, i.e. 1~13 are labels of Union(vessel, aneurysm).
We need to combine the two heads into 26 fgCls.

One way to do this is:
1. Initialize zero segmentation mask
2. Copy the first head's vessel labels, values from 1 to 13, to the output mask
3. For each of the 13 label mask in the second head, we use it to perform AND operation with the aneurysm label mask in the first head,
   resulting a subclass of aneurysm mask, values from 14 to 26. Set these values to the output mask.

Example1: Process all samples in a directory. 6min with 20 workers for 4594 samples.
python bravecowcow/post_process_2_seg_tasks_to_26fgCls.py \
    --dataset_pred_dir tmp/rsna_cropped_nifti_files_for_testing/pred \
    --max_workers 20

Example2: Process a single sample.
python bravecowcow/post_process_2_seg_tasks_to_26fgCls.py \
    --seg_task1_file output/1.2.826.0.1.3680043.8.498.13043233553603781549618395316305321837/seg_pred_1.nii.gz \
    --seg_task2_file output/1.2.826.0.1.3680043.8.498.13043233553603781549618395316305321837/seg_pred_2.nii.gz \
    --out_file output/1.2.826.0.1.3680043.8.498.13043233553603781549618395316305321837/seg_pred_26fgCls.nii.gz
"""

import argparse
import os
import glob
import numpy as np
import nibabel as nib
import concurrent.futures
from tqdm import tqdm
import traceback

# According to `dataset_26fgCls.json`, map the vessel label to the aneurysm label.
vessel_label_to_aneurysm_label = {
    1: 26,
    2: 25,
    3: 24,
    4: 23,
    5: 15,
    6: 14,
    7: 17,
    8: 16,
    9: 19,
    10: 18,
    11: 22,
    12: 21,
    13: 20
}

def merge_2_seg_tasks_to_26fgCls(seg_task1_file, seg_task2_file, out_file):
    seg_task1_nib_img = nib.load(seg_task1_file)
    seg_task1_np_img = seg_task1_nib_img.get_fdata()
    seg_task2_nib_img = nib.load(seg_task2_file)
    seg_task2_np_img = seg_task2_nib_img.get_fdata()

    assert seg_task1_np_img.shape == seg_task2_np_img.shape, f"Shape mismatch: {seg_task1_np_img.shape} != {seg_task2_np_img.shape}"
    assert len(seg_task1_np_img.shape) in [3, 4], f"seg_task1_np_img should be a 3D or 4D array, but got {seg_task1_np_img.shape}"
    
    out_np_img = seg_task1_np_img.copy().astype(np.uint8)
    out_np_img[out_np_img == 14] = 0

    aneurysm_mask = seg_task1_np_img == 14
    for i in range(1, 14):
        vessel_mask = seg_task2_np_img == i
        subclass_mask = vessel_mask & aneurysm_mask
        out_np_img[subclass_mask] = vessel_label_to_aneurysm_label[i]
    
    out_nib_img = nib.Nifti1Image(out_np_img, seg_task1_nib_img.affine)
    nib.save(out_nib_img, out_file)
    return out_nib_img

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_pred_dir', type=str, required=False, default=None, help='Directory containing the predictions of all samples. Merged results will also be saved to the directories of the original predictions.')
    parser.add_argument('--max_workers', type=int, required=False, default=8)
    parser.add_argument('--seg_task1_file', type=str, required=False, default=None)
    parser.add_argument('--seg_task2_file', type=str, required=False, default=None)
    parser.add_argument('--out_file', type=str, required=False, default=None)
    args = parser.parse_args()

    if args.seg_task1_file is not None and args.seg_task2_file is not None and args.out_file is not None:
        merge_2_seg_tasks_to_26fgCls(args.seg_task1_file, args.seg_task2_file, args.out_file)
    else:
        # parallelize the processing
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.max_workers) as executor:
            seg_task1_files = glob.glob(os.path.join(args.dataset_pred_dir, '*', 'seg_pred_1.nii.gz'))
            seg_task2_files = [x.replace('seg_pred_1.nii.gz', 'seg_pred_2.nii.gz') for x in seg_task1_files]
            out_files = [x.replace('seg_pred_1.nii.gz', 'seg_pred_26fgCls.nii.gz') for x in seg_task1_files]
            futures = []
            for seg_task1_file, seg_task2_file, out_file in zip(seg_task1_files, seg_task2_files, out_files):
                futures.append(executor.submit(merge_2_seg_tasks_to_26fgCls, seg_task1_file, seg_task2_file, out_file))
            for i, future in enumerate(tqdm(futures, desc="Process Files")):
                try:
                    res = future.result()
                except Exception as exc:
                    case_name = os.path.basename(os.path.dirname(seg_task1_files[i]))
                    print(f"Error processing {case_name}: {traceback.format_exc()}")
        print(f"Processed {len(futures)} files")