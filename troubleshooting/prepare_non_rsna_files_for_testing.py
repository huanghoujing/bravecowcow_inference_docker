import glob
import os
import shutil
import random
import numpy as np
import nibabel as nib

def combine_roi_and_cropped_label(roi_file, cropped_label_file, out_file):
    roi_nib_img = nib.load(roi_file)
    roi_np_img = roi_nib_img.get_fdata()
    affine1 = roi_nib_img.affine
    
    cropped_label_nib_img = nib.load(cropped_label_file)
    cropped_label_np_img = cropped_label_nib_img.get_fdata()
    affine2 = cropped_label_nib_img.affine
    
    assert np.allclose(affine1, affine2), f"Affine mismatch: {affine1} != {affine2}"
    
    combined_np_img = np.zeros_like(roi_np_img, dtype=np.uint8)
    combined_np_img[roi_np_img > 0] = cropped_label_np_img[:]
    combined_nib_img = nib.Nifti1Image(combined_np_img, affine1)
    
    nib.save(combined_nib_img, out_file)

def main():
    uncropped_img_dir = '/mnt/x/data2/RSNA/Dataset653_vessel_anatomy_aneurysm_26classes_resize_32_224_224/imagesTr_before_crop_nonRSNA_316'
    uncropped_label_dir = '/mnt/x/data2/RSNA/images_add_and_new_labels_20251012/labelsTr'
    # label_roi_dir = '/mnt/x/data2/RSNA/Dataset653_vessel_anatomy_aneurysm_26classes_resize_32_224_224/labelsTr_vessel_ROI_nonRSNA_314'
    
    case_names = glob.glob(os.path.join(uncropped_img_dir, '*.nii.gz'))
    case_names = [os.path.basename(case_name).replace('_0000.nii.gz', '') for case_name in case_names]
    case_names.sort()
    random.seed(42)
    random.shuffle(case_names)
    
    # case_names = case_names[:20]
    
    out_img_dir = 'tmp/non_rsna_nifti_files_for_testing/images'
    out_label_dir = 'tmp/non_rsna_nifti_files_for_testing/labels'
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_label_dir, exist_ok=True)

    n_copied = 0
    for name in case_names:
        img_file = os.path.join(uncropped_img_dir, name + '_0000.nii.gz')
        out_img_file = os.path.join(out_img_dir, name + '_0000.nii.gz') 
        
        label_file = os.path.join(uncropped_label_dir, name + '.nii.gz')
        out_label_file = os.path.join(out_label_dir, name + '.nii.gz')

        if not os.path.exists(img_file) or not os.path.exists(label_file):
            print(f"Skipping {name} because it does not have a pair of image,label files")
            continue
        
        shutil.copy(img_file, out_img_file)
        shutil.copy(label_file, out_label_file)

        n_copied += 1
        
        print(f"Saved to")
        print(f"    {out_img_file}")
        print(f"    {out_label_file}")
    print(f"Copied {n_copied} files")

if __name__ == '__main__':
    main()