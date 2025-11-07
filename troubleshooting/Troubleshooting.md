# RSNA Example Cases

The `SeriesInstanceUID` of the three RSNA Kaggle samples are
```
[
    '1.2.826.0.1.3680043.8.498.10028406715369553772267826812576760572',
    '1.2.826.0.1.3680043.8.498.10057359944432090722321480667591403108',
    '1.2.826.0.1.3680043.8.498.10076849691931487952247065581008547232'
]
```

Obtain them after `inference_server.run_local_gateway()` using
```python
df = pl.read_parquet('/kaggle/working/submission.parquet')
print(list(df["SeriesInstanceUID"]))
```

These samples seem not in the training set.

# Still DICOM -> NIFTI Error on Training Set?

```
Slice increment not consistent through all slices
---------------------------------------------------------
[-122.26074219 -302.26074219 -657.8       ] [ 0.   0.  -1.4]
[-122.26074219 -302.26074219 -657.1       ] [ 0.   0.  -0.7]
Instance Number: 237
---------------------------------------------------------
    Finding largest series...                                                                                                                                                                                                                                                                                      
Found 239 files in total, starting grouping...                                                                                                                                                                                                                                                                     
--------------------------------------------------                                                                                                                                                                                                                                                                 
Grouping completed. Identified 1 logical series in total.                                                                                                                                                                                                                                                          
--------------------------------------------------                                                                                                                                                                                                                                                                 
*** Found series with the most slices *** (Slice count: 239)                                                                                                                                                                                                                                                       
  Modality: CT                                                                                                                                                                                                                                                                                                     
  Orientation: (np.float64(1.0), np.float64(0.0), np.float64(0.0))...                                                                                                                                                                                                                                              
    Final target series file count: 239                                                                                                                                                                                                                                                                            
Inference:  40%|████████████████████████████████████████████████████████████████████████████████████████████████████████                                                                                                                                                            | 6/15 [00:26<00:45,  5.04s/it]Slice increment not consistent through all slices
---------------------------------------------------------
[-122.26074219 -302.26074219 -657.8       ] [ 0.   0.  -1.4]
[-122.26074219 -302.26074219 -657.1       ] [ 0.   0.  -0.7]
Instance Number: 237
---------------------------------------------------------
Inference:  40%|████████████████████████████████████████████████████████████████████████████████████████████████████████                                                                                                                                                            | 6/15 [00:26<00:40,  4.49s/it]
Traceback (most recent call last):
  File "/mnt/x/rsna_aneurysm_25_docker/infer.py", line 1228, in predict_dicom_series_or_nifti
    orig_nii = dicom2nifti.dicom_series_to_nifti(series_path, None, reorient_nifti=False)['NII']
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/user/.local/lib/python3.11/site-packages/dicom2nifti/convert_dicom.py", line 79, in dicom_series_to_nifti
    return dicom_array_to_nifti(dicom_input, output_file, reorient_nifti)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/user/.local/lib/python3.11/site-packages/dicom2nifti/convert_dicom.py", line 119, in dicom_array_to_nifti
    results = convert_generic.dicom_to_nifti(dicom_list, output_file)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/user/.local/lib/python3.11/site-packages/dicom2nifti/convert_generic.py", line 263, in dicom_to_nifti
    common.validate_slice_increment(dicom_input)
  File "/home/user/.local/lib/python3.11/site-packages/dicom2nifti/common.py", line 875, in validate_slice_increment
    raise ConversionValidationError('SLICE_INCREMENT_INCONSISTENT')
dicom2nifti.exceptions.ConversionValidationError: SLICE_INCREMENT_INCONSISTENT

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/mnt/x/rsna_aneurysm_25_docker/infer.py", line 1416, in <module>
    main()
  File "/mnt/x/rsna_aneurysm_25_docker/infer.py", line 1402, in main
    predict_dicom_series_or_nifti(
  File "/mnt/x/rsna_aneurysm_25_docker/infer.py", line 1257, in predict_dicom_series_or_nifti
    orig_nii = dicom2nifti.dicom_series_to_nifti(largest_series_path, None, reorient_nifti=False)['NII']
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/user/.local/lib/python3.11/site-packages/dicom2nifti/convert_dicom.py", line 79, in dicom_series_to_nifti
    return dicom_array_to_nifti(dicom_input, output_file, reorient_nifti)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/user/.local/lib/python3.11/site-packages/dicom2nifti/convert_dicom.py", line 119, in dicom_array_to_nifti
    results = convert_generic.dicom_to_nifti(dicom_list, output_file)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/user/.local/lib/python3.11/site-packages/dicom2nifti/convert_generic.py", line 263, in dicom_to_nifti
    common.validate_slice_increment(dicom_input)
  File "/home/user/.local/lib/python3.11/site-packages/dicom2nifti/common.py", line 875, in validate_slice_increment
    raise ConversionValidationError('SLICE_INCREMENT_INCONSISTENT')
dicom2nifti.exceptions.ConversionValidationError: SLICE_INCREMENT_INCONSISTENT
```

There was no such error when running the Kaggle Notebook.

Finally solved by sticking to the same package as the Notebook
- `sys.path.insert(0, 'packages/dicom2nifti_20250917')`

# CPU Inference Examples

```bash
# DICOM, CPU, Classification & Segmentation
# 173.9s
# OOM: --memory=16g     --shm-size=16g
# OK: --memory=30g     --shm-size=30g
python infer.py \
    --series_path /mnt/x/data2/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085 \
    --output_dir /mnt/x/rsna_aneurysm_25_docker/output/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085 \
    --cpu \
    --tta_batch_size 2

# DICOM, CPU, Classification
# 72s
# OK: --memory=16g     --shm-size=16g
python infer.py \
    --series_path /mnt/x/data2/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085 \
    --output_dir /mnt/x/rsna_aneurysm_25_docker/output/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085 \
    --only_forward_cls \
    --cpu \
    --tta_batch_size 2

# DICOM, CPU, Classification & Segmentation
# OK: --memory=16g     --shm-size=16g,  173s
# OK: --memory=12g     --shm-size=12g,   201s
################################################
# Log
################################################
# Time taken to initialize predictors: 3.1 seconds
# 0it [00:00, ?it/s]Processing multi-DICOM file (length: 147): /mnt/x/data2/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085
# Successfully run dicom2nifti.dicom_series_to_nifti for the input DICOM series
# img_cropped_tensor is on CPU, so keep float precision
# [*] fold_i = 0, Worker Using Device: cpu
#     Batch 1/8 time: 10.02s
#     Batch 2/8 time: 11.81s
#     Batch 3/8 time: 11.70s
#     Batch 4/8 time: 12.71s
#     Batch 5/8 time: 11.69s
#     Batch 6/8 time: 11.94s
#     Batch 7/8 time: 11.90s
#     Batch 8/8 time: 12.63s
# fold_i = 0, time: 94.43s
# [*] fold_i = 1, Worker Using Device: cpu
#     Batch 1/8 time: 12.18s
#     Batch 2/8 time: 12.52s
#     Batch 3/8 time: 12.28s
#     Batch 4/8 time: 11.90s
#     Batch 5/8 time: 12.06s
#     Batch 6/8 time: 12.32s
#     Batch 7/8 time: 13.65s
#     Batch 8/8 time: 13.91s
# fold_i = 1, time: 100.88s
# [*] Segmentation: Multi-Fold Ensemble & Resample & Pad to original shape...
#     Done, time: 2.07s
# Results saved to:
# - /mnt/x/rsna_aneurysm_25_docker/output/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085/cls_probs.csv
# - /mnt/x/rsna_aneurysm_25_docker/output/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085/seg_pred_1.nii.gz
# - /mnt/x/rsna_aneurysm_25_docker/output/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085/seg_pred_2.nii.gz
# 1it [03:22, 202.79s/it]
################################################
python infer.py \
    --series_path /mnt/x/data2/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085 \
    --output_dir /mnt/x/rsna_aneurysm_25_docker/output/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085 \
    --cpu \
    --tta_batch_size 1

```

# TTA Options

```bash
# TTAx4
python infer.py \
    --series_path /mnt/x/data2/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085 \
    --output_dir /mnt/x/rsna_aneurysm_25_docker/output/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085 \
    --tta_batch_size 1 \
    --gpu_limit_GB 8.0 \
    --tta_type TTAx4

# TTAx1
python infer.py \
    --series_path /mnt/x/data2/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085 \
    --output_dir /mnt/x/rsna_aneurysm_25_docker/output/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085 \
    --tta_batch_size 1 \
    --gpu_limit_GB 8.0 \
    --tta_type TTAx1

python infer.py \
    --series_path tmp/dicom_samples/1.2.826.0.1.3680043.8.498.10014757658335054766479957992112625961 \
    --output_dir output/1.2.826.0.1.3680043.8.498.10014757658335054766479957992112625961 \
    --tta_batch_size 1 \
    --gpu_limit_GB 8.0
```


# Data Source

RSNA cropped
- images
  - /mnt/x/data2/RSNA/Dataset635_vessel_anatomy_aneurysm_26classes_4595/imagesTr
- labels
  - /mnt/x/data2/RSNA/images_add_and_new_labels_20251012/labelsTr
- 4506 common casenames
  - 1820 w/ aneurysm
  - 2686 w/o aneurysm

# DICE Scores

Directly feed 4506 cropped NIFTI images through Stage1 & Stage2.

Resulting DICE scores:
- `troubleshooting/DICE_of_4506_cropped_samples/summary_seg_task1.json`
  - From the first segmentation task, we see the binary aneurysm DICE is 0.47.
- `troubleshooting/DICE_of_4506_cropped_samples/summary_seg_task2.json`
- `troubleshooting/DICE_of_4506_cropped_samples/summary_26fgCls.json`
  - However, the multi-class aneurysm DICE is almost 0.
  - This could be because the way to merge two seg tasks is too naive.

# Example Prediction

`rsna_cropped_nifti_15.zip` contains
- 15 RSNA cropped NFITI images, 13 with aneurysm, 2 without.
- Labels in 26 classes, 14 classes and 13 classes.
- Classification & segmentation predictions
