export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# NIFTI, GPU, Classification & Segmentation
# 10.45s / sample
# OK: --memory=12g     --shm-size=12g
# OK: GPU limited to 8GB
# python bravecowcow/infer.py \
#     --nifti_paths_dir tmp/nifti_samples \
#     --output_dir output/nifti_samples_res \
#     --tta_batch_size 1 \
#     --gpu_limit_GB 8.0 \
#     --skip_existing_pred


# NIFTI, GPU, Classification & Segmentation
# 316 cases, 29min:26s, 5.59s / case
# OK: --memory=40g     --shm-size=40g
# No limitation on GPU memory
# python bravecowcow/infer.py \
#     --nifti_paths_dir tmp/non_rsna_nifti_files_for_testing/images \
#     --output_dir tmp/non_rsna_nifti_files_for_testing/pred \
#     --tta_batch_size 8 \
#     --skip_existing_pred

# --memory=50g     --shm-size=50g
# 4594 cases
# 7:19:59 using 96GB VRAM
# 2 GPU workers, each with batch size 8
# python bravecowcow/infer.py \
#     --nifti_paths_dir /mnt/x/data2/RSNA/Dataset635_vessel_anatomy_aneurysm_26classes_4595/imagesTr \
#     --output_dir tmp/rsna_cropped_nifti_files_for_testing/pred \
#     --tta_batch_size 8 \
#     --skip_existing_pred


# --memory=50g     --shm-size=50g
# 15 cases
# 90s
python bravecowcow/infer.py \
    --nifti_paths_dir tmp/rsna_cropped_nifti_15/imagesTr \
    --output_dir tmp/rsna_cropped_nifti_15/pred \
    --tta_batch_size 8

