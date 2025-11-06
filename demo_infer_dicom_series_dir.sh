export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# DICOM, GPU, Classification & Segmentation
# 12s
# OK: --memory=12g     --shm-size=12g
# OK: GPU limited to 8GB
python infer.py \
    --series_paths_dir tmp/dicom_samples \
    --output_dir output/dicom_samples_res \
    --tta_batch_size 1 \
    --gpu_limit_GB 8.0 \
    --skip_existing_pred
