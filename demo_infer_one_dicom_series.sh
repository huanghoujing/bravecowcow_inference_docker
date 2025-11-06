export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# DICOM, GPU, Classification & Segmentation
# 12s
# OK: --memory=12g     --shm-size=12g
# OK: GPU limited to 8GB
python infer.py \
    --series_path tmp/dicom_samples/1.2.826.0.1.3680043.8.498.10021411248005513321236647460239137906 \
    --output_dir output/1.2.826.0.1.3680043.8.498.10021411248005513321236647460239137906 \
    --tta_batch_size 1 \
    --gpu_limit_GB 8.0
