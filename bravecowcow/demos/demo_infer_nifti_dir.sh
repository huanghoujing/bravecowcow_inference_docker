export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# NIFTI, GPU, Classification & Segmentation
# 10.45s / sample
# OK: --memory=12g     --shm-size=12g
# OK: GPU limited to 8GB
python bravecowcow/infer.py \
    --nifti_paths_dir tmp/nifti_samples \
    --output_dir output/nifti_samples_res \
    --tta_batch_size 1 \
    --gpu_limit_GB 8.0
