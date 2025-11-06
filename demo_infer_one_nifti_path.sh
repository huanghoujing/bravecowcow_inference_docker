export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# NIFTI, GPU, Classification & Segmentation
# 10.45s / sample
# OK: --memory=12g     --shm-size=12g
# OK: GPU limited to 8GB
python infer.py \
    --nifti_path tmp/nifti_samples/1.2.826.0.1.3680043.8.498.10035782880104673269567641444954004745.nii.gz \
    --output_dir output/1.2.826.0.1.3680043.8.498.10035782880104673269567641444954004745 \
    --tta_batch_size 1 \
    --gpu_limit_GB 8.0
