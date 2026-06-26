# About

This repo provides a reference Docker environment for running the inference of the [2nd Place Solution — RSNA Intracranial Aneurysm Detection](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/2nd-place-solution) locally.

Alternatively, you can also use the [Kaggle Notebook](https://www.kaggle.com/code/pengchengshi/bravecowcow-2nd-place-inference-demo).

# Difference Compared to Kaggle Notebook

- A python script `infer.py`, instead of Notebook wrapped variables and functions
- Options of input to call the script
  - One DICOM series dir
  - One NIFTI path
  - Directory of a list of DICOM series
  - Directory of a list of NIFTI files
- Optional to enable segmentation decoder
  - Make sure `model_weights/RSNA2025_stage2_models` contains decoder weights
  - Currently, these decoder weights are not public and stripped from public `.pth` files
  - Predictions of two segmentation tasks will be saved to NIFTI files
  - Results are optional to be merged into 26 classes.
- Classification scores saved to CSV file
- Options to try different TTA types: `TTAx1`, `TTAx4`, `TTAx8`
- Devices to select
  - CPU
  - One GPU
- Docker environment is provided
  - This may not be needed if one's pytorch env can run the inference without errors

# [Optional] Docker Environment

The `Dockerfile` in this project is a tested environment where we successfully installed nnXNet and other packages (as below).

## Prerequisite

You need `sudo` privilege to build or run docker.

## Build the Docker Image

```bash
bash build_docker.sh
```

## Enter Docker Interactive Mode

```bash
sudo docker run \
    -it \
    --platform=linux/amd64 \
    --gpus all \
    --memory=16g \
    --shm-size=16g \
    -v $HOME:$HOME \
    -v /mnt/x:/mnt/x \
    -u $(id -u):$(id -g) \
    bravecowcow:latest
```

Parameters:
- `-v $HOME:$HOME`: to read/write host home directory inside docker.
- `-v /mnt/x:/mnt/x`: to read/write any folder on your machine, where you should change `/mnt/x` to your own folder.
- `-u $(id -u):$(id -g)`: to run the docker as the host user, so that saved files are owned by the host user. This is consistent with our Dockerfile where we set `RUN adduser --uid ${UID}`.

## Docker Commit

If you use docker interactive container, after installing required packages, you can save the changes as a new docker image:
```bash
# First go to command line outside the docker

# Then, find your container ID
# Example output:
#   CONTAINER ID   IMAGE                  COMMAND       CREATED          STATUS                    PORTS     NAMES
#   56679dd71049   bravecowcow:latest   "/bin/bash"   39 minutes ago   Up 39 minutes                       inspiring_davinci
sudo docker ps -a

# Then, save docker image
CONTAINER_ID=56679dd71049  # Change this to your CONTAINER_ID
sudo docker commit ${CONTAINER_ID} bravecowcow:latest
```

Then next time you run `sudo docker run ... bravecowcow:latest`, it contains the installed packages.

# Installation

## Packages

```bash
# Go to the actual place of this project on your computer, e.g.
cd /mnt/x/rsna_aneurysm_25_docker

pip install -e .
```

## Model Weights

Download the model weights and put the folder under `THIS_PROJECT_DIR/bravecowcow` on your computer.

```
model_weights
├── Dataset180_2D_vessel_box_seg_stable
│   └── nnUNetTrainer__nnUNetPlans__2d
│       ├── dataset_fingerprint.json
│       ├── dataset.json
│       ├── fold_0
│       │   └── checkpoint_final.pth
│       └── plans.json
├── ResNet34_Plane_2D_cls
│   └── checkpoint_best_loss.pth
└── RSNA2025_stage2_models
    ├── onlyMirror01_250epochs
    │   ├── dataset_fingerprint.json
    │   ├── dataset.json
    │   ├── fold_1
    │   │   └── checkpoint_final.pth
    │   └── plans.json
    └── onlyMirror01_lr4e3_100epochs
        ├── dataset_fingerprint.json
        ├── dataset.json
        ├── fold_0
        │   └── checkpoint_final.pth
        └── plans.json
```

# Inference

Entrance script: `infer.py`, or equivalent command `BraveCoWCoWSlicer`.

```bash
# Go to the actual place of this project on your computer, e.g.
cd /mnt/x/rsna_aneurysm_25_docker

# Examples
bash bravecowcow/demos/demo_infer_one_nifti_path.sh
```

NOTE: For interactive docker container, the inference command is the same as above.

# Resource Requirement

We tested that 12G memory and 8G VRAM was enough to achieve full performance, with default setting `--tta_batch_size 1`.
- Time on CPU (AMD Ryzen 9950X3D): 203s / sample
- Time on GPU (RTX Pro 6000): 12s / sample

# Merge Predictions of Two Segmentation Tasks

One possible way to merge predictions of two segmentation tasks is `post_process_2_seg_tasks_to_26fgCls.py`.

It can convert the binary aneurysm mask into 13 classes.


# Additional: nnXNet Code & Training

Trainers used for the RSNA challenge:

```python
print(GLOBAL_VESSEL_ROI_PREDICTOR.trainer_name)
print(GLOBAL_ANEURYSM_PREDICTOR_ALL_FOLDS[0].trainer_name)
print(GLOBAL_ANEURYSM_PREDICTOR_ALL_FOLDS[1].trainer_name)
```

Results:
```
nnXNetTrainer
nnXNetTrainer_ResEncoderUNet_two_seg_with_cls_modality_CE_DC_AWDC_onlyMirror01_lr4e3_100epochs
nnXNetTrainer_ResEncoderUNet_two_seg_with_cls_modality_CE_DC_AWDC_onlyMirror01_250epochs
```

The full training details can be found at https://github.com/PengchengShi1220/RSNA2025_Intracranial-Aneurysm-Detection.

# Citation

If you find our code useful, please kindly cite:

```bibtex
@misc{shi2026intracranialaneurysmclassificationsegmentation,
      title={Intracranial Aneurysm Classification and Segmentation via Tri-Axial ROI and Multi-Task Learning}, 
      author={Pengcheng Shi and Kaiyuan Yang and Houjing Huang and Jiawei Chen and Yan Lu and Jiaqi Liu and Murong Xu and Bjoern Menze and Xinglin Zhang},
      year={2026},
      eprint={2606.26706},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.26706}, 
}
```
