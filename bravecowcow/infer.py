import sys
from pathlib import Path

current_script_dir = Path(__file__).parent.resolve()

sys.path.insert(0, str(current_script_dir / 'nnXNet_050'))
# It's important to use our modified versions here.
sys.path.insert(0, str(current_script_dir / 'dicom2nifti_20250917'))
sys.path.insert(0, str(current_script_dir / 'acvl_utils-0.2.5'))
sys.path.insert(0, str(current_script_dir / 'batchgenerators-0.25.1'))
sys.path.insert(0, str(current_script_dir / 'dynamic_network_architectures-0.3.1'))

import time
import argparse
import os
import glob
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import pydicom
import shutil
import gc
import tempfile
import nibabel as nib
import dicom2nifti
import requests
import zipfile
import torch.nn.functional as F
from skimage.transform import resize
from pathlib import Path
from typing import Tuple, Union, List, Tuple, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from nnxnet.inference.predict_from_raw_data_2D_orthogonal_planes_fast import nnXNetPredictor
from nnxnet.inference.predict_from_raw_data_two_seg_with_cls_no_seg_return_no_filter import nnXNetPredictor as nnXNetPredictorWithCls
from nnxnet.utilities.helpers import empty_cache, dummy_context
from bravecowcow.post_process_2_seg_tasks_to_26fgCls import merge_2_seg_tasks_to_26fgCls

DEBUG_RESTORE_SEG_TO_ORI_SPACE = False

# Constants
MODEL_PATHS = {
    'vessel_ROI_seg': os.path.join(str(current_script_dir), "model_weights", "Dataset180_2D_vessel_box_seg_stable", "nnUNetTrainer__nnUNetPlans__2d"),
    'aneurysm_cls_1': os.path.join(str(current_script_dir), "model_weights", "RSNA2025_stage2_models", "onlyMirror01_lr4e3_100epochs"),
    'aneurysm_cls_2': os.path.join(str(current_script_dir), "model_weights", "RSNA2025_stage2_models", "onlyMirror01_250epochs"),
    'plane_2d_cls': os.path.join(str(current_script_dir), "model_weights", "ResNet34_Plane_2D_cls", "checkpoint_best_loss.pth")
}

ID_COL = 'SeriesInstanceUID'
LABEL_COLS = [
    'Left Infraclinoid Internal Carotid Artery',
    'Right Infraclinoid Internal Carotid Artery',
    'Left Supraclinoid Internal Carotid Artery',
    'Right Supraclinoid Internal Carotid Artery',
    'Left Middle Cerebral Artery',
    'Right Middle Cerebral Artery',
    'Anterior Communicating Artery',
    'Left Anterior Cerebral Artery',
    'Right Anterior Cerebral Artery',
    'Left Posterior Communicating Artery',
    'Right Posterior Communicating Artery',
    'Basilar Tip',
    'Other Posterior Circulation',
    'Aneurysm Present',
]

# Define global variables at the module level
GLOBAL_VESSEL_ROI_PREDICTOR = None
GLOBAL_ANEURYSM_PREDICTOR_ALL_FOLDS = None
CLS_2D_PREDICTOR = None

# USE_NUM_GPUS = 2
# NUM_INFER_WORKERS = 2

# 20251103, HOUJING
# Use CPU or 1 GPU, in the main thread, for typical Slicer or local inference.
# If GPU is not available, `get_device()` will automatically return CPU.
USE_NUM_GPUS = 1
NUM_INFER_WORKERS = 1

# HOUJING: We found that in the Kaggle environment, it did not improve inference speed.
COMPILE_NETWORK = False

# executor = ThreadPoolExecutor(max_workers=NUM_INFER_WORKERS)
executor = None

def get_device(gpu_id: int = 0) -> torch.device:
    """
    Get the computation device, with validation for GPU availability.
    """
    if torch.cuda.is_available() and gpu_id < torch.cuda.device_count():
        return torch.device(f"cuda:{gpu_id}")
    return torch.device("cpu")

# DEVICE = get_device(gpu_id=0)

def limit_gpu_memory(target_gb: float, device_index: int = 0):
    """
    Limit PyTorch GPU memory usage to approximately `target_gb` gigabytes.
    
    Parameters
    ----------
    target_gb : float
        Desired GPU memory limit in GB (approximate).
    device_index : int, optional
        GPU device index (default = 0).
    """
    device = torch.device(f'cuda:{device_index}')
    total_mem = torch.cuda.get_device_properties(device).total_memory
    fraction = (target_gb * 1024**3) / total_mem
    fraction = min(max(fraction, 0.0), 1.0)  # clamp between 0 and 1

    torch.cuda.set_per_process_memory_fraction(fraction, device)
    print(f"[GPU {device_index}] Limiting memory to ~{target_gb:.2f} GB "
          f"({fraction * 100:.1f}% of {total_mem / 1024**3:.2f} GB total).")

def check_or_download_model_weights():
    """
    Check if all required model weights exist. If not, download and extract them.
    """
    MODEL_WEIGHTS_URL = "https://github.com/huanghoujing/bravecowcow_inference_docker/releases/download/v1.0.0/model_weights.zip"  #TODO: this URL should be accessible publicly
    weights_dir = Path(os.path.join(str(current_script_dir), "model_weights"))
    
    # Check if all required model paths exist
    all_exist = all(os.path.exists(path) for path in MODEL_PATHS.values())
    
    if all_exist:
        print(f"[*] All model weights found in {weights_dir}")
        return
    
    print(f"[*] Some model weights are missing. Downloading from {MODEL_WEIGHTS_URL} ...")
    
    weights_dir.mkdir(parents=True, exist_ok=True)
    temp_zip = weights_dir / "tmp_model_weights_download.zip"
    
    try:
        # Download the zip file
        with open(temp_zip, 'wb') as f:
            response = requests.get(MODEL_WEIGHTS_URL, stream=True, allow_redirects=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            progress_bar = tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading model weights")
            for chunk in response.iter_content(chunk_size=8192 * 16):
                if chunk:
                    f.write(chunk)
                    progress_bar.update(len(chunk))
            progress_bar.close()
        
        print("[*] Download finished. Extracting...")
        
        # Extract the zip file
        with zipfile.ZipFile(temp_zip, 'r') as zip_f:
            for member in zip_f.namelist():
                # Skip macOS metadata files
                if not member.startswith('__MACOSX') and not os.path.basename(member).startswith('._'):
                    zip_f.extract(member, weights_dir)
        
        print(f"[*] Model weights extracted to {weights_dir}")
        
        # Verify all paths now exist
        missing_paths = [path for path in MODEL_PATHS.values() if not os.path.exists(path)]
        if missing_paths:
            print(f"[Warning] The following model paths are still missing after extraction:")
            for path in missing_paths:
                print(f"    - {path}")
            raise FileNotFoundError("Some model weights are missing after extraction")
        
        print("[*] All model weights successfully downloaded and verified!")
        
    except requests.exceptions.RequestException as e:
        print(f"[Error] Failed to download model weights: {e}")
        raise
    except zipfile.BadZipFile:
        print("[Error] Downloaded file is not a valid zip file")
        raise
    finally:
        # Clean up temp file
        if os.path.exists(temp_zip):
            os.remove(temp_zip)

# ==================================================
# Plane Classification Model Definition
# ==================================================

class BasicBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetEncoder(nn.Module):
    def __init__(self, block, num_blocks, in_channels=1):
        super(ResNetEncoder, self).__init__()
        self.in_planes = 64
        self.block = block
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2) 
        self.embed_dim = 512 * block.expansion
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        return out


class CrossAttentionPooling(nn.Module):
    def __init__(self, embed_dim, query_num, num_classes, num_heads=4, dropout=0.0):
        super(CrossAttentionPooling, self).__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.query_num = query_num
        self.class_query = nn.Parameter(torch.randn(query_num, embed_dim))
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=False
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(query_num * embed_dim, num_classes) 
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.class_query)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.constant_(self.classifier.bias, 0)
        
        for name, param in self.cross_attention.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
    
    def forward(self, x):
        batch_size = x.shape[0]
        x = x.flatten(2)
        x = x.permute(2, 0, 1)
        query = self.class_query.unsqueeze(1).repeat(1, batch_size, 1)
        
        attended, _ = self.cross_attention(query=query, key=x, value=x)
        
        attended = self.norm(attended)
        attended = self.dropout(attended)
        attended_permuted = attended.permute(1, 0, 2)
        attended_flatten = attended_permuted.flatten(1)
        logits = self.classifier(attended_flatten) 
        return logits


class ClassificationHead(nn.Module):
    def __init__(self, embed_dim, query_num, num_classes, dropout=0.0, use_cross_attention=True, num_heads=4):
        super(ClassificationHead, self).__init__()
        if use_cross_attention:
            self.pooling = CrossAttentionPooling(
                embed_dim=embed_dim, 
                query_num=query_num, 
                num_classes=num_classes, 
                num_heads=num_heads, 
                dropout=dropout
            )
        else:
            self.pooling = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), 
                nn.Flatten(1), 
                nn.Dropout(dropout), 
                nn.Linear(embed_dim, num_classes)
            )
    
    def forward(self, x):
        return self.pooling(x)


class PlaneResNet34(nn.Module):
    """Single-task model: Plane classification only (3 classes: AX/SAG/COR)"""
    
    def __init__(self, dropout: float = 0.1):
        super(PlaneResNet34, self).__init__()
        
        self.encoder = ResNetEncoder(BasicBlock, [3, 4, 6, 3], in_channels=1)
        self.embed_dim = self.encoder.embed_dim
        
        self.head_plane = ClassificationHead(
            embed_dim=self.embed_dim, 
            query_num=3, 
            num_classes=3, 
            dropout=dropout, 
            use_cross_attention=True
        )

    def forward(self, x):
        features = self.encoder(x)
        logits = self.head_plane(features)
        return logits


class PlaneClassifier:
    """Axial Slice Plane Prediction"""
    
    # Plane Category Mapping
    PLANE_MAP = {0: 'AX', 1: 'SAG', 2: 'COR'}
    
    def __init__(self, checkpoint_path: str, device: str = 'cuda:0', target_size=(256, 256)):
        """
        Initialize the inferencer.
        
        Args:
            checkpoint_path: Path to the model weights.
            device: Inference device (e.g., 'cuda', 'cpu').
            target_size: Target image dimensions.
        """
        self.device = device
        self.target_size = target_size
        self.model = self._load_model(checkpoint_path)
    
    def _load_model(self, checkpoint_path: str) -> PlaneResNet34:
        """Load model - Modified: Using PlaneResNet34"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Model file does not exist: {checkpoint_path}")
        
        model = PlaneResNet34(dropout=0.0)
        
        # Load model weights
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        
        model.to(self.device)
        model.eval()
        
        return model
    
    def preprocess_slice(self, slice_2d: np.ndarray) -> torch.Tensor:
        """Preprocesses a 2D slice."""
        # 1. Type conversion and clipping
        slice_data = slice_2d
        
        # 2. Z-score normalization
        mean = slice_data.mean()
        std = slice_data.std()
        std = np.clip(std, 1e-8, None)
        slice_data = (slice_data - mean) / std
        
        # 3. Resize
        resized_slice = resize(slice_data, self.target_size, anti_aliasing=True).astype(np.float32)
        
        # 4. Convert to Tensor
        tensor = torch.from_numpy(resized_slice).unsqueeze(0).unsqueeze(0)
        
        return tensor
    
    def predict(self, tensor: torch.Tensor) -> Tuple[str, int, float, torch.Tensor]:
        """
        Performs Plane prediction - Updated: adapted for single-task model output format
        
        Args:
            tensor: Input tensor of shape [1, 1, H, W]
            
        Returns:
            plane_pred_label: Predicted class name ('AX', 'SAG', 'COR')
            plane_pred: Predicted class index (0, 1, 2)
            plane_prob: Maximum probability value
            plane_prob_list: Probability distribution over all classes [1, 3]
        """
        tensor = tensor.to(self.device)
        
        with torch.no_grad():
            logits = self.model(tensor)
        
        # Plane prediction
        plane_pred = logits.argmax(dim=1).item()
        plane_prob_list = F.softmax(logits, dim=1)
        plane_prob = plane_prob_list.max().item()
        plane_pred_label = self.PLANE_MAP[plane_pred]
        
        return plane_pred_label, plane_pred, plane_prob, plane_prob_list
    
    def inference_from_slice(
        self, 
        slice_2d: np.ndarray,
    ) -> Tuple[str, int, float, torch.Tensor]:
        """
        Performs inference from a 2D slice.
        
        Returns:
            plane_pred_label: Predicted class name
            plane_pred: Predicted class index
            plane_prob: Maximum probability
            plane_prob_list: Probability distribution
        """
        # 1. Preprocessing
        tensor = self.preprocess_slice(slice_2d)
        
        # 2. Inference
        plane_pred_label, plane_pred, plane_prob, plane_prob_list = self.predict(tensor)
        
        # 3. Print results
        self._print_result(plane_pred_label, plane_pred, plane_prob, plane_prob_list)
        
        return plane_pred_label, plane_pred, plane_prob, plane_prob_list
    
    def _print_result(self, plane_pred_label: str, plane_pred: int, plane_prob: float, plane_prob_list: torch.Tensor):
        """Prints the prediction results."""
        print("=" * 60)
        print("Plane Prediction Results:")
        print(f"  Predicted Class: {plane_pred_label}")
        print(f"  Class Index: {plane_pred}")
        print(f"  Confidence: {plane_prob:.4f} ({plane_prob*100:.2f}%)")
        print(f"  Probability Distribution: {plane_prob_list}")
        print("=" * 60)

def correct_orientation(pixel_array, spacing, plane_id):
    """
    Corrects image orientation to standard axial view.
    """
    if plane_id == 1:
        # Sagittal → Axial
        fixed_array = np.transpose(pixel_array, (1, 2, 0))
        fixed_array = fixed_array[::-1, :, :]
        fixed_spacing = [spacing[1], spacing[2], spacing[0]]
        print(f"  Corrected: {pixel_array.shape} → {fixed_array.shape}")
        print(f"  Corrected: {spacing} → {fixed_spacing}")
        return fixed_array, fixed_spacing

    elif plane_id == 2:
        # Coronal → Axial
        fixed_array = np.transpose(pixel_array, (1, 0, 2))
        fixed_array = fixed_array[::-1, :, :]
        fixed_spacing = [spacing[1], spacing[0], spacing[2]]
        print(f"  Corrected: {pixel_array.shape} → {fixed_array.shape}")
        print(f"  Corrected: {spacing} → {fixed_spacing}")
        return fixed_array, fixed_spacing
    else:
        # Already axial or no correction needed
        return pixel_array, spacing

#=====================================================

def reorient_nii(orig_nii, targ_aff="LPS"):
    """
    Reorient to the standard LPS+ DICOM coord.
    """
    if "".join(nib.aff2axcodes(orig_nii.affine)) == targ_aff:
        return orig_nii
    orig_ornt = nib.io_orientation(orig_nii.affine)
    targ_ornt = nib.orientations.axcodes2ornt(targ_aff)
    transform = nib.orientations.ornt_transform(orig_ornt, targ_ornt)
    img_orient = orig_nii.as_reoriented(transform)
    return img_orient

def get_orient_code_from_nib_nii(nii: nib.Nifti1Image) -> str:
    """Get the orientation code of a nii image."""
    return "".join(nib.aff2axcodes(nii.affine))

def get_orient_code_from_affine(affine: np.ndarray) -> str:
    """Get the orientation code of a nii image."""
    return "".join(nib.aff2axcodes(affine))

def may_compile_network(network):
    if COMPILE_NETWORK:
        return torch.compile(network)
    return network

def init_predictors(device):
    global GLOBAL_VESSEL_ROI_PREDICTOR, GLOBAL_ANEURYSM_PREDICTOR_ALL_FOLDS, CLS_2D_PREDICTOR
    
    # If already initialized, return the global instance directly
    if GLOBAL_VESSEL_ROI_PREDICTOR is not None and GLOBAL_ANEURYSM_PREDICTOR_ALL_FOLDS is not None and CLS_2D_PREDICTOR is not None:
        return GLOBAL_VESSEL_ROI_PREDICTOR, GLOBAL_ANEURYSM_PREDICTOR_ALL_FOLDS, CLS_2D_PREDICTOR
    
    # Stage 1: Vessel ROI Segmentation (Using the new multiplanar predictor)
    GLOBAL_VESSEL_ROI_PREDICTOR = nnXNetPredictor(
        tile_step_size=0.5,
        use_mirroring=False,
        use_gaussian=True,
        perform_everything_on_device=True,
        device=device,
        allow_tqdm=False
    )
    GLOBAL_VESSEL_ROI_PREDICTOR.initialize_from_trained_model_folder(
        model_training_output_dir=MODEL_PATHS['vessel_ROI_seg'],
        use_folds=(0,),
        checkpoint_name='checkpoint_final.pth',
    )
    GLOBAL_VESSEL_ROI_PREDICTOR.initialize_network_and_gaussian()
    GLOBAL_VESSEL_ROI_PREDICTOR.list_of_parameters = []  # clear memory
    GLOBAL_VESSEL_ROI_PREDICTOR.network = may_compile_network(GLOBAL_VESSEL_ROI_PREDICTOR.network)

    # Stage2: Aneurysm classification
    aneurysm_predictor_f0 = nnXNetPredictorWithCls(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=True,
        device=device,
        verbose=False
    )

    aneurysm_predictor_f1 = nnXNetPredictorWithCls(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=True,
        device=device,
        verbose=False
    )

    aneurysm_predictor_f0.initialize_from_trained_model_folder(
        model_training_output_dir=MODEL_PATHS['aneurysm_cls_1'],
        use_folds=(0, ),
        checkpoint_name="checkpoint_final.pth",
    )
    aneurysm_predictor_f0.initialize_network_and_gaussian()
    aneurysm_predictor_f0.list_of_parameters = []  # clear memory

    aneurysm_predictor_f1.initialize_from_trained_model_folder(
        model_training_output_dir=MODEL_PATHS['aneurysm_cls_2'],
        use_folds=(1, ),
        checkpoint_name="checkpoint_final.pth",
    )
    aneurysm_predictor_f1.initialize_network_and_gaussian()
    aneurysm_predictor_f1.list_of_parameters = []  # clear memory

    aneurysm_predictor_f0.network = may_compile_network(aneurysm_predictor_f0.network)
    aneurysm_predictor_f1.network = may_compile_network(aneurysm_predictor_f1.network)

    # ========== Initialize 2D Orientation Classifier Inferencer ==========
    CLS_2D_PREDICTOR = PlaneClassifier(
        checkpoint_path=MODEL_PATHS['plane_2d_cls'],
        device=device,
        target_size=(256, 256)
    )
    CLS_2D_PREDICTOR.model = may_compile_network(CLS_2D_PREDICTOR.model)

    GLOBAL_ANEURYSM_PREDICTOR_ALL_FOLDS = [aneurysm_predictor_f0, aneurysm_predictor_f1]
    return GLOBAL_VESSEL_ROI_PREDICTOR, GLOBAL_ANEURYSM_PREDICTOR_ALL_FOLDS, CLS_2D_PREDICTOR

# 20251103, HOUJING
# Moved to the main function:
# GLOBAL_VESSEL_ROI_PREDICTOR, GLOBAL_ANEURYSM_PREDICTOR, CLS_2D_PREDICTOR = init_predictors(DEVICE)

def group_dicom_files(study_folder_path: str) -> Dict[Tuple, List[str]]:
    """
    Groups DICOM files into pseudo-series based on StudyInstanceUID, 
    FrameOfReferenceUID, Modality, and ImageOrientationPatient.
    """
    dicom_groups = {}
    dicom_files = []

    for root, _, files in os.walk(study_folder_path):
        for file in files:
            if file.endswith(('.dcm', '.DCM')) or ('.' not in file and len(file) > 1):
                dicom_files.append(os.path.join(root, file))

    if not dicom_files:
        print(f"No DICOM files found in path: {study_folder_path}")
        return dicom_groups
    
    print(f"Found {len(dicom_files)} files in total, starting grouping...")

    for file_path in dicom_files:
        try:
            ds = pydicom.dcmread(file_path, stop_before_pixels=True)
            
            study_uid = getattr(ds, 'StudyInstanceUID', 'NO_STUDY_UID')
            frame_uid = getattr(ds, 'FrameOfReferenceUID', 'NO_FRAME_UID')
            modality = getattr(ds, 'Modality', 'UNKNOWN')
            
            orientation = getattr(ds, 'ImageOrientationPatient', [0, 0, 0, 0, 0, 0])
            orientation_key = tuple(np.round(orientation, 4)) 

            group_key = (study_uid, frame_uid, modality, orientation_key)

            if group_key not in dicom_groups:
                dicom_groups[group_key] = []
            dicom_groups[group_key].append(file_path)

        except (pydicom.errors.InvalidDicomError, Exception):
            continue

    print("-" * 50)
    print(f"Grouping completed. Identified {len(dicom_groups)} logical series in total.")
    return dicom_groups

def get_largest_series_files(all_series: Dict[Tuple, List[str]]) -> List[str]:
    """
    Finds the series with the most slices and returns the file list sorted by InstanceNumber.

    Args:
        all_series (dict): Grouping dictionary returned by group_dicom_files.

    Returns:
        list: List of DICOM file paths from the series with the most slices, sorted by InstanceNumber.
    """
    if not all_series:
        return []

    # 1. Find the series with the most slices
    # (Key, file list)
    max_layers_series_item = None
    max_layers = 0

    for group_key, file_list in all_series.items():
        if len(file_list) > max_layers:
            max_layers = len(file_list)
            max_layers_series_item = (group_key, file_list)

    if not max_layers_series_item:
        print("No valid series found.")
        return []

    target_group_key, target_series_files = max_layers_series_item
    
    print("-" * 50)
    print(f"*** Found series with the most slices *** (Slice count: {max_layers})")
    print(f"  Modality: {target_group_key[2]}")
    print(f"  Orientation: {target_group_key[3][:3]}...")

    # 2. Sort the target series (using InstanceNumber)
    sorted_files_with_number: List[Tuple[Any, str]] = []
    
    # Iterate through files to get InstanceNumber
    for fp in target_series_files:
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=True)
            # Sort by InstanceNumber. Use 0 if InstanceNumber doesn't exist.
            # Alternatively, consider using ImagePositionPatient[2] for sorting
            instance_number = getattr(ds, 'InstanceNumber', 0)
            sorted_files_with_number.append((instance_number, fp))
        except:
            pass

    # Sort by InstanceNumber
    sorted_files_with_number.sort(key=lambda x: x[0])
    
    final_file_paths = [fp for _, fp in sorted_files_with_number]
    
    return final_file_paths

def get_spacing_by_shape(shape):
    """
    Efficiently maps spacing based on the size of each axis.
    Rules:
    - Axis > 300: 0.5mm
    - 120 < Axis <= 300: 0.55mm  
    - 100 < Axis <= 120: 0.75mm
    - 80 < Axis <= 100: 1.0mm
    - 60 < Axis <= 80: 1.5mm
    - 45 < Axis <= 60: 3.0mm
    - Axis <= 45: 5.0mm
    """
    spacing = []
    for dim in shape:
        if dim > 300:
            spacing.append(0.5)
        elif dim > 120:
            spacing.append(0.55)
        elif dim > 100:
            spacing.append(0.75)
        elif dim > 80:
            spacing.append(1.0)
        elif dim > 60:
            spacing.append(1.5)
        elif dim > 45:
            spacing.append(3.0)
        else:
            spacing.append(5.0)
    return spacing

def flip_z(tensor: torch.Tensor) -> torch.Tensor:
    """Flip along Z-axis (superior-inferior): corresponds to dim=2"""
    assert len(tensor.shape) == 5, "tensor should be a 5D tensor with shape [B, C, D, H, W], but got {tensor.shape}"
    # Shape [B, C, D, H, W], D corresponds to dim=2
    return torch.flip(tensor, dims=[2])

def flip_y(tensor: torch.Tensor) -> torch.Tensor:
    """Flip along Y-axis (anterior-posterior): corresponds to dim=3"""
    assert len(tensor.shape) == 5, "tensor should be a 5D tensor with shape [B, C, D, H, W], but got {tensor.shape}"
    # Shape [B, C, D, H, W], H corresponds to dim=3
    return torch.flip(tensor, dims=[3])

def flip_x(tensor: torch.Tensor) -> torch.Tensor:
    """Flip along X-axis (left-right): corresponds to dim=4"""
    assert len(tensor.shape) == 5, "tensor should be a 5D tensor with shape [B, C, D, H, W], but got {tensor.shape}"
    # Shape [B, C, D, H, W], W corresponds to dim=4
    return torch.flip(tensor, dims=[4])

def flip_swap_x(tensor: torch.Tensor, left_right_pairs: Dict[int, int]) -> torch.Tensor:
    """Flip along X-axis and swap logits channels according to left-right label pairs.
    NOTE: flip then swap is the same as swap then flip.
    """
    assert len(tensor.shape) == 5, "tensor should be a 5D tensor with shape [B, C, D, H, W], but got {tensor.shape}"
    return flip_x(swap_left_right_logits(tensor, left_right_pairs))

def swap_left_right_labels(label_array: Union[torch.Tensor, np.ndarray], left_right_pairs: Dict[int, int]) -> Union[torch.Tensor, np.ndarray]:
    """label_array: could be any shape."""
    if isinstance(label_array, torch.Tensor):
        swapped_array = label_array.detach().clone()
    else:
        swapped_array = label_array.copy()
    
    for old_value, new_value in left_right_pairs.items():
        mask = label_array == old_value
        swapped_array[mask] = new_value
    
    return swapped_array

def swap_left_right_logits(logits: Union[torch.Tensor, np.ndarray], left_right_pairs: Dict[int, int]) -> Union[torch.Tensor, np.ndarray]:
    """It is as simple as swapping channels.
    logits: shape [B, C, D, H, W], where C is the number of classes (network output channels)
    left_right_pairs: a dictionary mapping the original label value to the swapped label value
    """
    assert len(logits.shape) == 5, "logits should be a 5D tensor or numpy array with shape [B, C, D, H, W], but got {logits.shape}"
    if isinstance(logits, torch.Tensor):
        swapped_logits = logits.detach().clone()
    else:
        swapped_logits = logits.copy()
    
    for old_value, new_value in left_right_pairs.items():
        swapped_logits[:, old_value, :, :, :] = logits[:, new_value, :, :, :]
    return swapped_logits

label_n2v = {
    "Other Posterior Circulation": 1,
    "BA-Tip": 2,
    "Right Posterior Communicating Artery": 3,
    "Left Posterior Communicating Artery": 4,
    "Right Infraclinoid Internal Carotid Artery": 5,
    "Left Infraclinoid Internal Carotid Artery": 6,
    "Right Supraclinoid Internal Carotid Artery": 7,
    "Left Supraclinoid Internal Carotid Artery": 8,
    "Right Middle Cerebral Artery": 9,
    "Left Middle Cerebral Artery": 10,
    "Right Anterior Cerebral Artery": 11,
    "Left Anterior Cerebral Artery": 12,
    "Anterior Communicating Artery": 13,
}

def create_left_right_pairs(labels_dict, verbose=False):
    left_right_pairs = {}
    
    label_names = list(labels_dict.keys())
    label_values = list(labels_dict.values())
    
    for i, name1 in enumerate(label_names):
        if name1.startswith('Right '):
            corresponding_left = name1.replace('Right ', 'Left ')
            if corresponding_left in labels_dict:
                right_value = labels_dict[name1]
                left_value = labels_dict[corresponding_left]
                left_right_pairs[right_value] = left_value
                left_right_pairs[left_value] = right_value
                if verbose:
                    print(f"Left-right pair: {name1}({right_value}) <-> {corresponding_left}({left_value})")
    
    return left_right_pairs

@torch.inference_mode()
def worker_infer(num_cls_task, tta_batch_size, image_resized, aneurysm_predictor_fold, fold_i, all_fold_mean_logits_by_task, only_forward_cls=True, all_fold_mean_seg_logits_by_task=None, tta_type='TTAx8'):
    """
    image_resized: can be on whatever device, because `image_resized = image_resized.to(device)` 
        will move it to correct device for inference. 
    Results are on CPU.
    all_fold_mean_logits_by_task: modified inplace in this function.
        It is thread-safe if we make sure different threads write to different slots (or sub-slots) of the list.
    all_fold_mean_seg_logits_by_task[task_i][fold_i]: modified inplace in this function.
        TTA results within each fold for each task are fused into a single mean logit, to save memory.
    tta_type: type of TTA (default: TTAx8)
    """
    assert (len(image_resized.shape) == 5) and (image_resized.shape[0] == 1), f"image_resized should be a 5D tensor with shape [1, 1, D, H, W], but got {image_resized.shape}"

    fold_time0 = time.time()
    device = aneurysm_predictor_fold.device
    print(f"[*] Stage2, fold_i = {fold_i}, Worker Using Device: {device}")

    # Task 2 (Location Classification) Left-right flip index mapping (13 classes: 0-12)
    # [L_ICL, R_ICL, L_SCL, R_SCL, L_MCA, R_MCA, AC, L_AC, R_AC, L_PC, R_PC, BT, OP]
    # 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
    # Swap: 1, 0, 3, 2, 5, 4, 6, 8, 7, 10, 9, 11, 12
    # Only for Task 2 logits (shape [N_classes=13])
    TASK2_SWAP_INDICES = [1, 0, 3, 2, 5, 4, 6, 8, 7, 10, 9, 11, 12]
    
    # Segmentation tasks left-right label swapping map
    SEG_SWAP_MAP = create_left_right_pairs(label_n2v)

    image_resized = image_resized.to(device)
    # ======================================================
    # TTA Step 1: Construct all TTA augmented image list
    # Add X-axis flip (left-right flip)
    # ======================================================
    
    if tta_type == 'TTAx8':
        # 1. Original image
        I_orig = image_resized
        # 2. Augmentation A: Y-axis flip (anterior-posterior)
        I_flip_y = flip_y(I_orig)
        # 3. Augmentation B: Z-axis flip (superior-inferior)
        I_flip_z = flip_z(I_orig)
        # 4. Augmentation C: Y-axis + Z-axis flip
        I_flip_yz = flip_y(I_flip_z)
        # 5. Augmentation D: X-axis flip (left-right)
        I_flip_x = flip_x(I_orig)
        # 6. Augmentation E: X-axis + Y-axis flip
        I_flip_xy = flip_x(I_flip_y)
        # 7. Augmentation F: X-axis + Z-axis flip
        I_flip_xz = flip_x(I_flip_z)
        # 8. Augmentation G: X-axis + Y-axis + Z-axis flip
        I_flip_xyz = flip_x(I_flip_yz)
        
        # TTA list (total 8 augmentations)
        tta_images = [
            I_orig, I_flip_y, I_flip_z, I_flip_yz,
            I_flip_x, I_flip_xy, I_flip_xz, I_flip_xyz
        ]
        
        # Mark which augmentations performed X-axis (left-right) flip
        # 0: not flipped, 1: X-axis flipped
        # Corresponds to tta_images list
        x_flip_masks = [0, 0, 0, 0, 1, 1, 1, 1]
        
        seg_logits_restore_funcs = [
            lambda x: x,
            lambda x: flip_y(x),
            lambda x: flip_z(x),
            lambda x: flip_z(flip_y(x)),
            lambda x: flip_swap_x(x, SEG_SWAP_MAP),
            lambda x: flip_swap_x(flip_y(x), SEG_SWAP_MAP),
            lambda x: flip_swap_x(flip_z(x), SEG_SWAP_MAP),
            lambda x: flip_swap_x(flip_z(flip_y(x)), SEG_SWAP_MAP),
        ]
    elif tta_type == 'TTAx4':
        # 1. Original image
        I_orig = image_resized
        # 2. Augmentation A: Y-axis flip (anterior-posterior)
        I_flip_y = flip_y(I_orig)
        # 3. Augmentation B: Z-axis flip (superior-inferior)
        I_flip_z = flip_z(I_orig)
        # 4. Augmentation C: Y-axis + Z-axis flip
        I_flip_yz = flip_y(I_flip_z)
        
        # TTA list (total 4 augmentations)
        tta_images = [
            I_orig, I_flip_y, I_flip_z, I_flip_yz,
        ]
        
        # Mark which augmentations performed X-axis (left-right) flip
        # 0: not flipped, 1: X-axis flipped
        # Corresponds to tta_images list
        x_flip_masks = [0, 0, 0, 0]
        
        seg_logits_restore_funcs = [
            lambda x: x,
            lambda x: flip_y(x),
            lambda x: flip_z(x),
            lambda x: flip_z(flip_y(x)),
        ]
    elif tta_type == 'TTAx1':
        # 1. Original image
        I_orig = image_resized
        tta_images = [
            I_orig
        ]
        x_flip_masks = [0]
        seg_logits_restore_funcs = [
            lambda x: x
        ]
    else:
        raise ValueError(f"Invalid tta_type: {tta_type}")

    # ======================================================
    # TTA Step 2: Iterative inference (supports tta_batch_size setting)
    # ======================================================
    
    num_tta_augments = len(tta_images) # 8
    # current_fold_tta_logits_by_task[task_i] is a list storing all TTA image logits for that task
    current_fold_tta_logits_by_task = [[] for _ in range(num_cls_task)]
    
    empty_cache(device)
    
    if tta_batch_size > num_tta_augments:
        old_tta_batch_size = tta_batch_size
        tta_batch_size = num_tta_augments
        print(f"[Warning] Invalid tta_batch_size ({old_tta_batch_size}) (> num_tta_augments {num_tta_augments}), so set it to {tta_batch_size}")
    elif tta_batch_size <= 0:
        old_tta_batch_size = tta_batch_size
        tta_batch_size = 1
        print(f"[Warning] Invalid tta_batch_size ({old_tta_batch_size}), so set it to {tta_batch_size}")

    n_batches = (num_tta_augments + tta_batch_size-1) // tta_batch_size
    batch_idx = 1
    for i in range(0, num_tta_augments, tta_batch_size):
        batch_time0 = time.time()
        # Construct current batch of TTA images and corresponding flip flags
        batch_tta_images = tta_images[i:i + tta_batch_size]
        batch_x_flip_masks = x_flip_masks[i:i + tta_batch_size]
        batch_seg_logits_restore_funcs = seg_logits_restore_funcs[i:i + tta_batch_size]
        
        # Stack into TTA Batch (shape: [tta_batch_size, 1, 224, 224, 224])
        image_tta_batch = torch.cat(batch_tta_images, dim=0)

        with torch.autocast(device.type, enabled=True) if device.type == 'cuda' else dummy_context():
            # predicted_logits_list shape: [task1_logits, task2_logits],

            if only_forward_cls:
                predicted_logits_list = aneurysm_predictor_fold.network(image_tta_batch, only_forward_cls=only_forward_cls)
            else:
                seg_logits_1, seg_logits_2, predicted_logits_list, cls_modality_pred = aneurysm_predictor_fold.network(image_tta_batch, only_forward_cls=only_forward_cls)
            
            # Collect logits for each task
            # Task 1 (first task, index 0): No left-right swap (assuming Aneurysm Present)
            current_fold_tta_logits_by_task[0].append(predicted_logits_list[0])
            
            # Task 2 (second task, index 1): Handle left-right swap
            current_task2_logits = predicted_logits_list[1]
            
            processed_logits_list = []
            for j, is_x_flipped in enumerate(batch_x_flip_masks):
                # If current TTA image performed X-axis flip (left-right flip)
                if is_x_flipped == 1:
                    # Swap left-right positions for Task 2 results
                    flipped_logits = current_task2_logits[j][TASK2_SWAP_INDICES]
                    processed_logits_list.append(flipped_logits)
                else:
                    # Otherwise keep original logits
                    processed_logits_list.append(current_task2_logits[j])            
            # Collect processed Task 2 logits
            current_fold_tta_logits_by_task[1].append(torch.stack(processed_logits_list))

            if not only_forward_cls:
                for j, (is_x_flipped, seg_logits_restore_func) in enumerate(zip(batch_x_flip_masks, batch_seg_logits_restore_funcs)):
                    this_sample_seg_logits_1 = seg_logits_restore_func(seg_logits_1[j:j+1])[0]  # shape: [C, D, H, W]
                    this_sample_seg_logits_2 = seg_logits_restore_func(seg_logits_2[j:j+1])[0]  # shape: [C, D, H, W]
                    
                    all_fold_mean_seg_logits_by_task[0][fold_i] += (this_sample_seg_logits_1 / num_tta_augments).cpu()
                    all_fold_mean_seg_logits_by_task[1][fold_i] += (this_sample_seg_logits_2 / num_tta_augments).cpu()
                del seg_logits_1, seg_logits_2, this_sample_seg_logits_1, this_sample_seg_logits_2
        
        del image_tta_batch
        empty_cache(device)

        # NOTE: `i` is the index of the first sample in the current batch, not the batch index
        print(f"    Batch {batch_idx}/{n_batches} time: {time.time() - batch_time0:.2f}s")
        batch_idx += 1


    # --------------------------------------------------
    # TTA Step 3: Current Fold result integration (Logits averaging)
    # --------------------------------------------------
    for task_i in range(num_cls_task):
        # Merge all batch logits for current fold into a large [num_tta_augments, num_classes] Tensor
        logits_tta = torch.cat(current_fold_tta_logits_by_task[task_i], dim=0)
        
        # Logits averaging (along dimension 0, i.e., batch dimension)
        mean_logit_fold = logits_tta.mean(dim=0, keepdim=False).cpu() # shape: [num_classes]
        
        # Collect current fold's TTA average logits
        all_fold_mean_logits_by_task[task_i][fold_i] = mean_logit_fold
    
    print(f"    fold_i = {fold_i}, time: {time.time() - fold_time0:.2f}s")

def predict_aneurysm_on_np_array(input_img_np, original_spacing, device, stage1_max_batch_size=16, tta_batch_size=2, only_forward_cls=True, tta_type='TTAx8'):
    """
    Aneurysm prediction function (with left-right flip TTA and left-right label swapping)
    
    Args:
        input_img_np: Input image numpy array
        original_spacing: Original image spacing (x, y, z)
        device: Computing device (cpu/cuda)
        only_forward_cls: If True, only return classification probability; If False, also return logits for both tasks
    
    Returns:
        prob_res: Classification probability array [cls task2 probabilities, cls task1 probabilities]
        seg_pred_label_1: Predicted label for segmentation task 1, numpy array
        seg_pred_label_2: Predicted label for segmentation task 2, numpy array
    """
    assert (len(input_img_np.shape) == 4) and (input_img_np.shape[0] == 1), f"Input image numpy array should be a 4D tensor with shape [1, D, H, W], but got {input_img_np.shape}"
    input_img_shape = input_img_np.shape[1:]

    time0 = time.time()
    print(f"[*] Stage1, Predicting vessel ROI...")
    # Stage 1: Vessel ROI prediction
    stage_1_target_spacing = np.array([1, 0.55, 0.5])
    with torch.no_grad():
        z_min_final, z_max_final, y_min_final, y_max_final, x_min_final, x_max_final = GLOBAL_VESSEL_ROI_PREDICTOR.predict_from_multi_axial_slices(
            input_img_np, original_spacing, stage_1_target_spacing, max_batch_size=stage1_max_batch_size
        )
    print(f"    Input image shape:   {input_img_shape}")
    print(f"    Vessel ROI shape:    {(z_max_final-z_min_final, y_max_final-y_min_final, x_max_final-x_min_final)}")
    print(f"    Vessel ROI start:end {z_min_final}:{z_max_final}, {y_min_final}:{y_max_final}, {x_min_final}:{x_max_final}")
    print(f"    Vessel ROI prediction done, time: {time.time() - time0:.2f}s")

    # Crop image to ROI region
    time0 = time.time()
    print(f"[*] Cropping image to ROI region...")
    img_cropped_np = input_img_np[0][z_min_final:z_max_final, y_min_final:y_max_final, x_min_final:x_max_final][None]  # shape: [1, D, H, W]
    ori_shape = input_img_np.shape[1:]
    assert len(ori_shape) == 3, f"Invalid original shape: {ori_shape}"

    del input_img_np 

    img_cropped_np = np.ascontiguousarray(img_cropped_np)  # shape: [1, D, H, W]

    # Stage 2: Aneurysm classification
    img_cropped_tensor = torch.from_numpy(img_cropped_np).float().to(device)  # shape: [1, D, H, W]
    if device.type == 'cuda':
        img_cropped_tensor = img_cropped_tensor.half()
        print(f"    img_cropped_tensor is on GPU, so set to HALF precision to save memory")
    else:
        print(f"    img_cropped_tensor is on CPU, so we have to keep FLOAT32 precision")

    # Image normalization
    image_normed = (img_cropped_tensor - img_cropped_tensor.mean()) / img_cropped_tensor.std().clip(1e-8)  # shape: [1, D, H, W]

    del img_cropped_tensor

    dst_shape = [224, 224, 224]
    
    # Image resampling
    ori_roi_shape = list(image_normed.shape[1:])
    image_resized = torch.nn.functional.interpolate(
        image_normed[None], size=dst_shape, mode='trilinear', align_corners=True
    )  # shape: [1, 1, D, H, W]

    del image_normed

    # Initialize a list to store logits for each TTA image
    # all_fold_mean_logits_by_task[task_i] is a list storing all TTA image logits for that task
    num_cls_task = 2
    n_folds = 2
    all_fold_mean_logits_by_task = [[None for _ in range(n_folds)] for _ in range(num_cls_task)]

    if not only_forward_cls:
        num_seg_task = 2
        all_fold_mean_seg_logits_by_task = [[0 for _ in range(n_folds)] for _ in range(num_seg_task)]
    else:
        all_fold_mean_seg_logits_by_task = None

    # ======================================================
    # Inference for each fold model in parallel or sequentially
    # ======================================================
    if executor is None:
        for fold_i, aneurysm_predictor_fold in enumerate(GLOBAL_ANEURYSM_PREDICTOR_ALL_FOLDS):
            worker_infer(num_cls_task, tta_batch_size, image_resized, aneurysm_predictor_fold, fold_i, all_fold_mean_logits_by_task, only_forward_cls=only_forward_cls, all_fold_mean_seg_logits_by_task=all_fold_mean_seg_logits_by_task, tta_type=tta_type)
    else:
        futures = []
        for fold_i, aneurysm_predictor_fold in enumerate(GLOBAL_ANEURYSM_PREDICTOR_ALL_FOLDS):
            # This runs asynchronously
            futures.append(executor.submit(worker_infer, num_cls_task, tta_batch_size, image_resized, aneurysm_predictor_fold, fold_i, all_fold_mean_logits_by_task, only_forward_cls, all_fold_mean_seg_logits_by_task, tta_type))
        # Iterating over as_completed(futures) ensures all tasks finish before moving on
        for future in as_completed(futures):
            pass
        
    # ======================================================
    # Final classification result integration (averaging TTA mean logits across all folds)
    # ======================================================
    
    aggregated_probs_list = []
    
    for task_i in range(num_cls_task):
        logits_tta = torch.stack(all_fold_mean_logits_by_task[task_i], dim=0)
        
        mean_logit = logits_tta.mean(dim=0, keepdim=False)
        
        # Convert to final probabilities using Sigmoid
        final_prob = torch.sigmoid(mean_logit)
        
        aggregated_probs_list.append(final_prob.to('cpu').numpy().flatten())

    # Merge probabilities: Task2 first, Task1 last (consistent with original code)
    task1_probs = aggregated_probs_list[0] # Task 1 (existence)
    task2_probs = aggregated_probs_list[1] # Task 2 (location)

    prob_res = np.concatenate([task2_probs, task1_probs], axis=0)

    if only_forward_cls:
        return prob_res, None, None

    # ======================================================
    # Segmentation: Multi-Fold Ensemble & Resample & Pad to original shape
    # ======================================================

    time0 = time.time()
    print(f"[*] Segmentation: Multi-Fold Ensemble & Resample & Pad to original shape...")
    folds_seg_pred_label_np = []
    for task_i in range(num_seg_task):
        # Multi-Fold Ensemble
        seg_logits = sum(all_fold_mean_seg_logits_by_task[task_i]) / len(all_fold_mean_seg_logits_by_task[task_i])
        assert len(seg_logits.shape) == 4, f"seg_logits should be a 4D tensor with shape [C, D, H, W], but got {seg_logits.shape}"

        # Save network output seg without resampling or padding, with dummy affine matrix
        if DEBUG_RESTORE_SEG_TO_ORI_SPACE:
            seg_pred_label = seg_logits.argmax(dim=0).cpu().numpy().astype(np.uint8)
            out_nii_path = os.path.join('output', 'debug', f"seg_pred_label_{task_i+1}_debug.nii.gz")
            os.makedirs(os.path.dirname(out_nii_path), exist_ok=True)
            nib.save(nib.Nifti1Image(seg_pred_label, np.eye(4)), out_nii_path)
            print(f"Saved DEBUG segmentation prediction to {out_nii_path}")
        
        # Resample
        # Per-channel resampling to avoid OOM
        output = []
        for c in range(seg_logits.shape[0]):
            this_channel_logits = torch.nn.functional.interpolate(
                seg_logits[c:c+1].unsqueeze(0), size=ori_roi_shape, mode='trilinear', align_corners=True
            )[0]  # shape: [1, D, H, W]
            output.append(this_channel_logits)
        seg_logits = torch.cat(output, dim=0)  # shape: [C, D, H, W]
        del output, this_channel_logits
        
        # Logits to Label
        seg_pred_label = seg_logits.argmax(dim=0).cpu().numpy().astype(np.uint8)  # shape: [D, H, W]
        
        # Pad to original shape
        seg_pred_label_ori_shape = np.zeros(ori_shape, dtype=np.uint8)  # shape: [D, H, W]
        seg_pred_label_ori_shape[z_min_final:z_max_final, y_min_final:y_max_final, x_min_final:x_max_final] = seg_pred_label

        folds_seg_pred_label_np.append(seg_pred_label_ori_shape)
    
    print(f"    Done, time: {time.time() - time0:.2f}s")
    assert input_img_shape == folds_seg_pred_label_np[0].shape, f"Input image shape {input_img_shape} does not match the task1 segmentation shape {folds_seg_pred_label_np[0].shape}"
    assert input_img_shape == folds_seg_pred_label_np[1].shape, f"Input image shape {input_img_shape} does not match the task2 segmentation shape {folds_seg_pred_label_np[1].shape}"
    return prob_res, folds_seg_pred_label_np[0], folds_seg_pred_label_np[1]

def process_single_timepoint_on_nib_nii(orig_nii, device, time_index=None, stage1_max_batch_size=16, tta_batch_size=2, only_forward_cls=True, tta_type='TTAx8'):
    """
    Process nibabel nii image for a single timepoint.
    Args:
        orig_nii: Input nibabel nii image
    Returns:
        prob_res: Classification probability array [cls task2 probabilities, cls task1 probabilities]
        seg_pred_label_1: Predicted label for segmentation task 1, nibabel nii image
        seg_pred_label_2: Predicted label for segmentation task 2, nibabel nii image
    """
    # Extract data for the specified timepoint
    # if time_index is not None and orig_nii.ndim == 4 and orig_nii.shape[3] > 1:
    if time_index is not None and orig_nii.ndim == 4:  # HOUJING: 20251103
        orig_data = orig_nii.get_fdata()[:, :, :, time_index]
        orig_nii = nib.Nifti1Image(orig_data, orig_nii.affine, orig_nii.header)
    
    input_img_shape = orig_nii.shape
    
    # Reorient to standard space
    img_orient = reorient_nii(orig_nii, targ_aff="LPS")
    input_img_np = img_orient.get_fdata()
    
    input_img_np = input_img_np.transpose(2, 1, 0)[None]
    original_spacing = img_orient.header.get_zooms()[:3]

    prob_res, seg_pred_label_1, seg_pred_label_2 = predict_aneurysm_on_np_array(input_img_np, original_spacing, device, stage1_max_batch_size=stage1_max_batch_size, tta_batch_size=tta_batch_size, only_forward_cls=only_forward_cls, tta_type=tta_type)

    if only_forward_cls:
        return prob_res, None, None

    seg_pred_label_1 = seg_pred_label_1.transpose(2, 1, 0)
    seg_pred_label_1 = nib.Nifti1Image(seg_pred_label_1, img_orient.affine)
    seg_pred_label_1 = reorient_nii(seg_pred_label_1, get_orient_code_from_nib_nii(orig_nii))

    seg_pred_label_2 = seg_pred_label_2.transpose(2, 1, 0)
    seg_pred_label_2 = nib.Nifti1Image(seg_pred_label_2, img_orient.affine)
    seg_pred_label_2 = reorient_nii(seg_pred_label_2, get_orient_code_from_nib_nii(orig_nii))

    assert input_img_shape == seg_pred_label_1.shape, f"Input image shape {input_img_shape} does not match the task1 segmentation shape {seg_pred_label_1.shape}"
    assert input_img_shape == seg_pred_label_2.shape, f"Input image shape {input_img_shape} does not match the task2 segmentation shape {seg_pred_label_2.shape}"

    return prob_res, seg_pred_label_1, seg_pred_label_2

def nib_nii_list_of_3d_to_4d(imgs: list[nib.Nifti1Image]) -> nib.Nifti1Image:
    """
    Merge a list of 3D nibabel nii images into a 4D nibabel nii image.
    Args:
        imgs: List of 3D nibabel nii images
    Returns:
        merged_img: 4D nibabel nii image
    """
    data_3d_list = [img.get_fdata() for img in imgs]

    # Stack along time axis
    data_4d = np.stack(data_3d_list, axis=-1)

    # Use affine and header from the first image
    affine = imgs[0].affine
    header = imgs[0].header

    # Save the merged 4D image
    merged_img = nib.Nifti1Image(data_4d, affine, header)
    return merged_img

def predict_dicom_series_or_nifti(output_dir: str, device: torch.device, series_path: str = None, nifti_path: str = None, stage1_max_batch_size=16, tta_batch_size=2, only_forward_cls=True, tta_type='TTAx8', to_merge_2_seg_tasks=False):
    """
    Make a prediction for a given DICOM series path or a NIFTI path.
    Args:
        series_path: Directory of a DICOM series
        nifti_path: Path to a nii image
        output_dir: Directory to save the classification probs (in csv) and optional segmentation predictions (in nii.gz)
    Returns:
        pred_df: Polars dataframe with the prediction results
        seg_pred_label_1: None if `only_forward_cls == True`; else predicted label for segmentation task 1, nibabel image
        seg_pred_label_2: None if `only_forward_cls == True`; else predicted label for segmentation task 2, nibabel image
        seg_pred_label_26cls: None if `only_forward_cls == True`; else predicted label for 26 classes, nibabel image
    """
    # Initialize variables
    seg_pred_label_1 = None
    seg_pred_label_2 = None
    seg_pred_label_26cls = None

    assert series_path is not None or nifti_path is not None, "Either series_path or nifti_path must be provided"
    assert series_path is None or nifti_path is None, "Only one of series_path or nifti_path can be provided"
    assert output_dir is not None, "output_dir must be provided"

    if series_path is not None:
        print(f"[*] Processing DICOM series: {series_path}")

        orig_nii = None
        series_id = os.path.basename(series_path)
        
        # Step 1: Quickly retrieve file list
        dicom_files = []
        for root, _, files in os.walk(series_path):
            for file in files:
                # Simplified file type checking
                if file.endswith(('.dcm', '.DCM')) or ('.' not in file and len(file) > 1):
                    dicom_files.append(os.path.join(root, file))
        
        if len(dicom_files) == 0:
            raise ValueError(f"No DICOM files found in {series_path}")

        elif len(dicom_files) == 1:
            print(f"[*] Processing single DICOM file: {dicom_files[0]}")
            print(f"[Warning] The spacing would be empirically guessed from the pixel array shape")

            ds = pydicom.dcmread(dicom_files[0], force=True)
            
            # Get pixel array
            pixel_array = ds.pixel_array
            # Pixel array shape: (150, 528, 528)
            # Computed spacing: [0.55, 0.5, 0.5]
            
            input_img_np = pixel_array[None]
            spacing = get_spacing_by_shape(pixel_array.shape)
            original_spacing = spacing[::-1]

            print(f"    Computed spacing: {spacing}")

            ''' 
            Add exception handling
            '''
            # Filter thick-slice T2 data
            if spacing[0] >= 3:
                print('Detected thick-slice T2 data, performing orientation analysis...')
                
                # ========== Inference from 2D numpy array ==========
                print("\nInference from 2D numpy array")     
                img_3d = pixel_array  # Directly use the loaded pixel_array
                D, _ , _ = pixel_array.shape
                slice_idx = D // 2
                slice_2d = img_3d[slice_idx, :, :]
                
                plane_label, plane_id, plane_conf, plane_probs = CLS_2D_PREDICTOR.inference_from_slice(
                    slice_2d=slice_2d)
                
                # Exception handling correction
                if len(pixel_array.shape) == 3 and plane_id != 0:
                    print('Entering exception handling...')
                    pixel_array, spacing = correct_orientation(pixel_array, spacing, plane_id)
                    print(f"Corrected pixel array shape: {pixel_array.shape}")
                    print(f"Corrected spacing: {spacing}")
                    input_img_np = pixel_array[None]
                    original_spacing = spacing[::-1]

            probs, seg_pred_label_1, seg_pred_label_2 = predict_aneurysm_on_np_array(
                input_img_np, original_spacing, device,
                stage1_max_batch_size=stage1_max_batch_size, tta_batch_size=tta_batch_size, only_forward_cls=only_forward_cls, tta_type=tta_type
            )
            if not only_forward_cls:
                seg_pred_label_1 = nib.Nifti1Image(seg_pred_label_1, np.diag([*spacing, 1]))
                seg_pred_label_2 = nib.Nifti1Image(seg_pred_label_2, np.diag([*spacing, 1]))
        else:
            print(f"[*] Processing multi-DICOM file (length: {len(dicom_files)}): {series_path}")

            try: 
                orig_nii = dicom2nifti.dicom_series_to_nifti(series_path, None, reorient_nifti=False)['NII']
                print(f"    Successfully run dicom2nifti.dicom_series_to_nifti for the input DICOM series")
            except:
                print(f"    Finding largest series...")
                all_series = group_dicom_files(series_path)
        
                # Find the series with the most slices and sort
                largest_series_files = get_largest_series_files(all_series)
        
                # Now largest_series_files contains the required DICOM file paths sorted by InstanceNumber
                if largest_series_files:
                    print(f"    Final target series file count: {len(largest_series_files)}")
                    # You can now use this list for subsequent image loading and processing
        
                # 20251103
                # largest_series_path = "/kaggle/largest_series_tmp_path"
        
                # create a temporary directory in `with` clause
                with tempfile.TemporaryDirectory() as temp_dir:
                    largest_series_path = temp_dir
                        
                    os.makedirs(largest_series_path, exist_ok=True)
            
                    # 4. Copy files
                    for file_path in largest_series_files:
                        filename = os.path.basename(file_path)
                        dest_path = os.path.join(largest_series_path, filename)
                        shutil.copy2(file_path, dest_path)
            
                    orig_nii = dicom2nifti.dicom_series_to_nifti(largest_series_path, None, reorient_nifti=False)['NII']
                    shutil.rmtree(largest_series_path)
    else:
        print(f"[*] Processing NIFTI file: {nifti_path}")
        orig_nii = nib.load(nifti_path)            

    if orig_nii is not None:
        # Process multi-timepoint data
        # if orig_nii.ndim == 4 and orig_nii.shape[3] > 1:
        if orig_nii.ndim == 4:  # HOUJING: 20251103
            # Get number of timepoints
            t = orig_nii.shape[3]
            
            # Store prediction probabilities for each timepoint
            all_timepoint_probs = []
            all_timepoint_seg_pred_label_1 = []
            all_timepoint_seg_pred_label_2 = []
            
            # Perform inference for each timepoint
            for t_i in range(t):
                print(f"Processing timepoint {t_i + 1}/{t}")
                
                # Use the reused processing function, passing time index
                timepoint_probs, seg_pred_label_1, seg_pred_label_2 = process_single_timepoint_on_nib_nii(
                    orig_nii,
                    device,
                    time_index=t_i,
                    stage1_max_batch_size=stage1_max_batch_size, tta_batch_size=tta_batch_size, only_forward_cls=only_forward_cls, tta_type=tta_type
                )
                all_timepoint_probs.append(timepoint_probs)
                all_timepoint_seg_pred_label_1.append(seg_pred_label_1)
                all_timepoint_seg_pred_label_2.append(seg_pred_label_2)
            
            # Combine probabilities from all timepoints, take maximum
            all_timepoint_probs = np.array(all_timepoint_probs)  # shape: (T, prob_length)
            probs = np.max(all_timepoint_probs, axis=0)

            if not only_forward_cls:
                seg_pred_label_1 = nib_nii_list_of_3d_to_4d(all_timepoint_seg_pred_label_1)
                seg_pred_label_2 = nib_nii_list_of_3d_to_4d(all_timepoint_seg_pred_label_2)
                del all_timepoint_seg_pred_label_1, all_timepoint_seg_pred_label_2
            
        else:
            # Single timepoint processing
            probs, seg_pred_label_1, seg_pred_label_2 = process_single_timepoint_on_nib_nii(
                orig_nii,
                device,
                stage1_max_batch_size=stage1_max_batch_size, tta_batch_size=tta_batch_size, only_forward_cls=only_forward_cls, tta_type=tta_type
            )
        if not only_forward_cls:
            assert orig_nii.shape == seg_pred_label_1.shape, f"Input image shape {orig_nii.shape} does not match the task1 segmentation shape {seg_pred_label_1.shape}"
            assert orig_nii.shape == seg_pred_label_2.shape, f"Input image shape {orig_nii.shape} does not match the task2 segmentation shape {seg_pred_label_2.shape}"
        

    pred_df = pl.DataFrame(
        data=[probs.tolist()],
        schema=LABEL_COLS,
        orient='row'
    )
        
    # Perform memory cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    os.makedirs(output_dir, exist_ok=True)

    out_csv_path = os.path.join(output_dir, f"cls_probs.csv")
    pred_df.write_csv(out_csv_path)
    print(f"[*] Results saved to:")
    print(f"    - {out_csv_path}")

    if not only_forward_cls:
        out_seg_pred_1_path = os.path.join(output_dir, f"seg_pred_1.nii.gz")
        out_seg_pred_2_path = os.path.join(output_dir, f"seg_pred_2.nii.gz")
        nib.save(seg_pred_label_1, out_seg_pred_1_path)
        nib.save(seg_pred_label_2, out_seg_pred_2_path)
        print(f"    - {out_seg_pred_1_path}")
        print(f"    - {out_seg_pred_2_path}")
        if to_merge_2_seg_tasks:
            out_seg_pred_26cls_path = os.path.join(output_dir, f"seg_pred_26fgCls.nii.gz")
            seg_pred_label_26cls = merge_2_seg_tasks_to_26fgCls(out_seg_pred_1_path, out_seg_pred_2_path, out_seg_pred_26cls_path)
            print(f"    - {out_seg_pred_26cls_path}")
        else:
            seg_pred_label_26cls = None

    return pred_df, seg_pred_label_1, seg_pred_label_2, seg_pred_label_26cls

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--series_path", required=False, default=None)
    parser.add_argument("--nifti_path", required=False, default=None)

    parser.add_argument("--series_paths_dir", required=False, default=None)
    parser.add_argument("--nifti_paths_dir", required=False, default=None)

    parser.add_argument("--output_dir", required=True, help='If input is a directory of DICOM/NIFTI sample(s), there would be a sub folder for each sample in output_dir; Otherwise, output_dir is for the input sample, without sub folder creation.')
    parser.add_argument('--cpu', action='store_true', default=False, help='Use CPU for processing (default: False, use GPU)')
    parser.add_argument('--gpu_limit_GB', type=float, default=None, help='Limit GPU memory usage to approximately `target_gb` gigabytes (default: None, no limit)')
    parser.add_argument("--stage1_max_batch_size", type=int, default=16, help='Stage1 max batch size of 2D slices (default: 16)')
    parser.add_argument("--tta_batch_size", type=int, default=1, help='TTA batch size of 3D volumes (default: 1)')
    parser.add_argument("--tta_type", default='TTAx8', choices=['TTAx1', 'TTAx4', 'TTAx8'], help='Type of TTA (default: TTAx8)')
    parser.add_argument("--only_forward_cls", action='store_true', default=False, help='Only forward classification probabilities (default: False, also forward decoders of two segmentation tasks)')
    parser.add_argument("--to_merge_2_seg_tasks", action='store_true', default=False, help='Merge the two segmentation tasks into 26 classes (default: False)')
    parser.add_argument("--skip_existing_pred", action='store_true', default=False, help='Skip existing prediction results (default: False, overwrite existing prediction results)')

    args = parser.parse_args()

    # Data Paths

    assert sum([args.series_path is not None, args.nifti_path is not None, args.series_paths_dir is not None, args.nifti_paths_dir is not None]) == 1, \
        "Only one of [series_path, nifti_path, series_paths_dir, nifti_paths_dir] must be provided"
    
    if args.series_paths_dir is not None:
        series_paths = [os.path.join(args.series_paths_dir, f) for f in os.listdir(args.series_paths_dir) if glob.glob(os.path.join(args.series_paths_dir, f, '*.dcm'))]
        series_paths.sort()
        nifti_paths = [None] * len(series_paths)
        output_dirs = [os.path.join(args.output_dir, os.path.basename(series_path)) for series_path in series_paths]
        print(f"[*] To process {len(series_paths)} DICOM series paths")
    elif args.nifti_paths_dir is not None:
        nifti_paths = [os.path.join(args.nifti_paths_dir, f) for f in os.listdir(args.nifti_paths_dir) if f.endswith('.nii.gz') or f.endswith('.nii')]
        nifti_paths.sort()
        series_paths = [None] * len(nifti_paths)
        output_dirs = [os.path.join(args.output_dir, os.path.basename(nifti_path).replace('.nii.gz', '').replace('.nii', '')) for nifti_path in nifti_paths]
        print(f"[*] To process {len(nifti_paths)} NIFTI paths")
    else:
        series_paths = [args.series_path]
        nifti_paths = [args.nifti_path]
        output_dirs = [args.output_dir]
        if args.series_path is not None:
            print(f"[*] To process one DICOM series path: {args.series_path}")
        elif args.nifti_path is not None:
            print(f"[*] To process one NIFTI path: {args.nifti_path}")

    # Initialize predictors
    # Check and download model weights if needed
    check_or_download_model_weights()

    if not args.cpu and torch.cuda.is_available() and args.gpu_limit_GB is not None:
        limit_gpu_memory(target_gb=args.gpu_limit_GB, device_index=0)

    time0 = time.time()
    device = torch.device("cpu") if args.cpu else get_device(gpu_id=0)
    init_predictors(device)
    print(f"[*] Time taken to initialize predictors: {time.time() - time0:.1f} s")

    # Inference

    for series_path, nifti_path, output_dir in tqdm(zip(series_paths, nifti_paths, output_dirs), desc="Inference", total=len(series_paths)):
        exist_cls = os.path.exists(os.path.join(output_dir, f"cls_probs.csv"))
        exist_seg_1 = os.path.exists(os.path.join(output_dir, f"seg_pred_1.nii.gz"))
        exist_seg_2 = os.path.exists(os.path.join(output_dir, f"seg_pred_2.nii.gz"))
        if args.skip_existing_pred and exist_cls and (args.only_forward_cls or exist_seg_1 and exist_seg_2):
            print(f"[*] Skipping existing prediction results: {output_dir}")
            continue

        predict_dicom_series_or_nifti(
            output_dir=output_dir,
            device=device,
            series_path=series_path,
            nifti_path=nifti_path,
            stage1_max_batch_size=args.stage1_max_batch_size,
            tta_batch_size=args.tta_batch_size,
            only_forward_cls=args.only_forward_cls,
            tta_type=args.tta_type,
            to_merge_2_seg_tasks=args.to_merge_2_seg_tasks
        )


if __name__ == "__main__":
    # print = tqdm.write
    main()