from setuptools import setup, find_packages
import os, platform, sys

def get_package_data():
    package_data = {
        'bravecowcow': [
            # JSON config files
            '*.json',
            # Model weights - include all files
            'model_weights/**/*',
            # Modified vendored packages - include all Python files
            'nnXNet_050/**/*.py',
            'nnXNet_050/**/*.md',
            'nnXNet_050/LICENSE',
            'dicom2nifti_20250917/**/*.py',
            'dicom2nifti_20250917/**/*.rst',
            'dicom2nifti_20250917/LICENSE',
            'acvl_utils-0.2.5/**/*.py',
            'batchgenerators-0.25.1/**/*.py',
            'batchgenerators-0.25.1/LICENSE',
            'dynamic_network_architectures-0.3.1/**/*.py',
            'dynamic_network_architectures-0.3.1/**/*.md',
            'dynamic_network_architectures-0.3.1/LICENCE',
        ],
    }
    return package_data

def get_platform_specific_deps():
    """OS-specific dependencies."""
    deps = []
    
    machine = platform.machine()
    is_macos = sys.platform == 'darwin'
    is_rosetta = is_macos and machine == 'x86_64'  # Run x86_64 on ARM Mac = Rosetta
    is_arm_mac = is_macos and machine == 'arm64'

    # package polars: macOS x86_64 (including Rosetta) requires lts-cpu version
    if is_macos and machine == 'x86_64':
        deps.append('polars-lts-cpu')
    else:
        deps.append('polars')
    
    # NumPy: for maximum compatibility, use NumPy 1.x
    deps.append('numpy>=1.21,<2')
    
    return deps

platform_deps = get_platform_specific_deps()

setup(
    name='bravecowcow',
    version='0.5.0',
    description='2nd Place Solution to the 2025 Kaggle Challenge: RSNA Intracranial Aneurysm Detection',
    url='https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/writeups/2nd-place-solution',
    python_requires='>=3.9',
    license='Apache 2.0',
    
    # Package discovery
    packages=find_packages(where='.', include=['bravecowcow', 'bravecowcow.*']),
    package_dir={'bravecowcow': 'bravecowcow'},
    
    # Include non-Python files
    package_data=get_package_data(),
    
    # Dependencies
    install_requires=[
        'torch>=2.1.2',
        'tqdm',
        'scipy',
        'scikit-learn',
        'scikit-image>=0.19.3',
        'SimpleITK>=2.2.1',
        'pandas',
        'graphviz',
        'tifffile',
        'requests',
        'nibabel',
        'matplotlib',
        'seaborn',
        'imagecodecs',
        'yacs',
        'adan_pytorch',
        'blosc2>=3.0.0b4',
        'connected-components-3d',
        'dicom',
        'einops',
        'hiddenlayer',
        'pydicom',
        'scikit_learn',
        'sphinx_rtd_theme',
        'threadpoolctl',
        'timm',
        'unittest2',
    ] + platform_deps,
    
    # Console scripts
    entry_points={
        'console_scripts': [
            'BraveCoWCoWSlicer=bravecowcow.infer:main',
        ],
    },
    
    # PyPI classifiers
    classifiers=[
        'Intended Audience :: Science/Research',
        'Intended Audience :: Healthcare Industry',
        'Programming Language :: Python',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Topic :: Scientific/Engineering',
        'Topic :: Scientific/Engineering :: Medical Science Apps.',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Operating System :: Unix',
        'Operating System :: MacOS',
        'Operating System :: Microsoft :: Windows',
    ],
    
    zip_safe=False,
)