# -*- mode: python ; coding: utf-8 -*-
# ============================================================================
# PyInstaller Spec File - VisionAI Sumi Detect
# ============================================================================
# Huong dan build:
#   pyinstaller main.spec
#
# Output:
#   - dist/VisionAISumiDetectV6.6.3/VisionAISumiDetectV6.6.3.exe
#   - dist/VisionAISumiDetectV6.6.3/* tat ca file can thiet
#
# Deployment:
#   - Copy toan bo folder dist/VisionAISumiDetectV6.6.3/ sang may target
#   - Chay VisionAISumiDetectV6.6.3.exe
# ============================================================================

from PyInstaller.utils.hooks import collect_data_files, collect_submodules
import os

block_cipher = None

# ============================================================================
# Thu thap tat ca module tu thu muc modules/
# ============================================================================
modules_hiddenimports = [
    'modules.csv_loader',
    'modules.camera_selector',
    'modules.image_watcher',
    'modules.roi_manager',
    'modules.model_manager',
    'modules.detector',
    'modules.comparator',
    'modules.result_manager',
    'modules.result_visualizer',
    'modules.camera_config_loader',
    'modules.result_gui',
    'modules.com_output',
    'modules.com_input',
    'modules.config_loader',
]

# ============================================================================
# Hidden imports cho cac thu vien ben ngoai
# ============================================================================
external_hiddenimports = [
    # OpenCV
    'cv2',
    'cv2.cv2',

    # NumPy
    'numpy',
    'numpy.core',
    'numpy.core._multiarray_umath',

    # Tkinter
    'tkinter',
    'tkinter.ttk',
    'tkinter.filedialog',
    'tkinter.messagebox',
    '_tkinter',

    # Ultralytics YOLO
    'ultralytics',
    'ultralytics.models',
    'ultralytics.models.yolo',
    'ultralytics.models.yolo.detect',
    'ultralytics.engine',
    'ultralytics.engine.predictor',
    'ultralytics.utils',
    'ultralytics.nn',
    'ultralytics.nn.modules',
    'ultralytics.nn.tasks',

    # PyTorch
    'torch',
    'torch.nn',
    'torch.nn.functional',
    'torchvision',
    'torchvision.models',

    # Matplotlib
    'matplotlib',
    'matplotlib.pyplot',
    'matplotlib.backends.backend_tkagg',

    # PyYAML
    'yaml',

    # PySerial
    'serial',
    'serial.tools',
    'serial.tools.list_ports',

    # Dependencies thuong dung boi scikit-image
    'scipy',
    'scipy.ndimage',
    'scipy.spatial',
    'scipy.spatial.ckdtree',
    'imageio',
    'tifffile',
    'networkx',
    'PIL',
    'PIL.Image',

    # Python standard libraries
    'datetime',
    'pathlib',
    'logging',
    'csv',
    'json',
    'time',
    'threading',
    'queue',
]

# ============================================================================
# Hidden imports cho scikit-image
# Package pip: scikit-image
# Import name: skimage
# ============================================================================
try:
    skimage_hiddenimports = collect_submodules('skimage')
except Exception:
    skimage_hiddenimports = [
        'skimage',
        'skimage.io',
        'skimage.color',
        'skimage.filters',
        'skimage.measure',
        'skimage.morphology',
        'skimage.transform',
        'skimage.exposure',
        'skimage.feature',
        'skimage.segmentation',
        'skimage.util',
        'skimage.draw',
        'skimage.restoration',
        'skimage.registration',
        'skimage.metrics',
        'skimage.filters.rank',
        'skimage.future',
        'skimage.graph',
    ]

all_hiddenimports = modules_hiddenimports + external_hiddenimports + skimage_hiddenimports

# ============================================================================
# Thu thap data files config, models, images, output
# ============================================================================
datas = [
    # Thu muc config bao gom ca products/
    ('config', 'config'),

    # Thu muc models file .pt
    ('models', 'models'),

    # Thu muc images
    ('images', 'images'),

    # Thu muc output tao san de tranh loi
    ('output', 'output'),
]

# ============================================================================
# Thu thap ultralytics data files neu can
# ============================================================================
try:
    ultralytics_datas = collect_data_files('ultralytics')
    datas += ultralytics_datas
except Exception:
    pass

# ============================================================================
# Thu thap scikit-image data files
# ============================================================================
try:
    skimage_datas = collect_data_files('skimage')
    datas += skimage_datas
except Exception:
    pass

# ============================================================================
# Thu thap data files cho imageio/tifffile neu can
# ============================================================================
try:
    imageio_datas = collect_data_files('imageio')
    datas += imageio_datas
except Exception:
    pass

try:
    tifffile_datas = collect_data_files('tifffile')
    datas += tifffile_datas
except Exception:
    pass

# ============================================================================
# Binary files DLLs, shared libraries
# ============================================================================
binaries = []

# ============================================================================
# Analysis - Phan tich dependencies
# ============================================================================
a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=all_hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Loai bo cac package khong can thiet de giam kich thuoc
        # KHONG exclude scipy vi scikit-image can scipy
        'pandas',
        'IPython',
        'notebook',
        'jupyter',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# ============================================================================
# PYZ - Python Archive
# ============================================================================
pyz = PYZ(
    a.pure,
    a.zipped_data,
    cipher=block_cipher,
)

# ============================================================================
# EXE - Executable
# ============================================================================
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='VisionAISumiDetectV6.6.3',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

# ============================================================================
# COLLECT - Thu thap tat ca files vao folder dist/
# ============================================================================
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='VisionAISumiDetectV6.6.3',
)

# ============================================================================
# LUU Y KHI BUILD
# ============================================================================
# 1. Dam bao cai dat tat ca dependencies:
#    pip install ultralytics opencv-python pyserial pyyaml torch torchvision scikit-image scipy imageio tifffile networkx pillow
#
# 2. Neu build bi loi, thu:
#    - Tat UPX: upx=False
#    - Bat debug mode: debug=True
#    - Xem log: build/main/warn-main.txt hoac build/VisionAISumiDetectV6.6.3/warn-VisionAISumiDetectV6.6.3.txt
#
# 3. Xoa build cu truoc khi build lai:
#    rmdir /s /q build
#    rmdir /s /q dist
#    pyinstaller main.spec
#
# 4. Test build:
#    cd dist/VisionAISumiDetectV6.6.3
#    VisionAISumiDetectV6.6.3.exe
#
# 5. Kich thuoc file:
#    - One-folder: co the rat lon vi bao gom PyTorch + YOLO + scikit-image
#
# ============================================================================