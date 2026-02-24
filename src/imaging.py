"""
3D CT/MRI and 2D Chest X-ray Data Pipeline
Handles DICOM, NIfTI, PNG/JPEG ingestion, RGB windowing, and base64 encoding
following Google's official MedGemma preprocessing specification.
"""

import base64
import io
import os
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import PIL.Image

# Optional imports - gracefully handle missing
try:
    import pydicom
    import pydicom.pixels
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False

try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False


MAX_SLICES = 85  # Max slices per volume as per Google's notebook

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


# --- Windowing ---

def norm_hu(ct_vol: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    """Clip and normalize Hounsfield Unit values to 0-255 uint8."""
    ct_vol = np.clip(ct_vol, hu_min, hu_max).astype(np.float32)
    ct_vol -= hu_min
    ct_vol /= (hu_max - hu_min)
    ct_vol *= 255.0
    return np.round(ct_vol).astype(np.uint8)


def apply_rgb_windowing(slice_2d: np.ndarray) -> np.ndarray:
    """
    Convert a 2D CT slice (Hounsfield Units) to an RGB image using
    Google's MedGemma 1.5 three-channel windowing scheme:
      R = Wide window       (-1024 to 1024 HU)
      G = Soft tissue       (-135  to  215 HU)
      B = Brain/fluid       (   0  to   80 HU)
    """
    r = norm_hu(slice_2d, -1024, 1024)
    g = norm_hu(slice_2d,  -135,  215)
    b = norm_hu(slice_2d,     0,   80)
    return np.stack([r, g, b], axis=-1)


# --- Encoding ---

def encode_slice_to_base64(rgb_array: np.ndarray, fmt: str = "jpeg") -> str:
    """Encode an RGB numpy array as a base64 data URI."""
    with io.BytesIO() as buf:
        PIL.Image.fromarray(rgb_array).save(buf, format=fmt)
        buf.seek(0)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/{fmt};base64,{b64}"


def array_to_pil(rgb_array: np.ndarray) -> PIL.Image.Image:
    """Convert RGB numpy array to PIL Image."""
    return PIL.Image.fromarray(rgb_array)


# --- Uniform slice sampling ---

def sample_slices(slices: List[np.ndarray], max_slices: int = MAX_SLICES) -> List[np.ndarray]:
    """Uniformly sample up to max_slices from a list of slices."""
    n = len(slices)
    if n <= max_slices:
        return slices
    indices = [int(round(i / max_slices * (n - 1))) for i in range(1, max_slices + 1)]
    return [slices[i] for i in indices]


# --- DICOM helpers ---

_RADIOGRAPH_MODALITIES = {"CR", "DX", "DR", "RG", "MG", "IO"}


def _is_radiograph(ds) -> bool:
    """Check if DICOM dataset is a 2D projection radiograph (not CT/MRI)."""
    modality = getattr(ds, "Modality", "").upper()
    if modality in _RADIOGRAPH_MODALITIES:
        return True
    sop_class = str(getattr(ds, "SOPClassUID", ""))
    if "Radiograph" in sop_class or "X-Ray" in sop_class:
        return True
    # If modality is not CT/MR/PT/NM (volumetric), and it's a single 2D frame,
    # treat it as a radiograph to get proper windowing
    if modality not in ("CT", "MR", "MRI", "PT", "NM", "US"):
        num_frames = int(getattr(ds, "NumberOfFrames", 1))
        if num_frames == 1:
            return True
    return False


def _apply_dicom_windowing(ds, arr: np.ndarray) -> np.ndarray:
    """
    Apply proper windowing for a DICOM radiograph using VOI LUT
    or DICOM Window Center/Width, falling back to percentile normalization.
    """
    pixel_data = arr.astype(np.float32)

    # Apply rescale slope/intercept if present
    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))
    pixel_data = pixel_data * slope + intercept

    # Check for Photometric Interpretation — invert if MONOCHROME1
    photo_interp = getattr(ds, "PhotometricInterpretation", "MONOCHROME2")
    invert = "MONOCHROME1" in str(photo_interp)

    # Try DICOM Window Center/Width first
    wc = getattr(ds, "WindowCenter", None)
    ww = getattr(ds, "WindowWidth", None)
    if wc is not None and ww is not None:
        if isinstance(wc, pydicom.multival.MultiValue):
            wc = float(wc[0])
        else:
            wc = float(wc)
        if isinstance(ww, pydicom.multival.MultiValue):
            ww = float(ww[0])
        else:
            ww = float(ww)
        low = wc - ww / 2
        high = wc + ww / 2
    else:
        # Fallback: use 1st-99th percentile for robust normalization
        low = float(np.percentile(pixel_data, 1))
        high = float(np.percentile(pixel_data, 99))

    if high <= low:
        high = low + 1.0

    normed = np.clip((pixel_data - low) / (high - low), 0, 1)
    if invert:
        normed = 1.0 - normed

    gray = (normed * 255).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


# --- DICOM loader ---

def _get_pixel_array(ds) -> np.ndarray:
    """Robustly extract a usable 2D pixel array from a DICOM dataset."""
    try:
        arr = ds.pixel_array
    except Exception:
        ds.decompress()
        arr = ds.pixel_array

    # Multi-frame: take the first frame
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] > 1 and arr.shape[0] < arr.shape[1]:
        pass  # (H, W, C) — normal color
    elif arr.ndim == 3 and arr.shape[2] not in (3, 4):
        arr = arr[0]  # (frames, H, W) — take first frame

    # If we still have a weird tiny shape, squeeze it
    if arr.ndim > 2:
        if arr.shape[0] == 1:
            arr = arr.squeeze(0)
        if arr.ndim > 2 and arr.shape[0] == 1:
            arr = arr.squeeze(0)

    # Convert color (RGB/YBR) to grayscale if needed
    if arr.ndim == 3 and arr.shape[2] in (3, 4):
        arr = np.mean(arr[:, :, :3], axis=2)

    if arr.ndim < 2 or min(arr.shape[:2]) < 2:
        raise ValueError(
            f"Cannot interpret DICOM pixel data: shape={arr.shape}, dtype={arr.dtype}"
        )

    return arr.astype(np.float32)


def load_dicom_file(filepath: str) -> Tuple[List[np.ndarray], bool]:
    """
    Load a single DICOM file. Returns (slices, is_radiograph).
    For radiographs, applies proper VOI windowing instead of HU windowing.
    """
    if not HAS_PYDICOM:
        raise RuntimeError("pydicom not installed")
    ds = pydicom.dcmread(filepath)
    is_rad = _is_radiograph(ds)
    arr = _get_pixel_array(ds)
    if is_rad:
        rgb = _apply_dicom_windowing(ds, arr)
        return [rgb], True
    else:
        try:
            slope = float(getattr(ds, "RescaleSlope", 1))
            intercept = float(getattr(ds, "RescaleIntercept", 0))
            arr = arr * slope + intercept
        except Exception:
            pass
        return [arr], False


def load_dicom_series(folder: str) -> Tuple[List[np.ndarray], bool]:
    """
    Load all DICOM slices from a folder, sort by InstanceNumber.
    Returns (slices, is_radiograph).
    For radiographs returns pre-windowed RGB; for CT/MRI returns raw HU arrays.
    """
    if not HAS_PYDICOM:
        raise RuntimeError("pydicom not installed")

    folder = Path(folder)
    dcm_files = sorted(folder.glob("*.dcm"))
    if not dcm_files:
        dcm_files = sorted(folder.glob("**/*.dcm"))
    if not dcm_files:
        raise FileNotFoundError(f"No DICOM files found in {folder}")

    datasets = []
    for f in dcm_files:
        try:
            ds = pydicom.dcmread(str(f))
            datasets.append(ds)
        except Exception:
            continue

    try:
        datasets.sort(key=lambda d: int(d.InstanceNumber))
    except Exception:
        pass

    is_rad = any(_is_radiograph(ds) for ds in datasets)

    slices = []
    for ds in datasets:
        try:
            arr = _get_pixel_array(ds)
        except Exception:
            continue
        if is_rad:
            slices.append(_apply_dicom_windowing(ds, arr))
        else:
            try:
                slope = float(getattr(ds, "RescaleSlope", 1))
                intercept = float(getattr(ds, "RescaleIntercept", 0))
                arr = arr * slope + intercept
            except Exception:
                pass
            slices.append(arr)

    if not slices:
        raise ValueError("No usable DICOM slices found in the series")

    return slices, is_rad


# --- NIfTI loader ---

def load_nifti_volume(filepath: str) -> List[np.ndarray]:
    """
    Load a NIfTI (.nii or .nii.gz) file and return axial slices
    as a list of 2D HU arrays.
    """
    if not HAS_NIBABEL:
        raise RuntimeError("nibabel not installed")

    img = nib.load(filepath)
    data = img.get_fdata().astype(np.float32)

    # Reorient to standard RAS if needed
    data = nib.as_closest_canonical(img).get_fdata().astype(np.float32)

    # data shape: (X, Y, Z) — iterate over Z (axial slices)
    slices = [data[:, :, z] for z in range(data.shape[2])]
    return slices


# --- Plain image (PNG/JPEG) loader ---

def load_plain_image(filepath: str) -> PIL.Image.Image:
    """Load a single PNG/JPEG chest X-ray as an RGB PIL image."""
    img = PIL.Image.open(filepath)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def load_plain_image_folder(folder: str) -> List[PIL.Image.Image]:
    """
    Load all PNG/JPEG images from a folder, sorted by filename.
    Returns a list of RGB PIL images.
    """
    folder = Path(folder)
    files = sorted(
        f for f in folder.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No image files found in {folder}")
    return [load_plain_image(str(f)) for f in files]


def pad_to_square(img: PIL.Image.Image) -> PIL.Image.Image:
    """
    Pad image to square format (per official MedGemma notebook).
    This maintains consistency with original preprocessing in model training.
    """
    arr = np.array(img)
    
    # Handle grayscale
    if len(arr.shape) < 3:
        arr = np.stack([arr, arr, arr], axis=-1)
    # Handle RGBA
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    
    h, w = arr.shape[:2]
    if h == w:
        return PIL.Image.fromarray(arr.astype(np.uint8))
    
    max_dim = max(h, w)
    if h < w:
        dh = w - h
        arr = np.pad(arr, ((dh // 2, dh - dh // 2), (0, 0), (0, 0)), mode='constant', constant_values=0)
    elif w < h:
        dw = h - w
        arr = np.pad(arr, ((0, 0), (dw // 2, dw - dw // 2), (0, 0)), mode='constant', constant_values=0)
    
    return PIL.Image.fromarray(arr.astype(np.uint8))


def prepare_plain_images(
    pil_images: List[PIL.Image.Image],
    max_slices: int = MAX_SLICES,
    target_size: Tuple[int, int] = (512, 512),
    fmt: str = "jpeg",
) -> Tuple[List[str], List[PIL.Image.Image]]:
    """
    Prepare plain PNG/JPEG images (e.g. chest X-rays) for MedGemma.
    Pads to square, resizes, samples, and base64-encodes each image.
    No HU windowing — images are already in display space.
    """
    sampled = pil_images[:max_slices] if len(pil_images) <= max_slices else \
        [pil_images[int(round(i / max_slices * (len(pil_images) - 1)))] for i in range(max_slices)]

    # Pad to square and resize (per official MedGemma notebook)
    processed = []
    for img in sampled:
        squared = pad_to_square(img)
        resized = squared.resize(target_size, PIL.Image.LANCZOS)
        # Ensure RGB mode
        if resized.mode != "RGB":
            resized = resized.convert("RGB")
        processed.append(resized)

    encoded = []
    for img in processed:
        with io.BytesIO() as buf:
            img.save(buf, format=fmt)
            buf.seek(0)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        encoded.append(f"data:image/{fmt};base64,{b64}")

    return encoded, processed


# --- Main entry point ---

def prepare_volume(
    source: str,
    max_slices: int = MAX_SLICES,
    fmt: str = "jpeg",
) -> Tuple[List[str], List[PIL.Image.Image]]:
    """
    Load imaging data from any supported source:
      - DICOM folder (CT/MRI series)
      - NIfTI file (.nii / .nii.gz)
      - Single PNG/JPEG image (chest X-ray)
      - Folder of PNG/JPEG images

    Returns:
        (encoded_slices, pil_images)
    """
    path = Path(source)
    suffix = path.suffix.lower()

    # Single image file (PNG/JPEG/BMP/TIFF) — check by extension regardless of is_file()
    if suffix in IMAGE_EXTENSIONS:
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {source}")
        pil = load_plain_image(str(path))
        return prepare_plain_images([pil], max_slices=1, fmt=fmt)

    # Single DICOM file
    if suffix == ".dcm":
        if not path.is_file():
            raise FileNotFoundError(f"DICOM file not found: {source}")
        slices, is_rad = load_dicom_file(str(path))
        if is_rad:
            pil_images = [array_to_pil(s) for s in slices]
            return prepare_plain_images(pil_images, max_slices=max_slices, fmt=fmt)
        sampled = sample_slices(slices, max_slices)
        rgb_slices = [apply_rgb_windowing(s) for s in sampled]
        encoded = [encode_slice_to_base64(s, fmt) for s in rgb_slices]
        pil_images = [array_to_pil(s) for s in rgb_slices]
        return encoded, pil_images

    # NIfTI file
    if suffix == ".nii" or "".join(path.suffixes).lower() == ".nii.gz":
        if not path.is_file():
            raise FileNotFoundError(f"NIfTI file not found: {source}")
        raw_slices = load_nifti_volume(str(path))
        sampled = sample_slices(raw_slices, max_slices)
        rgb_slices = [apply_rgb_windowing(s) for s in sampled]
        encoded = [encode_slice_to_base64(s, fmt) for s in rgb_slices]
        pil_images = [array_to_pil(s) for s in rgb_slices]
        return encoded, pil_images

    # Directory — check for images first, then DICOM
    if path.is_dir():
        image_files = [f for f in path.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
        if image_files:
            pils = load_plain_image_folder(str(path))
            return prepare_plain_images(pils, max_slices=max_slices, fmt=fmt)
        slices, is_rad = load_dicom_series(str(path))
        if is_rad:
            pil_images = [array_to_pil(s) for s in slices]
            return prepare_plain_images(pil_images, max_slices=max_slices, fmt=fmt)
        sampled = sample_slices(slices, max_slices)
        rgb_slices = [apply_rgb_windowing(s) for s in sampled]
        encoded = [encode_slice_to_base64(s, fmt) for s in rgb_slices]
        pil_images = [array_to_pil(s) for s in rgb_slices]
        return encoded, pil_images

    raise ValueError(
        f"Unsupported source: {source}. "
        "Expected a PNG/JPEG image, DICOM folder/file, .nii/.nii.gz file, or folder of images."
    )


def create_demo_volume(n_slices: int = 40) -> Tuple[List[str], List[PIL.Image.Image]]:
    """
    Generate a synthetic CT-like volume for demo/testing purposes
    when no real DICOM/NIfTI data is available.
    Creates a sphere in a noise background simulating a lesion.
    """
    slices_raw = []
    size = 256
    center = size // 2
    radius = 40

    for z in range(n_slices):
        # Background: air-like noise (-900 to -800 HU)
        arr = np.random.uniform(-900, -800, (size, size)).astype(np.float32)

        # Soft tissue body region (oval)
        Y, X = np.ogrid[:size, :size]
        body_mask = ((X - center) / 100) ** 2 + ((Y - center) / 120) ** 2 <= 1
        arr[body_mask] = np.random.uniform(20, 60, body_mask.sum())

        # Liver region (~50-70 HU)
        liver_mask = ((X - center - 20) / 60) ** 2 + ((Y - center + 10) / 50) ** 2 <= 1
        arr[liver_mask] = np.random.uniform(50, 70, liver_mask.sum())

        # Simulated lesion (hypodense, 20-30 HU) — varies with depth
        z_center = n_slices // 2
        lesion_r = max(0, radius - abs(z - z_center) * 2)
        if lesion_r > 0:
            lesion_mask = ((X - center - 15) / lesion_r) ** 2 + ((Y - center + 5) / lesion_r) ** 2 <= 1
            arr[lesion_mask] = np.random.uniform(20, 30, lesion_mask.sum())

        slices_raw.append(arr)

    rgb_slices = [apply_rgb_windowing(s) for s in slices_raw]
    encoded = [encode_slice_to_base64(s) for s in rgb_slices]
    pil_images = [array_to_pil(s) for s in rgb_slices]

    return encoded, pil_images
