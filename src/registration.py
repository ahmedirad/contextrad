"""
SimpleITK-based 3D Volume Registration & Difference Mapping

Handles:
  - Loading DICOM/NIfTI into SimpleITK volumes
  - Rigid/affine registration between T0 and T1 volumes
  - 3D voxel-level difference maps
  - Smart slice selection (pick slices with largest changes)
  - 2D fallback for plain images (CXR)
"""

import os
import numpy as np
import PIL.Image
from typing import List, Tuple, Dict, Any, Optional
from pathlib import Path

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False


def load_volume_sitk(source: str) -> Optional["sitk.Image"]:
    """Load a DICOM series or NIfTI file as a SimpleITK Image."""
    if not HAS_SITK:
        return None

    path = Path(source)

    if path.suffix.lower() in ('.nii',) or str(path).endswith('.nii.gz'):
        return sitk.ReadImage(str(path), sitk.sitkFloat32)

    if path.is_dir():
        reader = sitk.ImageSeriesReader()
        dicom_names = reader.GetGDCMSeriesFileNames(str(path))
        if dicom_names:
            reader.SetFileNames(dicom_names)
            reader.MetaDataDictionaryArrayUpdateOn()
            reader.LoadPrivateTagsOn()
            return sitk.Cast(reader.Execute(), sitk.sitkFloat32)

    return None


def register_volumes(
    fixed: "sitk.Image",
    moving: "sitk.Image",
    method: str = "rigid",
) -> Tuple["sitk.Image", "sitk.Transform"]:
    """
    Register moving volume to fixed volume using SimpleITK.
    Returns (resampled_moving, transform).
    """
    if not HAS_SITK:
        raise RuntimeError("SimpleITK not installed")

    if method == "rigid":
        initial_transform = sitk.CenteredTransformInitializer(
            fixed, moving,
            sitk.Euler3DTransform(),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )
    else:
        initial_transform = sitk.CenteredTransformInitializer(
            fixed, moving,
            sitk.AffineTransform(3),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )

    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.1)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsGradientDescent(
        learningRate=1.0, numberOfIterations=200,
        convergenceMinimumValue=1e-6, convergenceWindowSize=10,
    )
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetInitialTransform(initial_transform, inPlace=False)
    registration.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
    registration.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    final_transform = registration.Execute(fixed, moving)

    resampled = sitk.Resample(
        moving, fixed, final_transform,
        sitk.sitkLinear, 0.0, moving.GetPixelID(),
    )

    return resampled, final_transform


def compute_3d_difference(
    fixed: "sitk.Image",
    registered_moving: "sitk.Image",
) -> "sitk.Image":
    """Compute voxel-level absolute difference between registered volumes."""
    diff = sitk.Abs(sitk.Subtract(registered_moving, fixed))
    return diff


def select_informative_slices(
    diff_volume: "sitk.Image",
    max_slices: int = 10,
    min_change_threshold: float = 20.0,
) -> List[Dict[str, Any]]:
    """
    Pick slices with the largest mean absolute difference.
    Returns list of dicts with slice index and change score.
    """
    diff_arr = sitk.GetArrayFromImage(diff_volume)  # shape: (Z, Y, X)
    n_slices = diff_arr.shape[0]

    scores = []
    for z in range(n_slices):
        sl = diff_arr[z]
        significant_pixels = sl[sl > min_change_threshold]
        score = float(np.mean(significant_pixels)) if len(significant_pixels) > 0 else 0.0
        area_fraction = len(significant_pixels) / sl.size
        scores.append({
            "slice_index": z,
            "mean_change": round(score, 2),
            "area_fraction": round(area_fraction, 5),
            "total_slices": n_slices,
        })

    scores.sort(key=lambda s: s["mean_change"], reverse=True)
    selected = [s for s in scores if s["mean_change"] > 0][:max_slices]

    if not selected:
        step = max(1, n_slices // max_slices)
        selected = [scores[i] for i in range(0, n_slices, step)][:max_slices]

    selected.sort(key=lambda s: s["slice_index"])
    return selected


def extract_slice_as_pil(
    volume: "sitk.Image",
    slice_index: int,
    window_center: float = 40.0,
    window_width: float = 400.0,
) -> PIL.Image.Image:
    """Extract a single axial slice from a SimpleITK volume as a PIL Image."""
    arr = sitk.GetArrayFromImage(volume)  # (Z, Y, X)
    sl = arr[slice_index].astype(np.float32)

    vmin = window_center - window_width / 2
    vmax = window_center + window_width / 2
    sl = np.clip(sl, vmin, vmax)
    sl = ((sl - vmin) / (vmax - vmin) * 255).astype(np.uint8)

    rgb = np.stack([sl, sl, sl], axis=-1)
    return PIL.Image.fromarray(rgb)


def get_diff_heatmap_pil(
    diff_volume: "sitk.Image",
    slice_index: int,
    threshold: float = 15.0,
) -> PIL.Image.Image:
    """
    Extract a difference heatmap for a single slice.
    Returns an RGBA image with red = increased, blue = decreased.
    """
    arr = sitk.GetArrayFromImage(diff_volume)
    sl = arr[slice_index].astype(np.float32)

    h, w = sl.shape
    heatmap = np.zeros((h, w, 4), dtype=np.uint8)

    pos_mask = sl > threshold
    neg_mask = sl < -threshold

    if pos_mask.any():
        intensity = np.clip(sl[pos_mask] / 100.0, 0, 1)
        heatmap[pos_mask, 0] = (intensity * 255).astype(np.uint8)  # Red
        heatmap[pos_mask, 3] = (intensity * 180).astype(np.uint8)  # Alpha

    if neg_mask.any():
        intensity = np.clip(-sl[neg_mask] / 100.0, 0, 1)
        heatmap[neg_mask, 2] = (intensity * 255).astype(np.uint8)  # Blue
        heatmap[neg_mask, 3] = (intensity * 180).astype(np.uint8)  # Alpha

    return PIL.Image.fromarray(heatmap, 'RGBA')


def register_and_compare(
    t0_source: str,
    t1_source: str,
    max_slices: int = 10,
    registration_method: str = "rigid",
) -> Optional[Dict[str, Any]]:
    """
    Full 3D registration + comparison pipeline.
    Returns None if sources aren't volumetric (fallback to 2D).
    """
    if not HAS_SITK:
        return None

    fixed = load_volume_sitk(t0_source)
    moving = load_volume_sitk(t1_source)

    if fixed is None or moving is None:
        return None

    registered, transform = register_volumes(fixed, moving, method=registration_method)
    diff = compute_3d_difference(fixed, registered)
    informative = select_informative_slices(diff, max_slices=max_slices)

    slices_data = []
    for info in informative:
        idx = info["slice_index"]
        t0_pil = extract_slice_as_pil(fixed, idx)
        t1_pil = extract_slice_as_pil(registered, idx)
        diff_heatmap = get_diff_heatmap_pil(diff, idx)
        slices_data.append({
            **info,
            "t0_pil": t0_pil,
            "t1_pil": t1_pil,
            "diff_heatmap": diff_heatmap,
        })

    fixed_arr = sitk.GetArrayFromImage(fixed)
    return {
        "method": "simpleitk_3d",
        "registration": registration_method,
        "total_slices": fixed_arr.shape[0],
        "informative_slices": slices_data,
        "fixed_volume": fixed,
        "registered_volume": registered,
        "diff_volume": diff,
        "transform": transform,
    }
