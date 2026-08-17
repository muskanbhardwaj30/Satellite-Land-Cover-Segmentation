"""
dataset.py
==========
Data loading, preprocessing, augmentation, and tf.data pipeline
construction for the land cover segmentation project — adapted to read
directly from the **DeepGlobe Land Cover Classification Dataset**
(Kaggle: balraj98/deepglobe-land-cover-classification-dataset).

Expected folder layout (the raw Kaggle extraction, used as-is):

    <split_dir>/<id>_sat.jpg    # RGB satellite tile
    <split_dir>/<id>_mask.png   # RGB color-coded label mask

where <split_dir> is whatever you point config.TRAIN_IMAGE_DIR /
config.TRAIN_MASK_DIR (and the val/test equivalents) at. DeepGlobe ships
the satellite image and mask side by side in the *same* folder per split
(train/, valid/, test/), so it is perfectly fine — and expected — for
the image dir and mask dir of a given split to point at the exact same
path; pairing is done purely by filename, not by directory structure.

DeepGlobe ships 7 RGB-coded classes. This module automatically converts
them into this project's 5 integer classes (config.CLASS_NAMES) on read,
so every downstream file (model.py, losses.py, metrics.py, train.py,
predict.py, evaluate.py, change_detection.py, visualization.py) keeps
working with plain integer label masks exactly as before, with zero
changes required outside this file:

    DeepGlobe class      RGB color            ->  Project class
    ----------------     ------------------       ---------------
    Unknown                (0,   0,   0)       ->  background
    Urban land              (0, 255, 255)       ->  urban
    Agriculture land        (255, 255, 0)       ->  vegetation
    Rangeland               (255, 0, 255)       ->  vegetation
    Forest land             (0, 255, 0)         ->  vegetation
    Water                   (0, 0, 255)         ->  water
    Barren land             (255, 255, 255)     ->  bare_land

Note: DeepGlobe's official valid/ and test/ splits are NOT shipped with
masks (only train/ has labels). If you point config.VAL_*/TEST_* at the
official unlabeled folders, only predict.py (inference-only) will work
on them; train.py/evaluate.py require masks and will raise a clear
FileNotFoundError if none are found. If you need labeled validation/test
data, either carve a split out of train/ yourself (see
split_dataset_if_needed below), or use one of the community re-split
versions of this dataset that provide masks for all three folders.
"""

import os
import glob
import numpy as np
import cv2
import tensorflow as tf
from sklearn.model_selection import train_test_split

import config

try:
    import rasterio
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False


# --------------------------------------------------------------------------
# DEEPGLOBE CLASS PALETTE AND MAPPING TO THIS PROJECT'S 5 CLASSES
# --------------------------------------------------------------------------
# Fixed RGB colors used by DeepGlobe mask PNGs.
DEEPGLOBE_PALETTE = {
    "unknown":          (0, 0, 0),
    "urban_land":       (0, 255, 255),
    "agriculture_land": (255, 255, 0),
    "rangeland":        (255, 0, 255),
    "forest_land":      (0, 255, 0),
    "water":            (0, 0, 255),
    "barren_land":      (255, 255, 255),
}

# Merge rule required by this project: Agriculture + Rangeland + Forest -> vegetation.
DEEPGLOBE_TO_PROJECT_CLASS = {
    "unknown":          "background",
    "urban_land":       "urban",
    "agriculture_land": "vegetation",
    "rangeland":        "vegetation",
    "forest_land":      "vegetation",
    "water":            "water",
    "barren_land":      "bare_land",
}

_DEEPGLOBE_LUT = None  # lazily built 256^3 lookup table, cached after first build


def _build_deepglobe_lut() -> np.ndarray:
    """
    Build (once) a 256x256x256 uint8 lookup table mapping every possible
    RGB color to this project's integer class id. Any color not in the
    DeepGlobe palette (e.g. stray anti-aliased edge pixels) defaults to
    'background', which is a safe, conservative fallback.

    Using a full LUT makes RGB->label conversion a single fancy-index
    operation, so it stays fast even on DeepGlobe's large 2448x2448 tiles.

    Returns:
        np.ndarray of shape (256, 256, 256), dtype uint8.
    """
    global _DEEPGLOBE_LUT
    if _DEEPGLOBE_LUT is not None:
        return _DEEPGLOBE_LUT

    lut = np.zeros((256, 256, 256), dtype=np.uint8)  # default: background (0)
    for deepglobe_name, rgb in DEEPGLOBE_PALETTE.items():
        project_class_name = DEEPGLOBE_TO_PROJECT_CLASS[deepglobe_name]
        class_id = config.CLASS_NAMES.index(project_class_name)
        lut[rgb[0], rgb[1], rgb[2]] = class_id

    _DEEPGLOBE_LUT = lut
    return lut


def rgb_mask_to_label(mask_rgb: np.ndarray) -> np.ndarray:
    """
    Convert a DeepGlobe RGB color-coded mask into this project's integer
    label mask using the fixed palette / merge rule above.

    Args:
        mask_rgb: (H, W, 3) uint8 RGB mask as shipped by DeepGlobe.

    Returns:
        (H, W) uint8 integer label mask, values in [0, config.NUM_CLASSES-1].
    """
    lut = _build_deepglobe_lut()
    return lut[mask_rgb[..., 0], mask_rgb[..., 1], mask_rgb[..., 2]]


# --------------------------------------------------------------------------
# LOW LEVEL IO
# --------------------------------------------------------------------------
def _read_image(path: str) -> np.ndarray:
    """
    Read a satellite image tile (DeepGlobe '*_sat.jpg') as an RGB uint8
    numpy array. Supports plain jpg/png via OpenCV and GeoTIFF via
    rasterio when available (kept for compatibility with other
    georeferenced sources beyond DeepGlobe).

    Args:
        path: Full path to the image file.

    Returns:
        np.ndarray of shape (H, W, 3), dtype uint8.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext in (".tif", ".tiff") and RASTERIO_AVAILABLE:
        with rasterio.open(path) as src:
            bands = min(3, src.count)
            arr = src.read(list(range(1, bands + 1)))          # (C, H, W)
            arr = np.transpose(arr, (1, 2, 0))                 # (H, W, C)
            if arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=-1)
            arr = arr.astype(np.float32)
            arr_min, arr_max = arr.min(), arr.max()
            if arr_max > arr_min:
                arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
            return arr.astype(np.uint8)

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _read_mask(path: str) -> np.ndarray:
    """
    Read a segmentation mask and return it as this project's integer
    label array (0..NUM_CLASSES-1).

    DeepGlobe masks ('*_mask.png') are RGB color-coded images with 7
    fixed colors; these are converted automatically via
    rgb_mask_to_label(). Single-band GeoTIFF masks (legacy / non-DeepGlobe
    sources) are still read directly as integer labels for backward
    compatibility.

    Args:
        path: Full path to the mask file.

    Returns:
        np.ndarray of shape (H, W), dtype uint8, values in
        [0, config.NUM_CLASSES - 1].
    """
    ext = os.path.splitext(path)[1].lower()

    if ext in (".tif", ".tiff") and RASTERIO_AVAILABLE:
        # Legacy path: assumes the GeoTIFF already stores integer labels.
        with rasterio.open(path) as src:
            mask = src.read(1)
        return mask.astype(np.uint8)

    mask_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if mask_bgr is None:
        raise FileNotFoundError(f"Could not read mask at: {path}")
    mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
    return rgb_mask_to_label(mask_rgb)


# --------------------------------------------------------------------------
# PREPROCESSING
# --------------------------------------------------------------------------
def resize_image(image: np.ndarray, target_size=(config.IMAGE_HEIGHT, config.IMAGE_WIDTH)) -> np.ndarray:
    """Resize an image with bilinear interpolation (smooth, good for RGB)."""
    return cv2.resize(image, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)


def resize_mask(mask: np.ndarray, target_size=(config.IMAGE_HEIGHT, config.IMAGE_WIDTH)) -> np.ndarray:
    """Resize a mask with nearest-neighbour interpolation (preserves labels)."""
    return cv2.resize(mask, (target_size[1], target_size[0]), interpolation=cv2.INTER_NEAREST)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Scale uint8 image [0,255] to float32 [0,1]."""
    return image.astype(np.float32) / 255.0


def one_hot_encode_mask(mask: np.ndarray, num_classes: int = config.NUM_CLASSES) -> np.ndarray:
    """
    Convert an integer label mask (H, W) into a one-hot mask (H, W, C).

    Args:
        mask: Integer label mask.
        num_classes: Number of segmentation classes.

    Returns:
        One-hot float32 array of shape (H, W, num_classes).
    """
    return tf.keras.utils.to_categorical(mask, num_classes=num_classes).astype(np.float32)


def preprocess_pair(image_path: str, mask_path: str, augment: bool = False):
    """
    Full preprocessing pipeline for one (image, mask) pair: read
    (converting DeepGlobe's RGB mask to integer labels along the way),
    resize, optionally augment, normalize, and one-hot encode.

    Args:
        image_path: Path to the '*_sat.jpg' RGB image.
        mask_path: Path to the '*_mask.png' DeepGlobe color mask.
        augment: Whether to apply light random augmentation.

    Returns:
        (image, mask) tuple ready to feed into the model. image has shape
        (H, W, 3) float32 in [0,1]; mask has shape (H, W, NUM_CLASSES) if
        config.USE_CATEGORICAL else (H, W, 1) float32 in {0,1}.
    """
    image = _read_image(image_path)
    mask = _read_mask(mask_path)

    image = resize_image(image)
    mask = resize_mask(mask)

    if augment:
        image, mask = _augment(image, mask)

    image = normalize_image(image)

    if config.USE_CATEGORICAL:
        mask = one_hot_encode_mask(mask)
    else:
        mask = (mask > 0).astype(np.float32)[..., np.newaxis]

    return image, mask


def _augment(image: np.ndarray, mask: np.ndarray):
    """
    Apply simple, label-safe augmentations: horizontal/vertical flip and
    90-degree rotation. Both image and mask receive identical geometric
    transforms so pixel-label alignment is preserved.
    """
    if np.random.rand() > 0.5:
        image = np.fliplr(image)
        mask = np.fliplr(mask)
    if np.random.rand() > 0.5:
        image = np.flipud(image)
        mask = np.flipud(mask)
    if np.random.rand() > 0.5:
        k = np.random.choice([1, 2, 3])
        image = np.rot90(image, k)
        mask = np.rot90(mask, k)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


# --------------------------------------------------------------------------
# FILE DISCOVERY (DeepGlobe '*_sat.jpg' / '*_mask.png' naming convention)
# --------------------------------------------------------------------------
def _list_paired_files(image_dir: str, mask_dir: str):
    """
    Find matching (image, mask) file pairs using DeepGlobe's naming
    convention: an image named '<id>_sat.jpg' pairs with a mask named
    '<id>_mask.png'. The two files are typically in the *same* folder
    for DeepGlobe (train/, valid/, test/), so image_dir and mask_dir may
    safely be identical — the mask is looked up in mask_dir first, then
    in image_dir, so both same-folder and split-folder layouts work.

    Args:
        image_dir: Directory containing '*_sat.jpg' satellite tiles.
        mask_dir: Directory containing '*_mask.png' label masks
            (may be the same directory as image_dir).

    Returns:
        List of (image_path, mask_path) tuples.

    Raises:
        FileNotFoundError: if a '*_sat.jpg' tile has no matching mask in
            either mask_dir or image_dir. This is expected/normal for
            DeepGlobe's official valid/ and test/ folders, which ship
            without masks — use predict.py (not train.py/evaluate.py) on
            those.
    """
    sat_paths = sorted(glob.glob(os.path.join(image_dir, "*_sat.jpg")))

    pairs = []
    for sat_path in sat_paths:
        filename = os.path.basename(sat_path)
        if not filename.endswith("_sat.jpg"):
            continue
        sample_id = filename[: -len("_sat.jpg")]
        mask_filename = f"{sample_id}_mask.png"

        candidate_in_mask_dir = os.path.join(mask_dir, mask_filename)
        candidate_in_image_dir = os.path.join(image_dir, mask_filename)

        if os.path.exists(candidate_in_mask_dir):
            pairs.append((sat_path, candidate_in_mask_dir))
        elif os.path.exists(candidate_in_image_dir):
            pairs.append((sat_path, candidate_in_image_dir))
        else:
            raise FileNotFoundError(
                f"No DeepGlobe mask found for image '{sat_path}'. "
                f"Expected '{mask_filename}' inside '{mask_dir}' (or '{image_dir}'). "
                f"Note: DeepGlobe's official valid/ and test/ folders ship without "
                f"masks — use predict.py for inference-only on those splits."
            )
    return pairs


# --------------------------------------------------------------------------
# TF.DATA PIPELINE
# --------------------------------------------------------------------------
def _tf_wrapper(image_path, mask_path, augment):
    """Wrap the numpy preprocessing function for use inside tf.data."""
    def _py_fn(img_p, msk_p):
        img_p = img_p.numpy().decode("utf-8")
        msk_p = msk_p.numpy().decode("utf-8")
        image, mask = preprocess_pair(img_p, msk_p, augment=augment)
        return image, mask

    image, mask = tf.py_function(
        func=_py_fn, inp=[image_path, mask_path], Tout=[tf.float32, tf.float32]
    )
    mask_channels = config.NUM_CLASSES if config.USE_CATEGORICAL else 1
    image.set_shape([config.IMAGE_HEIGHT, config.IMAGE_WIDTH, config.IMAGE_CHANNELS])
    mask.set_shape([config.IMAGE_HEIGHT, config.IMAGE_WIDTH, mask_channels])
    return image, mask


def build_dataset(image_dir: str, mask_dir: str, batch_size: int = config.BATCH_SIZE,
                   augment: bool = False, shuffle: bool = False) -> tf.data.Dataset:
    """
    Build a batched, prefetching tf.data.Dataset from a directory of
    DeepGlobe '*_sat.jpg' / '*_mask.png' pairs.

    Args:
        image_dir: Directory containing '*_sat.jpg' tiles.
        mask_dir: Directory containing '*_mask.png' masks (may be the
            same directory as image_dir, as in the raw DeepGlobe layout).
        batch_size: Batch size.
        augment: Apply random augmentation (use only for training data).
        shuffle: Shuffle file order every epoch (use only for training data).

    Returns:
        A tf.data.Dataset yielding (image_batch, mask_batch).
    """
    pairs = _list_paired_files(image_dir, mask_dir)
    if not pairs:
        raise ValueError(
            f"No '*_sat.jpg' / '*_mask.png' pairs found in '{image_dir}' / '{mask_dir}'. "
            f"Populate these folders with the DeepGlobe dataset before building "
            f"the dataset (see README.md -> Dataset section)."
        )

    image_paths = [p[0] for p in pairs]
    mask_paths = [p[1] for p in pairs]

    ds = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(pairs), seed=config.RANDOM_SEED, reshuffle_each_iteration=True)

    ds = ds.map(lambda i, m: _tf_wrapper(i, m, augment), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def split_dataset_if_needed():
    """
    Convenience utility: if the user only populated data/raw with a flat
    DeepGlobe-style folder (id_sat.jpg + id_mask.png together), this
    function performs a train/val/test split and copies files into the
    expected data/train|val|test structure. Safe to call multiple times;
    it skips work if the split already exists.

    Not needed if you point config.TRAIN_IMAGE_DIR/TRAIN_MASK_DIR etc.
    directly at DeepGlobe's own train/valid/test folders.
    """
    import shutil

    if os.listdir(config.TRAIN_IMAGE_DIR):
        print("Train/val/test split already exists. Skipping split.")
        return

    raw_image_dir = os.path.join(config.RAW_DATA_DIR, "images")
    raw_mask_dir = os.path.join(config.RAW_DATA_DIR, "masks")
    if not os.path.isdir(raw_image_dir):
        print(f"No raw data found at '{raw_image_dir}'. Nothing to split.")
        return

    pairs = _list_paired_files(raw_image_dir, raw_mask_dir)
    train_pairs, temp_pairs = train_test_split(
        pairs, test_size=(config.VALIDATION_SPLIT + config.TEST_SPLIT),
        random_state=config.RANDOM_SEED,
    )
    relative_test_size = config.TEST_SPLIT / (config.VALIDATION_SPLIT + config.TEST_SPLIT)
    val_pairs, test_pairs = train_test_split(
        temp_pairs, test_size=relative_test_size, random_state=config.RANDOM_SEED
    )

    split_map = {
        "train": (train_pairs, config.TRAIN_IMAGE_DIR, config.TRAIN_MASK_DIR),
        "val": (val_pairs, config.VAL_IMAGE_DIR, config.VAL_MASK_DIR),
        "test": (test_pairs, config.TEST_IMAGE_DIR, config.TEST_MASK_DIR),
    }

    for split_name, (split_pairs, img_dst, mask_dst) in split_map.items():
        for img_path, mask_path in split_pairs:
            shutil.copy(img_path, os.path.join(img_dst, os.path.basename(img_path)))
            shutil.copy(mask_path, os.path.join(mask_dst, os.path.basename(mask_path)))
        print(f"{split_name}: {len(split_pairs)} samples")