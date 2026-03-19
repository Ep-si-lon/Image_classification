"""
dataset_loader.py
-----------------
Downloads a subset of the CIFAR-10 *test* split and saves the images as
individual JPEG files inside a local directory (default: 'input_images/').

Why CIFAR-10?
  • It is built into torchvision – no manual download link required.
  • 10 diverse classes (airplane, car, bird, cat, deer, dog, frog,
    horse, ship, truck) provide a nice variety for the organiser demo.
  • torchvision handles the download and caching automatically.

Note on classifier accuracy:
  CIFAR-10 images are 32×32 pixels, which is quite small for a model
  trained on 224×224 ImageNet images.  The ResNet18 predictions will
  therefore be in *ImageNet vocabulary* (e.g. "labrador_retriever" for a
  CIFAR dog), not CIFAR labels.  That is expected and intentional – the
  demo shows how the organiser maps those raw predictions to clean names.

Public API
----------
  input_dir = prepare_cifar10_samples(n_samples=50, save_dir="input_images")
"""

from pathlib import Path
from torchvision.datasets import CIFAR10
from PIL import Image


# CIFAR-10 human-readable class names (index → name)
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def prepare_cifar10_samples(
    n_samples: int  = 50,
    save_dir : str  = "input_images",
    root_dir : str  = ".cifar10_cache",
) -> Path:
    """
    Download the CIFAR-10 test set and save the first *n_samples* images
    as JPEG files in *save_dir*.

    Parameters
    ----------
    n_samples : int
        How many images to extract (max 10 000 – the test-set size).
    save_dir  : str
        Folder where the JPEG files will be written.
    root_dir  : str
        Cache folder for the raw CIFAR-10 binary files.

    Returns
    -------
    Path
        The *save_dir* path (ready to pass as --input to main.py).
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    # ── Download CIFAR-10 test split ──────────
    # torchvision downloads ~170 MB on the first run; cached thereafter.
    print("[DatasetLoader] Downloading / loading CIFAR-10 test split…")
    dataset = CIFAR10(
        root     = root_dir,
        train    = False,   # use the test split (10 000 images)
        download = True,
    )

    # ── Save as JPEG files ────────────────────
    n_samples = min(n_samples, len(dataset))
    print(f"[DatasetLoader] Saving {n_samples} images to '{save_path}/'…")

    for idx in range(n_samples):
        pil_image, label_idx  = dataset[idx]          # PIL Image, int
        class_name = CIFAR10_CLASSES[label_idx]        # e.g. "dog"
        file_name  = f"{class_name}_{idx:05d}.jpg"     # e.g. "dog_00042.jpg"
        file_path  = save_path / file_name

        # Only write if not already present (re-run safety)
        if not file_path.exists():
            # CIFAR-10 images are tiny (32×32); upscale a little for visibility
            pil_image = pil_image.resize((128, 128), Image.BICUBIC)
            pil_image.save(file_path, format="JPEG", quality=90)

    print(f"[DatasetLoader] Done. {n_samples} images ready in '{save_path}/'")
    return save_path
