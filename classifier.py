"""
classifier.py
-------------
Handles model loading and single-image inference using a pre-trained
ResNet18 (ImageNet weights) from torchvision.

Public API:
  classifier = ImageClassifier()
  label      = classifier.predict(image_path)   # returns a clean string like "dog"
"""

import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

from class_name_cleaner import clean_class_name
from imagenet_labels     import IMAGENET_LABELS


# ─────────────────────────────────────────────
# Standard ImageNet pre-processing transforms
# ─────────────────────────────────────────────
_IMAGENET_TRANSFORMS = transforms.Compose([
    transforms.Resize(256),              # resize shorter side to 256
    transforms.CenterCrop(224),          # crop to 224×224 (ResNet input size)
    transforms.ToTensor(),               # HWC uint8 → CHW float [0,1]
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],      # ImageNet mean per channel
        std =[0.229, 0.224, 0.225],      # ImageNet std  per channel
    ),
])


class ImageClassifier:
    """
    Wraps a pre-trained ResNet18 for single-image inference.

    Attributes
    ----------
    device : torch.device
        CPU or CUDA, auto-detected.
    model : torch.nn.Module
        Loaded ResNet18 in eval mode.
    """

    def __init__(self):
        # ── Device selection ──────────────────
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Classifier] Running on: {self.device}")

        # ── Load pre-trained ResNet18 ─────────
        # weights=IMAGENET1K_V1 downloads the official torchvision checkpoint
        # No manual training required – the model already knows 1,000 ImageNet classes.
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.model.to(self.device)
        self.model.eval()   # disable dropout / batchnorm training behaviour

    # ─────────────────────────────────────────
    def predict(self, image_path: Path | str) -> str:
        """
        Predict the top-1 ImageNet class for a single image.

        Parameters
        ----------
        image_path : Path | str
            Path to any image file (JPEG, PNG, BMP, …).

        Returns
        -------
        str
            A cleaned, human-readable class name (e.g. "dog", "car").
        """
        image_path = Path(image_path)

        # ── Load & pre-process ────────────────
        image = self._load_image(image_path)
        tensor = _IMAGENET_TRANSFORMS(image)   # shape: (3, 224, 224)
        tensor = tensor.unsqueeze(0)            # add batch dim → (1, 3, 224, 224)
        tensor = tensor.to(self.device)

        # ── Forward pass (no gradient needed) ─
        with torch.no_grad():
            logits = self.model(tensor)         # shape: (1, 1000)

        # ── Decode top-1 prediction ───────────
        probabilities  = F.softmax(logits, dim=1)
        top1_idx       = probabilities.argmax(dim=1).item()
        raw_label      = IMAGENET_LABELS[top1_idx]   # e.g. "golden_retriever, dog"
        confidence     = probabilities[0, top1_idx].item()

        clean_label = clean_class_name(raw_label)
        print(f"    [DEBUG] raw='{raw_label}'  →  clean='{clean_label}'  (conf={confidence:.2%})")
        return clean_label

    # ─────────────────────────────────────────
    @staticmethod
    def _load_image(path: Path) -> Image.Image:
        """
        Open an image file and ensure it is RGB.
        Handles grayscale, RGBA, and palette images transparently.
        """
        img = Image.open(path)
        if img.mode != "RGB":
            img = img.convert("RGB")
        return img
