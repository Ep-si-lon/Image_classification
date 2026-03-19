"""
main.py
-------
Entry point for the Image Classifier & File Organizer.

Flow:
  1. Load a pre-trained ResNet18 model (ImageNet weights).
  2. Download / prepare a small CIFAR-10 sample as input images.
  3. Classify every image in the input folder.
  4. Copy each image into organized_output/<predicted_class>/.
  5. Print a summary report.

Usage:
  python main.py [--input INPUT_DIR] [--output OUTPUT_DIR] [--samples N]

  If --input is omitted, the script auto-downloads N CIFAR-10 test images
  and saves them to 'input_images/' for you.
"""

import argparse
from pathlib import Path

from dataset_loader import prepare_cifar10_samples
from classifier   import ImageClassifier
from organizer    import FileOrganizer
from reporter     import print_summary


# ─────────────────────────────────────────────
# CLI argument parsing
# ─────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify images with ResNet18 and organise them into folders."
    )
    parser.add_argument(
        "--input",  type=str, default=None,
        help="Path to a folder that already contains images. "
             "If omitted, CIFAR-10 samples are downloaded automatically."
    )
    parser.add_argument(
        "--output", type=str, default="organized_output",
        help="Root folder for organised sub-folders (default: organized_output)."
    )
    parser.add_argument(
        "--samples", type=int, default=50,
        help="Number of CIFAR-10 test images to download when --input is omitted (default: 50)."
    )
    parser.add_argument(
        "--copy", action="store_true",
        help="Copy images instead of moving them (safe mode)."
    )
    return parser.parse_args()


# ─────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────
def main():
    args = parse_args()

    # ── Step 1: Resolve input folder ──────────
    if args.input:
        input_dir = Path(args.input)
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Input folder not found: {input_dir}")
        print(f"[INFO] Using existing input folder: {input_dir}")
    else:
        print(f"[INFO] No --input provided. Downloading {args.samples} CIFAR-10 samples…")
        input_dir = prepare_cifar10_samples(n_samples=args.samples, save_dir="input_images")
        print(f"[INFO] CIFAR-10 samples saved to: {input_dir}")

    # ── Step 2: Load the classifier ───────────
    print("[INFO] Loading pre-trained ResNet18 (ImageNet weights)…")
    classifier = ImageClassifier()

    # ── Step 3: Classify every image ──────────
    output_dir = Path(args.output)
    organizer  = FileOrganizer(output_root=output_dir, copy_mode=args.copy)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    image_paths      = [
        p for p in input_dir.iterdir()
        if p.suffix.lower() in image_extensions
    ]

    if not image_paths:
        print("[WARN] No images found in input folder. Exiting.")
        return

    results = []   # list of (original_path, predicted_class, destination_path)

    for img_path in image_paths:
        predicted_class = classifier.predict(img_path)
        dest_path       = organizer.organise(img_path, predicted_class)
        results.append((img_path, predicted_class, dest_path))
        print(f"  {img_path.name:<40} → [{predicted_class}]  →  {dest_path}")

    # ── Step 4: Summary ───────────────────────
    print_summary(results, output_dir, copy_mode=args.copy)


if __name__ == "__main__":
    main()
