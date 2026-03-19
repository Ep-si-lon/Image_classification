# 🖼️ Image Classifier & File Organizer

A Python pipeline that classifies images using a **pre-trained ResNet18** (ImageNet) and automatically organises them into labelled sub-folders.

---

## 📁 Project Structure

```
image_classifier_organizer/
├── main.py                  # Entry point & CLI
├── classifier.py            # ResNet18 model + inference
├── class_name_cleaner.py    # Raw label → clean folder name
├── dataset_loader.py        # CIFAR-10 sample downloader
├── organizer.py             # File copy/move + folder creation
├── reporter.py              # Summary report printer
├── imagenet_labels.py       # All 1,000 ImageNet class names
└── requirements.txt
```

---

## ⚡ Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> First run downloads ResNet18 weights (~45 MB) and CIFAR-10 test set (~170 MB) automatically.

### 2. Run with auto-downloaded CIFAR-10 images

```bash
python main.py
```

This downloads 50 CIFAR-10 test images → classifies each → copies them into `organized_output/`.

### 3. Classify your own images

```bash
python main.py --input /path/to/your/images
```

### 4. All CLI options

| Flag        | Default              | Description                                            |
|-------------|----------------------|--------------------------------------------------------|
| `--input`   | *(auto CIFAR-10)*    | Folder of images to classify                           |
| `--output`  | `organized_output`   | Root folder for the organised sub-folders              |
| `--samples` | `50`                 | Number of CIFAR-10 samples to download (if no --input) |
| `--copy`    | `False`              | Copy images instead of moving them (safe mode)         |

**Examples:**
```bash
# Download 100 CIFAR-10 samples, copy (don't move) to my_output/
python main.py --samples 100 --output my_output --copy

# Use your own folder
python main.py --input ~/Pictures/vacation --output organized_output --copy
```

---

## 🧠 How It Works

```
Input images
    │
    ▼
[dataset_loader]  ──  Downloads CIFAR-10 test images (if no --input)
    │
    ▼
[classifier]      ──  Loads pre-trained ResNet18 (ImageNet)
                      Runs each image through the model
                      Returns top-1 prediction index
    │
    ▼
[imagenet_labels] ──  Maps index → raw label (e.g. "golden_retriever")
    │
    ▼
[class_name_cleaner] ─  Cleans the label → folder-safe name (e.g. "dog")
    │
    ▼
[organizer]       ──  Creates organized_output/<class_name>/
                      Copies or moves the image there
    │
    ▼
[reporter]        ──  Prints summary table
```

---

## 📂 Example Output

```
organized_output/
├── dog/
│   ├── dog_00002.jpg
│   └── dog_00018.jpg
├── bird/
│   ├── bird_00001.jpg
│   └── bird_00007.jpg
├── car/
│   └── car_00004.jpg
├── aircraft/
│   └── airplane_00003.jpg
└── cat/
    └── cat_00005.jpg
```

**Summary report:**

```
════════════════════════════════════════════════════════════
  📂  IMAGE CLASSIFIER & ORGANISER — SUMMARY REPORT
════════════════════════════════════════════════════════════
  Total images processed : 50
  Action                 : Moved
  Output root            : /home/user/organized_output
  Unique classes found   : 8
────────────────────────────────────────────────────────────
  Class                          Count   Sub-folder
────────────────────────────────────────────────────────────
  dog                               12   organized_output/dog
  bird                               9   organized_output/bird
  car                                8   organized_output/car
  aircraft                           7   organized_output/aircraft
  cat                                5   organized_output/cat
  horse                              4   organized_output/horse
  truck                              3   organized_output/truck
  ship                               2   organized_output/ship
════════════════════════════════════════════════════════════
  ✅  All 50 image(s) have been moved successfully.
════════════════════════════════════════════════════════════
```

---

## 🔧 Extending the Project

**Add more class name mappings:**
Edit `OVERRIDE_MAP` in `class_name_cleaner.py`.

**Swap the model:**
In `classifier.py`, replace `resnet18` with any torchvision model:
```python
# MobileNetV2 (lighter, faster)
self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
```

**Use top-k predictions instead of top-1:**
In `classifier.py`, change `argmax` to `topk`:
```python
top_k = probabilities.topk(3, dim=1)
```

---

## 📋 Requirements

- Python 3.10+
- PyTorch 2.0+
- torchvision 0.15+
- Pillow 9.0+
