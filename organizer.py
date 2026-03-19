"""
organizer.py
------------
Handles all file-system operations for the classifier pipeline.

Responsibilities:
  • Create output sub-folders on demand (organised_output/<class_name>/).
  • Copy or move each image into the correct sub-folder.
  • Resolve naming conflicts by appending a numeric suffix.

Public API
----------
  organizer = FileOrganizer(output_root="organized_output", copy_mode=False)
  dest_path  = organizer.organise(src_path, predicted_class)
"""

import shutil
from pathlib import Path


class FileOrganizer:
    """
    Copies (or moves) images into sub-folders named after their predicted class.

    Parameters
    ----------
    output_root : str | Path
        Root directory where class sub-folders will be created.
        Created automatically if it does not exist.
    copy_mode : bool
        If True  → copy the file (original is preserved).
        If False → move the file (original is removed). Default: False.
    """

    def __init__(self, output_root: str | Path = "organized_output", copy_mode: bool = False):
        self.output_root = Path(output_root)
        self.copy_mode   = copy_mode

        # Create the root output folder if needed
        self.output_root.mkdir(parents=True, exist_ok=True)

    # ─────────────────────────────────────────
    def organise(self, src_path: Path | str, class_name: str) -> Path:
        """
        Copy or move *src_path* into output_root/<class_name>/.

        Parameters
        ----------
        src_path   : Path | str  – source image file.
        class_name : str         – predicted class (folder name to use).

        Returns
        -------
        Path
            The destination path where the file was written.
        """
        src_path = Path(src_path)

        # ── Create class sub-folder ───────────
        class_folder = self.output_root / class_name
        class_folder.mkdir(parents=True, exist_ok=True)

        # ── Resolve destination path ──────────
        # Handle filename collisions by appending _1, _2, … as needed.
        dest_path = self._unique_path(class_folder / src_path.name)

        # ── Copy or Move ──────────────────────
        if self.copy_mode:
            shutil.copy2(src_path, dest_path)   # copy2 preserves metadata
        else:
            shutil.move(str(src_path), dest_path)

        return dest_path

    # ─────────────────────────────────────────
    @staticmethod
    def _unique_path(candidate: Path) -> Path:
        """
        If *candidate* already exists, append an incrementing counter to the
        stem until a free filename is found.

        Example: if 'img.jpg' exists → try 'img_1.jpg', 'img_2.jpg', …
        """
        if not candidate.exists():
            return candidate

        stem   = candidate.stem
        suffix = candidate.suffix
        parent = candidate.parent
        counter = 1

        while True:
            new_path = parent / f"{stem}_{counter}{suffix}"
            if not new_path.exists():
                return new_path
            counter += 1
