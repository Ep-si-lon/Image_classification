"""
reporter.py
-----------
Generates and prints the final summary report after all images have been
classified and organised.

Public API
----------
  print_summary(results, output_dir, copy_mode)
"""

from pathlib import Path
from collections import Counter


def print_summary(
    results   : list[tuple[Path, str, Path]],
    output_dir: Path,
    copy_mode : bool = False,
) -> None:
    """
    Print a formatted summary of the classification + organisation run.

    Parameters
    ----------
    results    : list of (source_path, predicted_class, destination_path)
    output_dir : root folder where files were organised
    copy_mode  : whether files were copied (True) or moved (False)
    """
    action_verb = "Copied" if copy_mode else "Moved"
    total       = len(results)

    # Count images per predicted class
    class_counts = Counter(cls for _, cls, _ in results)

    # ── Header ────────────────────────────────
    print("\n" + "═" * 60)
    print("  📂  IMAGE CLASSIFIER & ORGANISER — SUMMARY REPORT")
    print("═" * 60)
    print(f"  Total images processed : {total}")
    print(f"  Action                 : {action_verb}")
    print(f"  Output root            : {output_dir.resolve()}")
    print(f"  Unique classes found   : {len(class_counts)}")
    print("─" * 60)

    # ── Per-class breakdown ───────────────────
    print(f"  {'Class':<30} {'Count':>5}   Sub-folder")
    print("─" * 60)
    for class_name, count in sorted(class_counts.items(), key=lambda x: -x[1]):
        folder = output_dir / class_name
        print(f"  {class_name:<30} {count:>5}   {folder}")

    # ── Errors / unclassified ─────────────────
    unknowns = [r for r in results if r[1] == "unknown"]
    if unknowns:
        print("─" * 60)
        print(f"  ⚠  {len(unknowns)} image(s) could not be cleanly classified → 'unknown/' folder")

    print("═" * 60)
    print(f"  ✅  All {total} image(s) have been {action_verb.lower()} successfully.")
    print("═" * 60 + "\n")
