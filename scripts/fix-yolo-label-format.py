"""
Fix YOLO Pose Label Format
===========================

YOLO11s-pose expects:
class_id x_center y_center width height x1 y1 v1 ... x68 y68 v68

Current format (205 columns):
class_id x1 y1 v1 ... x68 y68 v68

Expected format (209 columns):
class_id x_center y_center width height x1 y1 v1 ... x68 y68 v68

This script computes bounding box from keypoints and inserts it.
"""

import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm


def compute_bbox_from_keypoints(keypoints):
    """
    Compute normalized bounding box from keypoints.

    Args:
        keypoints: numpy array of shape (68, 2) with normalized coords

    Returns:
        (x_center, y_center, width, height) in normalized coordinates
    """
    # Get visible keypoints only (exclude any zeros)
    valid_kpts = keypoints[np.all(keypoints > 0, axis=1)]

    if len(valid_kpts) == 0:
        # Fallback: use all keypoints
        valid_kpts = keypoints

    x_min = valid_kpts[:, 0].min()
    y_min = valid_kpts[:, 1].min()
    x_max = valid_kpts[:, 0].max()
    y_max = valid_kpts[:, 1].max()

    # Add 5% padding
    width = (x_max - x_min) * 1.05
    height = (y_max - y_min) * 1.05

    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2

    # Clamp to [0, 1]
    x_center = np.clip(x_center, 0, 1)
    y_center = np.clip(y_center, 0, 1)
    width = np.clip(width, 0, 1)
    height = np.clip(height, 0, 1)

    return x_center, y_center, width, height


def fix_label_file(label_path):
    """
    Fix a single label file.

    Returns:
        'fixed', 'ok', or 'error'
    """
    try:
        with open(label_path) as f:
            line = f.read().strip()

        if not line:
            return 'error'

        vals = line.split()

        # Check current format
        if len(vals) == 205:
            # Format: class_id x1 y1 v1 ... x68 y68 v68
            class_id = vals[0]

            # Extract keypoints (68 points × 3 values)
            kpt_data = np.array(vals[1:], dtype=float).reshape(68, 3)
            coords = kpt_data[:, :2]  # x, y only
            visibility = kpt_data[:, 2]  # v values

            # Compute bounding box
            x_c, y_c, w, h = compute_bbox_from_keypoints(coords)

            # Build new format: class bbox keypoints
            new_vals = [class_id, f"{x_c:.6f}", f"{y_c:.6f}", f"{w:.6f}", f"{h:.6f}"]

            # Add keypoints back
            for i in range(68):
                new_vals.extend([
                    f"{coords[i, 0]:.6f}",
                    f"{coords[i, 1]:.6f}",
                    f"{visibility[i]:.1f}"
                ])

            # Verify
            if len(new_vals) != 209:
                print(f"Error: Generated {len(new_vals)} columns instead of 209")
                return 'error'

            # Write fixed label
            with open(label_path, 'w') as f:
                f.write(' '.join(new_vals) + '\n')

            return 'fixed'

        elif len(vals) == 209:
            # Already correct format
            return 'ok'

        elif len(vals) == 137:
            # Missing visibility values (old format)
            print(f"\n⚠️  {label_path.name}: 137 columns (missing visibility)")
            return 'error'

        else:
            print(f"\n⚠️  {label_path.name}: {len(vals)} columns (unexpected)")
            return 'error'

    except Exception as e:
        print(f"\n❌ {label_path.name}: {e}")
        return 'error'


def main():
    # Detect if running in Colab or local
    if len(sys.argv) > 1:
        project_root = Path(sys.argv[1])
    else:
        # Try common paths
        colab_path = Path('/content/drive/MyDrive/CV_Project_Facial_Landmarks')
        local_path = Path(__file__).parent.parent

        project_root = colab_path if colab_path.exists() else local_path

    processed_dir = project_root / 'processed'

    if not processed_dir.exists():
        print(f"❌ Processed directory not found: {processed_dir}")
        sys.exit(1)

    print("=" * 60)
    print("🔧 YOLO Label Format Fix: 205 → 209 columns")
    print("=" * 60)
    print(f"📁 Project root: {project_root}")
    print()

    stats = {'fixed': 0, 'ok': 0, 'errors': 0}

    for split in ['train', 'val', 'test']:
        label_dir = processed_dir / split / 'labels'

        if not label_dir.exists():
            print(f"⚠️  {split}: Directory not found, skipping")
            continue

        label_files = list(label_dir.glob('*.txt'))
        print(f"📁 {split}: Found {len(label_files)} labels")

        for label_file in tqdm(label_files, desc=f"Fixing {split}", unit="file"):
            result = fix_label_file(label_file)
            stats[result] += 1

    print("\n" + "=" * 60)
    print(f"✅ Fixed: {stats['fixed']} files (205 → 209 cols)")
    print(f"✅ Already OK: {stats['ok']} files (209 cols)")
    print(f"❌ Errors: {stats['errors']} files")
    print("=" * 60)

    if stats['fixed'] > 0:
        print("\n🎉 Labels fixed! Now delete cache and retry training.")
        print("\n💡 Next steps:")
        print("   1. Delete cache: rm processed/*/labels.cache")
        print("   2. Rerun training cell in notebook")

    if stats['errors'] > 0:
        print(f"\n⚠️  {stats['errors']} files had errors. Check logs above.")


if __name__ == '__main__':
    main()
