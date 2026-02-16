#!/usr/bin/env python3
"""
EMERGENCY FIX: Correct ALL WFLW labels from 209 columns to 205 columns
Pattern: Skip every 4th value (extra bbox coordinate from WFLW format)
"""
import sys
from pathlib import Path
from tqdm import tqdm

# For Colab compatibility
if 'PROJECT_ROOT' in locals():
    processed_root = Path(f"{PROJECT_ROOT}/processed")
else:
    processed_root = Path("/content/drive/MyDrive/CV_Project_Facial_Landmarks/processed")

print("="*80)
print("🚨 EMERGENCY WFLW LABEL FIX: 209 → 205 columns")
print("="*80)
print(f"📂 Processing: {processed_root}\n")

if not processed_root.exists():
    print(f"❌ ERROR: {processed_root} not found!")
    sys.exit(1)

# Track statistics
stats = {
    'total_checked': 0,
    'wflw_found': 0,
    'fixed_209': 0,
    'already_205': 0,
    'errors': 0
}

# Process each split
for split in ['train', 'val', 'test']:
    label_dir = processed_root / split / 'labels'

    if not label_dir.exists():
        print(f"⚠️  {split}/labels not found, skipping...")
        continue

    print(f"\n📁 Processing {split}/labels...")

    # Find ALL WFLW files
    wflw_files = list(label_dir.glob('wflw_*.txt'))

    if not wflw_files:
        print(f"   ℹ️  No WFLW files in {split}")
        continue

    print(f"   Found {len(wflw_files)} WFLW label files")

    # Process with progress bar
    for label_file in tqdm(wflw_files, desc=f"   Fixing {split}", unit="file"):
        stats['total_checked'] += 1
        stats['wflw_found'] += 1

        try:
            # Read current label
            with open(label_file) as f:
                line = f.read().strip()

            vals = line.split()
            col_count = len(vals)

            if col_count == 209:
                # FIX: class + (x y v)*68, skip every 4th value
                class_id = vals[0]
                coords = []

                idx = 1
                while idx + 2 < len(vals):
                    # Take x, y, v (skip 4th value)
                    coords.extend(vals[idx:idx+3])
                    idx += 4  # Move to next keypoint (skip bbox value)

                # Reconstruct line
                fixed_line = f"{class_id} {' '.join(coords)}\n"

                # Verify fix
                if len(fixed_line.split()) == 205:
                    with open(label_file, 'w') as f:
                        f.write(fixed_line)
                    stats['fixed_209'] += 1
                else:
                    print(f"\n   ❌ ERROR: {label_file.name} -> {len(fixed_line.split())} cols instead of 205")
                    stats['errors'] += 1

            elif col_count == 205:
                stats['already_205'] += 1

            else:
                print(f"\n   ⚠️  Unexpected: {label_file.name} has {col_count} columns")
                stats['errors'] += 1

        except Exception as e:
            print(f"\n   ❌ ERROR processing {label_file.name}: {e}")
            stats['errors'] += 1

# Final report
print("\n" + "="*80)
print("📊 FIX SUMMARY")
print("="*80)
print(f"Total files checked: {stats['total_checked']}")
print(f"  WFLW files found: {stats['wflw_found']}")
print(f"  ✅ Already correct (205 cols): {stats['already_205']}")
print(f"  🔧 Fixed (209 → 205): {stats['fixed_209']}")
print(f"  ❌ Errors: {stats['errors']}")
print("="*80)

if stats['fixed_209'] > 0:
    print(f"\n✅ SUCCESS: Fixed {stats['fixed_209']} WFLW label files!")
    print("👉 NOW delete runtime and restart training from Cell 1")
elif stats['already_205'] == stats['wflw_found']:
    print("\n✅ All WFLW labels already correct (205 columns)")
    print("⚠️  If training still fails, this may be a different issue")
else:
    print("\n⚠️  WARNING: No fixes applied, but some files may still be wrong")
    print(f"   Errors encountered: {stats['errors']}")

print("\n" + "="*80)
