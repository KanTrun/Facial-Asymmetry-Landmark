#!/usr/bin/env python3
"""Fix WFLW labels: 209 columns -> 205 columns"""
import sys
from pathlib import Path

if len(sys.argv) != 2:
    print("Usage: python fix_labels.py /path/to/processed")
    sys.exit(1)

processed_root = Path(sys.argv[1])

print("="*80)
print("LABEL FIXING SCRIPT - DETAILED MODE")
print("="*80)

fixed = 0
skipped_correct = 0
errors = 0

for split in ['train', 'val', 'test']:
    label_dir = processed_root / split / 'labels'

    if not label_dir.exists():
        print(f"⚠️  Directory not found: {label_dir}")
        continue

    print(f"\n📂 Processing {split}/labels...")
    split_fixed = 0
    split_checked = 0

    for label_file in label_dir.glob('*.txt'):
        with open(label_file) as f:
            line = f.read().strip()

        vals = line.split()
        split_checked += 1

        if len(vals) == 209:
            print(f"\n🔧 Fixing {label_file.name} ({len(vals)} -> 205 cols)")

            # Fix: class + (x y v)*68, skip every 4th value
            class_id = vals[0]
            coords = []

            idx = 1
            while idx + 2 < len(vals):
                coords.extend(vals[idx:idx+3])  # x, y, v
                idx += 4  # Skip extra value

            fixed_line = f"{class_id} {' '.join(coords)}\n"

            if len(fixed_line.split()) == 205:
                # Show before/after
                print(f"   Before: {' '.join(vals[:15])}... (total: {len(vals)})")
                print(f"   After:  {' '.join(fixed_line.split()[:15])}... (total: {len(fixed_line.split())})")

                with open(label_file, 'w') as f:
                    f.write(fixed_line)
                fixed += 1
                split_fixed += 1
            else:
                print(f"❌ ERROR: {label_file.name} -> {len(fixed_line.split())} columns instead of 205")
                errors += 1
        elif len(vals) == 205:
            skipped_correct += 1
        else:
            print(f"⚠️  Unexpected column count in {label_file.name}: {len(vals)} columns")
            errors += 1

    print(f"   ✅ {split}: Checked {split_checked} files, fixed {split_fixed}")

print("\n" + "="*80)
print("FINAL SUMMARY:")
print(f"  Total files checked: {fixed + skipped_correct + errors}")
print(f"  ✅ Already correct (205 cols): {skipped_correct}")
print(f"  🔧 Fixed (209 -> 205): {fixed}")
print(f"  ❌ Errors/unexpected: {errors}")
print("="*80)
