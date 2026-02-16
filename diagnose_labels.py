#!/usr/bin/env python3
"""Comprehensive label diagnosis to find 209-column labels"""
import sys
from pathlib import Path
from collections import defaultdict

if len(sys.argv) != 2:
    print("Usage: python diagnose_labels.py /path/to/processed")
    sys.exit(1)

processed_root = Path(sys.argv[1])

print("="*80)
print("COMPREHENSIVE LABEL DIAGNOSIS")
print("="*80)

# 1. Check specific problem files mentioned in error
print("\n1. CHECKING SPECIFIC PROBLEM FILES FROM YOLO ERROR:")
print("-"*80)
problem_files = [
    'wflw_9_Press_Conference_Press_Conference_9_709.txt',
    'wflw_9_Press_Conference_Press_Conference_9_884.txt',
]

for problem_file in problem_files:
    for split in ['train', 'val', 'test']:
        label_path = processed_root / split / 'labels' / problem_file
        if label_path.exists():
            with open(label_path) as f:
                content = f.read().strip()

            vals = content.split()
            print(f"\n📄 {split}/{problem_file}")
            print(f"   Total columns: {len(vals)}")
            print(f"   First 20 values: {' '.join(vals[:20])}")
            print(f"   Last 10 values: {' '.join(vals[-10:])}")
            print(f"   File size: {label_path.stat().st_size} bytes")

            if len(vals) == 209:
                print(f"   ❌ FOUND 209 COLUMNS!")
            elif len(vals) == 205:
                print(f"   ✅ Correct: 205 columns")
            else:
                print(f"   ⚠️  Unexpected column count: {len(vals)}")

# 2. Scan ALL labels and categorize by column count
print("\n\n2. FULL SCAN OF ALL LABELS BY COLUMN COUNT:")
print("-"*80)
column_counts = defaultdict(list)

for split in ['train', 'val', 'test']:
    label_dir = processed_root / split / 'labels'
    if not label_dir.exists():
        print(f"⚠️  {split}/labels directory not found!")
        continue

    print(f"\nScanning {split}/labels...")
    for label_file in label_dir.glob('*.txt'):
        with open(label_file) as f:
            content = f.read().strip()

        vals = content.split()
        col_count = len(vals)

        # Store file info
        column_counts[col_count].append(f"{split}/{label_file.name}")

# Print summary
print("\n📊 COLUMN COUNT DISTRIBUTION:")
for col_count in sorted(column_counts.keys()):
    files = column_counts[col_count]
    print(f"\n{col_count} columns: {len(files)} files")

    if col_count == 209:
        print("   ❌ THESE FILES HAVE 209 COLUMNS:")
        for f in files[:10]:  # Show first 10
            print(f"      - {f}")
        if len(files) > 10:
            print(f"      ... and {len(files) - 10} more")
    elif col_count == 205:
        print(f"   ✅ Correct format")
    else:
        print(f"   ⚠️  Unexpected column count!")
        for f in files[:5]:
            print(f"      - {f}")

# 3. Check for wflw_9 pattern specifically
print("\n\n3. CHECKING ALL wflw_9_Press_Conference FILES:")
print("-"*80)
wflw9_files = []

for split in ['train', 'val', 'test']:
    label_dir = processed_root / split / 'labels'
    if not label_dir.exists():
        continue

    for label_file in label_dir.glob('wflw_9_Press_Conference*.txt'):
        with open(label_file) as f:
            content = f.read().strip()

        vals = content.split()
        wflw9_files.append({
            'path': f"{split}/{label_file.name}",
            'columns': len(vals),
            'file': label_file
        })

print(f"Found {len(wflw9_files)} wflw_9_Press_Conference files")
for item in sorted(wflw9_files, key=lambda x: x['columns'], reverse=True)[:20]:
    status = "❌" if item['columns'] == 209 else "✅" if item['columns'] == 205 else "⚠️"
    print(f"{status} {item['columns']} cols: {item['path']}")

# 4. Final summary
print("\n\n4. FINAL SUMMARY:")
print("="*80)
total_files = sum(len(files) for files in column_counts.values())
files_205 = len(column_counts.get(205, []))
files_209 = len(column_counts.get(209, []))
other_files = total_files - files_205 - files_209

print(f"Total label files scanned: {total_files}")
print(f"  ✅ 205 columns (correct): {files_205}")
print(f"  ❌ 209 columns (wrong): {files_209}")
print(f"  ⚠️  Other column counts: {other_files}")

if files_209 > 0:
    print("\n🔴 ACTION REQUIRED: Found files with 209 columns!")
    print("These files need to be fixed before training can proceed.")
else:
    print("\n✅ All labels have correct format!")
    print("If YOLO still reports 209 columns, this may be a cache/sync issue.")

print("\n" + "="*80)
