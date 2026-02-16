"""
Diagnostic script to analyze actual label file format
Run this in Colab to understand the real data structure
"""

from pathlib import Path

def analyze_label_format(label_dir, num_samples=10):
    """Analyze first N label files to determine format"""

    label_files = list(Path(label_dir).glob('*.txt'))[:num_samples]

    print(f"Analyzing {len(label_files)} label files from: {label_dir}")
    print("="*80)

    format_stats = {}

    for i, label_path in enumerate(label_files, 1):
        print(f"\n[{i}] File: {label_path.name}")

        with open(label_path) as f:
            lines = f.readlines()

        print(f"  Lines: {len(lines)}")

        for line_idx, line in enumerate(lines[:3], 1):  # First 3 lines
            parts = line.strip().split()

            if len(parts) < 2:
                print(f"  Line {line_idx}: EMPTY or INVALID")
                continue

            class_id = parts[0]
            coords = parts[1:]
            num_coords = len(coords)

            print(f"  Line {line_idx}:")
            print(f"    Class ID: {class_id}")
            print(f"    Num coords: {num_coords}")

            # Try to infer format
            if num_coords % 2 == 0:
                num_points = num_coords // 2
                print(f"    Format guess: {num_points} points (x,y)")
            elif num_coords % 3 == 0:
                num_points = num_coords // 3
                print(f"    Format guess: {num_points} points (x,y,vis)")
            else:
                print(f"    Format guess: UNKNOWN (not divisible by 2 or 3)")

            # Show first few coordinates
            sample_coords = ' '.join(coords[:12])
            print(f"    Sample coords: {sample_coords}...")

            # Track format
            format_key = f"{num_coords}_coords"
            format_stats[format_key] = format_stats.get(format_key, 0) + 1

    print("\n" + "="*80)
    print("FORMAT SUMMARY:")
    for fmt, count in sorted(format_stats.items(), key=lambda x: x[1], reverse=True):
        print(f"  {fmt}: {count} occurrences")
    print("="*80)

# Usage in Colab:
# analyze_label_format('/content/processed/train/labels', num_samples=20)
