# ULTRA-DIAGNOSTIC: Count ACTUAL columns in labels
from pathlib import Path

PROJECT_ROOT = "/content/drive/MyDrive/CV_Project_Facial_Landmarks"
processed_root = Path(f"{PROJECT_ROOT}/processed")

print("="*60)
print("COUNTING ACTUAL COLUMN VALUES IN LABELS")
print("="*60)

# Check both 300W and WFLW samples
test_files = [
    ('train/labels/300w_trainset_2921368012_2.txt', '300W'),
    ('train/labels/wflw_9_Press_Conference_Press_Conference_9_709.txt', 'WFLW')
]

for rel_path, dataset in test_files:
    label_path = processed_root / rel_path

    if label_path.exists():
        with open(label_path) as f:
            content = f.read().strip()

        vals = content.split()

        print(f"\n{dataset}: {label_path.name}")
        print(f"  Total values: {len(vals)}")
        print(f"  First 10: {' '.join(vals[:10])}")
        print(f"  Last 10: {' '.join(vals[-10:])}")

        # Calculate expected
        if len(vals) > 0:
            class_id = vals[0]
            coords = vals[1:]
            print(f"  Class: {class_id}")
            print(f"  Coordinates: {len(coords)} values")

            # Check if has visibility (every 3rd value)
            if len(coords) % 3 == 0:
                print(f"  Format: x,y,v * {len(coords)//3} points = WITH visibility")
            elif len(coords) % 2 == 0:
                print(f"  Format: x,y * {len(coords)//2} points = NO visibility")
            else:
                print(f"  Format: IRREGULAR ({len(coords)} coords)")
    else:
        print(f"\n{dataset}: FILE NOT FOUND - {rel_path}")

print("\n" + "="*60)
