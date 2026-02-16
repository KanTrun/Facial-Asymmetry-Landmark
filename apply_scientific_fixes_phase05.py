import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

# Read notebook
with open(r'D:\DoAn_ComputerVision_Nhom4\notebooks\phase-05-spatial-attention.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}\n")

# Track updates
updates = []

# ============================================================
# FIX 1: Cell 30 (Cell 13) - Adaptive IOD Validation
# ============================================================
print("Searching for Cell 13 (compute_asymmetry_score)...")
for idx, cell in enumerate(nb['cells']):
    if cell.get('cell_type') == 'code':
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']

        if 'def compute_asymmetry_score' in source and 'landmarks' in source:
            print(f"FOUND Cell 13 at index {idx}")

            new_source = """def compute_asymmetry_score(landmarks):
    \"\"\"Compute facial asymmetry score with IOD validation.

    Args:
        landmarks: (68, 2) array of (x, y) coordinates (normalized or pixels)
    Returns:
        float or None: asymmetry score (None if invalid detection)
    \"\"\"
    # Eye height difference
    left_eye_y = np.mean(landmarks[36:42, 1])
    right_eye_y = np.mean(landmarks[42:48, 1])
    eye_asymmetry = abs(left_eye_y - right_eye_y)

    # Mouth corner difference
    left_mouth_y = landmarks[48, 1]
    right_mouth_y = landmarks[54, 1]
    mouth_asymmetry = abs(left_mouth_y - right_mouth_y)

    # Eyebrow height difference
    left_brow_y = np.mean(landmarks[17:22, 1])
    right_brow_y = np.mean(landmarks[22:27, 1])
    brow_asymmetry = abs(left_brow_y - right_brow_y)

    # Inter-ocular distance (IOD)
    left_eye_center = np.mean(landmarks[36:42], axis=0)
    right_eye_center = np.mean(landmarks[42:48], axis=0)
    iod = np.linalg.norm(left_eye_center - right_eye_center)

    # CRITICAL: Validate IOD (adaptive threshold for normalized vs pixel coords)
    # Normalized coords: IOD ~0.05-0.15, Pixel coords: IOD ~50-150
    threshold = 0.01 if iod < 1.0 else 10.0
    if iod < threshold:
        return None

    # Weighted asymmetry score
    total_asymmetry = (
        1.0 * eye_asymmetry +
        1.5 * mouth_asymmetry +
        0.8 * brow_asymmetry
    ) / iod

    return total_asymmetry


# Test function
test_img = str(test_images[0])
results = model_attn(test_img, verbose=False)
landmarks = results[0].keypoints.xy.cpu().numpy()[0]
asym_score = compute_asymmetry_score(landmarks)

if asym_score is not None:
    print(f"Test asymmetry score: {asym_score:.4f}")
    print(f"IOD: {np.linalg.norm(np.mean(landmarks[36:42], axis=0) - np.mean(landmarks[42:48], axis=0)):.4f}")
    print("Function ready for evaluation")
else:
    print("WARNING: Test image has invalid IOD")"""

            nb['cells'][idx]['source'] = new_source
            updates.append(f"Cell {idx}: Fixed compute_asymmetry_score with adaptive IOD validation")
            break

# ============================================================
# FIX 2: Cell 32 (Cell 14) - Robust Evaluation with Stats
# ============================================================
print("\nSearching for Cell 14 (evaluation loop)...")
for idx, cell in enumerate(nb['cells']):
    if cell.get('cell_type') == 'code':
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']

        if 'asymmetry_errors_baseline' in source and 'model_baseline = YOLO' in source:
            print(f"FOUND Cell 14 at index {idx}")

            new_source = """# Load baseline model
from tqdm.notebook import tqdm
from scipy import stats

with patch_torch_load():
    baseline_path = f"{PROJECT_ROOT}/checkpoints/yolo11n_distilled_68/weights/best.pt"
    model_baseline = YOLO(baseline_path)
    model_baseline.model.eval()
    print(f"Loaded baseline model (no attention)")

test_images_full = list(test_img_dir.glob('*.jpg'))

asymmetry_errors_baseline = []
asymmetry_errors_attention = []

skip_reasons = {
    'no_label': 0,
    'invalid_format': 0,
    'invalid_gt_iod': 0,
    'invalid_baseline_iod': 0,
    'invalid_attention_iod': 0
}

pbar = tqdm(test_images_full, desc="Evaluating", unit="img")

for img_path in pbar:
    label_path = img_path.parent.parent / 'labels' / f"{img_path.stem}.txt"

    if not label_path.exists():
        skip_reasons['no_label'] += 1
        continue

    with open(label_path) as f:
        line = f.readline().strip().split()
        coords = list(map(float, line[1:]))

        if len(coords) == 208:
            gt_landmarks = np.array(coords[4:]).reshape(-1, 3)[:, :2]
        elif len(coords) == 204:
            gt_landmarks = np.array(coords).reshape(-1, 3)[:, :2]
        elif len(coords) == 136:
            gt_landmarks = np.array(coords).reshape(-1, 2)
        else:
            skip_reasons['invalid_format'] += 1
            continue

    if len(gt_landmarks) != 68:
        skip_reasons['invalid_format'] += 1
        continue

    # Validate ground truth
    gt_asymmetry = compute_asymmetry_score(gt_landmarks)
    if gt_asymmetry is None:
        skip_reasons['invalid_gt_iod'] += 1
        continue

    # Baseline prediction
    pred_baseline = model_baseline(str(img_path), verbose=False)[0].keypoints.xy.cpu().numpy()
    if len(pred_baseline) == 0 or len(pred_baseline[0]) != 68:
        skip_reasons['invalid_baseline_iod'] += 1
        continue

    pred_asym_baseline = compute_asymmetry_score(pred_baseline[0])
    if pred_asym_baseline is None:
        skip_reasons['invalid_baseline_iod'] += 1
        continue

    # Attention prediction
    pred_attention = model_attn(str(img_path), verbose=False)[0].keypoints.xy.cpu().numpy()
    if len(pred_attention) == 0 or len(pred_attention[0]) != 68:
        skip_reasons['invalid_attention_iod'] += 1
        continue

    pred_asym_attention = compute_asymmetry_score(pred_attention[0])
    if pred_asym_attention is None:
        skip_reasons['invalid_attention_iod'] += 1
        continue

    # Both valid
    asymmetry_errors_baseline.append(abs(pred_asym_baseline - gt_asymmetry))
    asymmetry_errors_attention.append(abs(pred_asym_attention - gt_asymmetry))

    # Update progress
    valid = len(asymmetry_errors_baseline)
    if valid > 0:
        pbar.set_postfix({
            'valid': valid,
            'baseline': f'{np.mean(asymmetry_errors_baseline):.4f}',
            'attention': f'{np.mean(asymmetry_errors_attention):.4f}'
        })

pbar.close()

# Statistics
mean_baseline = np.mean(asymmetry_errors_baseline)
std_baseline = np.std(asymmetry_errors_baseline)
mean_attention = np.mean(asymmetry_errors_attention)
std_attention = np.std(asymmetry_errors_attention)
improvement = (1 - mean_attention / mean_baseline) * 100

# Paired t-test
t_stat, p_value = stats.ttest_rel(asymmetry_errors_baseline, asymmetry_errors_attention)

print(f"\\n{'='*60}")
print(f"Asymmetry Detection Evaluation")
print(f"{'='*60}")
print(f"Total images: {len(test_images_full)}")
print(f"Valid: {len(asymmetry_errors_baseline)}")
print(f"Skipped: {len(test_images_full) - len(asymmetry_errors_baseline)}")
print(f"\\nSkip reasons:")
for reason, count in skip_reasons.items():
    if count > 0:
        print(f"  {reason}: {count}")
print(f"\\n{'='*60}")
print(f"Baseline:")
print(f"  Mean: {mean_baseline:.6f} +/- {std_baseline:.6f}")
print(f"\\nAttention:")
print(f"  Mean: {mean_attention:.6f} +/- {std_attention:.6f}")
print(f"\\nImprovement: {improvement:+.2f}%")
print(f"t-test: t={t_stat:.4f}, p={p_value:.6f}")
print(f"Significant: {'Yes' if p_value < 0.05 else 'No'}")
print(f"\\nTarget >10%: {'PASS' if improvement >= 10 else 'FAIL'}")
print(f"{'='*60}")"""

            nb['cells'][idx]['source'] = new_source
            updates.append(f"Cell {idx}: Fixed evaluation with tqdm progress bar and statistical analysis")
            break

# Save notebook
with open(r'D:\DoAn_ComputerVision_Nhom4\notebooks\phase-05-spatial-attention.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"\n{'='*60}")
print("NOTEBOOK UPDATED SUCCESSFULLY")
print(f"{'='*60}")
for update in updates:
    print(f"  ✓ {update}")
print(f"{'='*60}")
print("\nScientific Fixes Applied:")
print("  1. Cell 13: Adaptive IOD threshold (handles normalized/pixel coords)")
print("  2. Cell 14: Progress bar + robust error handling + paired t-test")
print("\nREADY FOR RE-EVALUATION IN GOOGLE COLAB")
print(f"{'='*60}")
