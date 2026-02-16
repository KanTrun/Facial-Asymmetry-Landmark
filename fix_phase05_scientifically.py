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
# FIX 1: Cell 13 - compute_asymmetry_score with IOD validation
# ============================================================
for idx, cell in enumerate(nb['cells']):
    if cell.get('cell_type') == 'code':
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']

        if 'def compute_asymmetry_score' in source and 'landmarks' in source:
            print(f"FOUND Cell 13 (asymmetry function) at index {idx}")

            new_source = """def compute_asymmetry_score(landmarks):
    """
    """Compute facial asymmetry score from 68 landmarks with validation.

    Args:
        landmarks: (68, 2) array of (x, y) coordinates
    Returns:
        asymmetry_score: float or None if detection invalid
    """
    """
    # Eye height difference (vertical asymmetry)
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

    # Normalize by inter-ocular distance (IOD)
    left_eye_center = np.mean(landmarks[36:42], axis=0)
    right_eye_center = np.mean(landmarks[42:48], axis=0)
    iod = np.linalg.norm(left_eye_center - right_eye_center)

    # CRITICAL: Validate IOD (must be reasonable)
    if iod < 10.0:  # Less than 10 pixels = invalid detection
        return None

    # Weighted asymmetry score
    total_asymmetry = (
        1.0 * eye_asymmetry +      # Eyes (critical)
        1.5 * mouth_asymmetry +    # Mouth (most critical)
        0.8 * brow_asymmetry       # Brows
    ) / iod

    return total_asymmetry


# Test asymmetry function
test_img = str(test_images[0])
results = model_attn(test_img, verbose=False)
landmarks = results[0].keypoints.xy.cpu().numpy()[0]
asym_score = compute_asymmetry_score(landmarks)

if asym_score is not None:
    print(f"Test asymmetry score: {asym_score:.4f}")
    print("Function ready for evaluation")
else:
    print("WARNING: Test image has invalid IOD!")"""

            nb['cells'][idx]['source'] = new_source
            updates.append(f"Cell {idx}: Fixed compute_asymmetry_score with IOD validation")
            break

# ============================================================
# FIX 2: Insert Cell 13.5 - Checkpoint Verification
# ============================================================
cell_13_5_markdown = {
    "cell_type": "markdown",
    "source": "## Cell 13.5: Checkpoint Verification\n**CRITICAL**: Verify baseline model produces valid detections"
}

cell_13_5_code = {
    "cell_type": "code",
    "source": """print("="*60)
print("CHECKPOINT VERIFICATION")
print("="*60)

with patch_torch_load():
    baseline_path = f"{PROJECT_ROOT}/checkpoints/yolo11n_distilled_68/weights/best.pt"
    ckpt = torch.load(baseline_path)

    # Check metadata
    print(f"\\nCheckpoint keys: {list(ckpt.keys())}")

    if 'train_args' in ckpt:
        args = ckpt['train_args']
        print(f"\\nTraining configuration:")
        print(f"  Project: {getattr(args, 'project', 'N/A')}")
        print(f"  Epochs: {getattr(args, 'epochs', 'N/A')}")
        print(f"  Data: {getattr(args, 'data', 'N/A')}")
        print(f"  Model: {getattr(args, 'model', 'N/A')}")

    # Test baseline on single image
    print(f"\\nTesting baseline on sample image...")
    model_test = YOLO(baseline_path)
    test_img = list(test_img_dir.glob('*.jpg'))[0]
    results = model_test(str(test_img), verbose=False)

    if len(results[0].keypoints.xy) > 0:
        kpts = results[0].keypoints.xy[0].cpu().numpy()
        print(f"  Detected landmarks: {len(kpts)}")

        if len(kpts) == 68:
            # Check IOD
            left_eye = np.mean(kpts[36:42], axis=0)
            right_eye = np.mean(kpts[42:48], axis=0)
            iod = np.linalg.norm(left_eye - right_eye)
            print(f"  IOD: {iod:.2f} pixels")

            if iod < 10:
                print(f"\\n  WARNING: IOD too small - baseline may produce invalid detections!")
            else:
                print(f"\\n  PASS: Baseline checkpoint appears valid")
        else:
            print(f"\\n  ERROR: Expected 68 landmarks, got {len(kpts)}")
    else:
        print(f"\\n  ERROR: Baseline failed to detect any landmarks!")

print("="*60)"""
}

# Find where to insert (after Cell 13 which has asymmetry function)
for idx, cell in enumerate(nb['cells']):
    if cell.get('cell_type') == 'code':
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if 'def compute_asymmetry_score' in source:
            # Insert after this cell
            insert_idx = idx + 1
            nb['cells'].insert(insert_idx, cell_13_5_markdown)
            nb['cells'].insert(insert_idx + 1, cell_13_5_code)
            updates.append(f"Inserted Cell 13.5: Checkpoint verification at index {insert_idx}")
            print(f"Inserted checkpoint verification at index {insert_idx}")
            break

# ============================================================
# FIX 3: Cell 14 - Robust Evaluation Loop
# ============================================================
for idx, cell in enumerate(nb['cells']):
    if cell.get('cell_type') == 'code':
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']

        if 'asymmetry_errors_baseline' in source and 'model_baseline = YOLO' in source:
            print(f"\\nFOUND Cell 14 (evaluation) at index {idx}")

            new_source = """# Load baseline model (Phase 03, no attention)
from tqdm.notebook import tqdm

with patch_torch_load():
    baseline_path = f"{PROJECT_ROOT}/checkpoints/yolo11n_distilled_68/weights/best.pt"
    model_baseline = YOLO(baseline_path)
    model_baseline.model.eval()
    print(f"Loaded baseline model (no attention)")

# Test on all test images
test_images_full = list(test_img_dir.glob('*.jpg'))

asymmetry_errors_baseline = []
asymmetry_errors_attention = []

# Track skipped images by reason
skip_reasons = {
    'no_label': 0,
    'invalid_label_format': 0,
    'invalid_gt_iod': 0,
    'invalid_baseline_pred': 0,
    'invalid_attention_pred': 0,
    'baseline_detection_failed': 0,
    'attention_detection_failed': 0
}

# Progress bar setup
pbar = tqdm(test_images_full, desc="Evaluating asymmetry", unit="img")

for img_path in pbar:
    label_path = img_path.parent.parent / 'labels' / f"{img_path.stem}.txt"

    if not label_path.exists():
        skip_reasons['no_label'] += 1
        continue

    with open(label_path) as f:
        line = f.readline().strip().split()
        coords = list(map(float, line[1:]))

        # Handle multiple formats
        if len(coords) == 208:  # class_id + 68*(x,y,vis) + 4 box coords
            gt_landmarks = np.array(coords[4:]).reshape(-1, 3)[:, :2]
        elif len(coords) == 204:  # 68*(x,y,vis)
            gt_landmarks = np.array(coords).reshape(-1, 3)[:, :2]
        elif len(coords) == 136:  # 68*(x,y)
            gt_landmarks = np.array(coords).reshape(-1, 2)
        else:
            skip_reasons['invalid_label_format'] += 1
            continue

    if len(gt_landmarks) != 68:
        skip_reasons['invalid_label_format'] += 1
        continue

    # Validate ground truth
    gt_asymmetry = compute_asymmetry_score(gt_landmarks)
    if gt_asymmetry is None:
        skip_reasons['invalid_gt_iod'] += 1
        continue

    # Baseline prediction
    pred_baseline = model_baseline(str(img_path), verbose=False)[0].keypoints.xy.cpu().numpy()
    if len(pred_baseline) == 0 or len(pred_baseline[0]) != 68:
        skip_reasons['baseline_detection_failed'] += 1
        continue

    pred_asym_baseline = compute_asymmetry_score(pred_baseline[0])
    if pred_asym_baseline is None:
        skip_reasons['invalid_baseline_pred'] += 1
        continue

    # Attention prediction
    pred_attention = model_attn(str(img_path), verbose=False)[0].keypoints.xy.cpu().numpy()
    if len(pred_attention) == 0 or len(pred_attention[0]) != 68:
        skip_reasons['attention_detection_failed'] += 1
        continue

    pred_asym_attention = compute_asymmetry_score(pred_attention[0])
    if pred_asym_attention is None:
        skip_reasons['invalid_attention_pred'] += 1
        continue

    # Both predictions valid - compute errors
    asymmetry_errors_baseline.append(abs(pred_asym_baseline - gt_asymmetry))
    asymmetry_errors_attention.append(abs(pred_asym_attention - gt_asymmetry))

    # Update progress bar with current stats
    valid_count = len(asymmetry_errors_baseline)
    if valid_count > 0:
        pbar.set_postfix({
            'valid': valid_count,
            'baseline': f'{np.mean(asymmetry_errors_baseline):.4f}',
            'attention': f'{np.mean(asymmetry_errors_attention):.4f}'
        })

pbar.close()

# Compute statistics
mean_error_baseline = np.mean(asymmetry_errors_baseline)
std_error_baseline = np.std(asymmetry_errors_baseline)
mean_error_attention = np.mean(asymmetry_errors_attention)
std_error_attention = np.std(asymmetry_errors_attention)

improvement_percent = (1 - mean_error_attention / mean_error_baseline) * 100

# Statistical significance (paired t-test)
from scipy import stats
t_stat, p_value = stats.ttest_rel(asymmetry_errors_baseline, asymmetry_errors_attention)

print(f"\\n{'='*60}")
print(f"Asymmetry Detection Evaluation")
print(f"{'='*60}")
print(f"Total images: {len(test_images_full)}")
print(f"Valid evaluations: {len(asymmetry_errors_baseline)}")
print(f"Skipped: {len(test_images_full) - len(asymmetry_errors_baseline)}")
print(f"\\nSkip reasons:")
for reason, count in skip_reasons.items():
    if count > 0:
        print(f"  {reason}: {count}")
print(f"\\n{'='*60}")
print(f"Baseline (no attention):")
print(f"  Mean error: {mean_error_baseline:.6f} ± {std_error_baseline:.6f}")
print(f"\\nAttention-enhanced:")
print(f"  Mean error: {mean_error_attention:.6f} ± {std_error_attention:.6f}")
print(f"\\nImprovement: {improvement_percent:+.2f}%")
print(f"Statistical significance (paired t-test):")
print(f"  t-statistic: {t_stat:.4f}")
print(f"  p-value: {p_value:.6f}")
print(f"  Significant: {'Yes (p<0.05)' if p_value < 0.05 else 'No (p>=0.05)'}")
print(f"\\nTarget: 10-15% improvement → {'PASS' if improvement_percent >= 10 else 'FAIL'}")
print(f"{'='*60}")"""

            nb['cells'][idx]['source'] = new_source
            updates.append(f"Cell {idx}: Fixed evaluation with robust error handling")
            print(f"Fixed evaluation cell at index {idx}")
            break

# Save notebook
with open(r'D:\DoAn_ComputerVision_Nhom4\notebooks\phase-05-spatial-attention.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"\\n{'='*60}")
print("NOTEBOOK UPDATED SUCCESSFULLY")
print(f"{'='*60}")
for update in updates:
    print(f"  {update}")
print(f"{'='*60}")
