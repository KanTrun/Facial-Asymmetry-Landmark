"""
Dataset Validation Utility for Facial Landmarks Training
Handles format inconsistencies and validates data before training
"""

from pathlib import Path
import numpy as np
from typing import Tuple, Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetValidator:
    """Validates and fixes facial landmark datasets"""

    def __init__(self, expected_landmarks: int = 68):
        self.expected_landmarks = expected_landmarks
        self.stats = {
            'total': 0,
            'valid': 0,
            'skipped': 0,
            'fixed': 0,
            'errors': {}
        }

    def parse_label_line(self, line: str) -> Tuple[str, np.ndarray, bool]:
        """
        Parse label line and normalize to consistent format

        Returns:
            (class_id, landmarks_array, is_valid)
            landmarks_array shape: (68, 2) normalized x,y coordinates
        """
        parts = line.strip().split()
        if len(parts) < 2:
            return None, None, False

        class_id = parts[0]
        coords = list(map(float, parts[1:]))

        # Handle different formats
        if len(coords) == self.expected_landmarks * 2:  # 136 values: x,y pairs
            landmarks = np.array(coords).reshape(self.expected_landmarks, 2)
            return class_id, landmarks, True

        elif len(coords) == self.expected_landmarks * 3:  # 204 values: x,y,vis triples
            landmarks = np.array(coords).reshape(self.expected_landmarks, 3)[:, :2]
            return class_id, landmarks, True

        else:
            # Unexpected format - log and skip
            error_key = f"unexpected_length_{len(coords)}"
            self.stats['errors'][error_key] = self.stats['errors'].get(error_key, 0) + 1
            return None, None, False

    def format_yolo_label(self, class_id: str, landmarks: np.ndarray,
                         include_visibility: bool = True) -> str:
        """
        Format landmarks as YOLO label string

        Args:
            class_id: Class identifier (usually '0' for face)
            landmarks: (68, 2) array of normalized x,y coordinates
            include_visibility: If True, add visibility flag (2.0 = visible)

        Returns:
            Formatted label string
        """
        if include_visibility:
            # Format: class_id x1 y1 vis1 x2 y2 vis2 ...
            flat_coords = []
            for x, y in landmarks:
                flat_coords.extend([x, y, 2.0])
            return f"{class_id} {' '.join(map(str, flat_coords))}\n"
        else:
            # Format: class_id x1 y1 x2 y2 ...
            flat_coords = landmarks.flatten().tolist()
            return f"{class_id} {' '.join(map(str, flat_coords))}\n"

    def validate_dataset(self, dataset_dir: Path, fix: bool = False) -> Dict:
        """
        Validate entire dataset and optionally fix issues

        Args:
            dataset_dir: Path to dataset directory (should contain images/ and labels/)
            fix: If True, create fixed versions of invalid labels

        Returns:
            Statistics dictionary
        """
        images_dir = dataset_dir / 'images'
        labels_dir = dataset_dir / 'labels'

        if not images_dir.exists() or not labels_dir.exists():
            logger.error(f"Invalid dataset structure at {dataset_dir}")
            return self.stats

        label_files = list(labels_dir.glob('*.txt'))
        logger.info(f"Validating {len(label_files)} label files...")

        if fix:
            fixed_labels_dir = dataset_dir / 'labels_fixed'
            fixed_labels_dir.mkdir(exist_ok=True)

        for label_path in label_files:
            self.stats['total'] += 1

            try:
                with open(label_path) as f:
                    line = f.readline()

                class_id, landmarks, is_valid = self.parse_label_line(line)

                if is_valid:
                    self.stats['valid'] += 1

                    if fix:
                        # Write normalized format
                        fixed_label = self.format_yolo_label(class_id, landmarks)
                        fixed_path = fixed_labels_dir / label_path.name
                        with open(fixed_path, 'w') as f:
                            f.write(fixed_label)
                        self.stats['fixed'] += 1
                else:
                    self.stats['skipped'] += 1
                    logger.debug(f"Skipped {label_path.name}")

            except Exception as e:
                self.stats['skipped'] += 1
                error_key = f"exception_{type(e).__name__}"
                self.stats['errors'][error_key] = self.stats['errors'].get(error_key, 0) + 1
                logger.debug(f"Error processing {label_path.name}: {e}")

            # Progress update
            if self.stats['total'] % 1000 == 0:
                logger.info(f"Processed {self.stats['total']} files...")

        return self.stats

    def print_summary(self):
        """Print validation summary"""
        print("\n" + "="*60)
        print("DATASET VALIDATION SUMMARY")
        print("="*60)
        print(f"Total files:     {self.stats['total']}")
        print(f"Valid:           {self.stats['valid']} ({self.stats['valid']/max(1,self.stats['total'])*100:.1f}%)")
        print(f"Skipped:         {self.stats['skipped']}")
        print(f"Fixed:           {self.stats['fixed']}")

        if self.stats['errors']:
            print("\nError Breakdown:")
            for error_type, count in sorted(self.stats['errors'].items(),
                                          key=lambda x: x[1], reverse=True):
                print(f"  {error_type}: {count}")
        print("="*60)


def validate_and_fix_dataset(dataset_path: str, fix: bool = True) -> Dict:
    """
    Convenience function to validate and fix a dataset

    Usage:
        stats = validate_and_fix_dataset('/content/processed/train', fix=True)
    """
    validator = DatasetValidator(expected_landmarks=68)
    stats = validator.validate_dataset(Path(dataset_path), fix=fix)
    validator.print_summary()
    return stats


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) < 2:
        print("Usage: python dataset_validator.py <dataset_path> [--fix]")
        sys.exit(1)

    dataset_path = sys.argv[1]
    fix = '--fix' in sys.argv

    validate_and_fix_dataset(dataset_path, fix=fix)
