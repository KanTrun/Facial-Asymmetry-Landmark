import 'dart:math';
import 'package:facial_asymmetry_mobile/domain/entities/voluntary_movement_metrics.dart';

class VoluntaryMovementAnalyzer {
  // Eye landmarks
  static const List<int> leftEyeUpper = [37, 38];
  static const List<int> leftEyeLower = [41, 40];
  static const List<int> rightEyeUpper = [43, 44];
  static const List<int> rightEyeLower = [47, 46];

  // Mouth landmarks
  static const int mouthLeftCorner = 48;
  static const int mouthRightCorner = 54;

  // Brow landmarks
  static const List<int> leftBrow = [17, 18, 19, 20, 21];
  static const List<int> rightBrow = [22, 23, 24, 25, 26];

  // Reference points for IOD
  static const int leftEyeOuter = 36;
  static const int rightEyeOuter = 45;

  double _calculateIod(List<Point<double>> landmarks) {
    if (landmarks.length < 68) return 0.0;

    final p1 = landmarks[leftEyeOuter];
    final p2 = landmarks[rightEyeOuter];

    return sqrt(pow(p1.x - p2.x, 2) + pow(p1.y - p2.y, 2));
  }

  double _palpebralFissureHeight(List<Point<double>> landmarks, String eye) {
    Point<double> upper, lower;

    if (eye == 'left') {
      upper = _meanPoint(landmarks, leftEyeUpper);
      lower = _meanPoint(landmarks, leftEyeLower);
    } else {
      upper = _meanPoint(landmarks, rightEyeUpper);
      lower = _meanPoint(landmarks, rightEyeLower);
    }

    return (upper.y - lower.y).abs();
  }

  Point<double> _meanPoint(List<Point<double>> landmarks, List<int> indices) {
    double sumX = 0;
    double sumY = 0;
    for (final idx in indices) {
      sumX += landmarks[idx].x;
      sumY += landmarks[idx].y;
    }
    return Point(sumX / indices.length, sumY / indices.length);
  }

  String _classifySeverity(double asymmetryRatio) {
    if (asymmetryRatio < 0.05) return 'normal';
    if (asymmetryRatio < 0.10) return 'mild';
    if (asymmetryRatio < 0.20) return 'moderate';
    return 'severe';
  }

  String _determineAffectedSide(double leftChange, double rightChange) {
    final diff = (leftChange - rightChange).abs();
    if (diff < 0.05) return 'symmetric';
    if (leftChange < rightChange) return 'left';
    return 'right';
  }

  VoluntaryMovementMetrics computeSmileAsymmetry(
    List<Point<double>> baselineLandmarks,
    List<Point<double>> smileLandmarks
  ) {
    final iod = _calculateIod(baselineLandmarks);
    if (iod < 1e-6) return VoluntaryMovementMetrics.empty();

    // Left corner elevation
    final leftBaselineY = baselineLandmarks[mouthLeftCorner].y;
    final leftSmileY = smileLandmarks[mouthLeftCorner].y;
    final leftElevation = (leftBaselineY - leftSmileY) / iod;

    // Right corner elevation
    final rightBaselineY = baselineLandmarks[mouthRightCorner].y;
    final rightSmileY = smileLandmarks[mouthRightCorner].y;
    final rightElevation = (rightBaselineY - rightSmileY) / iod;

    final asymmetryRatio = (leftElevation - rightElevation).abs();

    return VoluntaryMovementMetrics(
      asymmetryRatio: asymmetryRatio,
      leftChange: leftElevation,
      rightChange: rightElevation,
      severity: _classifySeverity(asymmetryRatio),
      affectedSide: _determineAffectedSide(leftElevation, rightElevation),
    );
  }

  VoluntaryMovementMetrics computeEyeClosureAsymmetry(
    List<Point<double>> baselineLandmarks,
    List<Point<double>> closureLandmarks
  ) {
    final iod = _calculateIod(baselineLandmarks);
    if (iod < 1e-6) return VoluntaryMovementMetrics.empty();

    // Left eye
    final leftBaselineHeight = _palpebralFissureHeight(baselineLandmarks, 'left');
    final leftClosedHeight = _palpebralFissureHeight(closureLandmarks, 'left');
    final leftClosureAmount = (leftBaselineHeight - leftClosedHeight) / iod;

    // Right eye
    final rightBaselineHeight = _palpebralFissureHeight(baselineLandmarks, 'right');
    final rightClosedHeight = _palpebralFissureHeight(closureLandmarks, 'right');
    final rightClosureAmount = (rightBaselineHeight - rightClosedHeight) / iod;

    final asymmetryRatio = (leftClosureAmount - rightClosureAmount).abs();

    return VoluntaryMovementMetrics(
      asymmetryRatio: asymmetryRatio,
      leftChange: leftClosureAmount,
      rightChange: rightClosureAmount,
      severity: _classifySeverity(asymmetryRatio),
      affectedSide: _determineAffectedSide(leftClosureAmount, rightClosureAmount),
    );
  }

  VoluntaryMovementMetrics computeFrownAsymmetry(
    List<Point<double>> baselineLandmarks,
    List<Point<double>> frownLandmarks
  ) {
    final iod = _calculateIod(baselineLandmarks);
    if (iod < 1e-6) return VoluntaryMovementMetrics.empty();

    // Left brow
    final leftBrowBaseline = _meanPoint(baselineLandmarks, leftBrow);
    final leftBrowFrown = _meanPoint(frownLandmarks, leftBrow);
    final leftDepression = (leftBrowFrown.y - leftBrowBaseline.y) / iod;

    // Right brow
    final rightBrowBaseline = _meanPoint(baselineLandmarks, rightBrow);
    final rightBrowFrown = _meanPoint(frownLandmarks, rightBrow);
    final rightDepression = (rightBrowFrown.y - rightBrowBaseline.y) / iod;

    final asymmetryRatio = (leftDepression - rightDepression).abs();

    return VoluntaryMovementMetrics(
      asymmetryRatio: asymmetryRatio,
      leftChange: leftDepression,
      rightChange: rightDepression,
      severity: _classifySeverity(asymmetryRatio),
      affectedSide: _determineAffectedSide(leftDepression, rightDepression),
    );
  }
}
