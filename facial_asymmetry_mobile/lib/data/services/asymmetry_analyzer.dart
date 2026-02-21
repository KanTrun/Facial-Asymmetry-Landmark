import 'dart:math';
import 'package:facial_asymmetry_mobile/domain/entities/asymmetry_metrics.dart';

/// Asymmetry Analyzer using Vector Projection Method (Tilt-Invariant)
/// 
/// This implementation uses the face's intrinsic coordinate system defined by
/// the eye line, making measurements independent of head tilt.
class AsymmetryAnalyzer {
  // Landmark indices (68-point iBUG)
  static const List<int> leftEye = [36, 37, 38, 39, 40, 41];
  static const List<int> rightEye = [42, 43, 44, 45, 46, 47];
  static const List<int> leftBrow = [17, 18, 19, 20, 21];
  static const List<int> rightBrow = [22, 23, 24, 25, 26];
  static const int mouthLeft = 48;
  static const int mouthRight = 54;
  static const int noseTip = 30;

  // Eye opening landmarks (for ptosis detection)
  static const List<int> leftEyeTop = [37, 38];
  static const List<int> leftEyeBottom = [40, 41];
  static const List<int> rightEyeTop = [43, 44];
  static const List<int> rightEyeBottom = [46, 47];

  /// Get eye centroids (geometric centers)
  (Point<double>, Point<double>) _getEyeCentroids(List<Point<double>> landmarks) {
    final leftCenter = _calculateCentroid(landmarks, leftEye);
    final rightCenter = _calculateCentroid(landmarks, rightEye);
    return (leftCenter, rightCenter);
  }

  /// Get the face vertical vector (perpendicular to eye line)
  /// This defines the "up" direction relative to face orientation
  Point<double> _getFaceVerticalVector(Point<double> leftEyeC, Point<double> rightEyeC) {
    // Eye vector: from left eye to right eye
    final eyeVecX = rightEyeC.x - leftEyeC.x;
    final eyeVecY = rightEyeC.y - leftEyeC.y;
    
    // Perpendicular vector (rotate 90 degrees): (-dy, dx)
    // This points "downward" in face coordinates (since Y increases downward in images)
    return Point(-eyeVecY, eyeVecX);
  }

  /// Calculate vertical distance of a point from an eye center
  /// using vector projection onto the face vertical axis
  double _getVerticalDistance(
    Point<double> point,
    Point<double> eyeCenter,
    Point<double> faceVertical,
    double faceVerticalNorm,
  ) {
    if (faceVerticalNorm < 1e-6) return 0.0;
    
    // Normalize the vertical vector
    final normVertX = faceVertical.x / faceVerticalNorm;
    final normVertY = faceVertical.y / faceVerticalNorm;
    
    // Vector from eye center to point
    final vecX = point.x - eyeCenter.x;
    final vecY = point.y - eyeCenter.y;
    
    // Project onto vertical axis (dot product)
    // This gives the "height" difference regardless of head tilt
    final verticalDist = vecX * normVertX + vecY * normVertY;
    
    return verticalDist.abs();
  }

  /// Compute all metrics using Vector Projection Method
  AsymmetryMetrics computeAllMetrics(List<Point<double>> landmarks) {
    if (landmarks.length < 68) {
      return AsymmetryMetrics(
        eyeAsymmetry: 0,
        mouthAsymmetry: 0,
        browAsymmetry: 0,
        sunnybrookScore: 0,
        totalScore: 0,
      );
    }

    // 1. Establish Reference Frame (The Eyes)
    final (leftEyeC, rightEyeC) = _getEyeCentroids(landmarks);
    
    // Eye vector (the "horizon" of the face)
    final eyeVecX = rightEyeC.x - leftEyeC.x;
    final eyeVecY = rightEyeC.y - leftEyeC.y;
    final iod = sqrt(eyeVecX * eyeVecX + eyeVecY * eyeVecY); // Inter-ocular distance
    
    if (iod < 1e-6) {
      return AsymmetryMetrics(
        eyeAsymmetry: 0,
        mouthAsymmetry: 0,
        browAsymmetry: 0,
        sunnybrookScore: 0,
        totalScore: 0,
      );
    }

    // Face vertical vector (perpendicular to eye line)
    final faceVertical = _getFaceVerticalVector(leftEyeC, rightEyeC);
    final faceVertNorm = sqrt(faceVertical.x * faceVertical.x + faceVertical.y * faceVertical.y);

    // Face midline (between eyes)
    final midlineX = (leftEyeC.x + rightEyeC.x) / 2;
    final midlineY = (leftEyeC.y + rightEyeC.y) / 2;

    // --- METRIC 1: MOUTH ASYMMETRY (Combined Vertical + Horizontal) ---
    // Compare BOTH vertical drop AND horizontal position of mouth corners
    final mouthL = landmarks[mouthLeft];
    final mouthR = landmarks[mouthRight];
    
    // Vertical drop difference (one corner lower than other)
    final dropL = _getVerticalDistance(mouthL, leftEyeC, faceVertical, faceVertNorm);
    final dropR = _getVerticalDistance(mouthR, rightEyeC, faceVertical, faceVertNorm);
    final verticalMouthAsym = (dropL - dropR).abs() / iod;
    
    // Horizontal shift - project mouth center onto eye line to get lateral deviation
    // Use the eye line vector direction for proper horizontal measurement
    final eyeLineNormX = (rightEyeC.x - leftEyeC.x) / iod;
    final eyeLineNormY = (rightEyeC.y - leftEyeC.y) / iod;
    
    // Mouth center
    final mouthCenterX = (mouthL.x + mouthR.x) / 2;
    final mouthCenterY = (mouthL.y + mouthR.y) / 2;
    
    // Vector from face center to mouth center (reuse midlineX/Y from above)
    final toMouthX = mouthCenterX - midlineX;
    final toMouthY = mouthCenterY - midlineY;
    
    // Project onto eye line (horizontal component relative to face)
    final horizontalDeviation = (toMouthX * eyeLineNormX + toMouthY * eyeLineNormY).abs();
    final horizontalMouthAsym = horizontalDeviation / iod;
    
    // Mouth width asymmetry (distance from each corner to nose)
    final nosePt = landmarks[noseTip];
    final distL = sqrt(pow(mouthL.x - nosePt.x, 2) + pow(mouthL.y - nosePt.y, 2));
    final distR = sqrt(pow(mouthR.x - nosePt.x, 2) + pow(mouthR.y - nosePt.y, 2));
    final mouthWidthAsym = (distL - distR).abs() / iod;
    
    // Combined mouth asymmetry (max of all measures)
    final mouthAsym = max(verticalMouthAsym, max(horizontalMouthAsym, mouthWidthAsym));
    
    // Normalize by IOD (already done above)

    // --- METRIC 2: BROW DROOP ---
    final browLC = _calculateCentroid(landmarks, leftBrow);
    final browRC = _calculateCentroid(landmarks, rightBrow);
    
    final liftL = _getVerticalDistance(browLC, leftEyeC, faceVertical, faceVertNorm);
    final liftR = _getVerticalDistance(browRC, rightEyeC, faceVertical, faceVertNorm);
    
    final browAsym = (liftL - liftR).abs() / iod;

    // --- METRIC 3: EYE OPENING (Intrinsic) ---
    // Vertical opening size - invariant to tilt
    final lTop = _calculateCentroid(landmarks, leftEyeTop);
    final lBot = _calculateCentroid(landmarks, leftEyeBottom);
    final rTop = _calculateCentroid(landmarks, rightEyeTop);
    final rBot = _calculateCentroid(landmarks, rightEyeBottom);
    
    final hL = sqrt(pow(lTop.x - lBot.x, 2) + pow(lTop.y - lBot.y, 2));
    final hR = sqrt(pow(rTop.x - rBot.x, 2) + pow(rTop.y - rBot.y, 2));
    
    final eyeAsym = (hL - hR).abs() / iod;

    // --- SCORING ---
    return _calculateScores(eyeAsym, mouthAsym, browAsym);
  }

  /// Calculate Sunnybrook-style scores - BALANCED for clinical use
  AsymmetryMetrics _calculateScores(double eyeAsym, double mouthAsym, double browAsym) {
    // BALANCED scoring - allow natural baseline but penalize real asymmetry
    // Scientific basis: 
    // - Natural asymmetry: 0.02-0.06 (2-6%) - NORMAL variation
    // - Mild facial palsy: 0.08-0.15 (8-15%) - noticeable
    // - Moderate: 0.15-0.25 (15-25%) - obvious
    // - Severe: > 0.25 (>25%) - significant paralysis
    
    // Eye: Ptosis is critical
    // eyeAsym < 0.03 = perfect (5), eyeAsym = 0.10 = 0
    final eyeScore = max(0.0, 5.0 - max(0.0, eyeAsym - 0.03) * 70.0);
    
    // Mouth: Most visible asymmetry sign
    // mouthAsym < 0.05 = perfect (5), mouthAsym = 0.15 = 0  
    final mouthScore = max(0.0, 5.0 - max(0.0, mouthAsym - 0.05) * 50.0);
    
    // Brow: Allow more variation
    // browAsym < 0.04 = perfect (5), browAsym = 0.14 = 0
    final browScore = max(0.0, 5.0 - max(0.0, browAsym - 0.04) * 50.0);
    
    // Cheek: Combined measure with tolerance
    final combinedAsym = max(0.0, (eyeAsym + mouthAsym + browAsym) / 3 - 0.04);
    final cheekScore = max(0.0, 5.0 - combinedAsym * 50.0);
    
    final total = eyeScore + mouthScore + browScore + cheekScore;
    final sunnybrook = min(20.0, max(0.0, total));
    
    // Debug output with raw values
    print('RAW: vertMouth=$mouthAsym, eye=$eyeAsym, brow=$browAsym');
    print('SCORES: eye=${eyeScore.toStringAsFixed(1)}, mouth=${mouthScore.toStringAsFixed(1)}, brow=${browScore.toStringAsFixed(1)}, total=${(sunnybrook*5).toStringAsFixed(0)}%');
    
    return AsymmetryMetrics(
      eyeAsymmetry: eyeAsym,
      mouthAsymmetry: mouthAsym,
      browAsymmetry: browAsym,
      sunnybrookScore: sunnybrook,
      totalScore: sunnybrook * 5.0, // Scale to 0-100
    );
  }

  /// Helper to calculate centroid of a set of landmarks
  Point<double> _calculateCentroid(List<Point<double>> landmarks, List<int> indices) {
    double sumX = 0;
    double sumY = 0;

    for (var index in indices) {
      sumX += landmarks[index].x;
      sumY += landmarks[index].y;
    }

    return Point(sumX / indices.length, sumY / indices.length);
  }

  /// Get clinical interpretation based on Sunnybrook score
  Map<String, dynamic> getClinicalInterpretation(double sunnybrookScore) {
    if (sunnybrookScore >= 18) {
      return {
        'severity': 'Excellent',
        'recommendation': 'Normal Symmetry',
        'color': '#4CAF50',
      };
    } else if (sunnybrookScore >= 14) {
      return {
        'severity': 'Mild',
        'recommendation': 'Monitor',
        'color': '#FFC107',
      };
    } else if (sunnybrookScore >= 8) {
      return {
        'severity': 'Moderate',
        'recommendation': 'Medical Review',
        'color': '#FF9800',
      };
    }
    return {
      'severity': 'Severe',
      'recommendation': 'Urgent Attention',
      'color': '#F44336',
    };
  }
}
