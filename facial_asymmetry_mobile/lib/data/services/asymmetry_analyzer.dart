import 'dart:math';
import 'package:facial_asymmetry_mobile/domain/entities/asymmetry_metrics.dart';

/// Asymmetry Analyzer using Vector Projection Method (Tilt-Invariant)
/// 
/// This implementation uses the face's intrinsic coordinate system defined by
/// the eye line, making measurements independent of head tilt.
/// Also includes YAW compensation for perspective distortion when head turns.
class AsymmetryAnalyzer {
  // Landmark indices (68-point iBUG)
  static const List<int> leftEye = [36, 37, 38, 39, 40, 41];
  static const List<int> rightEye = [42, 43, 44, 45, 46, 47];
  static const List<int> leftBrow = [17, 18, 19, 20, 21];
  static const List<int> rightBrow = [22, 23, 24, 25, 26];
  static const int mouthLeft = 48;
  static const int mouthRight = 54;
  static const int noseTip = 30;
  
  /// Detect head yaw (turn) by comparing eye-to-nose distances
  /// Returns yaw factor: 1.0 = frontal, >1.0 = turned (higher = more turned)
  /// CONSERVATIVE: Only activate when head is CLEARLY turned (high threshold)
  /// Facial expressions can shift nose slightly - don't false trigger!
  double _detectYawFactor(Point<double> leftEyeC, Point<double> rightEyeC, Point<double> nose) {
    final distL = sqrt(pow(leftEyeC.x - nose.x, 2) + pow(leftEyeC.y - nose.y, 2));
    final distR = sqrt(pow(rightEyeC.x - nose.x, 2) + pow(rightEyeC.y - nose.y, 2));
    
    // Ratio of distances: if equal = frontal, if different = turned
    final ratio = (distL > distR) ? (distL / distR) : (distR / distL);
    
    // CONSERVATIVE yaw compensation:
    // - ratio 1.0-1.25 = frontal/expression → factor 1.0 (no compensation)
    // - ratio 1.25-1.5 = slightly turned → factor 1.0-2.0
    // - ratio 1.5+ = clearly turned → factor 2.0 (cap - still detect asymmetry)
    // Higher threshold to avoid false positive from facial expressions
    if (ratio < 1.25) return 1.0;  // Most expressions stay in this range
    if (ratio > 1.5) return 2.0;   // Cap at 2.0 - still detect real asymmetry
    
    // Linear scaling for smooth transition
    // ratio 1.25 → 1.0, ratio 1.5 → 2.0
    final t = (ratio - 1.25) / (1.5 - 1.25); // 0 to 1
    return 1.0 + t; // Linear: 1.0 → 2.0
  }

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

    // --- METRIC 1: MOUTH ASYMMETRY ---
    // Focus ONLY on VERTICAL droop (key indicator of facial palsy)
    // Width/distance metrics are unreliable due to natural nose position variance
    final mouthL = landmarks[mouthLeft];
    final mouthR = landmarks[mouthRight];
    
    // Vertical drop difference (one corner lower than other) - ONLY reliable measure
    final dropL = _getVerticalDistance(mouthL, leftEyeC, faceVertical, faceVertNorm);
    final dropR = _getVerticalDistance(mouthR, rightEyeC, faceVertical, faceVertNorm);
    final verticalMouthAsym = (dropL - dropR).abs() / iod;
    
    // DEBUG: Print raw mouth measurements
    print('MOUTH dropL=${dropL.toStringAsFixed(1)} dropR=${dropR.toStringAsFixed(1)} diff=${(dropL-dropR).abs().toStringAsFixed(1)}');
    
    // Use ONLY vertical droop - skip width metrics (unreliable)
    final mouthAsym = verticalMouthAsym;
    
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
    
    // DEBUG: Print eye opening heights
    print('EYE hL=${hL.toStringAsFixed(1)} hR=${hR.toStringAsFixed(1)} IOD=${iod.toStringAsFixed(1)}');
    
    final eyeAsym = (hL - hR).abs() / iod;

    // --- YAW DETECTION (EARLY) ---
    // Detect if face is turned - CRITICAL for mouth asymmetry correction
    final nosePt2 = landmarks[noseTip];
    final yawFactor = _detectYawFactor(leftEyeC, rightEyeC, nosePt2);
    
    // Debug: Print RAW values before correction
    print('RAW E:${eyeAsym.toStringAsFixed(3)} M:${mouthAsym.toStringAsFixed(3)} B:${browAsym.toStringAsFixed(3)} YAW:${yawFactor.toStringAsFixed(1)}');
    
    // --- PERSPECTIVE CORRECTION ---
    // IMPORTANT: Do NOT correct mouth asymmetry - that's what we're measuring!
    // Mouth asymmetry = key indicator of facial palsy / stroke
    // Only correct eye/brow for perspective (less important for diagnosis)
    final correctedMouthAsym = mouthAsym; // NO CORRECTION - must detect real asymmetry
    final correctedBrowAsym = browAsym / yawFactor;
    // Eye asymmetry is less affected by yaw (vertical measurement)
    final correctedEyeAsym = eyeAsym / sqrt(yawFactor);

    // --- SCORING ---
    return _calculateScores(correctedEyeAsym, correctedMouthAsym, correctedBrowAsym, yawFactor);
  }

  /// Calculate Sunnybrook-style scores - SENSITIVE for detecting asymmetry
  /// Asymmetry values are already yaw-corrected, so use fixed thresholds here
  AsymmetryMetrics _calculateScores(double eyeAsym, double mouthAsym, double browAsym, double yawFactor) {
    // SENSITIVE baselines - vertical-only mouth measurement gives smaller values
    // From testing: normal relaxed face shows M:0.00-0.01 (dropL≈dropR)
    const double eyeBaseline = 0.015;   // 1.5% natural eye variation
    const double mouthBaseline = 0.01;  // 1% - vertical droop only is very precise
    const double browBaseline = 0.02;   // 2% natural brow variation
    
    // HIGH penalties - detect small asymmetry
    // Eye: baseline 0.015 → 5pts, asymmetry 0.08 → 0pts
    const double eyePenalty = 77.0;   // 5 / (0.08 - 0.015) = 77
    // Mouth: baseline 0.01 → 5pts, asymmetry 0.06 → 0pts (vertical droop is very sensitive)
    const double mouthPenalty = 100.0;  // 5 / (0.06 - 0.01) = 100
    // Brow: baseline 0.02 → 5pts, asymmetry 0.08 → 0pts
    const double browPenalty = 83.0;   // 5 / (0.08 - 0.02) = 83
    
    // Eye: Critical for facial palsy detection
    final eyeScore = max(0.0, 5.0 - max(0.0, eyeAsym - eyeBaseline) * eyePenalty);
    
    // Mouth: Most visible sign of asymmetry
    final mouthScore = max(0.0, 5.0 - max(0.0, mouthAsym - mouthBaseline) * mouthPenalty);
    
    // Brow: Secondary indicator
    final browScore = max(0.0, 5.0 - max(0.0, browAsym - browBaseline) * browPenalty);
    
    // Cheek/Overall: Combined measure with sensitive baseline
    const double cheekBaseline = 0.015;  // Average of baselines
    final combinedAsym = max(0.0, (eyeAsym + mouthAsym + browAsym) / 3 - cheekBaseline);
    final cheekScore = max(0.0, 5.0 - combinedAsym * 80.0);
    
    final total = eyeScore + mouthScore + browScore + cheekScore;
    final sunnybrook = min(20.0, max(0.0, total));
    
    // Debug output with yaw info (minimal for performance)
    print('YAW:${yawFactor.toStringAsFixed(1)} E:${eyeAsym.toStringAsFixed(2)} M:${mouthAsym.toStringAsFixed(2)} B:${browAsym.toStringAsFixed(2)} → ${(sunnybrook*5).toStringAsFixed(0)}%');
    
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
