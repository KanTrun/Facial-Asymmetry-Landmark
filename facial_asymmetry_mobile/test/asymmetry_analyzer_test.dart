import 'dart:math';
import 'package:facial_asymmetry_mobile/data/services/asymmetry_analyzer.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('AsymmetryAnalyzer (Vector Projection Method)', () {
    late AsymmetryAnalyzer analyzer;

    setUp(() {
      analyzer = AsymmetryAnalyzer();
    });

    /// Helper to create symmetric face landmarks
    List<Point<double>> _createSymmetricFace() {
      final landmarks = List.generate(68, (index) => const Point(0.0, 0.0));

      // Eyes (symmetrical vertically)
      for (var i in AsymmetryAnalyzer.leftEye) {
        landmarks[i] = const Point(30.0, 100.0);
      }
      for (var i in AsymmetryAnalyzer.rightEye) {
        landmarks[i] = const Point(70.0, 100.0);
      }

      // Brows
      for (var i in AsymmetryAnalyzer.leftBrow) {
        landmarks[i] = const Point(30.0, 80.0);
      }
      for (var i in AsymmetryAnalyzer.rightBrow) {
        landmarks[i] = const Point(70.0, 80.0);
      }

      // Mouth corners
      landmarks[48] = const Point(35.0, 150.0);
      landmarks[54] = const Point(65.0, 150.0);

      // Nose
      landmarks[30] = const Point(50.0, 120.0);

      return landmarks;
    }

    test('computeAllMetrics handles empty landmarks', () {
      final result = analyzer.computeAllMetrics([]);
      expect(result.totalScore, 0);
      expect(result.sunnybrookScore, 0);
    });

    test('symmetric face gets high score', () {
      final landmarks = _createSymmetricFace();
      final metrics = analyzer.computeAllMetrics(landmarks);

      // Symmetric face should have low asymmetry values
      expect(metrics.eyeAsymmetry, lessThan(0.05));
      expect(metrics.mouthAsymmetry, lessThan(0.05));
      expect(metrics.browAsymmetry, lessThan(0.05));

      // High total score (close to 100)
      expect(metrics.totalScore, greaterThan(80));
    });

    test('tilt-invariance: tilted symmetric face gets similar score', () {
      final landmarks = _createSymmetricFace();
      final metricsUpright = analyzer.computeAllMetrics(landmarks);

      // Rotate all landmarks by 30 degrees around center
      const centerX = 50.0;
      const centerY = 115.0;
      const angleRad = 30 * pi / 180;
      final cosA = cos(angleRad);
      final sinA = sin(angleRad);

      final tiltedLandmarks = landmarks.map((p) {
        final dx = p.x - centerX;
        final dy = p.y - centerY;
        final newX = centerX + dx * cosA - dy * sinA;
        final newY = centerY + dx * sinA + dy * cosA;
        return Point(newX, newY);
      }).toList();

      final metricsTilted = analyzer.computeAllMetrics(tiltedLandmarks);

      // Scores should be similar (within 10 points)
      expect(
        (metricsTilted.totalScore - metricsUpright.totalScore).abs(),
        lessThan(10),
      );
    });

    test('asymmetric mouth droop is detected', () {
      final landmarks = _createSymmetricFace();

      // Make left mouth corner droop
      landmarks[48] = const Point(35.0, 160.0); // Left droops 10px more

      final metrics = analyzer.computeAllMetrics(landmarks);

      // Mouth asymmetry should be detected
      expect(metrics.mouthAsymmetry, greaterThan(0.05));

      // Score should be lower than perfect
      expect(metrics.totalScore, lessThan(90));
    });

    test('getClinicalInterpretation returns correct severity', () {
      expect(
        analyzer.getClinicalInterpretation(19)['severity'],
        'Excellent',
      );
      expect(
        analyzer.getClinicalInterpretation(15)['severity'],
        'Mild',
      );
      expect(
        analyzer.getClinicalInterpretation(10)['severity'],
        'Moderate',
      );
      expect(
        analyzer.getClinicalInterpretation(5)['severity'],
        'Severe',
      );
    });
  });
}
