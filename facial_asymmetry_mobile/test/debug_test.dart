import 'dart:math';
import 'package:facial_asymmetry_mobile/data/services/asymmetry_analyzer.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('Debug IOD', () {
    final analyzer = AsymmetryAnalyzer();
    final landmarks = List.generate(68, (index) => Point(0.0, 0.0));

    // Set eyes first
    for (var i in AsymmetryAnalyzer.leftEye) landmarks[i] = Point(20.0, 10.0);
    for (var i in AsymmetryAnalyzer.rightEye) landmarks[i] = Point(80.0, 10.0);

    // Set outer corners to define IOD=100 explicitly
    landmarks[36] = Point(0.0, 10.0);
    landmarks[45] = Point(100.0, 10.0);

    // Check IOD manually
    final p36 = landmarks[36];
    final p45 = landmarks[45];
    final iod = sqrt(pow(p36.x - p45.x, 2) + pow(p36.y - p45.y, 2));
    print('DEBUG: P36=${p36}, P45=${p45}, IOD=$iod');

    final normalized = analyzer.normalizeLandmarks(landmarks);
    print('DEBUG: Norm36=${normalized[36]}, Norm45=${normalized[45]}');

    // Check mouth
    landmarks[48] = Point(30.0, 50.0);
    landmarks[54] = Point(70.0, 60.0);

    final m1 = landmarks[48];
    final m2 = landmarks[54];
    final mNorm1 = normalized[48]; // Warning: normalized was computed before mouth set? No, wait.

    // Recalculate normalized with mouth
    final normalizedWithMouth = analyzer.normalizeLandmarks(landmarks);
    final mNormNew1 = normalizedWithMouth[48];
    final mNormNew2 = normalizedWithMouth[54];

    print('DEBUG: MouthNorm1=$mNormNew1, MouthNorm2=$mNormNew2');
    print('DEBUG: MouthDiff=${(mNormNew1.y - mNormNew2.y).abs()}');

    final score = analyzer.computeSunnybrookResting(landmarks);
    print('DEBUG: Score=$score');
  });
}
