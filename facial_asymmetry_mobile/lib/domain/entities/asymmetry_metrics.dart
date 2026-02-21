class AsymmetryMetrics {
  final double eyeAsymmetry;
  final double mouthAsymmetry;
  final double browAsymmetry;
  final double sunnybrookScore;
  final double totalScore;

  AsymmetryMetrics({
    required this.eyeAsymmetry,
    required this.mouthAsymmetry,
    required this.browAsymmetry,
    required this.sunnybrookScore,
    required this.totalScore,
  });

  Map<String, dynamic> toJson() {
    return {
      'eye_asymmetry': eyeAsymmetry,
      'mouth_asymmetry': mouthAsymmetry,
      'brow_asymmetry': browAsymmetry,
      'sunnybrook_resting': sunnybrookScore,
      'total_score': totalScore,
    };
  }

  factory AsymmetryMetrics.fromJson(Map<String, dynamic> json) {
    return AsymmetryMetrics(
      eyeAsymmetry: json['eye_asymmetry'] ?? 0.0,
      mouthAsymmetry: json['mouth_asymmetry'] ?? 0.0,
      browAsymmetry: json['brow_asymmetry'] ?? 0.0,
      sunnybrookScore: json['sunnybrook_resting'] ?? 0.0,
      totalScore: json['total_score'] ?? 0.0,
    );
  }
}

class ClinicalInterpretation {
  final String severity;
  final String recommendation;
  final String color;
  final String urgency;

  ClinicalInterpretation({
    required this.severity,
    required this.recommendation,
    required this.color,
    required this.urgency,
  });

  factory ClinicalInterpretation.fromScore(double score) {
    // score is 0-100 (totalScore, not sunnybrookScore)
    // Higher score = more symmetric (better)
    if (score >= 85) {
      return ClinicalInterpretation(
        severity: 'Excellent Symmetry',
        recommendation: 'No asymmetry concern',
        color: 'green',
        urgency: 'none',
      );
    } else if (score >= 65) {
      return ClinicalInterpretation(
        severity: 'Mild Asymmetry',
        recommendation: 'Monitor for changes',
        color: 'yellow',
        urgency: 'low',
      );
    } else if (score >= 40) {
      return ClinicalInterpretation(
        severity: 'Moderate Asymmetry',
        recommendation: 'Refer to specialist',
        color: 'orange',
        urgency: 'medium',
      );
    } else {
      return ClinicalInterpretation(
        severity: 'Severe Asymmetry',
        recommendation: 'Urgent medical referral',
        color: 'red',
        urgency: 'high',
      );
    }
  }
}
