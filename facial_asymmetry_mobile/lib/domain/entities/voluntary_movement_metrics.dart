class VoluntaryMovementMetrics {
  final double asymmetryRatio;
  final double leftChange;
  final double rightChange;
  final String severity;
  final String affectedSide;

  VoluntaryMovementMetrics({
    required this.asymmetryRatio,
    required this.leftChange,
    required this.rightChange,
    required this.severity,
    required this.affectedSide,
  });

  factory VoluntaryMovementMetrics.empty() {
    return VoluntaryMovementMetrics(
      asymmetryRatio: 0.0,
      leftChange: 0.0,
      rightChange: 0.0,
      severity: 'normal',
      affectedSide: 'symmetric',
    );
  }

  Map<String, dynamic> toJson() {
    return {
      'asymmetry_ratio': asymmetryRatio,
      'left_change': leftChange,
      'right_change': rightChange,
      'severity': severity,
      'affected_side': affectedSide,
    };
  }
}
