import 'dart:ui';
import 'package:facial_asymmetry_mobile/domain/entities/asymmetry_metrics.dart';
import 'package:flutter/material.dart';

/// Modern glassmorphic metrics panel widget
class MetricsPanel extends StatelessWidget {
  final AsymmetryMetrics? metrics;
  final bool isVisible;

  const MetricsPanel({
    super.key,
    required this.metrics,
    this.isVisible = true,
  });

  @override
  Widget build(BuildContext context) {
    if (!isVisible || metrics == null) return const SizedBox.shrink();

    final interpretation = ClinicalInterpretation.fromScore(metrics!.totalScore);

    return ClipRRect(
      borderRadius: BorderRadius.circular(20),
      child: BackdropFilter(
        filter: ImageFilter.blur(sigmaX: 15, sigmaY: 15),
        child: Container(
          padding: const EdgeInsets.all(20),
          decoration: BoxDecoration(
            color: Colors.black.withOpacity(0.3),
            borderRadius: BorderRadius.circular(20),
            border: Border.all(
              color: Colors.white.withOpacity(0.1),
              width: 1.5,
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              // Header
              Row(
                children: [
                  Container(
                    padding: const EdgeInsets.all(8),
                    decoration: BoxDecoration(
                      color: const Color(0xFF00D4FF).withOpacity(0.2),
                      borderRadius: BorderRadius.circular(10),
                    ),
                    child: const Icon(
                      Icons.analytics_rounded,
                      color: Color(0xFF00D4FF),
                      size: 20,
                    ),
                  ),
                  const SizedBox(width: 12),
                  const Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        "Analysis Results",
                        style: TextStyle(
                          color: Colors.white,
                          fontSize: 14,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      Text(
                        "Real-time metrics",
                        style: TextStyle(
                          color: Colors.white54,
                          fontSize: 10,
                        ),
                      ),
                    ],
                  ),
                ],
              ),
              
              const SizedBox(height: 20),
              
              // Main score
              _buildMainScore(),
              
              const SizedBox(height: 16),
              
              // Divider
              Container(
                height: 1,
                decoration: BoxDecoration(
                  gradient: LinearGradient(
                    colors: [
                      Colors.transparent,
                      Colors.white.withOpacity(0.2),
                      Colors.transparent,
                    ],
                  ),
                ),
              ),
              
              const SizedBox(height: 16),
              
              // Detail metrics
              _buildDetailMetric("Eye", metrics!.eyeAsymmetry, Icons.remove_red_eye_outlined),
              _buildDetailMetric("Mouth", metrics!.mouthAsymmetry, Icons.sentiment_satisfied_outlined),
              _buildDetailMetric("Brow", metrics!.browAsymmetry, Icons.face_outlined),
              
              const SizedBox(height: 16),
              
              // Severity badge
              _buildSeverityBadge(interpretation),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildMainScore() {
    final score = metrics!.totalScore;
    final color = _getScoreColor(score);
    
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              "Symmetry Score",
              style: TextStyle(
                color: Colors.white70,
                fontSize: 12,
              ),
            ),
            const SizedBox(height: 4),
            Row(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                Text(
                  score.toStringAsFixed(0),
                  style: TextStyle(
                    color: color,
                    fontSize: 36,
                    fontWeight: FontWeight.bold,
                  ),
                ),
                const Padding(
                  padding: EdgeInsets.only(bottom: 6),
                  child: Text(
                    "/100",
                    style: TextStyle(
                      color: Colors.white54,
                      fontSize: 14,
                    ),
                  ),
                ),
              ],
            ),
          ],
        ),
        
        // Circular indicator
        SizedBox(
          width: 60,
          height: 60,
          child: Stack(
            children: [
              CircularProgressIndicator(
                value: score / 100,
                strokeWidth: 6,
                backgroundColor: Colors.white.withOpacity(0.1),
                valueColor: AlwaysStoppedAnimation<Color>(color),
              ),
              Center(
                child: Icon(
                  _getScoreIcon(score),
                  color: color,
                  size: 24,
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildDetailMetric(String label, double value, IconData icon) {
    final percentage = (value * 100).clamp(0, 100);
    final color = _getAsymmetryColor(value);
    
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 6),
      child: Row(
        children: [
          Icon(icon, color: Colors.white54, size: 16),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              label,
              style: const TextStyle(
                color: Colors.white70,
                fontSize: 12,
              ),
            ),
          ),
          // Progress bar
          Expanded(
            flex: 2,
            child: Container(
              height: 6,
              decoration: BoxDecoration(
                color: Colors.white.withOpacity(0.1),
                borderRadius: BorderRadius.circular(3),
              ),
              child: FractionallySizedBox(
                alignment: Alignment.centerLeft,
                widthFactor: (percentage / 30).clamp(0, 1),
                child: Container(
                  decoration: BoxDecoration(
                    color: color,
                    borderRadius: BorderRadius.circular(3),
                  ),
                ),
              ),
            ),
          ),
          const SizedBox(width: 10),
          SizedBox(
            width: 45,
            child: Text(
              "${percentage.toStringAsFixed(1)}%",
              style: TextStyle(
                color: color,
                fontSize: 11,
                fontWeight: FontWeight.bold,
              ),
              textAlign: TextAlign.right,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildSeverityBadge(ClinicalInterpretation interpretation) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
      decoration: BoxDecoration(
        color: _getColor(interpretation.color).withOpacity(0.15),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(
          color: _getColor(interpretation.color).withOpacity(0.3),
        ),
      ),
      child: Row(
        children: [
          Icon(
            _getSeverityIcon(interpretation.severity),
            color: _getColor(interpretation.color),
            size: 18,
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  interpretation.severity,
                  style: TextStyle(
                    color: _getColor(interpretation.color),
                    fontSize: 12,
                    fontWeight: FontWeight.bold,
                  ),
                ),
                Text(
                  interpretation.recommendation,
                  style: TextStyle(
                    color: Colors.white.withOpacity(0.6),
                    fontSize: 10,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Color _getScoreColor(double score) {
    if (score >= 80) return const Color(0xFF4CAF50);
    if (score >= 60) return const Color(0xFFFF9800);
    if (score >= 40) return const Color(0xFFFF5722);
    return const Color(0xFFF44336);
  }

  Color _getAsymmetryColor(double value) {
    if (value < 0.05) return const Color(0xFF4CAF50);
    if (value < 0.10) return const Color(0xFFFF9800);
    if (value < 0.20) return const Color(0xFFFF5722);
    return const Color(0xFFF44336);
  }

  IconData _getScoreIcon(double score) {
    if (score >= 80) return Icons.check_circle;
    if (score >= 60) return Icons.info;
    return Icons.warning;
  }

  IconData _getSeverityIcon(String severity) {
    if (severity.contains("Excellent")) return Icons.verified;
    if (severity.contains("Mild")) return Icons.info_outline;
    if (severity.contains("Moderate")) return Icons.warning_amber;
    return Icons.error_outline;
  }

  Color _getColor(String colorName) {
    switch (colorName) {
      case "green": return const Color(0xFF4CAF50);
      case "yellow": return const Color(0xFFFFEB3B);
      case "orange": return const Color(0xFFFF9800);
      case "red": return const Color(0xFFF44336);
      default: return Colors.grey;
    }
  }
}
