import 'dart:math';
import 'package:facial_asymmetry_mobile/data/services/inference_service.dart';
import 'package:facial_asymmetry_mobile/data/services/movement_protocol.dart';
import 'package:flutter/material.dart';

/// Custom painter for rendering facial landmarks on camera preview
class LandmarkPainter extends CustomPainter {
  final InferenceResult? result;
  final bool showLandmarks;
  final bool showBBox;
  final Size? previewSize;

  // Landmark groups for 68-point model
  static const List<int> jawline = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
  static const List<int> leftBrow = [17, 18, 19, 20, 21];
  static const List<int> rightBrow = [22, 23, 24, 25, 26];
  static const List<int> noseBridge = [27, 28, 29, 30];
  static const List<int> noseBottom = [31, 32, 33, 34, 35];
  static const List<int> leftEye = [36, 37, 38, 39, 40, 41];
  static const List<int> rightEye = [42, 43, 44, 45, 46, 47];
  static const List<int> outerLip = [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59];
  static const List<int> innerLip = [60, 61, 62, 63, 64, 65, 66, 67];

  LandmarkPainter({
    this.result,
    this.showLandmarks = true,
    this.showBBox = true,
    this.previewSize,
  });

  @override
  void paint(Canvas canvas, Size size) {
    if (result == null || result!.landmarks.isEmpty) return;

    final landmarks = result!.landmarks;
    if (landmarks.length < 68) return;

    final letterbox = result!.letterboxInfo;
    
    // Transform landmarks from model space (640x640 letterboxed) to display space
    // Step 1: Inverse letterbox transform (640x640 → original rotated image)
    // Step 2: Scale to display widget size
    // NOTE: No un-flip needed - front camera preview is already mirrored to match model input
    final screenLandmarks = landmarks.map((point) {
      double x = point.x;
      double y = point.y;
      
      if (letterbox != null) {
        // Step 1: Inverse letterbox transform
        x = (x - letterbox.offsetX) / letterbox.scale;
        y = (y - letterbox.offsetY) / letterbox.scale;
        
        // Step 2: Scale to display size (no flip needed)
        final scaleX = size.width / letterbox.originalWidth;
        final scaleY = size.height / letterbox.originalHeight;
        x *= scaleX;
        y *= scaleY;
      } else {
        // Fallback: simple scale from 640x640
        x = x * size.width / 640.0;
        y = y * size.height / 640.0;
      }
      
      return Offset(x, y);
    }).toList();

    if (showBBox) {
      _drawBoundingBox(canvas, screenLandmarks);
    }

    if (showLandmarks) {
      _drawConnections(canvas, screenLandmarks);
      _drawLandmarkPoints(canvas, screenLandmarks);
    }

    _drawProtocolOverlay(canvas, size);
  }

  void _drawConnections(Canvas canvas, List<Offset> landmarks) {
    final connectionPaint = Paint()
      ..color = Colors.white.withOpacity(0.4)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 0.8;

    // Draw connections for each facial region
    _drawPath(canvas, landmarks, jawline, connectionPaint, closed: false);
    _drawPath(canvas, landmarks, leftBrow, connectionPaint, closed: false);
    _drawPath(canvas, landmarks, rightBrow, connectionPaint, closed: false);
    _drawPath(canvas, landmarks, noseBridge, connectionPaint, closed: false);
    _drawPath(canvas, landmarks, noseBottom, connectionPaint, closed: false);
    _drawPath(canvas, landmarks, leftEye, connectionPaint, closed: true);
    _drawPath(canvas, landmarks, rightEye, connectionPaint, closed: true);
    _drawPath(canvas, landmarks, outerLip, connectionPaint, closed: true);
    _drawPath(canvas, landmarks, innerLip, connectionPaint, closed: true);
  }

  void _drawPath(Canvas canvas, List<Offset> landmarks, List<int> indices, 
                 Paint paint, {bool closed = false}) {
    if (indices.isEmpty) return;

    final path = Path();
    path.moveTo(landmarks[indices[0]].dx, landmarks[indices[0]].dy);
    
    for (int i = 1; i < indices.length; i++) {
      path.lineTo(landmarks[indices[i]].dx, landmarks[indices[i]].dy);
    }
    
    if (closed) path.close();
    canvas.drawPath(path, paint);
  }

  void _drawLandmarkPoints(Canvas canvas, List<Offset> landmarks) {
    for (int i = 0; i < landmarks.length; i++) {
      final center = landmarks[i];
      
      // Color based on region - smaller dots for precision tracking
      Color color;
      double radius;
      
      if (leftEye.contains(i) || rightEye.contains(i)) {
        color = const Color(0xFF00D4FF); // Cyan for eyes
        radius = 1.8;
      } else if (outerLip.contains(i) || innerLip.contains(i)) {
        color = const Color(0xFFFF6B6B); // Red for mouth
        radius = 1.5;
      } else if (leftBrow.contains(i) || rightBrow.contains(i)) {
        color = const Color(0xFFFFE66D); // Yellow for brows
        radius = 1.5;
      } else if (noseBridge.contains(i) || noseBottom.contains(i)) {
        color = const Color(0xFF4ECDC4); // Teal for nose
        radius = 1.3;
      } else {
        color = const Color(0xFF95E1A3); // Green for jawline
        radius = 1.2;
      }

      // Main point (no glow for cleaner tracking)
      final paint = Paint()
        ..color = color
        ..style = PaintingStyle.fill;
      canvas.drawCircle(center, radius, paint);
    }
  }

  void _drawBoundingBox(Canvas canvas, List<Offset> landmarks) {
    double minX = double.infinity, minY = double.infinity;
    double maxX = double.negativeInfinity, maxY = double.negativeInfinity;

    for (var point in landmarks) {
      minX = min(minX, point.dx);
      minY = min(minY, point.dy);
      maxX = max(maxX, point.dx);
      maxY = max(maxY, point.dy);
    }

    // Add padding
    const padding = 20.0;
    final rect = RRect.fromLTRBR(
      minX - padding, minY - padding,
      maxX + padding, maxY + padding,
      const Radius.circular(12),
    );

    // Gradient border (thinner for cleaner look)
    final paint = Paint()
      ..shader = const LinearGradient(
        colors: [Color(0xFF00D4FF), Color(0xFF7B68EE)],
      ).createShader(rect.outerRect)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.5;

    canvas.drawRRect(rect, paint);

    // Corner accents
    _drawCornerAccents(canvas, rect.outerRect);
  }

  void _drawCornerAccents(Canvas canvas, Rect rect) {
    final accentPaint = Paint()
      ..color = const Color(0xFF00D4FF)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3.0
      ..strokeCap = StrokeCap.round;

    const cornerLength = 15.0;

    // Top-left
    canvas.drawLine(
      Offset(rect.left, rect.top + cornerLength),
      rect.topLeft,
      accentPaint,
    );
    canvas.drawLine(
      rect.topLeft,
      Offset(rect.left + cornerLength, rect.top),
      accentPaint,
    );

    // Top-right
    canvas.drawLine(
      Offset(rect.right - cornerLength, rect.top),
      rect.topRight,
      accentPaint,
    );
    canvas.drawLine(
      rect.topRight,
      Offset(rect.right, rect.top + cornerLength),
      accentPaint,
    );

    // Bottom-left
    canvas.drawLine(
      Offset(rect.left, rect.bottom - cornerLength),
      rect.bottomLeft,
      accentPaint,
    );
    canvas.drawLine(
      rect.bottomLeft,
      Offset(rect.left + cornerLength, rect.bottom),
      accentPaint,
    );

    // Bottom-right
    canvas.drawLine(
      Offset(rect.right - cornerLength, rect.bottom),
      rect.bottomRight,
      accentPaint,
    );
    canvas.drawLine(
      rect.bottomRight,
      Offset(rect.right, rect.bottom - cornerLength),
      accentPaint,
    );
  }

  void _drawProtocolOverlay(Canvas canvas, Size size) {
    if (result?.protocolState == null) return;
    final state = result!.protocolState!;
    if (state.state == MovementState.idle) return;

    // Progress bar background
    final bgPaint = Paint()
      ..color = Colors.black.withOpacity(0.4)
      ..style = PaintingStyle.fill;
    
    final bgRect = RRect.fromLTRBR(30, 60, size.width - 30, 72, const Radius.circular(6));
    canvas.drawRRect(bgRect, bgPaint);

    // Progress fill with gradient
    final progressWidth = (size.width - 60) * state.progress;
    if (progressWidth > 0) {
      final progressRect = RRect.fromLTRBR(30, 60, 30 + progressWidth, 72, const Radius.circular(6));
      final progressPaint = Paint()
        ..shader = const LinearGradient(
          colors: [Color(0xFF00D4FF), Color(0xFF7B68EE)],
        ).createShader(progressRect.outerRect);
      canvas.drawRRect(progressRect, progressPaint);
    }

    // Prompt text
    final textPainter = TextPainter(
      text: TextSpan(
        text: state.prompt,
        style: TextStyle(
          color: Colors.white,
          fontSize: 20,
          fontWeight: FontWeight.w600,
          shadows: [
            Shadow(blurRadius: 8, color: Colors.black.withOpacity(0.8)),
          ],
        ),
      ),
      textDirection: TextDirection.ltr,
      textAlign: TextAlign.center,
    );

    textPainter.layout(maxWidth: size.width - 40);
    textPainter.paint(canvas, Offset((size.width - textPainter.width) / 2, 85));

    // Movement feedback
    if (state.movementDetected) {
      final feedbackPainter = TextPainter(
        text: const TextSpan(
          text: "GOOD!",
          style: TextStyle(
            color: Color(0xFF4CAF50),
            fontSize: 28,
            fontWeight: FontWeight.bold,
            shadows: [Shadow(blurRadius: 6, color: Colors.black)],
          ),
        ),
        textDirection: TextDirection.ltr,
      );
      feedbackPainter.layout();
      feedbackPainter.paint(
        canvas,
        Offset((size.width - feedbackPainter.width) / 2, size.height / 2),
      );
    }
  }

  @override
  bool shouldRepaint(covariant LandmarkPainter oldDelegate) {
    return oldDelegate.result != result ||
           oldDelegate.showLandmarks != showLandmarks ||
           oldDelegate.showBBox != showBBox;
  }
}

/// Heatmap painter for asymmetry visualization
class HeatmapPainter extends CustomPainter {
  final InferenceResult result;

  HeatmapPainter(this.result);

  @override
  void paint(Canvas canvas, Size size) {
    final landmarks = result.landmarks;
    if (landmarks.isEmpty || landmarks.length < 68) return;
    
    final letterbox = result.letterboxInfo;

    // Transform landmarks from model space to display space
    List<Offset> transformedLandmarks = landmarks.map((point) {
      double x = point.x;
      double y = point.y;
      
      if (letterbox != null) {
        x = (x - letterbox.offsetX) / letterbox.scale;
        y = (y - letterbox.offsetY) / letterbox.scale;
        // No un-flip needed - camera preview matches model input
        final scaleX = size.width / letterbox.originalWidth;
        final scaleY = size.height / letterbox.originalHeight;
        x *= scaleX;
        y *= scaleY;
      } else {
        x = x * size.width / 640.0;
        y = y * size.height / 640.0;
      }
      
      return Offset(x, y);
    }).toList();

    // Eye regions
    _drawRegion(canvas, transformedLandmarks, [36, 37, 38, 39, 40, 41], 
                const Color(0x6000D4FF));
    _drawRegion(canvas, transformedLandmarks, [42, 43, 44, 45, 46, 47], 
                const Color(0x6000D4FF));

    // Mouth region
    _drawRegion(canvas, transformedLandmarks, [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59], 
                const Color(0x60FF6B6B));
  }

  void _drawRegion(Canvas canvas, List<Offset> landmarks, List<int> indices, Color color) {
    if (indices.isEmpty) return;

    final path = Path();
    path.moveTo(landmarks[indices[0]].dx, landmarks[indices[0]].dy);

    for (int i = 1; i < indices.length; i++) {
      path.lineTo(landmarks[indices[i]].dx, landmarks[indices[i]].dy);
    }
    path.close();

    canvas.drawPath(path, Paint()..color = color..style = PaintingStyle.fill);
  }

  @override
  bool shouldRepaint(covariant HeatmapPainter oldDelegate) => true;
}
