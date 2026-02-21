import 'dart:math';
import 'package:facial_asymmetry_mobile/data/services/voluntary_movement_analyzer.dart';

enum MovementState {
  idle,
  resting,
  transition,
  smile,
  eyeClosure,
  frown,
  complete
}

class MovementProtocolState {
  final MovementState state;
  final String prompt;
  final double progress;
  final bool baselineCaptured;
  final bool movementDetected;

  MovementProtocolState({
    required this.state,
    required this.prompt,
    required this.progress,
    required this.baselineCaptured,
    required this.movementDetected,
  });
}

class MovementProtocol {
  final double holdDuration;
  final double transitionDuration;

  // State management
  MovementState currentState = MovementState.idle;
  int? stateStartTime;
  int currentMovementIndex = 0;

  // Baseline capture
  List<Point<double>>? baselineLandmarks;
  final List<List<Point<double>>> _baselineFrames = [];

  // Movement sequence
  final List<MovementState> _movementSequence = [
    MovementState.resting,
    MovementState.smile,
    MovementState.eyeClosure,
    MovementState.frown
  ];

  // Prompts
  final Map<MovementState, String> _prompts = {
    MovementState.idle: "Click 'Start Assessment' to begin",
    MovementState.resting: "Please relax your face",
    MovementState.transition: "Get ready...",
    MovementState.smile: "Please smile!",
    MovementState.eyeClosure: "Close your eyes!",
    MovementState.frown: "Please frown!",
    MovementState.complete: "Assessment complete"
  };

  final VoluntaryMovementAnalyzer _analyzer = VoluntaryMovementAnalyzer();

  MovementProtocol({
    this.holdDuration = 3.0,
    this.transitionDuration = 2.0,
  });

  void start() {
    currentState = MovementState.resting;
    stateStartTime = DateTime.now().millisecondsSinceEpoch;
    currentMovementIndex = 0;
    baselineLandmarks = null;
    _baselineFrames.clear();
  }

  void reset() {
    currentState = MovementState.idle;
    stateStartTime = null;
    currentMovementIndex = 0;
    baselineLandmarks = null;
    _baselineFrames.clear();
  }

  MovementProtocolState update(List<Point<double>>? landmarks) {
    if (currentState == MovementState.idle) {
      return MovementProtocolState(
        state: MovementState.idle,
        prompt: _prompts[MovementState.idle]!,
        progress: 0.0,
        baselineCaptured: false,
        movementDetected: false,
      );
    }

    final currentTime = DateTime.now().millisecondsSinceEpoch;
    final elapsed = (currentTime - (stateStartTime ?? currentTime)) / 1000.0;

    // Handle state transitions
    if (currentState == MovementState.resting) {
      if (landmarks != null) {
        _captureBaselineFrame(landmarks);
      }

      if (elapsed >= holdDuration) {
        _finalizeBaseline();
        _transitionToNextMovement();
      }
    } else if (currentState == MovementState.transition) {
      if (elapsed >= transitionDuration) {
        _advanceToMovement();
      }
    } else if ([MovementState.smile, MovementState.eyeClosure, MovementState.frown].contains(currentState)) {
      if (elapsed >= holdDuration) {
        if (currentMovementIndex < _movementSequence.length - 1) {
          _transitionToNextMovement();
        } else {
          currentState = MovementState.complete;
          stateStartTime = DateTime.now().millisecondsSinceEpoch;
        }
      }
    }

    // Validate movement
    bool movementDetected = false;
    if ([MovementState.smile, MovementState.eyeClosure, MovementState.frown].contains(currentState)) {
      if (landmarks != null && baselineLandmarks != null) {
        movementDetected = _validateMovement(currentState, landmarks, baselineLandmarks!);
      }
    }

    return MovementProtocolState(
      state: currentState,
      prompt: _getCurrentPrompt(),
      progress: _calculateProgress(),
      baselineCaptured: baselineLandmarks != null,
      movementDetected: movementDetected,
    );
  }

  void _captureBaselineFrame(List<Point<double>> landmarks) {
    _baselineFrames.add(List.from(landmarks));
    // Keep last 30 frames (~1 second at 30 FPS)
    if (_baselineFrames.length > 30) {
      _baselineFrames.removeAt(0);
    }
  }

  void _finalizeBaseline() {
    if (_baselineFrames.isNotEmpty) {
      // Calculate mean landmarks
      final numPoints = _baselineFrames[0].length;
      final meanLandmarks = List<Point<double>>.filled(numPoints, const Point(0, 0));

      for (int i = 0; i < numPoints; i++) {
        double sumX = 0;
        double sumY = 0;
        for (final frame in _baselineFrames) {
          sumX += frame[i].x;
          sumY += frame[i].y;
        }
        meanLandmarks[i] = Point(
          sumX / _baselineFrames.length,
          sumY / _baselineFrames.length
        );
      }
      baselineLandmarks = meanLandmarks;
    }
  }

  void _transitionToNextMovement() {
    currentState = MovementState.transition;
    stateStartTime = DateTime.now().millisecondsSinceEpoch;
    currentMovementIndex++;
  }

  void _advanceToMovement() {
    if (currentMovementIndex < _movementSequence.length) {
      currentState = _movementSequence[currentMovementIndex];
      stateStartTime = DateTime.now().millisecondsSinceEpoch;
    }
  }

  double _calculateProgress() {
    if (currentState == MovementState.idle) return 0.0;
    if (currentState == MovementState.complete) return 1.0;

    final segmentProgress = {
      MovementState.resting: [0.0, 0.2],
      MovementState.smile: [0.2, 0.45],
      MovementState.eyeClosure: [0.45, 0.72],
      MovementState.frown: [0.72, 1.0],
    };

    if (segmentProgress.containsKey(currentState)) {
      final range = segmentProgress[currentState]!;
      final start = range[0];
      final end = range[1];

      final elapsed = (DateTime.now().millisecondsSinceEpoch - (stateStartTime ?? 0)) / 1000.0;
      final segmentPercent = min(1.0, elapsed / holdDuration);

      return start + (end - start) * segmentPercent;
    } else if (currentState == MovementState.transition) {
      if (currentMovementIndex > 0) {
        final prevState = _movementSequence[currentMovementIndex - 1];
        if (segmentProgress.containsKey(prevState)) {
          return segmentProgress[prevState]![1];
        }
      }
    }

    return 0.5;
  }

  String _getCurrentPrompt() {
    if (currentState == MovementState.transition) {
      if (currentMovementIndex < _movementSequence.length) {
        final nextState = _movementSequence[currentMovementIndex];
        return "Get ready: ${_prompts[nextState] ?? 'Next movement'}";
      }
    }
    return _prompts[currentState] ?? "";
  }

  bool _validateMovement(
    MovementState state,
    List<Point<double>> current,
    List<Point<double>> baseline
  ) {
    // Calculate IOD for threshold scaling
    final leftEyeOuter = baseline[VoluntaryMovementAnalyzer.leftEyeOuter];
    final rightEyeOuter = baseline[VoluntaryMovementAnalyzer.rightEyeOuter];
    final iod = sqrt(pow(leftEyeOuter.x - rightEyeOuter.x, 2) +
                     pow(leftEyeOuter.y - rightEyeOuter.y, 2));

    if (iod < 1e-6) return false;

    if (state == MovementState.smile) {
      // Mouth corners (48, 54) move up
      final leftChange = (baseline[VoluntaryMovementAnalyzer.mouthLeftCorner].y - current[VoluntaryMovementAnalyzer.mouthLeftCorner].y) / iod;
      final rightChange = (baseline[VoluntaryMovementAnalyzer.mouthRightCorner].y - current[VoluntaryMovementAnalyzer.mouthRightCorner].y) / iod;
      return (leftChange > 0.05) || (rightChange > 0.05);
    } else if (state == MovementState.eyeClosure) {
      // Check eye closure amount
      final metrics = _analyzer.computeEyeClosureAsymmetry(baseline, current);
      return (metrics.leftChange > 0.15) || (metrics.rightChange > 0.15);
    } else if (state == MovementState.frown) {
      // Brows move down
      final metrics = _analyzer.computeFrownAsymmetry(baseline, current);
      return (metrics.leftChange > 0.05) || (metrics.rightChange > 0.05);
    }

    return false;
  }
}
