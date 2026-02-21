import 'dart:ui';
import 'package:camera/camera.dart';
import 'package:facial_asymmetry_mobile/data/services/camera_service.dart';
import 'package:facial_asymmetry_mobile/data/services/inference_service.dart';
import 'package:facial_asymmetry_mobile/data/services/movement_protocol.dart';
import 'package:facial_asymmetry_mobile/presentation/widgets/landmark_painter.dart';
import 'package:facial_asymmetry_mobile/presentation/screens/summary_screen.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> with TickerProviderStateMixin {
  final CameraService _cameraService = CameraService();
  final InferenceService _inferenceService = InferenceService();

  bool _isLoading = true;
  InferenceResult? _inferenceResult;
  bool _showLandmarks = true;
  bool _showMetrics = true;
  bool _hasNavigatedToSummary = false;
  int _fps = 0;
  int _lastFrameTime = 0;
  int _frameCount = 0;

  late AnimationController _pulseController;
  late Animation<double> _pulseAnimation;

  @override
  void initState() {
    super.initState();
    SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
    SystemChrome.setSystemUIOverlayStyle(
      const SystemUiOverlayStyle(
        statusBarColor: Colors.transparent,
        statusBarIconBrightness: Brightness.light,
      ),
    );

    _pulseController = AnimationController(
      vsync: this,
      duration: const Duration(seconds: 2),
    )..repeat(reverse: true);

    _pulseAnimation = Tween<double>(begin: 0.8, end: 1.0).animate(
      CurvedAnimation(parent: _pulseController, curve: Curves.easeInOut),
    );

    _initialize();
  }

  Future<void> _initialize() async {
    await _cameraService.initialize();
    await _inferenceService.initialize();
    
    _inferenceService.onResult = (result) {
      if (mounted) {
        final now = DateTime.now().millisecondsSinceEpoch;
        _frameCount++;
        if (now - _lastFrameTime > 1000) {
          _fps = _frameCount;
          _frameCount = 0;
          _lastFrameTime = now;
        }

        setState(() => _inferenceResult = result);

        if (result.protocolState?.state == MovementState.complete && 
            !_hasNavigatedToSummary && result.metrics != null) {
          _hasNavigatedToSummary = true;
          _inferenceService.resetProtocol();

          Navigator.push(
            context,
            MaterialPageRoute(
              builder: (context) => SummaryScreen(metrics: result.metrics!),
            ),
          ).then((_) {
            _hasNavigatedToSummary = false;
            _inferenceService.resetProtocol();
          });
        }
      }
    };

    if (mounted) setState(() => _isLoading = false);

    _cameraService.startImageStream((image) {
      if (!_hasNavigatedToSummary) {
        _inferenceService.processCameraImage(image);
      }
    });
  }

  @override
  void dispose() {
    _pulseController.dispose();
    _cameraService.stopImageStream();
    _cameraService.dispose();
    _inferenceService.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF0A0E21),
      body: _isLoading || !_cameraService.isInitialized
          ? _buildLoadingScreen()
          : _buildMainScreen(),
    );
  }

  Widget _buildLoadingScreen() {
    return Container(
      decoration: const BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [Color(0xFF1A1F3C), Color(0xFF0A0E21)],
        ),
      ),
      child: Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            AnimatedBuilder(
              animation: _pulseAnimation,
              builder: (context, child) {
                return Transform.scale(
                  scale: _pulseAnimation.value,
                  child: Container(
                    width: 100,
                    height: 100,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      gradient: const LinearGradient(
                        colors: [Color(0xFF00D4FF), Color(0xFF7B68EE)],
                      ),
                      boxShadow: [
                        BoxShadow(
                          color: const Color(0xFF00D4FF).withOpacity(0.4),
                          blurRadius: 30,
                          spreadRadius: 5,
                        ),
                      ],
                    ),
                    child: const Icon(
                      Icons.face_retouching_natural,
                      size: 50,
                      color: Colors.white,
                    ),
                  ),
                );
              },
            ),
            const SizedBox(height: 32),
            const Text(
              "Initializing Camera...",
              style: TextStyle(
                color: Colors.white,
                fontSize: 18,
                fontWeight: FontWeight.w500,
                letterSpacing: 1.2,
              ),
            ),
            const SizedBox(height: 8),
            Text(
              "Please wait",
              style: TextStyle(
                color: Colors.white.withOpacity(0.5),
                fontSize: 14,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildMainScreen() {
    return Stack(
      fit: StackFit.expand,
      children: [
        // Camera Preview
        _buildCameraPreview(),
        
        // Top gradient overlay
        _buildTopGradient(),
        
        // Bottom gradient overlay
        _buildBottomGradient(),
        
        // Status bar
        _buildStatusBar(),
        
        // Metrics panel
        if (_showMetrics && _inferenceResult != null)
          _buildMetricsCard(),
        
        // Bottom controls
        _buildBottomControls(),
        
        // No face overlay
        if (_inferenceResult != null && _inferenceResult!.landmarks.isEmpty)
          _buildNoFaceOverlay(),
      ],
    );
  }

  Widget _buildCameraPreview() {
    return ClipRRect(
      child: SizedBox.expand(
        child: FittedBox(
          fit: BoxFit.cover,
          child: SizedBox(
            width: _cameraService.controller!.value.previewSize?.height ?? 1,
            height: _cameraService.controller!.value.previewSize?.width ?? 1,
            child: Stack(
              children: [
                CameraPreview(_cameraService.controller!),
                if (_inferenceResult?.landmarks.isNotEmpty == true)
                  CustomPaint(
                    size: Size(
                      _cameraService.controller!.value.previewSize?.height ?? 640,
                      _cameraService.controller!.value.previewSize?.width ?? 640,
                    ),
                    painter: LandmarkPainter(
                      result: _inferenceResult,
                      showLandmarks: _showLandmarks,
                    ),
                  ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildTopGradient() {
    return Positioned(
      top: 0,
      left: 0,
      right: 0,
      height: 150,
      child: Container(
        decoration: BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: [
              Colors.black.withOpacity(0.7),
              Colors.transparent,
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildBottomGradient() {
    return Positioned(
      bottom: 0,
      left: 0,
      right: 0,
      height: 200,
      child: Container(
        decoration: BoxDecoration(
          gradient: LinearGradient(
            begin: Alignment.bottomCenter,
            end: Alignment.topCenter,
            colors: [
              Colors.black.withOpacity(0.8),
              Colors.transparent,
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildStatusBar() {
    final hasLandmarks = _inferenceResult?.landmarks.isNotEmpty == true;
    
    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
        child: Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            // App title
            Row(
              children: [
                Container(
                  padding: const EdgeInsets.all(8),
                  decoration: BoxDecoration(
                    color: Colors.white.withOpacity(0.1),
                    borderRadius: BorderRadius.circular(10),
                  ),
                  child: const Icon(
                    Icons.face_retouching_natural,
                    color: Color(0xFF00D4FF),
                    size: 24,
                  ),
                ),
                const SizedBox(width: 12),
                const Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text(
                      "Face Analysis",
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 16,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    Text(
                      "Real-time Detection",
                      style: TextStyle(
                        color: Colors.white54,
                        fontSize: 11,
                      ),
                    ),
                  ],
                ),
              ],
            ),
            
            // Status indicators
            Row(
              children: [
                _buildStatusChip(
                  icon: hasLandmarks ? Icons.check_circle : Icons.cancel,
                  label: hasLandmarks ? "Face OK" : "No Face",
                  color: hasLandmarks ? const Color(0xFF4CAF50) : const Color(0xFFFF5252),
                ),
                const SizedBox(width: 8),
                _buildStatusChip(
                  icon: Icons.speed,
                  label: "$_fps FPS",
                  color: _fps >= 15 ? const Color(0xFF4CAF50) : const Color(0xFFFF9800),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildStatusChip({
    required IconData icon,
    required String label,
    required Color color,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: color.withOpacity(0.2),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: color.withOpacity(0.5)),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(icon, color: color, size: 14),
          const SizedBox(width: 4),
          Text(
            label,
            style: TextStyle(
              color: color,
              fontSize: 11,
              fontWeight: FontWeight.w600,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildMetricsCard() {
    final metrics = _inferenceResult!.metrics;
    if (metrics == null) return const SizedBox.shrink();

    return Positioned(
      top: 100,
      right: 16,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(16),
        child: BackdropFilter(
          filter: ImageFilter.blur(sigmaX: 10, sigmaY: 10),
          child: Container(
            width: 160,
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: Colors.black.withOpacity(0.4),
              borderRadius: BorderRadius.circular(16),
              border: Border.all(
                color: Colors.white.withOpacity(0.1),
              ),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const Icon(Icons.analytics, color: Color(0xFF00D4FF), size: 16),
                    const SizedBox(width: 6),
                    const Text(
                      "Analysis",
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 12,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                _buildMetricRow("Score", "${metrics.totalScore.toStringAsFixed(0)}%", 
                    _getScoreColor(metrics.totalScore)),
                _buildMetricRow("Eye", "${(metrics.eyeAsymmetry * 100).toStringAsFixed(1)}%",
                    _getAsymColor(metrics.eyeAsymmetry)),
                _buildMetricRow("Mouth", "${(metrics.mouthAsymmetry * 100).toStringAsFixed(1)}%",
                    _getAsymColor(metrics.mouthAsymmetry)),
                _buildMetricRow("Brow", "${(metrics.browAsymmetry * 100).toStringAsFixed(1)}%",
                    _getAsymColor(metrics.browAsymmetry)),
                const SizedBox(height: 8),
                Text(
                  "Processing: ${_inferenceResult!.totalTimeMs}ms",
                  style: TextStyle(
                    color: Colors.white.withOpacity(0.5),
                    fontSize: 9,
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildMetricRow(String label, String value, Color color) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(
            label,
            style: TextStyle(
              color: Colors.white.withOpacity(0.7),
              fontSize: 11,
            ),
          ),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
            decoration: BoxDecoration(
              color: color.withOpacity(0.2),
              borderRadius: BorderRadius.circular(8),
            ),
            child: Text(
              value,
              style: TextStyle(
                color: color,
                fontSize: 11,
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Color _getScoreColor(double score) {
    if (score >= 80) return const Color(0xFF4CAF50);
    if (score >= 60) return const Color(0xFFFF9800);
    return const Color(0xFFFF5252);
  }

  Color _getAsymColor(double value) {
    if (value < 0.08) return const Color(0xFF4CAF50);
    if (value < 0.15) return const Color(0xFFFF9800);
    return const Color(0xFFFF5252);
  }

  Widget _buildBottomControls() {
    return Positioned(
      bottom: 0,
      left: 0,
      right: 0,
      child: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Row(
            children: [
              // Toggle buttons
              _buildControlButton(
                icon: _showLandmarks ? Icons.visibility : Icons.visibility_off,
                onTap: () => setState(() => _showLandmarks = !_showLandmarks),
              ),
              const SizedBox(width: 12),
              _buildControlButton(
                icon: _showMetrics ? Icons.analytics : Icons.analytics_outlined,
                onTap: () => setState(() => _showMetrics = !_showMetrics),
              ),
              const Spacer(),
              
              // Main action button
              GestureDetector(
                onTap: () => _inferenceService.resetProtocol(),
                child: Container(
                  width: 72,
                  height: 72,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    gradient: const LinearGradient(
                      begin: Alignment.topLeft,
                      end: Alignment.bottomRight,
                      colors: [Color(0xFF00D4FF), Color(0xFF7B68EE)],
                    ),
                    boxShadow: [
                      BoxShadow(
                        color: const Color(0xFF00D4FF).withOpacity(0.4),
                        blurRadius: 20,
                        spreadRadius: 2,
                      ),
                    ],
                  ),
                  child: const Icon(
                    Icons.play_arrow_rounded,
                    color: Colors.white,
                    size: 36,
                  ),
                ),
              ),
              
              const Spacer(),
              
              // Reset button
              _buildControlButton(
                icon: Icons.refresh,
                onTap: () => _inferenceService.resetProtocol(),
                color: const Color(0xFFFF5252),
              ),
              const SizedBox(width: 12),
              _buildControlButton(
                icon: Icons.settings,
                onTap: () {},
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildControlButton({
    required IconData icon,
    required VoidCallback onTap,
    Color? color,
  }) {
    return GestureDetector(
      onTap: onTap,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(12),
        child: BackdropFilter(
          filter: ImageFilter.blur(sigmaX: 5, sigmaY: 5),
          child: Container(
            width: 48,
            height: 48,
            decoration: BoxDecoration(
              color: Colors.white.withOpacity(0.1),
              borderRadius: BorderRadius.circular(12),
              border: Border.all(color: Colors.white.withOpacity(0.2)),
            ),
            child: Icon(
              icon,
              color: color ?? Colors.white,
              size: 22,
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildNoFaceOverlay() {
    return Center(
      child: ClipRRect(
        borderRadius: BorderRadius.circular(20),
        child: BackdropFilter(
          filter: ImageFilter.blur(sigmaX: 10, sigmaY: 10),
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 32, vertical: 24),
            decoration: BoxDecoration(
              color: Colors.black.withOpacity(0.5),
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: Colors.white.withOpacity(0.1)),
            ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(
                  Icons.face,
                  color: Color(0xFFFF9800),
                  size: 48,
                ),
                const SizedBox(height: 16),
                const Text(
                  "No Face Detected",
                  style: TextStyle(
                    color: Colors.white,
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                  ),
                ),
                const SizedBox(height: 8),
                Text(
                  "Position your face in the frame",
                  style: TextStyle(
                    color: Colors.white.withOpacity(0.7),
                    fontSize: 14,
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
