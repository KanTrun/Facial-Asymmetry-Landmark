import 'dart:io';
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';

/// Optimized camera service for real-time face detection
class CameraService {
  CameraController? _controller;
  List<CameraDescription>? _cameras;
  bool _isStreaming = false;

  CameraController? get controller => _controller;
  bool get isInitialized => _controller?.value.isInitialized ?? false;

  Future<void> initialize() async {
    try {
      _cameras = await availableCameras();
      if (_cameras == null || _cameras!.isEmpty) {
        debugPrint('No cameras available');
        return;
      }

      // Select front camera for face analysis
      final frontCamera = _cameras!.firstWhere(
        (camera) => camera.lensDirection == CameraLensDirection.front,
        orElse: () => _cameras!.first,
      );

      // Use LOW resolution for real-time performance (320x240)
      // YOLO11 input is 640x640 anyway, letterbox handles scaling
      _controller = CameraController(
        frontCamera,
        ResolutionPreset.low,  // 320x240 - fast inference
        enableAudio: false,
        imageFormatGroup: Platform.isAndroid
            ? ImageFormatGroup.yuv420
            : ImageFormatGroup.bgra8888,
      );

      await _controller!.initialize();
      
      // Lock exposure and focus for stability
      if (_controller!.value.isInitialized) {
        try {
          await _controller!.setExposureMode(ExposureMode.auto);
          await _controller!.setFocusMode(FocusMode.auto);
        } catch (e) {
          debugPrint('Could not set camera modes: $e');
        }
      }
      
      debugPrint('Camera initialized: ${_controller!.value.previewSize}');
    } catch (e) {
      debugPrint('Error initializing camera: $e');
    }
  }

  Future<void> startImageStream(Function(CameraImage) onAvailable) async {
    if (_controller == null || !isInitialized || _isStreaming) return;

    try {
      await _controller!.startImageStream((image) {
        if (_isStreaming) {
          onAvailable(image);
        }
      });
      _isStreaming = true;
      debugPrint('Camera stream started');
    } catch (e) {
      debugPrint('Error starting image stream: $e');
    }
  }

  Future<void> stopImageStream() async {
    if (_controller == null || !_isStreaming) return;

    try {
      await _controller!.stopImageStream();
      _isStreaming = false;
      debugPrint('Camera stream stopped');
    } catch (e) {
      debugPrint('Error stopping image stream: $e');
    }
  }

  void dispose() {
    _controller?.dispose();
    _controller = null;
    _isStreaming = false;
  }
}
