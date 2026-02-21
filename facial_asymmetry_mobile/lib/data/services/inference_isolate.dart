import 'dart:isolate';
import 'dart:math';
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:facial_asymmetry_mobile/data/services/tflite_service.dart';
import 'package:facial_asymmetry_mobile/data/services/asymmetry_analyzer.dart';
import 'package:facial_asymmetry_mobile/data/services/movement_protocol.dart';
import 'package:facial_asymmetry_mobile/domain/entities/asymmetry_metrics.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'dart:io';

/// Data class to send camera frame data across isolate boundary
class CameraFrameData {
  final Uint8List yPlane;
  final Uint8List? uPlane;
  final Uint8List? vPlane;
  final int width;
  final int height;
  final int uvRowStride;
  final int uvPixelStride;
  final bool isAndroid;

  CameraFrameData({
    required this.yPlane,
    this.uPlane,
    this.vPlane,
    required this.width,
    required this.height,
    required this.uvRowStride,
    required this.uvPixelStride,
    required this.isAndroid,
  });
}

class InferenceIsolate {
  static const String debugName = "InferenceIsolate";

  ReceivePort? _receivePort;
  SendPort? _sendPort;
  Isolate? _isolate;

  Function(InferenceResult)? onResult;

  bool _isReady = false;
  bool _isProcessing = false;

  static const int _processingTargetFps = 15;
  static const int _minFrameIntervalMs = 1000 ~/ _processingTargetFps;
  int _lastProcessedTimestamp = 0;

  Future<void> start() async {
    _receivePort = ReceivePort();
    RootIsolateToken? rootIsolateToken = RootIsolateToken.instance;

    // Load model in main isolate
    final modelData = await rootBundle.load(
      'assets/models/yolo11n_fpn_attention_best_float32.tflite'
    );
    final modelBytes = modelData.buffer.asUint8List();

    _isolate = await Isolate.spawn(
      _isolateEntry,
      _IsolateInitData(_receivePort!.sendPort, rootIsolateToken, modelBytes),
      debugName: debugName,
    );

    _receivePort!.listen((message) {
      if (message is SendPort) {
        _sendPort = message;
        _isReady = true;
        print("Inference isolate ready");
      } else if (message is InferenceResult) {
        _isProcessing = false;
        onResult?.call(message);
      } else if (message is String) {
        print("Isolate message: $message");
      }
    });
  }

  /// Convert CameraImage to serializable data and send to isolate
  void processCameraImage(CameraImage image) {
    if (!_isReady || _isProcessing || _sendPort == null) return;

    final now = DateTime.now().millisecondsSinceEpoch;
    if (now - _lastProcessedTimestamp < _minFrameIntervalMs) {
      return;
    }

    _lastProcessedTimestamp = now;
    _isProcessing = true;

    try {
      // Extract raw bytes - these are copyable across isolate
      final CameraFrameData frameData;

      if (Platform.isAndroid) {
        frameData = CameraFrameData(
          yPlane: Uint8List.fromList(image.planes[0].bytes),
          uPlane: Uint8List.fromList(image.planes[1].bytes),
          vPlane: Uint8List.fromList(image.planes[2].bytes),
          width: image.width,
          height: image.height,
          uvRowStride: image.planes[1].bytesPerRow,
          uvPixelStride: image.planes[1].bytesPerPixel ?? 1,
          isAndroid: true,
        );
      } else {
        // iOS BGRA format
        frameData = CameraFrameData(
          yPlane: Uint8List.fromList(image.planes[0].bytes),
          width: image.width,
          height: image.height,
          uvRowStride: 0,
          uvPixelStride: 0,
          isAndroid: false,
        );
      }

      _sendPort!.send(frameData);
    } catch (e) {
      _isProcessing = false;
      print("Error preparing frame data: $e");
    }
  }

  static void _isolateEntry(_IsolateInitData initData) async {
    if (initData.rootToken != null) {
      BackgroundIsolateBinaryMessenger.ensureInitialized(initData.rootToken!);
    }

    final receivePort = ReceivePort();
    initData.mainSendPort.send(receivePort.sendPort);

    // Initialize services
    final tfliteService = TfliteService();
    try {
      await tfliteService.initialize(modelBytes: initData.modelBytes);
      initData.mainSendPort.send("TFLite initialized successfully");
    } catch (e) {
      initData.mainSendPort.send("TFLite init error: $e");
      return;
    }

    final asymmetryAnalyzer = AsymmetryAnalyzer();
    final movementProtocol = MovementProtocol();
    movementProtocol.start();

    receivePort.listen((message) async {
      if (message is CameraFrameData) {
        final totalStopwatch = Stopwatch()..start();
        final preprocessingStopwatch = Stopwatch();
        final inferenceStopwatch = Stopwatch();

        try {
          // 1. Convert raw bytes to image
          preprocessingStopwatch.start();
          final processedImage = _processFrameData(message);
          preprocessingStopwatch.stop();

          if (processedImage == null) {
            initData.mainSendPort.send(InferenceResult(landmarks: []));
            return;
          }

          // Compute letterbox info for coordinate inverse transform
          // After rotation: width = original height, height = original width
          final rotatedWidth = message.height;
          final rotatedHeight = message.width;
          final letterboxInfo = LetterboxInfo.compute(rotatedWidth, rotatedHeight, 640);

          // 2. Run inference
          inferenceStopwatch.start();
          final landmarks = tfliteService.runInference(processedImage);
          inferenceStopwatch.stop();

          // 3. Analyze
          AsymmetryMetrics? metrics;
          if (landmarks.isNotEmpty) {
            metrics = asymmetryAnalyzer.computeAllMetrics(landmarks);
          }

          // 4. Protocol update
          final protocolState = movementProtocol.update(
            landmarks.isNotEmpty ? landmarks : null
          );

          totalStopwatch.stop();

          initData.mainSendPort.send(InferenceResult(
            landmarks: landmarks,
            metrics: metrics,
            protocolState: protocolState,
            letterboxInfo: letterboxInfo,
            inferenceTimeMs: inferenceStopwatch.elapsedMilliseconds,
            preprocessingTimeMs: preprocessingStopwatch.elapsedMilliseconds,
            totalTimeMs: totalStopwatch.elapsedMilliseconds,
          ));
        } catch (e) {
          initData.mainSendPort.send("Inference error: $e");
          initData.mainSendPort.send(InferenceResult(landmarks: []));
        }
      } else if (message == 'dispose') {
        tfliteService.dispose();
      } else if (message == 'reset_protocol') {
        movementProtocol.reset();
        movementProtocol.start();
      }
    });
  }

  /// Convert CameraFrameData to processed img.Image
  static img.Image? _processFrameData(CameraFrameData frame) {
    try {
      img.Image converted;

      if (frame.isAndroid && frame.uPlane != null && frame.vPlane != null) {
        // YUV420 conversion
        converted = _convertYUV420(
          frame.yPlane,
          frame.uPlane!,
          frame.vPlane!,
          frame.width,
          frame.height,
          frame.uvRowStride,
          frame.uvPixelStride,
        );
      } else {
        // BGRA conversion (iOS)
        converted = img.Image.fromBytes(
          width: frame.width,
          height: frame.height,
          bytes: frame.yPlane.buffer,
          order: img.ChannelOrder.bgra,
        );
      }

      // Rotate and flip for front camera
      img.Image rotated = img.copyRotate(converted, angle: -90);
      img.Image mirrored = img.flipHorizontal(rotated);

      // Letterbox to 640x640
      return _letterboxImage(mirrored, 640);
    } catch (e) {
      print("Image processing error: $e");
      return null;
    }
  }

  static img.Image _convertYUV420(
    Uint8List yPlane,
    Uint8List uPlane,
    Uint8List vPlane,
    int width,
    int height,
    int uvRowStride,
    int uvPixelStride,
  ) {
    final img.Image buffer = img.Image(width: width, height: height);

    for (int y = 0; y < height; y++) {
      final int yRowOffset = y * width;
      final int uvRowOffset = (y >> 1) * uvRowStride;

      for (int x = 0; x < width; x++) {
        final int uvOffset = uvRowOffset + (x >> 1) * uvPixelStride;

        final int yp = yPlane[yRowOffset + x];
        final int up = uPlane[uvOffset];
        final int vp = vPlane[uvOffset];

        final int yVal = yp << 16;
        final int uVal = up - 128;
        final int vVal = vp - 128;

        int r = ((yVal + 91881 * vVal) >> 16).clamp(0, 255);
        int g = ((yVal - 22554 * uVal - 46802 * vVal) >> 16).clamp(0, 255);
        int b = ((yVal + 116130 * uVal) >> 16).clamp(0, 255);

        buffer.setPixelRgb(x, y, r, g, b);
      }
    }
    return buffer;
  }

  static img.Image _letterboxImage(img.Image source, int targetSize) {
    final double scale = targetSize /
        (source.width > source.height ? source.width : source.height);

    final int newWidth = (source.width * scale).round();
    final int newHeight = (source.height * scale).round();

    final img.Image resized = img.copyResize(
      source,
      width: newWidth,
      height: newHeight,
      interpolation: img.Interpolation.linear,
    );

    final img.Image result = img.Image(width: targetSize, height: targetSize);
    img.fill(result, color: img.ColorRgb8(114, 114, 114));

    final int offsetX = (targetSize - newWidth) ~/ 2;
    final int offsetY = (targetSize - newHeight) ~/ 2;

    return img.compositeImage(result, resized, dstX: offsetX, dstY: offsetY);
  }

  void resetProtocol() {
    _sendPort?.send('reset_protocol');
  }

  void dispose() {
    _sendPort?.send('dispose');
    _isolate?.kill();
    _receivePort?.close();
    _isReady = false;
  }
}

class _IsolateInitData {
  final SendPort mainSendPort;
  final RootIsolateToken? rootToken;
  final Uint8List modelBytes;

  _IsolateInitData(this.mainSendPort, this.rootToken, this.modelBytes);
}

/// Letterbox metadata for coordinate inverse transform
class LetterboxInfo {
  final double scale;
  final int offsetX;
  final int offsetY;
  final int originalWidth;  // after rotation
  final int originalHeight; // after rotation

  const LetterboxInfo({
    required this.scale,
    required this.offsetX,
    required this.offsetY,
    required this.originalWidth,
    required this.originalHeight,
  });

  static LetterboxInfo compute(int srcWidth, int srcHeight, int targetSize) {
    final double scale = targetSize /
        (srcWidth > srcHeight ? srcWidth : srcHeight).toDouble();
    final int newWidth = (srcWidth * scale).round();
    final int newHeight = (srcHeight * scale).round();
    final int offsetX = (targetSize - newWidth) ~/ 2;
    final int offsetY = (targetSize - newHeight) ~/ 2;
    return LetterboxInfo(
      scale: scale,
      offsetX: offsetX,
      offsetY: offsetY,
      originalWidth: srcWidth,
      originalHeight: srcHeight,
    );
  }
}

class InferenceResult {
  final List<Point<double>> landmarks;
  final AsymmetryMetrics? metrics;
  final MovementProtocolState? protocolState;
  final LetterboxInfo? letterboxInfo;
  final int inferenceTimeMs;
  final int preprocessingTimeMs;
  final int totalTimeMs;

  InferenceResult({
    required this.landmarks,
    this.metrics,
    this.protocolState,
    this.letterboxInfo,
    this.inferenceTimeMs = 0,
    this.preprocessingTimeMs = 0,
    this.totalTimeMs = 0,
  });
}
