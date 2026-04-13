import 'dart:io';
import 'dart:math';
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:facial_asymmetry_mobile/data/services/tflite_service.dart';
import 'package:facial_asymmetry_mobile/data/services/asymmetry_analyzer.dart';
import 'package:facial_asymmetry_mobile/data/services/movement_protocol.dart';
import 'package:facial_asymmetry_mobile/domain/entities/asymmetry_metrics.dart';
import 'package:flutter/foundation.dart';
import 'package:image/image.dart' as img;

/// Data class for passing image data to compute isolate
class _ImageData {
  final Uint8List yPlane;
  final Uint8List? uPlane;
  final Uint8List? vPlane;
  final int width;
  final int height;
  final int uvRowStride;
  final int uvPixelStride;
  final bool isAndroid;

  _ImageData({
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

/// Optimized inference service with background image processing
class InferenceService {
  final TfliteService _tfliteService = TfliteService();
  final AsymmetryAnalyzer _asymmetryAnalyzer = AsymmetryAnalyzer();
  final MovementProtocol _movementProtocol = MovementProtocol();

  Function(InferenceResult)? onResult;

  bool _isProcessing = false;
  bool _isInitialized = false;

  // No FPS throttling - process frames as fast as possible
  // The _isProcessing flag naturally limits rate to inference speed

  Future<void> initialize() async {
    try {
      await _tfliteService.initialize();
      _movementProtocol.start();
      _isInitialized = true;
      print("Inference service ready");
    } catch (e) {
      print("Inference service init error: $e");
    }
  }

  bool get isInitialized => _isInitialized;

  void processCameraImage(CameraImage image) {
    if (!_isInitialized || _isProcessing) return;

    _isProcessing = true;

    final imageData = _extractImageData(image);
    _processAsync(imageData);
  }

  _ImageData _extractImageData(CameraImage image) {
    if (Platform.isAndroid) {
      return _ImageData(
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
      return _ImageData(
        yPlane: Uint8List.fromList(image.planes[0].bytes),
        width: image.width,
        height: image.height,
        uvRowStride: 0,
        uvPixelStride: 0,
        isAndroid: false,
      );
    }
  }

  Future<void> _processAsync(_ImageData imageData) async {
    try {
      // Heavy processing on background isolate
      final Uint8List? rgbBytes = await compute(_processImageInBackground, imageData);
      
      if (rgbBytes == null) {
        _isProcessing = false;
        onResult?.call(InferenceResult(landmarks: []));
        return;
      }

      final processedImage = img.Image.fromBytes(
        width: 640,
        height: 640,
        bytes: rgbBytes.buffer,
        order: img.ChannelOrder.rgb,
      );

      final landmarks = _tfliteService.runInference(processedImage);

      // Compute letterbox info for coordinate inverse transform
      // After rotation: width = original height, height = original width
      final rotatedWidth = imageData.height;
      final rotatedHeight = imageData.width;
      final letterboxInfo = LetterboxInfo.compute(rotatedWidth, rotatedHeight, 640);

      AsymmetryMetrics? metrics;
      if (landmarks.isNotEmpty) {
        metrics = _asymmetryAnalyzer.computeAllMetrics(landmarks);
      }

      final protocolState = _movementProtocol.update(
        landmarks.isNotEmpty ? landmarks : null,
      );

      onResult?.call(InferenceResult(
        landmarks: landmarks,
        metrics: metrics,
        protocolState: protocolState,
        letterboxInfo: letterboxInfo,
      ));
    } catch (e) {
      print("Inference error: $e");
      onResult?.call(InferenceResult(landmarks: []));
    } finally {
      _isProcessing = false;
    }
  }

  void resetProtocol() {
    _movementProtocol.reset();
    _movementProtocol.start();
  }

  void dispose() {
    _tfliteService.dispose();
  }
}

Uint8List? _processImageInBackground(_ImageData data) {
  try {
    img.Image converted;

    if (data.isAndroid && data.uPlane != null && data.vPlane != null) {
      converted = _convertYUV420Fast(
        data.yPlane,
        data.uPlane!,
        data.vPlane!,
        data.width,
        data.height,
        data.uvRowStride,
        data.uvPixelStride,
      );
    } else {
      converted = img.Image.fromBytes(
        width: data.width,
        height: data.height,
        bytes: data.yPlane.buffer,
        order: img.ChannelOrder.bgra,
      );
    }

    img.Image rotated = img.copyRotate(converted, angle: -90);
    img.Image mirrored = img.flipHorizontal(rotated);
    img.Image letterboxed = _letterboxImage(mirrored, 640);

    return _imageToRgbBytes(letterboxed);
  } catch (e) {
    return null;
  }
}

/// Ultra-fast YUV420 conversion with optional downsampling
img.Image _convertYUV420Fast(
  Uint8List yPlane,
  Uint8List uPlane,
  Uint8List vPlane,
  int width,
  int height,
  int uvRowStride,
  int uvPixelStride,
) {
  // For low-res input (320x240), process all pixels
  // For higher res, downsample by 2x for speed
  final int skipFactor = (width > 400) ? 2 : 1;
  final int outW = width ~/ skipFactor;
  final int outH = height ~/ skipFactor;
  
  final rgbBytes = Uint8List(outW * outH * 3);
  int rgbIndex = 0;

  for (int y = 0; y < height; y += skipFactor) {
    final int yRowOffset = y * width;
    final int uvRowOffset = (y >> 1) * uvRowStride;

    for (int x = 0; x < width; x += skipFactor) {
      final int uvOffset = uvRowOffset + (x >> 1) * uvPixelStride;

      final int yp = yPlane[yRowOffset + x];
      final int up = uPlane[uvOffset];
      final int vp = vPlane[uvOffset];

      // Fast YUV to RGB (integer math)
      final int c = yp - 16;
      final int d = up - 128;
      final int e = vp - 128;

      rgbBytes[rgbIndex++] = ((298 * c + 409 * e + 128) >> 8).clamp(0, 255);
      rgbBytes[rgbIndex++] = ((298 * c - 100 * d - 208 * e + 128) >> 8).clamp(0, 255);
      rgbBytes[rgbIndex++] = ((298 * c + 516 * d + 128) >> 8).clamp(0, 255);
    }
  }

  return img.Image.fromBytes(
    width: outW,
    height: outH,
    bytes: rgbBytes.buffer,
    order: img.ChannelOrder.rgb,
  );
}

img.Image _letterboxImage(img.Image source, int targetSize) {
  final double scale = targetSize /
      (source.width > source.height ? source.width : source.height);

  final int newWidth = (source.width * scale).round();
  final int newHeight = (source.height * scale).round();

  final img.Image resized = img.copyResize(
    source,
    width: newWidth,
    height: newHeight,
    interpolation: img.Interpolation.average,  // Better quality, still fast
  );

  final img.Image result = img.Image(width: targetSize, height: targetSize);
  img.fill(result, color: img.ColorRgb8(114, 114, 114));

  final int offsetX = (targetSize - newWidth) ~/ 2;
  final int offsetY = (targetSize - newHeight) ~/ 2;

  return img.compositeImage(result, resized, dstX: offsetX, dstY: offsetY);
}

Uint8List _imageToRgbBytes(img.Image image) {
  final bytes = Uint8List(image.width * image.height * 3);
  int index = 0;
  
  for (int y = 0; y < image.height; y++) {
    for (int x = 0; x < image.width; x++) {
      final pixel = image.getPixel(x, y);
      bytes[index++] = pixel.r.toInt();
      bytes[index++] = pixel.g.toInt();
      bytes[index++] = pixel.b.toInt();
    }
  }
  
  return bytes;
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
