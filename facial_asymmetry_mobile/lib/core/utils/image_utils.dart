import 'dart:io';
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:image/image.dart' as img;

/// Optimized image utilities for real-time camera processing
class ImageUtils {
  // Cache for original image dimensions (before rotation)
  static int lastOrigWidth = 0;
  static int lastOrigHeight = 0;

  /// Convert CameraImage to img.Image with platform-specific optimizations
  static img.Image convertCameraImage(CameraImage image) {
    // Store original dimensions
    lastOrigWidth = image.width;
    lastOrigHeight = image.height;

    if (Platform.isAndroid) {
      return _convertYUV420Optimized(image);
    } else if (Platform.isIOS) {
      return _convertBGRA8888(image);
    } else {
      throw UnsupportedError('Unsupported platform');
    }
  }

  /// Optimized YUV420 to RGB conversion
  static img.Image _convertYUV420Optimized(CameraImage image) {
    final int width = image.width;
    final int height = image.height;

    final Uint8List yPlane = image.planes[0].bytes;
    final Uint8List uPlane = image.planes[1].bytes;
    final Uint8List vPlane = image.planes[2].bytes;

    final int uvRowStride = image.planes[1].bytesPerRow;
    final int uvPixelStride = image.planes[1].bytesPerPixel ?? 1;

    final img.Image buffer = img.Image(width: width, height: height);

    for (int y = 0; y < height; y++) {
      final int yRowOffset = y * width;
      final int uvRowOffset = (y >> 1) * uvRowStride;

      for (int x = 0; x < width; x++) {
        final int uvOffset = uvRowOffset + (x >> 1) * uvPixelStride;

        final int yp = yPlane[yRowOffset + x];
        final int up = uPlane[uvOffset];
        final int vp = vPlane[uvOffset];

        // Optimized YUV to RGB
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

  static img.Image _convertBGRA8888(CameraImage image) {
    return img.Image.fromBytes(
      width: image.width,
      height: image.height,
      bytes: image.planes[0].bytes.buffer,
      order: img.ChannelOrder.bgra,
    );
  }

  /// Process camera image for YOLO model inference
  static img.Image processCameraImage(CameraImage image, int targetSize) {
    // 1. Convert to RGB
    img.Image converted = convertCameraImage(image);

    // 2. Rotate -90 for front camera (counterclockwise)
    img.Image rotated = img.copyRotate(converted, angle: -90);

    // 3. Mirror for selfie mode
    img.Image mirrored = img.flipHorizontal(rotated);

    // 4. Letterbox to square
    return _letterboxImage(mirrored, targetSize);
  }

  /// Create letterboxed square image
  static img.Image _letterboxImage(img.Image source, int targetSize) {
    final double scale =
        targetSize / (source.width > source.height ? source.width : source.height);

    final int newWidth = (source.width * scale).round();
    final int newHeight = (source.height * scale).round();

    final img.Image resized = img.copyResize(
      source,
      width: newWidth,
      height: newHeight,
      interpolation: img.Interpolation.linear,
    );

    // Gray padding (YOLO standard)
    final img.Image result = img.Image(width: targetSize, height: targetSize);
    img.fill(result, color: img.ColorRgb8(114, 114, 114));

    final int offsetX = (targetSize - newWidth) ~/ 2;
    final int offsetY = (targetSize - newHeight) ~/ 2;

    return img.compositeImage(result, resized, dstX: offsetX, dstY: offsetY);
  }

  /// Get letterbox parameters for coordinate transformation
  static LetterboxParams getLetterboxParams(
      int srcWidth, int srcHeight, int targetSize) {
    final double scale =
        targetSize / (srcWidth > srcHeight ? srcWidth : srcHeight);

    final int newWidth = (srcWidth * scale).round();
    final int newHeight = (srcHeight * scale).round();

    return LetterboxParams(
      scale: scale,
      offsetX: (targetSize - newWidth) ~/ 2,
      offsetY: (targetSize - newHeight) ~/ 2,
      newWidth: newWidth,
      newHeight: newHeight,
    );
  }
}

/// Letterbox transformation parameters
class LetterboxParams {
  final double scale;
  final int offsetX;
  final int offsetY;
  final int newWidth;
  final int newHeight;

  LetterboxParams({
    required this.scale,
    required this.offsetX,
    required this.offsetY,
    required this.newWidth,
    required this.newHeight,
  });
}
