import 'dart:io';
import 'dart:typed_data';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'dart:math';

/// TFLite service for YOLO11 keypoint detection
class TfliteService {
  Interpreter? _interpreter;
  bool _hasLoggedShapes = false;
  
  // Model configuration
  static const int inputSize = 640;
  static const int numKeypoints = 68;
  static const int keypointDims = 3; // x, y, confidence
  static const double confidenceThreshold = 0.15;

  bool get isInitialized => _interpreter != null;

  Future<void> initialize({Uint8List? modelBytes}) async {
    try {
      final options = InterpreterOptions();
      // Note: XNNPACK delegate disabled due to crash on some devices
      // options.addDelegate(XNNPackDelegate(
      //   options: XNNPackDelegateOptions(numThreads: 4),
      // ));
      options.threads = 4;

      if (modelBytes != null) {
        _interpreter = Interpreter.fromBuffer(modelBytes, options: options);
      } else {
        _interpreter = await Interpreter.fromAsset(
          'assets/models/yolo11n_fpn_attention_best_float32.tflite',
          options: options,
        );
      }

      if (_interpreter != null) {
        final inputTensor = _interpreter!.getInputTensor(0);
        final outputTensor = _interpreter!.getOutputTensor(0);
        print('TFLite Model Loaded:');
        print('  Input: ${inputTensor.shape} (${inputTensor.type})');
        print('  Output: ${outputTensor.shape} (${outputTensor.type})');
      }
    } catch (e) {
      print('TFLite initialization error: $e');
    }
  }

  /// Run inference and return 68 keypoints in pixel coordinates (640x640)
  List<Point<double>> runInference(img.Image inputImage) {
    if (_interpreter == null) return [];

    try {
      // Use fast input preparation
      final flatInput = _prepareInputFast(inputImage);
      
      // Reshape to [1, 640, 640, 3] for the interpreter
      final input = flatInput.buffer.asFloat32List().reshape([1, inputSize, inputSize, 3]);
      
      final outputTensor = _interpreter!.getOutputTensor(0);
      final outputShape = outputTensor.shape;
      
      if (!_hasLoggedShapes) {
        print('Output shape: $outputShape');
        _hasLoggedShapes = true;
      }

      final output = _createOutputBuffer(outputShape);
      _interpreter!.run(input, output);
      return _parseOutput(output, outputShape);
    } catch (e) {
      print('Inference error: $e');
      return [];
    }
  }

  /// Optimized input preparation using flat Float32List (much faster than nested lists)
  Float32List _prepareInputFast(img.Image image) {
    final int size = inputSize * inputSize * 3;
    final buffer = Float32List(size);
    int idx = 0;
    
    for (int y = 0; y < inputSize; y++) {
      for (int x = 0; x < inputSize; x++) {
        final pixel = image.getPixel(x, y);
        buffer[idx++] = pixel.r / 255.0;
        buffer[idx++] = pixel.g / 255.0;
        buffer[idx++] = pixel.b / 255.0;
      }
    }
    
    return buffer;
  }

  dynamic _createOutputBuffer(List<int> shape) {
    if (shape.length == 3) {
      return List.generate(shape[0], (_) =>
        List.generate(shape[1], (_) =>
          List.filled(shape[2], 0.0)
        )
      );
    } else if (shape.length == 2) {
      return List.generate(shape[0], (_) =>
        List.filled(shape[1], 0.0)
      );
    }
    return List.filled(shape.reduce((a, b) => a * b), 0.0);
  }

  List<Point<double>> _parseOutput(dynamic output, List<int> shape) {
    if (shape.length != 3) {
      print('Unexpected output shape: $shape');
      return [];
    }

    final int dim1 = shape[1];
    final int dim2 = shape[2];
    final int expectedFeatures = 5 + numKeypoints * keypointDims;
    final bool featuresFirst = (dim1 == expectedFeatures) || (dim1 < dim2 && dim1 > 100);
    final int featureCount = featuresFirst ? dim1 : dim2;
    final int anchorCount = featuresFirst ? dim2 : dim1;
    final int detectedClasses = featureCount - 5 - (numKeypoints * keypointDims);
    
    if (featureCount < 5 + numKeypoints * keypointDims) {
      return _parseDirectKeypointOutput(output, shape);
    }

    double bestConf = 0.0;
    int bestAnchor = -1;
    final batch = output[0];
    
    for (int a = 0; a < anchorCount; a++) {
      double objScore;
      if (featuresFirst) {
        objScore = _sigmoid((batch[4][a] as num).toDouble());
      } else {
        objScore = _sigmoid((batch[a][4] as num).toDouble());
      }

      double classConf = 1.0;
      if (detectedClasses > 0) {
        classConf = 0.0;
        for (int c = 0; c < detectedClasses; c++) {
          double score = featuresFirst
              ? _sigmoid((batch[5 + c][a] as num).toDouble())
              : _sigmoid((batch[a][5 + c] as num).toDouble());
          classConf = max(classConf, score);
        }
      }

      final conf = objScore * classConf;
      if (conf > bestConf) {
        bestConf = conf;
        bestAnchor = a;
      }
    }

    print('Best detection: conf=$bestConf, anchor=$bestAnchor');

    if (bestAnchor < 0 || bestConf < confidenceThreshold) {
      return [];
    }

    final int keypointOffset = 5 + max(0, detectedClasses);
    final List<Point<double>> keypoints = [];

    for (int k = 0; k < numKeypoints; k++) {
      final int idx = keypointOffset + k * keypointDims;
      double x, y;
      if (featuresFirst) {
        x = (batch[idx][bestAnchor] as num).toDouble();
        y = (batch[idx + 1][bestAnchor] as num).toDouble();
      } else {
        x = (batch[bestAnchor][idx] as num).toDouble();
        y = (batch[bestAnchor][idx + 1] as num).toDouble();
      }

      if (x <= 1.5 && y <= 1.5) {
        x *= inputSize;
        y *= inputSize;
      }
      keypoints.add(Point<double>(x, y));
    }

    return keypoints;
  }

  List<Point<double>> _parseDirectKeypointOutput(dynamic output, List<int> shape) {
    if (shape.length == 3 && shape[1] == numKeypoints && shape[2] == keypointDims) {
      final List<Point<double>> keypoints = [];
      final batch = output[0];
      
      for (int k = 0; k < numKeypoints; k++) {
        double x = (batch[k][0] as num).toDouble();
        double y = (batch[k][1] as num).toDouble();
        
        if (x <= 1.5 && y <= 1.5) {
          x *= inputSize;
          y *= inputSize;
        }
        keypoints.add(Point<double>(x, y));
      }
      return keypoints;
    }
    return [];
  }

  double _sigmoid(double x) => 1.0 / (1.0 + exp(-x));

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
  }
}
