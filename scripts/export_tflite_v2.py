import os
import shutil
import tempfile
import traceback
import sys
import subprocess
from ultralytics import YOLO
import torch

# Monkey patch torch.load to set weights_only=False by default for this script
original_load = torch.load
def safe_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return original_load(*args, **kwargs)
torch.load = safe_load

def export_model_v2():
    print("Starting optimized export...")

    # Paths
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    mobile_model_path = os.path.join(project_root, "facial_asymmetry_mobile", "assets", "models", "yolo11n_fpn_attention_best.pt")
    root_model_path = os.path.join(project_root, "assets", "models", "yolo11n_fpn_attention_best.pt")

    model_path = mobile_model_path if os.path.exists(mobile_model_path) else root_model_path

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return False

    # Create temp dir
    temp_base = "C:\\Temp"
    if not os.path.exists(temp_base):
        try:
            os.makedirs(temp_base)
        except:
            temp_base = None

    try:
        if temp_base:
            temp_dir = tempfile.mkdtemp(dir=temp_base)
        else:
            temp_dir = tempfile.mkdtemp()

        print(f"Working in temporary directory: {temp_dir}")

        # Copy model to temp dir
        temp_model_path = os.path.join(temp_dir, "best.pt")
        shutil.copy2(model_path, temp_model_path)
        print(f"Copied model to {temp_model_path}")

        # Load the model
        model = YOLO(temp_model_path)

        # TFLite export is proving extremely difficult due to onnx2tf and windows path issues
        # and dimension mismatches with the attention modules.
        # We will focus on getting a working ONNX model for now as a reliable fallback,
        # but we will TRY one more simple tflite export without int8 as a last ditch effort.

        dest_dir = os.path.join(project_root, "facial_asymmetry_mobile", "assets", "models")

        print("Exporting to ONNX (Opset 12)...")
        try:
            onnx_file = model.export(format="onnx", opset=12, nms=True)
            if isinstance(onnx_file, str) and os.path.exists(onnx_file):
                 dest_onnx = os.path.join(dest_dir, "yolo11n_fpn_attention_best.onnx")
                 shutil.copy2(onnx_file, dest_onnx)
                 print(f"SUCCESS: ONNX model saved to {dest_onnx}")
        except Exception as e:
            print(f"ONNX export failed: {e}")

        print("Attempting Float32 TFLite Export (Simpler)...")
        try:
             # Try without int8, maybe that's the blocker
             tflite_file = model.export(format="tflite", int8=False, nms=True)

             # Search for it
             found_tflite = None
             if isinstance(tflite_file, str) and tflite_file.endswith(".tflite"):
                 found_tflite = tflite_file
             else:
                 for root, dirs, files in os.walk(temp_dir):
                    for file in files:
                        if file.endswith(".tflite"):
                            found_tflite = os.path.join(root, file)
                            break

             if found_tflite:
                 dest_tflite = os.path.join(dest_dir, "yolo11n_fpn_attention_best_float32.tflite")
                 shutil.copy2(found_tflite, dest_tflite)
                 print(f"SUCCESS: TFLite (Float32) model saved to {dest_tflite}")
                 return True
             else:
                 print("TFLite export ran but file not found.")

        except Exception as e:
            print(f"Float32 TFLite export failed: {e}")

    except Exception as e:
        print(f"General error: {e}")
        traceback.print_exc()

    finally:
        # Cleanup
        if 'temp_dir' in locals() and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir, ignore_errors=True)
                print("Cleaned up temp directory.")
            except:
                pass

    return False

if __name__ == "__main__":
    export_model_v2() # Don't exit with error, just do best effort
    sys.exit(0)
