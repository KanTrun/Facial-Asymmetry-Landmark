import os
import torch
import shutil
import tempfile
from ultralytics import YOLO

# Monkey patch torch.load to set weights_only=False by default for this script
original_load = torch.load
def safe_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return original_load(*args, **kwargs)
torch.load = safe_load

def export_model():
    # Use absolute path and normalize it
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    mobile_model_path = os.path.join(project_root, "facial_asymmetry_mobile", "assets", "models", "yolo11n_fpn_attention_best.pt")
    root_model_path = os.path.join(project_root, "assets", "models", "yolo11n_fpn_attention_best.pt")

    model_path = mobile_model_path if os.path.exists(mobile_model_path) else root_model_path

    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return

    print(f"Loading model from {model_path}...")

    # Create a temporary directory in C:/Temp/ if possible, or fallback
    # Short path is crucial for ONNX tools on Windows
    temp_base = "C:\\Temp"
    if not os.path.exists(temp_base):
        try:
            os.makedirs(temp_base)
        except:
            temp_base = None # Fallback to system temp

    try:
        if temp_base:
            temp_dir = tempfile.mkdtemp(dir=temp_base)
        else:
            temp_dir = tempfile.mkdtemp()

        print(f"Created temp working directory: {temp_dir}")

        # Copy model to temp dir with a short name
        temp_model_path = os.path.join(temp_dir, "m.pt")
        shutil.copy2(model_path, temp_model_path)

        print(f"Copied model to {temp_model_path}")

        # Load model from temp location
        model = YOLO(temp_model_path)

        print("Exporting to TFLite (INT8)...")

        # Try to install onnx_graphsurgeon manually
        # The logs say: ModuleNotFoundError: No module named 'onnx_graphsurgeon'
        import subprocess
        import sys
        try:
             print("Attempting to install onnx_graphsurgeon manually...")
             # Nvidia doesn't publish onnx-graphsurgeon to standard PyPI sometimes, or it's tricky
             # Ultralytics tries to install from https://pypi.ngc.nvidia.com
             subprocess.check_call([sys.executable, "-m", "pip", "install", "onnx_graphsurgeon", "--index-url", "https://pypi.ngc.nvidia.com/simple", "--user"])
             print("Installed onnx_graphsurgeon.")
        except Exception as e:
             print(f"Failed to install onnx_graphsurgeon from nvidia index: {e}")
             # Try standard pypi just in case
             try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "onnx_graphsurgeon", "--user"])
             except:
                pass

        try:
            # First try without INT8 to see if it works, then with INT8 if needed
            # But the requirement is INT8.
            # Try half=False, int8=False first (FP32) to see if basic flow works
            print("Retrying TFLite export...")
            model.export(format="tflite", int8=True, nms=True)

        except Exception as e:
            print(f"Export failed: {e}")


        print("Export attempt complete.")

        # Locate the exported file in the temp dir
        found_path = None

        # Check recursively in temp dir
        for root, dirs, files in os.walk(temp_dir):
            for file in files:
                if file.endswith(".tflite"):
                    found_path = os.path.join(root, file)
                    print(f"Found exported file: {found_path}")
                    # Prioritize int8 if available
                    if "int8" in file:
                        break
            if found_path and "int8" in found_path: break

        if found_path:
            # Copy back to Flutter asset location
            # Determine suffix based on what we found
            if "int8" in found_path:
                suffix = "_int8.tflite"
            elif "float16" in found_path:
                suffix = "_fp16.tflite"
            else:
                suffix = ".tflite"

            dest_dir = os.path.join(project_root, "facial_asymmetry_mobile", "assets", "models")
            os.makedirs(dest_dir, exist_ok=True)
            final_output_path = os.path.join(dest_dir, f"yolo11n_fpn_attention_best{suffix}")
            shutil.copy2(found_path, final_output_path)
            print(f"Success: {final_output_path} created.")
        else:
            print("Error: Could not find exported TFLite file in temp directory.")
            # Verify if ONNX file exists, at least we have that
            for root, dirs, files in os.walk(temp_dir):
                for file in files:
                    if file.endswith(".onnx"):
                         onnx_path = os.path.join(root, file)
                         final_onnx_path = model_path.replace(".pt", ".onnx")
                         shutil.copy2(onnx_path, final_onnx_path)
                         print(f"Fallback: Saved ONNX model to {final_onnx_path}")

    except Exception as e:
        print(f"Export process failed: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Clean up
        if 'temp_dir' in locals() and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir, ignore_errors=True)
                print("Cleaned up temp directory.")
            except Exception as e:
                print(f"Warning: Failed to clean up temp dir: {e}")

if __name__ == "__main__":
    export_model()
