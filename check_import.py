
try:
    from ultralytics.nn.tasks import PoseModel
    print("Successfully imported PoseModel")
except ImportError as e:
    print(f"Failed to import PoseModel: {e}")
except Exception as e:
    print(f"An error occurred: {e}")
