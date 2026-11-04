import os
import runpy
import sys
from pathlib import Path

worker_script = os.environ["KUBRIC_WORKER_SCRIPT"]
conda_site_packages = os.environ.get("KUBRIC_CONDA_SITE_PACKAGES", "")

# Kubric rendering does not need TensorFlow. If TensorFlow from the Conda
# environment is imported inside Blender, it may crash Blender because of
# binary/CUDA/shared-library conflicts. Keep TensorFlow available for the
# normal ETAP Python process, but block it inside Blender.
if os.environ.get("KUBRIC_BLOCK_TENSORFLOW_IN_BLENDER", "1") == "1":
    for module_name in [
        "tensorflow",
        "tensorflow_datasets",
        "tensorflow_metadata",
        "tensorboard",
        "keras",
    ]:
        sys.modules[module_name] = None

for path in conda_site_packages.split(os.pathsep):
    if path and path not in sys.path:
        sys.path.append(path)

launcher_path = Path(__file__).resolve()
worker_path = Path(worker_script).resolve()

for index, value in enumerate(sys.argv):
    try:
        if Path(value).resolve() == launcher_path:
            sys.argv[index] = str(worker_path)
    except Exception:
        pass

print("Launcher worker:", worker_script)
print("Python executable:", sys.executable)
print("sys.path head:", sys.path[:10])
print("sys.path tail:", sys.path[-10:])
print("TensorFlow blocked in Blender:", os.environ.get("KUBRIC_BLOCK_TENSORFLOW_IN_BLENDER", "1"))

runpy.run_path(worker_script, run_name="__main__")
