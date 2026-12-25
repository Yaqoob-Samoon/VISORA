import sys
import platform
import torch
import torchvision
import transformers
import sklearn
import numpy as np
import pandas as pd
import cv2

print("=" * 50)
print("VISORA - ENVIRONMENT VERIFICATION")
print("=" * 50)

print("\nSYSTEM INFORMATION")
print("Python:", sys.version.split()[0])
print("Architecture:", platform.machine())
print("Operating System:", platform.system())

print("\nLIBRARY VERSIONS")
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Transformers:", transformers.__version__)
print("Scikit-learn:", sklearn.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("OpenCV:", cv2.__version__)

print("\nGPU INFORMATION")
print("MPS Built:", torch.backends.mps.is_built())
print("MPS Available:", torch.backends.mps.is_available())

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Selected Device:", device)

print("\nCOMPUTATION TEST")

try:
    x = torch.randn(1000, 1000, device=device)
    y = torch.randn(1000, 1000, device=device)

    result = torch.matmul(x, y)

    if device.type == "mps":
        torch.mps.synchronize()

    assert torch.isfinite(result).all().item()

    print("Matrix multiplication: PASSED")
    print("Output shape:", result.shape)
    print("Execution device:", result.device)

except Exception as error:
    print("Computation failed:", error)
    raise

print("\nENVIRONMENT VERIFICATION SUCCESSFUL")
print("=" * 50)
