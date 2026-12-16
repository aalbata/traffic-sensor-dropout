"""Traffic-speed forecasting under controlled sensor-history dropout."""
import os

# cuBLAS reads this variable when it initializes; a fixed workspace makes GPU
# matrix products repeatable from run to run. It has no effect on the CPU.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
