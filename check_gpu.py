
import torch
print("--- GPU HEALTH CHECK ---")
print("CUDA Available:", torch.cuda.is_available())
print("Device Count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Device Name:", torch.cuda.get_device_name(0))
    print("Memory Allocated:", torch.cuda.memory_allocated(0) / 1024**3, "GB")
    print("Memory Cached:", torch.cuda.memory_reserved(0) / 1024**3, "GB")
else:
    print("WARNING: Using CPU only. Training will be extremely slow/unstable.")
print("--- END CHECK ---")
