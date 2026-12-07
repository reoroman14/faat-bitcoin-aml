# Environment check: torch, CUDA, GPU and torch_geometric versions
import sys
import torch
import torch_geometric
print("python", sys.version.split()[0])
print("torch", torch.__version__)
print("torch.version.cuda", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("capability", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)
print("torch_geometric", torch_geometric.__version__)
# Small GPU op to confirm kernels run on this architecture
x = torch.randn(1000, 1000, device="cuda")
print("matmul_ok", float((x @ x).sum().isfinite()))
