import torch

device = torch.device("cuda")

x = torch.randn(1024, 1024, device=device)
y = torch.randn(1024, 1024, device=device)

z = torch.matmul(x, y)

print(z.device)
print(z.shape)