import torch

# s = torch.tensor(0, dtype=torch.float32)
# for i in range(1000):
#     s += torch.tensor(0.01, dtype=torch.float32)

# print(s)


# s = torch.tensor(0, dtype=torch.float16)
# for i in range(1000):
#     s += torch.tensor(0.01, dtype=torch.float16)

# print(s)


# s = torch.tensor(0, dtype=torch.float32)
# for i in range(1000):
#     s += torch.tensor(0.01, dtype=torch.float16)

# print(s)


# s = torch.tensor(0, dtype=torch.float32)

# for i in range(1000):
#     x = torch.tensor(0.01, dtype=torch.float16)
#     s += x.type(torch.float32)
# print(s)


import torch
import torch.nn as nn

class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.ln(x)
        x = self.fc2(x)
        return x

model = ToyModel(128, 10).cuda().float()   # params start FP32
x = torch.randn(4, 128, device="cuda", dtype=torch.float32)
y = torch.randint(0, 10, (4,), device="cuda")

with torch.autocast(device_type="cuda", dtype=torch.float16):
    print("param fc1.weight:", model.fc1.weight.dtype)

    h1 = model.relu(model.fc1(x))
    print("fc1 output:", h1.dtype)

    h2 = model.ln(h1)
    print("ln output:", h2.dtype)

    logits = model.fc2(h2)
    print("logits:", logits.dtype)

    loss = nn.functional.cross_entropy(logits, y)
    print("loss:", loss.dtype, loss)

loss.backward()
for name, p in model.named_parameters():
    print(f"grad {name}:", p.grad.dtype)
