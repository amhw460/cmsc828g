import torch

class FusionSmoke(torch.nn.Module):
    def forward(self, x):
        first = x.sum(dim=1)
        second = (x * x).sum(dim=1)
        return first + second

PROGRAM = FusionSmoke
