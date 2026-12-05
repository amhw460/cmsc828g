import torch


class Model(torch.nn.Module):
    def forward(self, x):
        first = x.sum(dim=1)
        second = (x * x).sum(dim=1)
        return first + second


def get_init_inputs():
    return []


def get_inputs():
    return [torch.rand(64, 64)]
