"""Official timm wrapper for tiny_vit_11m_224 (pretrained=False)."""
import torch
import torch.nn as nn
import timm


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = timm.create_model("tiny_vit_11m_224", pretrained=False)

    def forward(self, x):
        return self.net(x)


def get_init_inputs():
    return []


def get_inputs():
    return [torch.randn(8, 3, 224, 224)]
