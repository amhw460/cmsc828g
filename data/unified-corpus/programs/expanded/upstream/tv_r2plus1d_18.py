"""Official torchvision R(2+1)D-18 factorized spatial+temporal 3D conv video model."""
import torch, torch.nn as nn, torchvision.models.video as tv_vid

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = tv_vid.r2plus1d_18(weights=None)
    def forward(self, x):
        return self.net(x)

def get_init_inputs(): return []
def get_inputs(): return [torch.randn(2, 3, 16, 112, 112)]
