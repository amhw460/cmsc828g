"""Official HuggingFace PerceiverModel (cross-attention into latent bottleneck)."""
import torch, torch.nn as nn
from transformers import PerceiverConfig, PerceiverModel

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = PerceiverConfig(num_latents=128, d_latents=512, d_model=256,
                              num_blocks=1, num_self_attends_per_block=6,
                              num_self_attention_heads=8, num_cross_attention_heads=4)
        self.net = PerceiverModel(cfg)
    def forward(self, x):
        return self.net(inputs=x, return_dict=False)[0]

def get_init_inputs(): return []
def get_inputs(): return [torch.randn(4, 256, 256)]
