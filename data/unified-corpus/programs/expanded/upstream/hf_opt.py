"""Official HuggingFace OPTModel (Pre-LN ReLU decoder)."""
import torch, torch.nn as nn
from transformers import OPTConfig, OPTModel

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = OPTConfig(vocab_size=32000, hidden_size=768, ffn_dim=3072,
                        num_hidden_layers=6, num_attention_heads=12, use_cache=False)
        self.net = OPTModel(cfg)
    def forward(self, x):
        return self.net(input_ids=x, use_cache=False, return_dict=False)[0]

def get_init_inputs(): return []
def get_inputs(): return [torch.randint(0, 32000, (4, 256))]
