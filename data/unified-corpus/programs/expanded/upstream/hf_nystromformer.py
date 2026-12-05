"""Official HuggingFace NystromformerModel (Nystrom landmark O(N) linear attention)."""
import torch, torch.nn as nn
from transformers import NystromformerConfig, NystromformerModel

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = NystromformerConfig(vocab_size=32000, hidden_size=768, intermediate_size=3072,
                                  num_hidden_layers=6, num_attention_heads=12, num_landmarks=64)
        self.net = NystromformerModel(cfg)
    def forward(self, x):
        return self.net(input_ids=x, return_dict=False)[0]

def get_init_inputs(): return []
def get_inputs(): return [torch.randint(0, 32000, (4, 256))]
