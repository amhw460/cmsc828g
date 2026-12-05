"""Official HuggingFace GPT2Model (Conv1D + NewGELU)."""
import torch, torch.nn as nn
from transformers import GPT2Config, GPT2Model

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = GPT2Config(vocab_size=32000, n_embd=768, n_layer=6, n_head=12, use_cache=False)
        self.net = GPT2Model(cfg)
    def forward(self, x):
        return self.net(input_ids=x, use_cache=False, return_dict=False)[0]

def get_init_inputs(): return []
def get_inputs(): return [torch.randint(0, 32000, (4, 256))]
