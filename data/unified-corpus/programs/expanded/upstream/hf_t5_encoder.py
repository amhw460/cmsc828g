"""Official HuggingFace T5EncoderModel (RMSNorm + relative position bias buckets)."""
import torch, torch.nn as nn
from transformers import T5Config, T5EncoderModel

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = T5Config(vocab_size=32128, d_model=768, d_kv=64, d_ff=2048,
                       num_layers=6, num_heads=12, use_cache=False)
        self.net = T5EncoderModel(cfg)
    def forward(self, x):
        return self.net(input_ids=x, return_dict=False)[0]

def get_init_inputs(): return []
def get_inputs(): return [torch.randint(0, 32128, (4, 256))]
