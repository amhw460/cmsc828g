"""Official HuggingFace BertModel (Post-LN bidirectional Transformer)."""
import torch, torch.nn as nn
from transformers import BertConfig, BertModel

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = BertConfig(vocab_size=30522, hidden_size=768, intermediate_size=3072,
                         num_hidden_layers=6, num_attention_heads=12)
        self.net = BertModel(cfg)
    def forward(self, x):
        return self.net(input_ids=x, return_dict=False)[0]

def get_init_inputs(): return []
def get_inputs(): return [torch.randint(0, 30522, (4, 256))]
