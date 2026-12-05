"""Official HuggingFace AlbertModel (factorized embeddings + cross-layer weight sharing)."""
import torch, torch.nn as nn
from transformers import AlbertConfig, AlbertModel

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = AlbertConfig(vocab_size=30000, embedding_size=128, hidden_size=768,
                           intermediate_size=3072, num_hidden_layers=6, num_attention_heads=12)
        self.net = AlbertModel(cfg)
    def forward(self, x):
        return self.net(input_ids=x, return_dict=False)[0]

def get_init_inputs(): return []
def get_inputs(): return [torch.randint(0, 30000, (4, 256))]
