"""Official HuggingFace WhisperEncoder (Conv1d audio stem + Transformer)."""
import torch, torch.nn as nn
from transformers import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = WhisperConfig(d_model=512, encoder_layers=6, encoder_attention_heads=8,
                            encoder_ffn_dim=2048, num_mel_bins=80, max_source_positions=500)
        self.net = WhisperEncoder(cfg)
    def forward(self, x):
        return self.net(input_features=x, return_dict=False)[0]

def get_init_inputs(): return []
def get_inputs(): return [torch.randn(4, 80, 1000)]
