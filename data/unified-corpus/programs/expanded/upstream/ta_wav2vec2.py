"""Official torchaudio wav2vec2_base (Conv1d feature extractor + Transformer)."""
import torch, torch.nn as nn, torchaudio.models as ta_models

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = ta_models.wav2vec2_base()
    def forward(self, x):
        return self.net(x)[0]

def get_init_inputs(): return []
def get_inputs(): return [torch.randn(4, 32000)]
