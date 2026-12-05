"""Official torchaudio ConvTasNet (dilated TCN audio source separation)."""
import torch, torch.nn as nn, torchaudio.models as ta_models

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = ta_models.ConvTasNet(num_sources=2, enc_kernel_size=16, enc_num_feats=256,
                                        msk_kernel_size=3, msk_num_feats=128, msk_num_hidden_feats=256,
                                        msk_num_layers=6, msk_num_stacks=2)
    def forward(self, x):
        return self.net(x)

def get_init_inputs(): return []
def get_inputs(): return [torch.randn(4, 1, 8000)]
