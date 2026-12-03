# Original ParityBench input helpers, unchanged definitions.
# Source: jansel/pytorch-jit-paritybench, commit c1c182cd3199f76051a8aa671b3202ebd2d1c064
import torch

class DummyBlock(torch.nn.ReLU):
    expansion = 1

    def __str__(self):
        return "_mock_layer()"

    __repr__ = __str__

def _mock_layer(in_features=None, out_features=None, *args, **kwargs):
    if in_features and out_features:
        return torch.nn.Linear(in_features, out_features, **kwargs)
    return DummyBlock()

class _mock_config(dict):
    __getattr__ = dict.__getitem__
