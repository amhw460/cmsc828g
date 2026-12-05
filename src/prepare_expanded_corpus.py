#!/usr/bin/env python3
"""Generate a 100% third-party upstream expanded corpus (80 verified models):
  - 67 verified timm==0.9.16 vision/ViT/hybrid models
  - 9 official HuggingFace transformers==4.35.2 models (LLMs, encoders, linear/non-standard attention)
  - 1 official torchvision==0.15.2 3D video model (r2plus1d_18)
  - 3 official torchaudio==2.0.2 audio/speech models

All models instantiate from official configs / weights=None (zero weight downloads),
track `is_overlap_variant`, `overlaps_with`, and `overlap_degree` for ablation studies,
and partition unique canonical families 80/10/10 (inheriting KernelBench L3 splits for overlaps).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Source 1: 67 verified passing timm models (sequencer2d_s dropped).
# Tuple: (timm_name, canonical_family, img_size, base_batch, is_overlap, overlaps_with, overlap_degree)
# ---------------------------------------------------------------------------
TIMM_MODELS: list[tuple[str, str, int, int, bool, str, str]] = [
    # Modern CNNs (28)
    ("convnext_tiny", "timm_convnext", 224, 8, False, "", "unique"),
    ("convnextv2_tiny", "timm_convnext", 224, 8, True, "timm_convnext (convnext_tiny)", "high_v2_variant"),
    ("convmixer_768_32", "timm_convmixer", 224, 8, False, "", "unique"),
    ("cspresnet50", "l3_resnet", 224, 8, True, "kb_l3_resnet (ResNet18/101)", "medium_resnet_derivative"),
    ("cspdarknet53", "timm_darknet", 224, 8, True, "timm_darknet (darknet53)", "high_csp_variant"),
    ("darknet53", "timm_darknet", 224, 8, False, "", "unique"),
    ("dla34", "timm_dla", 224, 8, False, "", "unique"),
    ("dpn68", "timm_dpn", 224, 8, False, "", "unique"),
    ("ese_vovnet19b_dw", "timm_vovnet", 224, 8, False, "", "unique"),
    ("fbnetc_100", "timm_fbnet", 224, 8, False, "", "unique"),
    ("ghostnet_100", "timm_ghostnet", 224, 8, False, "", "unique"),
    ("ghostnetv2_100", "timm_ghostnet", 224, 8, True, "timm_ghostnet (ghostnet_100)", "high_v2_variant"),
    ("gernet_s", "timm_gernet", 224, 8, False, "", "unique"),
    ("hrnet_w18_small", "timm_hrnet", 224, 8, False, "", "unique"),
    ("inception_v3", "l3_googlenet", 299, 8, True, "kb_l3_googlenet (InceptionV1)", "medium_inception_derivative"),
    ("inception_resnet_v2", "l3_googlenet", 299, 8, True, "kb_l3_googlenet (InceptionV1)", "medium_inception_derivative"),
    ("mixnet_s", "timm_mixnet", 224, 8, False, "", "unique"),
    ("mnasnet_100", "timm_mnasnet", 224, 8, False, "", "unique"),
    ("nfnet_l0", "timm_nfnet", 224, 8, False, "", "unique"),
    ("repvgg_a2", "timm_repvgg", 224, 8, False, "", "unique"),
    ("repghostnet_100", "timm_ghostnet", 224, 8, True, "timm_ghostnet (ghostnet_100)", "high_reparam_variant"),
    ("rexnet_100", "timm_rexnet", 224, 8, False, "", "unique"),
    ("res2net50_26w_4s", "l3_resnet", 224, 8, True, "kb_l3_resnet (ResNet18/101)", "medium_resnet_derivative"),
    ("resnest50d", "l3_resnet", 224, 8, True, "kb_l3_resnet (ResNet18/101)", "medium_resnet_derivative"),
    ("resnext50_32x4d", "l3_resnet", 224, 8, True, "kb_l3_resnet (ResNet18/101)", "high_resnet_derivative"),
    ("seresnext50_32x4d", "l3_resnet", 224, 8, True, "kb_l3_resnet (ResNet18/101)", "high_resnet_derivative"),
    ("skresnet34", "l3_resnet", 224, 8, True, "kb_l3_resnet (ResNet18/101)", "medium_resnet_derivative"),
    ("xception41", "timm_xception", 299, 8, False, "", "unique"),
    # Vision Transformers (15)
    ("beit_base_patch16_224", "timm_beit", 224, 8, False, "", "unique"),
    ("cait_xxs24_224", "timm_cait", 224, 8, False, "", "unique"),
    ("convit_tiny", "timm_convit", 224, 8, False, "", "unique"),
    ("crossvit_tiny_240", "timm_crossvit", 240, 8, False, "", "unique"),
    ("deit3_small_patch16_224", "l3_vit", 224, 8, True, "kb_l3_vit (VisionTransformer)", "high_vit_derivative"),
    ("eva02_tiny_patch14_224", "timm_eva02", 224, 8, False, "", "unique"),
    ("gcvit_xxtiny", "timm_gcvit", 224, 8, False, "", "unique"),
    ("mvitv2_tiny", "timm_mvitv2", 224, 8, False, "", "unique"),
    ("pit_xs_224", "timm_pit", 224, 8, False, "", "unique"),
    ("pvt_v2_b1", "timm_pvtv2", 224, 8, False, "", "unique"),
    ("swinv2_cr_tiny_ns_224", "l3_swin", 224, 8, True, "kb_l3_swin (SwinMLP/Swin)", "high_swin_derivative"),
    ("twins_pcpvt_small", "timm_twins", 224, 8, False, "", "unique"),
    ("visformer_tiny", "timm_visformer", 224, 8, False, "", "unique"),
    ("volo_d1_224", "timm_volo", 224, 8, False, "", "unique"),
    ("xcit_tiny_12_p16_224", "timm_xcit", 224, 8, False, "", "unique"),
    # Hybrids & Token Mixers (24)
    ("caformer_s18", "timm_caformer", 224, 8, False, "", "unique"),
    ("coat_lite_tiny", "timm_coat", 224, 8, False, "", "unique"),
    ("coatnet_0_rw_224", "timm_coatnet", 224, 8, False, "", "unique"),
    ("convformer_s18", "timm_caformer", 224, 8, True, "timm_caformer (caformer_s18)", "medium_metaformer_sibling"),
    ("davit_tiny", "timm_davit", 224, 8, False, "", "unique"),
    ("edgenext_small", "timm_edgenext", 224, 8, False, "", "unique"),
    ("efficientformer_l1", "timm_efficientformer", 224, 8, False, "", "unique"),
    ("efficientformerv2_s1", "timm_efficientformer", 224, 8, True, "timm_efficientformer (efficientformer_l1)", "high_v2_variant"),
    ("efficientvit_b1", "timm_efficientvit_b", 224, 8, False, "", "unique"),
    ("efficientvit_m4", "timm_efficientvit_m", 224, 8, False, "", "unique"),
    ("fastvit_t8", "timm_fastvit", 224, 8, False, "", "unique"),
    ("focalnet_tiny_srf", "timm_focalnet", 224, 8, False, "", "unique"),
    ("gmlp_s16_224", "timm_gmlp", 224, 8, False, "", "unique"),
    ("levit_128s", "timm_levit", 224, 8, False, "", "unique"),
    ("maxvit_tiny_tf_224", "timm_maxvit", 224, 8, False, "", "unique"),
    ("mixer_b16_224", "timm_mlpmixer", 224, 8, False, "", "unique"),
    ("mobileone_s1", "timm_mobileone", 224, 8, False, "", "unique"),
    ("mobilevit_s", "timm_mobilevit", 256, 8, False, "", "unique"),
    ("mobilevitv2_100", "timm_mobilevit", 256, 8, True, "timm_mobilevit (mobilevit_s)", "high_v2_variant"),
    ("nextvit_small", "timm_nextvit", 224, 8, False, "", "unique"),
    ("poolformer_s12", "timm_poolformer", 224, 8, False, "", "unique"),
    ("poolformerv2_s12", "timm_poolformer", 224, 8, True, "timm_poolformer (poolformer_s12)", "high_v2_variant"),
    ("resmlp_12_224", "timm_resmlp", 224, 8, False, "", "unique"),
    ("tiny_vit_11m_224", "timm_tinyvit", 224, 8, False, "", "unique"),
]


# ---------------------------------------------------------------------------
# Source 2: Official HuggingFace transformers==4.35.2 models (16 models)
# Source 3: Official torchvision==0.15.2 3D video & segmentation models (7 models)
# Source 4: Official torchaudio==2.0.2 audio/speech models (5 models)
# Each entry: (name, source_group, canonical_family, is_overlap, overlaps_with, overlap_degree, code)
# ---------------------------------------------------------------------------
UPSTREAM_MODELS: list[tuple[str, str, str, bool, str, str, str]] = [
    ('hf_gpt_neox', 'transformers', 'hf_gpt_neox', False, '', 'unique', '"""Official HuggingFace GPTNeoXModel (parallel attention + MLP + RoPE)."""\nimport torch, torch.nn as nn\nfrom transformers import GPTNeoXConfig, GPTNeoXModel\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        cfg = GPTNeoXConfig(vocab_size=32000, hidden_size=768, intermediate_size=3072,\n                            num_hidden_layers=6, num_attention_heads=12, use_cache=False)\n        self.net = GPTNeoXModel(cfg)\n    def forward(self, x):\n        return self.net(input_ids=x, use_cache=False, return_dict=False)[0]\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randint(0, 32000, (4, 256))]\n'),
    ('hf_opt', 'transformers', 'hf_opt', False, '', 'unique', '"""Official HuggingFace OPTModel (Pre-LN ReLU decoder)."""\nimport torch, torch.nn as nn\nfrom transformers import OPTConfig, OPTModel\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        cfg = OPTConfig(vocab_size=32000, hidden_size=768, ffn_dim=3072,\n                        num_hidden_layers=6, num_attention_heads=12, use_cache=False)\n        self.net = OPTModel(cfg)\n    def forward(self, x):\n        return self.net(input_ids=x, use_cache=False, return_dict=False)[0]\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randint(0, 32000, (4, 256))]\n'),
    ('hf_gpt2', 'transformers', 'l3_minigpt', True, 'kb_l3_minigpt (MiniGPT)', 'high_gpt_derivative', '"""Official HuggingFace GPT2Model (Conv1D + NewGELU)."""\nimport torch, torch.nn as nn\nfrom transformers import GPT2Config, GPT2Model\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        cfg = GPT2Config(vocab_size=32000, n_embd=768, n_layer=6, n_head=12, use_cache=False)\n        self.net = GPT2Model(cfg)\n    def forward(self, x):\n        return self.net(input_ids=x, use_cache=False, return_dict=False)[0]\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randint(0, 32000, (4, 256))]\n'),
    ('hf_bert', 'transformers', 'hf_bert', False, '', 'unique', '"""Official HuggingFace BertModel (Post-LN bidirectional Transformer)."""\nimport torch, torch.nn as nn\nfrom transformers import BertConfig, BertModel\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        cfg = BertConfig(vocab_size=30522, hidden_size=768, intermediate_size=3072,\n                         num_hidden_layers=6, num_attention_heads=12)\n        self.net = BertModel(cfg)\n    def forward(self, x):\n        return self.net(input_ids=x, return_dict=False)[0]\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randint(0, 30522, (4, 256))]\n'),
    ('hf_albert', 'transformers', 'hf_albert', False, '', 'unique', '"""Official HuggingFace AlbertModel (factorized embeddings + cross-layer weight sharing)."""\nimport torch, torch.nn as nn\nfrom transformers import AlbertConfig, AlbertModel\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        cfg = AlbertConfig(vocab_size=30000, embedding_size=128, hidden_size=768,\n                           intermediate_size=3072, num_hidden_layers=6, num_attention_heads=12)\n        self.net = AlbertModel(cfg)\n    def forward(self, x):\n        return self.net(input_ids=x, return_dict=False)[0]\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randint(0, 30000, (4, 256))]\n'),
    ('hf_t5_encoder', 'transformers', 'hf_t5_encoder', False, '', 'unique', '"""Official HuggingFace T5EncoderModel (RMSNorm + relative position bias buckets)."""\nimport torch, torch.nn as nn\nfrom transformers import T5Config, T5EncoderModel\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        cfg = T5Config(vocab_size=32128, d_model=768, d_kv=64, d_ff=2048,\n                       num_layers=6, num_heads=12, use_cache=False)\n        self.net = T5EncoderModel(cfg)\n    def forward(self, x):\n        return self.net(input_ids=x, return_dict=False)[0]\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randint(0, 32128, (4, 256))]\n'),
    ('hf_nystromformer', 'transformers', 'hf_nystromformer', False, '', 'unique', '"""Official HuggingFace NystromformerModel (Nystrom landmark O(N) linear attention)."""\nimport torch, torch.nn as nn\nfrom transformers import NystromformerConfig, NystromformerModel\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        cfg = NystromformerConfig(vocab_size=32000, hidden_size=768, intermediate_size=3072,\n                                  num_hidden_layers=6, num_attention_heads=12, num_landmarks=64)\n        self.net = NystromformerModel(cfg)\n    def forward(self, x):\n        return self.net(input_ids=x, return_dict=False)[0]\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randint(0, 32000, (4, 256))]\n'),
    ('hf_perceiver', 'transformers', 'hf_perceiver', False, '', 'unique', '"""Official HuggingFace PerceiverModel (cross-attention into latent bottleneck)."""\nimport torch, torch.nn as nn\nfrom transformers import PerceiverConfig, PerceiverModel\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        cfg = PerceiverConfig(num_latents=128, d_latents=512, d_model=256,\n                              num_blocks=1, num_self_attends_per_block=6,\n                              num_self_attention_heads=8, num_cross_attention_heads=4)\n        self.net = PerceiverModel(cfg)\n    def forward(self, x):\n        return self.net(inputs=x, return_dict=False)[0]\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randn(4, 256, 256)]\n'),
    ('hf_whisper_encoder', 'transformers', 'hf_whisper_encoder', False, '', 'unique', '"""Official HuggingFace WhisperEncoder (Conv1d audio stem + Transformer)."""\nimport torch, torch.nn as nn\nfrom transformers import WhisperConfig\nfrom transformers.models.whisper.modeling_whisper import WhisperEncoder\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        cfg = WhisperConfig(d_model=512, encoder_layers=6, encoder_attention_heads=8,\n                            encoder_ffn_dim=2048, num_mel_bins=80, max_source_positions=500)\n        self.net = WhisperEncoder(cfg)\n    def forward(self, x):\n        return self.net(input_features=x, return_dict=False)[0]\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randn(4, 80, 1000)]\n'),
    ('tv_r2plus1d_18', 'torchvision', 'tv_r2plus1d_video', False, '', 'unique', '"""Official torchvision R(2+1)D-18 factorized spatial+temporal 3D conv video model."""\nimport torch, torch.nn as nn, torchvision.models.video as tv_vid\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.net = tv_vid.r2plus1d_18(weights=None)\n    def forward(self, x):\n        return self.net(x)\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randn(2, 3, 16, 112, 112)]\n'),
    ('ta_wav2vec2', 'torchaudio', 'ta_wav2vec2', False, '', 'unique', '"""Official torchaudio wav2vec2_base (Conv1d feature extractor + Transformer)."""\nimport torch, torch.nn as nn, torchaudio.models as ta_models\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.net = ta_models.wav2vec2_base()\n    def forward(self, x):\n        return self.net(x)[0]\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randn(4, 32000)]\n'),
    ('ta_hubert', 'torchaudio', 'ta_wav2vec2', True, 'ta_wav2vec2 (HuBERT shares W2V2 backbone)', 'high_wav2vec2_sibling', '"""Official torchaudio hubert_base."""\nimport torch, torch.nn as nn, torchaudio.models as ta_models\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.net = ta_models.hubert_base()\n    def forward(self, x):\n        return self.net(x)[0]\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randn(4, 32000)]\n'),
    ('ta_conv_tasnet', 'torchaudio', 'ta_conv_tasnet', False, '', 'unique', '"""Official torchaudio ConvTasNet (dilated TCN audio source separation)."""\nimport torch, torch.nn as nn, torchaudio.models as ta_models\n\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.net = ta_models.ConvTasNet(num_sources=2, enc_kernel_size=16, enc_num_feats=256,\n                                        msk_kernel_size=3, msk_num_feats=128, msk_num_hidden_feats=256,\n                                        msk_num_layers=6, msk_num_stacks=2)\n    def forward(self, x):\n        return self.net(x)\n\ndef get_init_inputs(): return []\ndef get_inputs(): return [torch.randn(4, 1, 8000)]\n'),
]

def render_timm_wrapper(model_name: str, img_size: int, batch_size: int) -> str:
    return f'''"""Official timm wrapper for {model_name} (pretrained=False)."""
import torch
import torch.nn as nn
import timm


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = timm.create_model("{model_name}", pretrained=False)

    def forward(self, x):
        return self.net(x)


def get_init_inputs():
    return []


def get_inputs():
    return [torch.randn({batch_size}, 3, {img_size}, {img_size})]
'''


def load_existing_kb_family_splits() -> dict[str, str]:
    splits_json = PROJECT_ROOT / "data/modal-a100-graphs/splits.json"
    kb_csv = PROJECT_ROOT / "data/kernelbench-splits/assignments.csv"
    if not (splits_json.exists() and kb_csv.exists()):
        return {}
    pid_to_split = json.loads(splits_json.read_text(encoding="utf-8"))
    fam_to_split: dict[str, str] = {}
    with kb_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pid = r["id"]
            if pid in pid_to_split:
                fam_to_split[r["family"]] = pid_to_split[pid]
    return fam_to_split


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus-out", type=Path, default=PROJECT_ROOT / "data/expanded-corpus")
    p.add_argument("--splits-out", type=Path, default=PROJECT_ROOT / "data/expanded-splits")
    p.add_argument("--batch-scales", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    timm_dir = args.corpus_out / "programs/timm"
    upstream_dir = args.corpus_out / "programs/upstream"
    timm_dir.mkdir(parents=True, exist_ok=True)
    upstream_dir.mkdir(parents=True, exist_ok=True)

    # Clean up failed sequencer2d_s and old hand-written modern/ folder if present
    seq_file = timm_dir / "sequencer2d_s.py"
    if seq_file.exists():
        seq_file.unlink()

    base_entries: list[dict] = []

    for model_name, family, img_size, bs, is_overlap, overlaps_with, overlap_degree in TIMM_MODELS:
        fpath = timm_dir / f"{model_name}.py"
        fpath.write_text(render_timm_wrapper(model_name, img_size, bs), encoding="utf-8")
        sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        base_entries.append({
            "base_program_id": f"exp_timm_{model_name}",
            "symbol_base": model_name,
            "family": family,
            "level": 3,
            "source_group": "timm",
            "is_overlap_variant": is_overlap,
            "overlaps_with": overlaps_with,
            "overlap_degree": overlap_degree,
            "program_file": f"programs/timm/{model_name}.py",
            "file_sha256": sha,
        })

    for name, src_grp, family, is_overlap, overlaps_with, overlap_degree, code in UPSTREAM_MODELS:
        fpath = upstream_dir / f"{name}.py"
        fpath.write_text(code, encoding="utf-8")
        sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        base_entries.append({
            "base_program_id": f"exp_{name}",
            "symbol_base": name,
            "family": family,
            "level": 3,
            "source_group": src_grp,
            "is_overlap_variant": is_overlap,
            "overlaps_with": overlaps_with,
            "overlap_degree": overlap_degree,
            "program_file": f"programs/upstream/{name}.py",
            "file_sha256": sha,
        })

    existing_fam_splits = load_existing_kb_family_splits()
    fam_to_split: dict[str, str] = {}
    rng = random.Random(args.seed)

    # Stratify new unique canonical families 80/10/10 across each official library source
    for sg in ("timm", "transformers", "torchvision", "torchaudio"):
        new_fams = sorted({
            e["family"]
            for e in base_entries
            if e["source_group"] == sg and e["family"] not in existing_fam_splits and e["family"] not in fam_to_split
        })
        if not new_fams:
            continue
        rng.shuffle(new_fams)
        n = len(new_fams)
        n_val = max(1, round(n * 0.10)) if n >= 3 else 0
        n_test = max(1, round(n * 0.10)) if n >= 3 else 0
        n_train = n - n_val - n_test
        for f in new_fams[:n_train]:
            fam_to_split[f] = "train"
        for f in new_fams[n_train : n_train + n_val]:
            fam_to_split[f] = "validation"
        for f in new_fams[n_train + n_val :]:
            fam_to_split[f] = "test"

    for e in base_entries:
        if e["family"] in existing_fam_splits:
            fam_to_split[e["family"]] = existing_fam_splits[e["family"]]

    manifest_rows = []
    by_split = {"train": [], "validation": [], "test": []}
    for e in base_entries:
        sp = fam_to_split[e["family"]]
        for scale in args.batch_scales:
            tag = (
                "bs1"
                if scale == 1.0
                else (f"bs{int(scale)}" if float(scale).is_integer() else f"bs{str(scale).replace('.', 'p')}")
            )
            row = {
                "id": f"{e['base_program_id']}__{tag}",
                "base_program_id": e["base_program_id"],
                "loader": "kernelbench",
                "level": e["level"],
                "family": e["family"],
                "source_group": e["source_group"],
                "is_overlap_variant": e["is_overlap_variant"],
                "overlaps_with": e["overlaps_with"],
                "overlap_degree": e["overlap_degree"],
                "dim0_batch_safe": True,
                "symbol": f"{e['symbol_base']}_{tag}",
                "program_file": e["program_file"],
                "file_sha256": e["file_sha256"],
                "batch_scale": float(scale),
            }
            manifest_rows.append(row)
            by_split[sp].append(row)

    args.corpus_out.mkdir(parents=True, exist_ok=True)
    with (args.corpus_out / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(r) + "\n")

    args.splits_out.mkdir(parents=True, exist_ok=True)
    for sp, rows in by_split.items():
        with (args.splits_out / f"{sp}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    with (args.splits_out / "assignments.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "id", "split", "symbol", "family", "source_group",
                "is_overlap_variant", "overlaps_with", "overlap_degree",
                "level", "batch_scale", "dim0_batch_safe", "program_file",
            ],
        )
        w.writeheader()
        for sp, rows in by_split.items():
            for r in rows:
                w.writerow({
                    "id": r["id"],
                    "split": sp,
                    "symbol": r["symbol"],
                    "family": r["family"],
                    "source_group": r["source_group"],
                    "is_overlap_variant": r["is_overlap_variant"],
                    "overlaps_with": r["overlaps_with"],
                    "overlap_degree": r["overlap_degree"],
                    "level": r["level"],
                    "batch_scale": r["batch_scale"],
                    "dim0_batch_safe": r["dim0_batch_safe"],
                    "program_file": r["program_file"],
                })

    core_models = [e for e in base_entries if not e["is_overlap_variant"]]
    overlap_models = [e for e in base_entries if e["is_overlap_variant"]]
    by_source = {
        sg: sum(1 for e in base_entries if e["source_group"] == sg)
        for sg in ("timm", "transformers", "torchvision", "torchaudio")
    }
    manifest_sha256 = hashlib.sha256((args.corpus_out / "manifest.jsonl").read_bytes()).hexdigest()
    info = {
        "source_manifest_sha256": manifest_sha256,
        "base_models": len(base_entries),
        "by_source": by_source,
        "unique_core_models": len(core_models),
        "overlap_derivative_models": len(overlap_models),
        "batch_scales": args.batch_scales,
        "total_workloads": len(manifest_rows),
        "core_models_by_split": {
            sp: sum(1 for e in core_models if fam_to_split[e["family"]] == sp)
            for sp in ("train", "validation", "test")
        },
        "overlap_models_by_split": {
            sp: sum(1 for e in overlap_models if fam_to_split[e["family"]] == sp)
            for sp in ("train", "validation", "test")
        },
        "workloads_by_split": {sp: len(rows) for sp, rows in by_split.items()},
        "canonical_families_by_split": {sp: len({r["family"] for r in rows}) for sp, rows in by_split.items()},
        "inherited_kb_family_splits": {k: fam_to_split[k] for k in sorted(existing_fam_splits) if k in fam_to_split},
    }
    (args.splits_out / "split_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
