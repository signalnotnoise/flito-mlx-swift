# 02 — Weights & Bundle Format

## Checkpoint Conversion (`scripts/convert_weights.py`)

`scripts/convert_weights.py` converts PyTorch/Lightning FLiTo checkpoints (`flito_*.ckpt`), the LITO tokenizer (`lito_new_ft_voxel.ckpt`), standalone Meta DINOv2 ViT-L/14+reg weights (`--dino-ckpt dinov2_vitl14_reg4_pretrain.pth`), and upstream TRELLIS `SparseStructureDecoder` (`ss_dec_conv3d_16l8_fp16`) into Swift-ready `.safetensors` archives + `config.json` using pure Python and `numpy` (no PyTorch installation required for ZIP `.ckpt`/`.pth` or `.safetensors` inputs). Real checkpoint extraction automatically handles EMA/module prefixes (`velocity_estimator_ema.module.`, `gs_decoder.`, optional `pretrained_tokenizer.*` fallback).

### Layout & Key Transformations

| Component | PyTorch -> Swift / MLX Transform | Target File / Key Anchor |
| :--- | :--- | :--- |
| SpatialDINOv2 | `patch_embed.proj.weight` & `learnable_model.weight` `(O, I, kH, kW) -> (O, kH, kW, I)`; `attn.{qkv,proj} -> attn.{linear_qkv,linear_out}`; prebake `pos_embed`; normalize chunked `blocks.<c>.<i>.*`; drop `mask_token` | `Sources/FLiToRuntime/SpatialDINOv2.swift#SpatialDINOv2` |
| `dit` | `t_proj.{0,2} -> t_proj_linear{1,2}`, `t0_proj.1 -> t0_proj_linear`, `adaLN_modulation.{0,2} -> adaLN_linear{1,2}`; keep `RMSNorm.scale`; drop `t_embedder.freq_bands` | `Sources/FLiToRuntime/DiffusionTransformer.swift#DiffusionTransformer` |
| `dit_imf` | `time_embedder_dict.*.mlp.{0,2} -> *_linear{1,2}`, `adaln_mlp_dict.*.1 -> adaln_mlp_dict.*`, `modality_blocks.{h}.{i}.* -> modality_blocks.{h}.blocks.{i}.*` | `Sources/FLiToRuntime/MultiHeadFullSelfDiT.swift#MultiHeadFullSelfDiffusionTransformer` |
| `SSLatentDecoder` | Split any `.w12.` -> `.w1.` + `.w2.`; drop `freq_bands` | `Sources/FLiToRuntime/VoxelDecoder.swift#SSLatentDecoder` |
| `SparseStructureDecoder` | Transpose 5D Conv3d `(O, I, kD, kH, kW) -> (O, kD, kH, kW, I)`; `out_layer.0 -> out_norm`, `out_layer.2 -> out_conv` | `Sources/FLiToRuntime/SparseStructureDecoder.swift#SparseStructureDecoder` |
| `GaussianDecoderXv` | Split `.w12.` -> `.w1.` + `.w2.`; preserve `perceiver.blocks.*.kv_linear`; Sequential `2k -> norms.k`, `2k+1 -> mlps.k`, `2N -> final_layer`; drop `xyz_encoding.freq_bands` | `Sources/FLiToRuntime/GaussianDecoder.swift#GaussianDecoderXv` |

## Strict Loading Contract

`Sources/FLiToRuntime/FLiToModel.swift#FLiToModel.load` supports both:
1. **Bundle Directory**: `config.json` + either split archives (`spatial_dino.safetensors`, `generator.safetensors`, `voxel_decoder.safetensors`, `ss_decoder.safetensors`, `gaussian_decoder.safetensors`) or `model.safetensors`.
2. **Single File**: `model.safetensors` with dotted component prefixes (`spatial_dino.*`, `generator.*`, `voxel_decoder.*`, `ss_decoder.*`, `gaussian_decoder.*`) plus sibling `config.json` or explicit `Sources/FLiToRuntime/FLiToConfiguration.swift#FLiToConfiguration`.

Every component is loaded on `.cpu` and updated strictly via `[.shapeMismatch, .noUnusedKeys, .allModelKeysSet]`.
