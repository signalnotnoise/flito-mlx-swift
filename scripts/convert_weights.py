#!/usr/bin/env python3
"""Convert Apple FLiTo PyTorch/Lightning and TRELLIS checkpoints into FLiToRuntime bundles.

Implements exact state-dict key remapping, NCHW->NHWC Conv2d transposes,
NCDHW->NDHWC Conv3d transposes, fused xformers w12->(w1, w2) splitting,
Sequential index-to-name expansion, and architecture auto-detection matching
Sources/FLiToRuntime.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


_DIT_SEQUENTIAL_MAP = (
    ("t_proj.0.", "t_proj_linear1."),
    ("t_proj.2.", "t_proj_linear2."),
    ("t0_proj.1.", "t0_proj_linear."),
)

_DIT_FINAL_SEQ_MAP = (
    ("final_layer.adaLN_modulation.0.", "final_layer.adaLN_linear1."),
    ("final_layer.adaLN_modulation.2.", "final_layer.adaLN_linear2."),
)

_IMF_TIME_EMBED_MLP_RE = re.compile(r"^(time_embedder_dict\.[^.]+\.mlp)\.(\d+)\.(weight|bias)$")
_IMF_ADALN_RE = re.compile(r"^(adaln_mlp_dict\.[^.]+)\.(\d+)\.(weight|bias)$")
_IMF_MODALITY_BLOCK_RE = re.compile(r"^modality_blocks\.(\d+)\.(\d+)\.(.+)$")


def _transpose_conv2d_nchw_to_nhwc(tensor: Any, transpose_fn: Optional[Callable[[Any, Tuple[int, ...]], Any]] = None) -> Any:
    """Transpose Conv2d weights from PyTorch (O, I, kH, kW) to MLX (O, kH, kW, I)."""
    if transpose_fn is not None:
        return transpose_fn(tensor, (0, 2, 3, 1))
    if hasattr(tensor, "permute"):
        return tensor.permute(0, 2, 3, 1).contiguous()
    if hasattr(tensor, "transpose"):
        transposed = tensor.transpose(0, 2, 3, 1)
        if hasattr(transposed, "strides"):
            import numpy as np

            return np.ascontiguousarray(transposed)
        return transposed
    raise TypeError(f"Unsupported tensor type for Conv2d transpose: {type(tensor)}")


def _transpose_conv3d_ncdhw_to_ndhwc(tensor: Any, transpose_fn: Optional[Callable[[Any, Tuple[int, ...]], Any]] = None) -> Any:
    """Transpose Conv3d weights from PyTorch (O, I, kD, kH, kW) to MLX (O, kD, kH, kW, I)."""
    if transpose_fn is not None:
        return transpose_fn(tensor, (0, 2, 3, 4, 1))
    if hasattr(tensor, "permute"):
        return tensor.permute(0, 2, 3, 4, 1).contiguous()
    if hasattr(tensor, "transpose"):
        transposed = tensor.transpose(0, 2, 3, 4, 1)
        if hasattr(transposed, "strides"):
            import numpy as np

            return np.ascontiguousarray(transposed)
        return transposed
    raise TypeError(f"Unsupported tensor type for Conv3d transpose: {type(tensor)}")


def _split_fused_w12(tensor: Any) -> Tuple[Any, Any]:
    """Split fused xformers w12 weight/bias along axis 0 into (w1, w2)."""
    half = tensor.shape[0] // 2
    return tensor[:half], tensor[half:]


def convert_spatial_dino_state_dict(
    state: Dict[str, Any],
    target_ph: int = 37,
    target_pw: int = 37,
    prebake_pos_embed_fn: Optional[Callable[[Any, int, int], Any]] = None,
) -> Dict[str, Any]:
    """Convert PyTorch SpatialDinov2 state_dict into FLiToRuntime SpatialDINOv2 weights."""
    out: Dict[str, Any] = {}
    for key, val in state.items():
        if key == "dinov2_model.model.mask_token" or key.endswith(".mask_token"):
            continue

        if key.startswith("dinov2_model.model."):
            sub = key[len("dinov2_model.model.") :]
            if sub == "pos_embed":
                if prebake_pos_embed_fn is not None:
                    val = prebake_pos_embed_fn(val, target_ph, target_pw)
                out[key] = val
                continue
            if sub == "patch_embed.proj.weight":
                out[key] = _transpose_conv2d_nchw_to_nhwc(val)
                continue
            m = re.match(r"^(blocks\.\d+\.attn)\.qkv\.(weight|bias)$", sub)
            if m:
                out[f"dinov2_model.model.{m.group(1)}.linear_qkv.{m.group(2)}"] = val
                continue
            m = re.match(r"^(blocks\.\d+\.attn)\.proj\.(weight|bias)$", sub)
            if m:
                out[f"dinov2_model.model.{m.group(1)}.linear_out.{m.group(2)}"] = val
                continue
            out[key] = val
            continue

        if key == "learnable_model.weight":
            out[key] = _transpose_conv2d_nchw_to_nhwc(val)
            continue

        if key in (
            "learnable_model.bias",
            "learnable_linear_layernorm.weight",
            "learnable_linear_layernorm.bias",
            "learnable_paddings",
            "learnable_joint_layernorm.weight",
            "learnable_joint_layernorm.bias",
        ):
            out[key] = val
            continue

        raise ValueError(f"Unhandled SpatialDinov2 key: {key}")

    return out


def convert_dit_state_dict(state: Dict[str, Any]) -> Dict[str, Any]:
    """Convert PyTorch DiffusionTransformer (`dit`) state_dict into FLiToRuntime keys."""
    out: Dict[str, Any] = {}
    has_final_adaln = any(k.startswith("final_layer.adaLN_modulation.") for k in state)

    for key, val in state.items():
        if key == "t_embedder.freq_bands":
            continue
        if any(pat in key for pat in ("t_proj.1.", "t0_proj.0.", "adaLN_modulation.1.")):
            continue
        if "final_layer" not in key and any(
            pat in key for pat in (".norm1.weight", ".norm1.bias", ".norm2.weight", ".norm2.bias")
        ):
            continue
        if has_final_adaln and key in ("final_layer.norm_final.weight", "final_layer.norm_final.bias"):
            continue

        remapped = key
        for pt_prefix, swift_prefix in _DIT_SEQUENTIAL_MAP:
            if remapped.startswith(pt_prefix):
                remapped = swift_prefix + remapped[len(pt_prefix) :]
                break
        else:
            for pt_prefix, swift_prefix in _DIT_FINAL_SEQ_MAP:
                if remapped.startswith(pt_prefix):
                    remapped = swift_prefix + remapped[len(pt_prefix) :]
                    break

        out[remapped] = val
    return out


def convert_dit_imf_state_dict(state: Dict[str, Any]) -> Dict[str, Any]:
    """Convert PyTorch MultiHeadFullSelfDiffusionTransformer (`dit_imf`) state_dict."""
    out: Dict[str, Any] = {}
    for key, val in state.items():
        if key.startswith("time_embedder_dict.") and key.endswith(".freqs"):
            continue

        m = _IMF_TIME_EMBED_MLP_RE.match(key)
        if m:
            prefix, idx, suffix = m.group(1), int(m.group(2)), m.group(3)
            if idx == 0:
                out[f"{prefix}_linear1.{suffix}"] = val
            elif idx == 2:
                out[f"{prefix}_linear2.{suffix}"] = val
            continue

        m = _IMF_ADALN_RE.match(key)
        if m:
            prefix, idx, suffix = m.group(1), int(m.group(2)), m.group(3)
            if idx == 1:
                out[f"{prefix}.{suffix}"] = val
            continue

        m = _IMF_MODALITY_BLOCK_RE.match(key)
        if m:
            head_idx, block_idx, rest = m.group(1), m.group(2), m.group(3)
            out[f"modality_blocks.{head_idx}.blocks.{block_idx}.{rest}"] = val
            continue

        out[key] = val
    return out


def _remap_sequential_mlp_key(key: str, prefix: str, num_mlp_layers: int) -> Optional[str]:
    """Remap `prefix.<seq_idx>.<rest>` to `prefix.{norms.k|mlps.k|final_layer}.<rest>`."""
    if not key.startswith(prefix + "."):
        return None
    suffix = key[len(prefix) + 1 :]
    dot_pos = suffix.find(".")
    if dot_pos == -1:
        return None
    idx_str = suffix[:dot_pos]
    if not idx_str.isdigit():
        return None
    idx = int(idx_str)
    rest = suffix[dot_pos + 1 :]
    final_idx = 2 * num_mlp_layers
    if idx == final_idx:
        return f"{prefix}.final_layer.{rest}"
    if idx < final_idx and idx % 2 == 0:
        return f"{prefix}.norms.{idx // 2}.{rest}"
    if idx < final_idx and idx % 2 == 1:
        return f"{prefix}.mlps.{idx // 2}.{rest}"
    return None


def _infer_sequential_layer_counts(state: Dict[str, Any], prefixes: Iterable[str]) -> Dict[str, int]:
    """Infer `(LayerNorm, MLP) * N + FinalLayer` count N from state_dict keys."""
    counts: Dict[str, int] = {}
    for prefix in prefixes:
        pat = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.")
        indices = []
        for k in state:
            m = pat.match(k)
            if m:
                indices.append(int(m.group(1)))
        if indices:
            counts[prefix] = max(indices) // 2
    return counts


def convert_voxel_decoder_state_dict(state: Dict[str, Any]) -> Dict[str, Any]:
    """Convert PyTorch SSLatentDecoder state_dict into FLiToRuntime keys."""
    out: Dict[str, Any] = {}
    for key, val in state.items():
        if key.endswith(".freq_bands") or key == "zyx_pos_encoder.freq_bands":
            continue
        if ".w12." in key:
            prefix, suffix = key.split(".w12.", 1)
            w1, w2 = _split_fused_w12(val)
            out[f"{prefix}.w1.{suffix}"] = w1
            out[f"{prefix}.w2.{suffix}"] = w2
            continue
        out[key] = val
    return out


def convert_ss_decoder_state_dict(state: Dict[str, Any]) -> Dict[str, Any]:
    """Convert TRELLIS SparseStructureDecoder (`ss_dec_conv3d_16l8_fp16`) state_dict to NDHWC MLX keys."""
    out: Dict[str, Any] = {}
    for raw_key, val in state.items():
        key = raw_key
        for outer_prefix in ("ss_decoder.", "decoder."):
            if key.startswith(outer_prefix):
                key = key[len(outer_prefix) :]
                break

        if key.startswith("out_layer.0."):
            remapped = "out_norm." + key[len("out_layer.0.") :]
        elif key.startswith("out_layer.1."):
            continue
        elif key.startswith("out_layer.2."):
            remapped = "out_conv." + key[len("out_layer.2.") :]
        else:
            remapped = key

        if len(getattr(val, "shape", ())) == 5:
            val = _transpose_conv3d_ncdhw_to_ndhwc(val)

        out[remapped] = val
    return out


def convert_gaussian_decoder_state_dict(
    state: Dict[str, Any],
    seq_layer_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Convert PyTorch GaussianDecoderXv state_dict to FLiToRuntime keys."""
    seq_prefixes = ("point_mlp", "gs_output_shape_mlp", "gs_output_color_mlp")
    if seq_layer_counts is None:
        seq_layer_counts = _infer_sequential_layer_counts(state, seq_prefixes)

    direct_prefixes = ("perceiver.", "point_linear.", "gs_output_shape_mlp.", "gs_output_color_mlp.", "point_mlp.")
    out: Dict[str, Any] = {}

    def _remap(key: str) -> Optional[str]:
        for prefix, num_layers in seq_layer_counts.items():
            res = _remap_sequential_mlp_key(key, prefix, num_layers)
            if res is not None:
                return res
        if key.startswith("xyz_encoding."):
            return None
        for dp in direct_prefixes:
            if key.startswith(dp):
                return key
        return None

    for key, val in state.items():
        if ".w12." in key:
            prefix, suffix = key.split(".w12.", 1)
            probe_key = f"{prefix}.w1.{suffix}"
            remapped_w1 = _remap(probe_key)
            if remapped_w1 is None:
                continue
            remapped_w2 = remapped_w1.replace(".w1.", ".w2.")
            w1, w2 = _split_fused_w12(val)
            out[remapped_w1] = w1
            out[remapped_w2] = w2
            continue

        remapped = _remap(key)
        if remapped is not None:
            out[remapped] = val

    return out


def infer_generator_config(gen_weights: Dict[str, Any], variant: str = "flito_1step") -> Dict[str, Any]:
    """Infer DiTGeneratorConfiguration dictionary from converted MLX weight shapes."""
    is_imf = "shared_blocks.0.attn.linear_qkv.weight" in gen_weights or any(
        k.startswith("time_embedder_dict.") for k in gen_weights
    )

    pos_mtx = gen_weights["pos_mtx"]
    num_latent_patches, pos_dim = int(pos_mtx.shape[0]), int(pos_mtx.shape[1])
    z_proj_w = gen_weights["z_proj.weight"]
    dim_hidden, dim_latent_in = int(z_proj_w.shape[0]), int(z_proj_w.shape[1])

    cond_w = gen_weights.get("cond_embedder.y_proj.fc1.weight")
    dim_cond_token = int(cond_w.shape[1]) if cond_w is not None else 5120
    use_cond_token = cond_w is not None

    if is_imf:
        final_w = gen_weights["modality_final_layers.0.linear.weight"]
        dim_out_total = int(final_w.shape[0])
        patch_size = 1
        # If patchified, dim_latent_in = dim_latent * patch_size
        dim_latent = dim_out_total // patch_size
        num_latent = num_latent_patches * patch_size

        block_prefix = "shared_blocks."
        block_indices = {
            int(k.split(".")[1]) for k in gen_weights if k.startswith(block_prefix) and k.split(".")[1].isdigit()
        }
        num_shared_blocks = max(block_indices) + 1 if block_indices else 30

        modality_heads = {
            int(k.split(".")[1]) for k in gen_weights if k.startswith("modality_final_layers.")
        }
        num_modalities = max(modality_heads) + 1 if modality_heads else 1
        mod_blocks = {
            int(k.split(".")[3])
            for k in gen_weights
            if k.startswith("modality_blocks.0.blocks.")
        }
        num_modality_blocks = max(mod_blocks) + 1 if mod_blocks else 0

        use_swiglu = "shared_blocks.0.mlp.w1.weight" in gen_weights
        use_rmsnorm = "shared_blocks.0.norm1.scale" in gen_weights
        use_qk_norm = "shared_blocks.0.attn.rmsnorm_q.scale" in gen_weights
        use_adaln = "shared_blocks.0.scale_shift_table" in gen_weights

        if use_swiglu:
            swiglu_h = int(gen_weights["shared_blocks.0.mlp.w1.weight"].shape[0])
            mlp_ratio = (swiglu_h * 3.0 / 2.0) / dim_hidden
            for cand in (4.0, 3.0, 2.0, 8.0 / 3.0, 6.0):
                aligned = 256 * ((int(2 * int(dim_hidden * cand) / 3) + 255) // 256)
                if aligned == swiglu_h:
                    mlp_ratio = cand
                    break
        else:
            mlp_ratio = int(gen_weights["shared_blocks.0.mlp.fc1.weight"].shape[0]) / dim_hidden

        cond_pos = gen_weights.get("cond_pos_mtx")
        total_time_tokens = int(cond_pos.shape[0]) if cond_pos is not None else 0
        active_time_heads = sum(
            1
            for name in ("time_start", "time_end", "time_delta")
            if f"time_embedder_dict.{name}.mlp_linear1.weight" in gen_weights
        )
        per_head = total_time_tokens // active_time_heads if active_time_heads > 0 else 0

        return {
            "architecture": "dit_imf",
            "numLatent": num_latent,
            "dimLatent": dim_latent,
            "dimCondToken": dim_cond_token,
            "patchSize": patch_size,
            "hasPosProj": False,
            "initPosEmbDim": None,
            "latentMean": 0.0661,
            "latentStd": 1.6464,
            "tEps": 0.0,
            "samplerType": "imf",
            "odeMethod": "euler",
            "defaultNumSteps": 4 if "4step" in variant else 1,
            "defaultGuidanceScale": 1.0,
            "dimHidden": dim_hidden,
            "numSelfHeads": dim_hidden // 64 if dim_hidden % 64 == 0 else 24,
            "numCrossHeads": dim_hidden // 64 if dim_hidden % 64 == 0 else 24,
            "mlpRatio": mlp_ratio,
            "mlpType": "swiglu" if use_swiglu else "gelu",
            "normType": "rmsnorm" if use_rmsnorm else "layernorm",
            "qkNorm": use_qk_norm,
            "qkNormEps": 1e-8,
            "rmsnormEps": 1e-6,
            "numSharedBlocks": num_shared_blocks,
            "numModalityBlocks": num_modality_blocks,
            "numModalities": num_modalities,
            "numTimeStartTokens": per_head if "time_embedder_dict.time_start.mlp_linear1.weight" in gen_weights else 0,
            "numTimeEndTokens": per_head if "time_embedder_dict.time_end.mlp_linear1.weight" in gen_weights else 0,
            "numTimeDeltaTokens": per_head if "time_embedder_dict.time_delta.mlp_linear1.weight" in gen_weights else 0,
            "numCFGScaleTokens": 0,
            "numCFGStartTimeTokens": 0,
            "numCFGEndTimeTokens": 0,
            "useAdaLNTimeStart": "adaln_mlp_dict.time_start.weight" in gen_weights,
            "useAdaLNTimeEnd": "adaln_mlp_dict.time_end.weight" in gen_weights,
            "useAdaLNTimeDelta": "adaln_mlp_dict.time_delta.weight" in gen_weights,
            "useAdaLNCFGScale": False,
            "useAdaLNCFGStartTime": False,
            "useAdaLNCFGEndTime": False,
            "useAdaLN": use_adaln,
            "useCondToken": use_cond_token,
            "hasCrossAttn": False,
            "fourierEmbedNumFreqs": 32,
            "fourierEmbedMinFreqLog2": 0.0,
            "fourierEmbedMaxFreqLog2": 12.0,
        }

    # Standard DiT
    final_w = gen_weights["final_layer.linear.weight"]
    dim_latent = int(final_w.shape[0])
    block_indices = {
        int(k.split(".")[1]) for k in gen_weights if k.startswith("blocks.") and k.split(".")[1].isdigit()
    }
    num_blocks = max(block_indices) + 1 if block_indices else 28
    use_swiglu = "blocks.0.mlp.w1.weight" in gen_weights
    use_qk_norm = "blocks.0.attn.rmsnorm_q.scale" in gen_weights
    has_cross = "blocks.0.cross_attn.linear_q.weight" in gen_weights
    has_pos_proj = "pos_proj.weight" in gen_weights
    t_in_dim = int(gen_weights["t_proj_linear1.weight"].shape[1])

    if use_swiglu:
        swiglu_h = int(gen_weights["blocks.0.mlp.w1.weight"].shape[0])
        mlp_ratio = (swiglu_h * 3.0 / 2.0) / dim_hidden
        for cand in (4.0, 3.0, 2.0, 8.0 / 3.0, 6.0):
            aligned = 256 * ((int(2 * int(dim_hidden * cand) / 3) + 255) // 256)
            if aligned == swiglu_h:
                mlp_ratio = cand
                break
    else:
        mlp_ratio = int(gen_weights["blocks.0.mlp.fc1.weight"].shape[0]) / dim_hidden

    return {
        "architecture": "dit",
        "numLatent": num_latent_patches,
        "dimLatent": dim_latent,
        "dimCondToken": dim_cond_token,
        "patchSize": 1,
        "hasPosProj": has_pos_proj,
        "initPosEmbDim": pos_dim if has_pos_proj else None,
        "latentMean": 0.0661,
        "latentStd": 1.6464,
        "tEps": 0.0,
        "samplerType": "fm",
        "odeMethod": "heun_0.25" if "teacher" in variant else "euler",
        "defaultNumSteps": 50 if "teacher" in variant else 4,
        "defaultGuidanceScale": 7.0 if "teacher" in variant else 1.0,
        "dimHidden": dim_hidden,
        "numSelfHeads": dim_hidden // 64 if dim_hidden % 64 == 0 else 24,
        "numCrossHeads": dim_hidden // 64 if dim_hidden % 64 == 0 else 24,
        "mlpRatio": mlp_ratio,
        "mlpType": "swiglu" if use_swiglu else "gelu",
        "normType": "layernorm",
        "qkNorm": use_qk_norm,
        "qkNormEps": 1e-8,
        "rmsnormEps": 1e-6,
        "numSharedBlocks": num_blocks,
        "numModalityBlocks": 0,
        "numModalities": 1,
        "numTimeStartTokens": 0,
        "numTimeEndTokens": 0,
        "numTimeDeltaTokens": 0,
        "numCFGScaleTokens": 0,
        "numCFGStartTimeTokens": 0,
        "numCFGEndTimeTokens": 0,
        "useAdaLNTimeStart": False,
        "useAdaLNTimeEnd": False,
        "useAdaLNTimeDelta": False,
        "useAdaLNCFGScale": False,
        "useAdaLNCFGStartTime": False,
        "useAdaLNCFGEndTime": False,
        "useAdaLN": True,
        "useCondToken": use_cond_token,
        "hasCrossAttn": has_cross,
        "fourierEmbedNumFreqs": t_in_dim // 2,
        "fourierEmbedMinFreqLog2": 0.0,
        "fourierEmbedMaxFreqLog2": 12.0,
    }


def _strip_matching_prefix(state: Dict[str, Any], candidates: Tuple[str, ...]) -> Dict[str, Any]:
    """Extract sub-dictionary matching the first non-empty prefix in `candidates`."""
    for prefix in candidates:
        matched = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        if matched:
            return matched
    return {}


_SAFETENSORS_DTYPE_READ_MAP = {
    "F32": "<f4",
    "F16": "<f2",
    "F64": "<f8",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "<i1",
    "U8": "u1",
    "BOOL": "?",
}

_TORCH_STORAGE_DTYPE_MAP = {
    "FloatStorage": ("F32", "<f4", 4),
    "HalfStorage": ("F16", "<f2", 2),
    "BFloat16Storage": ("BF16", "<u2", 2),
    "DoubleStorage": ("F64", "<f8", 8),
    "LongStorage": ("I64", "<i8", 8),
    "IntStorage": ("I32", "<i4", 4),
    "ShortStorage": ("I16", "<i2", 2),
    "CharStorage": ("I8", "<i1", 1),
    "ByteStorage": ("U8", "u1", 1),
    "UInt8Storage": ("U8", "u1", 1),
    "BoolStorage": ("BOOL", "?", 1),
}


class _LazyZipTensor:
    """Lazy descriptor for a tensor stored inside a PyTorch ZIP checkpoint archive."""

    def __init__(
        self,
        zip_path: Path,
        member_name: str,
        dtype_tag: str,
        offset: int,
        shape: Tuple[int, ...],
        stride: Tuple[int, ...],
    ) -> None:
        self.zip_path = zip_path
        self.member_name = member_name
        self.dtype_tag = dtype_tag
        self.offset = int(offset)
        self.shape = tuple(int(s) for s in shape)
        self.stride = tuple(int(s) for s in stride)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def read_from(self, zf: Any) -> Any:
        import numpy as np

        raw = zf.read(self.member_name)
        if self.dtype_tag == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            flat = (u16.astype(np.uint32) << 16).view(np.float32)
        else:
            np_dt = _SAFETENSORS_DTYPE_READ_MAP.get(self.dtype_tag)
            if np_dt is None:
                raise ValueError(f"Unsupported storage dtype '{self.dtype_tag}' in {self.zip_path}")
            flat = np.frombuffer(raw, dtype=np_dt)

        numel = 1
        for dim in self.shape:
            numel *= dim

        if not self.shape:
            return np.array(flat[self.offset : self.offset + 1].reshape(()), copy=True)

        expected_stride = 1
        is_contiguous = True
        for dim, st in zip(reversed(self.shape), reversed(self.stride)):
            if dim > 1 and st != expected_stride:
                is_contiguous = False
                break
            expected_stride *= dim

        if is_contiguous:
            return np.array(flat[self.offset : self.offset + numel].reshape(self.shape), copy=True)

        byte_strides = tuple(st * flat.dtype.itemsize for st in self.stride)
        strided = np.lib.stride_tricks.as_strided(
            flat[self.offset :],
            shape=self.shape,
            strides=byte_strides,
        )
        return np.array(strided, copy=True)


def _materialize_tensors(mapping: Dict[str, Any]) -> Dict[str, Any]:
    """Read any `_LazyZipTensor` entries from their underlying ZIP archives in one batched pass per archive."""
    import zipfile

    lazy_by_zip: Dict[Path, List[Tuple[str, _LazyZipTensor]]] = {}
    out: Dict[str, Any] = {}
    for k, v in mapping.items():
        if isinstance(v, _LazyZipTensor):
            lazy_by_zip.setdefault(v.zip_path, []).append((k, v))
        else:
            out[k] = v

    for zip_path, items in lazy_by_zip.items():
        with zipfile.ZipFile(zip_path, "r") as zf:
            for key, lazy in items:
                out[key] = lazy.read_from(zf)
    return out


def _load_safetensors_numpy(path: Path) -> Dict[str, Any]:
    """Load tensors from a `.safetensors` file using `safetensors.numpy` or pure Python + numpy."""
    try:
        from safetensors.numpy import load_file as st_load_file  # type: ignore

        return dict(st_load_file(str(path)))
    except ImportError:
        pass

    import numpy as np

    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        tensors: Dict[str, Any] = {}
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            st_dtype = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            if st_dtype == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
                tensors[key] = (u16.astype(np.uint32) << 16).view(np.float32)
            else:
                np_dt = _SAFETENSORS_DTYPE_READ_MAP.get(st_dtype)
                if np_dt is None:
                    raise ValueError(f"Unsupported safetensors dtype '{st_dtype}' for key '{key}'")
                tensors[key] = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
        return tensors


def _load_pytorch_zip_checkpoint(path: Path) -> Dict[str, Any]:
    """Lazily parse a PyTorch ZIP `.ckpt`/`.pth` state_dict without requiring PyTorch."""
    import codecs
    import collections
    import io
    import pickle
    import zipfile

    with zipfile.ZipFile(path, "r") as zf:
        pkl_candidates = [n for n in zf.namelist() if n.endswith("data.pkl")]
        if not pkl_candidates:
            raise ValueError(f"No data.pkl found inside PyTorch ZIP archive {path}")
        pkl_name = pkl_candidates[0]
        archive_prefix = pkl_name[: -len("data.pkl")]
        pkl_bytes = zf.read(pkl_name)

    class _DummyStorage:
        def __init__(self, stype_name: str, key: str) -> None:
            self.stype_name = stype_name
            self.key = key

    def _rebuild_tensor_v2(
        storage: _DummyStorage,
        offset: int,
        size: Iterable[int],
        stride: Iterable[int],
        requires_grad: Any = False,
        backward_hooks: Any = None,
    ) -> _LazyZipTensor:
        if storage.stype_name not in _TORCH_STORAGE_DTYPE_MAP:
            raise ValueError(f"Unsupported PyTorch storage type '{storage.stype_name}' in {path}")
        dtype_tag = _TORCH_STORAGE_DTYPE_MAP[storage.stype_name][0]
        member_name = f"{archive_prefix}data/{storage.key}"
        return _LazyZipTensor(
            zip_path=path,
            member_name=member_name,
            dtype_tag=dtype_tag,
            offset=int(offset),
            shape=tuple(size),
            stride=tuple(stride),
        )

    def _rebuild_tensor_v3(
        storage: _DummyStorage,
        offset: int,
        size: Iterable[int],
        stride: Iterable[int],
        requires_grad: Any = False,
        backward_hooks: Any = None,
        dtype: Any = None,
    ) -> _LazyZipTensor:
        return _rebuild_tensor_v2(storage, offset, size, stride, requires_grad, backward_hooks)

    def _rebuild_tensor(
        storage: _DummyStorage,
        offset: int,
        size: Iterable[int],
        stride: Iterable[int],
    ) -> _LazyZipTensor:
        return _rebuild_tensor_v2(storage, offset, size, stride)

    def _rebuild_parameter(data: Any, requires_grad: Any = False, backward_hooks: Any = None) -> Any:
        return data

    def _rebuild_parameter_with_state(
        data: Any,
        requires_grad: Any = False,
        backward_hooks: Any = None,
        state: Any = None,
    ) -> Any:
        return data

    def _rebuild_from_type_v2(
        func: Callable[..., Any],
        new_type: Any,
        args: Iterable[Any],
        state: Any = None,
    ) -> Any:
        return func(*args)

    class _StubObject:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._args = args
            self._kwargs = kwargs

        def __setstate__(self, state: Any) -> None:
            self._state = state

    _stub_cache: Dict[str, Any] = {}

    class _ZipUnpickler(pickle.Unpickler):
        def persistent_load(self, pid: Any) -> _DummyStorage:
            if not isinstance(pid, tuple) or len(pid) < 3 or pid[0] != "storage":
                raise pickle.UnpicklingError(f"Unsupported persistent id in {path}: {pid}")
            storage_cls, storage_key = pid[1], pid[2]
            stype_name = getattr(storage_cls, "__name__", str(storage_cls))
            return _DummyStorage(stype_name=stype_name, key=str(storage_key))

        def find_class(self, module: str, name: str) -> Any:
            if module == "torch._utils":
                if name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if name == "_rebuild_tensor_v3":
                    return _rebuild_tensor_v3
                if name == "_rebuild_tensor":
                    return _rebuild_tensor
                if name == "_rebuild_parameter":
                    return _rebuild_parameter
                if name == "_rebuild_parameter_with_state":
                    return _rebuild_parameter_with_state
            if module == "torch._tensor" and name in ("_rebuild_from_type_v2", "_rebuild_from_type"):
                return _rebuild_from_type_v2
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if module == "_codecs" and name == "encode":
                return codecs.encode
            if module == "builtins":
                import builtins

                if hasattr(builtins, name):
                    return getattr(builtins, name)
            cache_key = f"{module}.{name}"
            if cache_key not in _stub_cache:
                _stub_cache[cache_key] = type(name, (_StubObject,), {"__module__": module})
            return _stub_cache[cache_key]

    ckpt = _ZipUnpickler(io.BytesIO(pkl_bytes)).load()
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            return dict(ckpt["state_dict"])
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            return dict(ckpt["model"])
        if "teacher" in ckpt and isinstance(ckpt["teacher"], dict):
            return dict(ckpt["teacher"])
        return dict(ckpt)
    raise ValueError(f"Unexpected root object {type(ckpt)} inside checkpoint {path}")


def _cast_numpy_for_safetensors(tensor: Any, dtype: str = "float32") -> Tuple[Any, str]:
    """Convert a numpy/torch tensor into a contiguous C-ordered numpy array and safetensors dtype tag."""
    import numpy as np

    arr = tensor.detach().cpu().float().numpy() if hasattr(tensor, "detach") else np.asarray(tensor, dtype=np.float32)
    if dtype == "float32":
        return np.ascontiguousarray(arr, dtype="<f4"), "F32"
    if dtype == "float16":
        return np.ascontiguousarray(arr, dtype="<f2"), "F16"
    if dtype == "bfloat16":
        f32 = np.ascontiguousarray(arr, dtype="<f4")
        u32 = f32.view(np.uint32)
        rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
        return np.ascontiguousarray(bf16), "BF16"
    raise ValueError(f"Unsupported output dtype: {dtype}")


def _save_safetensors_numpy(path: Path, tensors: Dict[str, Any], dtype: str = "float32") -> None:
    """Save numpy/torch tensors in .safetensors format using pure stdlib + numpy."""
    if dtype in ("float32", "float16"):
        try:
            from safetensors.numpy import save_file as st_save_file  # type: ignore

            np_tensors = {k: _cast_numpy_for_safetensors(v, dtype=dtype)[0] for k, v in tensors.items()}
            st_save_file(np_tensors, str(path))
            return
        except ImportError:
            pass

    header: Dict[str, Any] = {}
    body_chunks: List[bytes] = []
    offset = 0
    for k in sorted(tensors):
        arr, st_dtype = _cast_numpy_for_safetensors(tensors[k], dtype=dtype)
        raw = arr.tobytes()
        header[k] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        body_chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in body_chunks:
            f.write(chunk)


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    """Load PyTorch (.ckpt/.pt/.pth) or .safetensors state_dict without requiring PyTorch for ZIP/.safetensors."""
    import zipfile

    if path.suffix == ".safetensors":
        return _load_safetensors_numpy(path)
    if zipfile.is_zipfile(path):
        return _load_pytorch_zip_checkpoint(path)

    import torch  # type: ignore

    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"]
    if isinstance(ckpt, dict) and "teacher" in ckpt:
        return ckpt["teacher"]
    return ckpt


def _normalize_dino_backbone_key(key: str) -> Optional[str]:
    """Normalize standalone DINOv2 checkpoint keys into `dinov2_model.model.*`."""
    sub = key
    for prefix in ("dinov2_model.model.", "model."):
        if sub.startswith(prefix):
            sub = sub[len(prefix) :]
            break
    if sub == "mask_token" or sub.endswith(".mask_token"):
        return None
    m = re.match(r"^blocks\.\d+\.(\d+)\.(.+)$", sub)
    if m:
        sub = f"blocks.{m.group(1)}.{m.group(2)}"
    return f"dinov2_model.model.{sub}"


def _prebake_pos_embed(pos_embed: Any, target_ph: int, target_pw: int) -> Any:
    """Return DINOv2 pos_embed directly when grid matches or bicubic-interpolate via PyTorch/PIL."""
    n_pe, d = pos_embed.shape[1], pos_embed.shape[2]
    src_n = n_pe - 1
    if src_n == target_ph * target_pw:
        return pos_embed

    sqrt_n = int(round(math.sqrt(src_n)))
    if hasattr(pos_embed, "detach"):
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        cls_pe = pos_embed[:, :1]
        patch_pe = pos_embed[:, 1:].reshape(1, sqrt_n, sqrt_n, d).permute(0, 3, 1, 2).float()
        patch_pe = F.interpolate(
            patch_pe,
            scale_factor=(float(target_pw + 0.1) / sqrt_n, float(target_ph + 0.1) / sqrt_n),
            mode="bicubic",
            antialias=False,
        ).to(pos_embed.dtype)
        patch_pe = patch_pe.permute(0, 2, 3, 1).reshape(1, target_ph * target_pw, d)
        return torch.cat([cls_pe, patch_pe], dim=1)

    try:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore
        import numpy as np

        t = torch.from_numpy(np.asarray(pos_embed, dtype=np.float32))
        cls_pe = t[:, :1]
        patch_pe = t[:, 1:].reshape(1, sqrt_n, sqrt_n, d).permute(0, 3, 1, 2)
        patch_pe = F.interpolate(
            patch_pe,
            scale_factor=(float(target_pw + 0.1) / sqrt_n, float(target_ph + 0.1) / sqrt_n),
            mode="bicubic",
            antialias=False,
        )
        patch_pe = patch_pe.permute(0, 2, 3, 1).reshape(1, target_ph * target_pw, d)
        return torch.cat([cls_pe, patch_pe], dim=1).numpy()
    except ImportError:
        import numpy as np
        from PIL import Image  # type: ignore

        arr = np.asarray(pos_embed, dtype=np.float32)
        cls_pe = arr[:, :1]
        grid = arr[0, 1:].reshape(sqrt_n, sqrt_n, d)
        resized = np.empty((target_ph, target_pw, d), dtype=np.float32)
        for ch in range(d):
            im = Image.fromarray(grid[:, :, ch], mode="F")
            resized[:, :, ch] = np.asarray(im.resize((target_pw, target_ph), resample=Image.Resampling.BICUBIC), dtype=np.float32)
        patch_pe = resized.reshape(1, target_ph * target_pw, d)
        return np.concatenate([cls_pe, patch_pe], axis=1)


def convert_checkpoints(args: argparse.Namespace) -> None:
    """Convert FLiTo checkpoints on disk to a FLiToRuntime bundle directory."""
    gen_raw = _load_checkpoint(Path(args.generator_ckpt))
    tok_raw = _load_checkpoint(Path(args.tokenizer_ckpt)) if args.tokenizer_ckpt else gen_raw
    ss_raw = _load_checkpoint(Path(args.ss_decoder_ckpt))

    if args.use_ema:
        dino_src = _strip_matching_prefix(gen_raw, ("patch_encoder_ema.module.", "ema_patch_encoder.", "patch_encoder."))
        gen_src = _strip_matching_prefix(gen_raw, ("velocity_estimator_ema.module.", "ema_velocity_estimator.", "velocity_estimator."))
        voxel_src = _strip_matching_prefix(
            tok_raw,
            ("voxel_decoder_ema.module.", "ema_voxel_decoder.", "voxel_decoder.", "pretrained_tokenizer.voxel_decoder."),
        )
        gs_src = _strip_matching_prefix(
            tok_raw,
            (
                "gs_decoder_ema.module.",
                "ema_gs_decoder.",
                "gs_decoder.",
                "ema_gaussian_decoder.",
                "gaussian_decoder.",
                "pretrained_tokenizer.gs_decoder.",
            ),
        )
    else:
        dino_src = _strip_matching_prefix(gen_raw, ("patch_encoder.",))
        gen_src = _strip_matching_prefix(gen_raw, ("velocity_estimator.",))
        voxel_src = _strip_matching_prefix(tok_raw, ("voxel_decoder.", "pretrained_tokenizer.voxel_decoder."))
        gs_src = _strip_matching_prefix(
            tok_raw,
            ("gs_decoder.", "gaussian_decoder.", "pretrained_tokenizer.gs_decoder."),
        )

    if args.dino_ckpt:
        dino_raw = _load_checkpoint(Path(args.dino_ckpt))
        for raw_k, v in dino_raw.items():
            norm_k = _normalize_dino_backbone_key(raw_k)
            if norm_k is not None:
                dino_src[norm_k] = v

    if not dino_src:
        raise ValueError(f"Could not locate patch_encoder keys in {args.generator_ckpt}")
    if "dinov2_model.model.cls_token" not in dino_src:
        raise ValueError(
            "SpatialDINOv2 backbone keys (dinov2_model.model.cls_token) missing from generator checkpoint; "
            "pass --dino-ckpt path/to/dinov2_vitl14_reg4_pretrain.pth"
        )
    if not gen_src:
        raise ValueError(f"Could not locate velocity_estimator keys in {args.generator_ckpt}")
    if not voxel_src:
        raise ValueError("Could not locate voxel_decoder keys in tokenizer/generator checkpoint")
    if not gs_src:
        raise ValueError("Could not locate gs_decoder/gaussian_decoder keys in tokenizer/generator checkpoint")

    dino_src = _materialize_tensors(dino_src)
    gen_src = _materialize_tensors(gen_src)
    voxel_src = _materialize_tensors(voxel_src)
    gs_src = _materialize_tensors(gs_src)
    ss_raw = _materialize_tensors(ss_raw)

    target_grid = args.image_size // 14
    spatial_dino = convert_spatial_dino_state_dict(
        dino_src,
        target_ph=target_grid,
        target_pw=target_grid,
        prebake_pos_embed_fn=_prebake_pos_embed,
    )
    if any(k.startswith("time_embedder_dict.") for k in gen_src):
        generator = convert_dit_imf_state_dict(gen_src)
    else:
        generator = convert_dit_state_dict(gen_src)
    voxel_decoder = convert_voxel_decoder_state_dict(voxel_src)
    ss_decoder = convert_ss_decoder_state_dict(ss_raw)
    gaussian_decoder = convert_gaussian_decoder_state_dict(gs_src)

    gen_cfg = infer_generator_config(generator, variant=args.variant)
    if args.config:
        base_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    else:
        base_cfg = {}

    num_paddings = int(spatial_dino["learnable_paddings"].shape[0]) if "learnable_paddings" in spatial_dino else 0
    has_kv_linear = "perceiver.blocks.0.kv_linear.weight" in gaussian_decoder

    full_cfg = {
        "variant": args.variant,
        "imageSize": args.image_size,
        "spatialDINO": base_cfg.get(
            "spatialDINO",
            {
                "modelName": "dinov2_vitl14_reg_rgba_4_11_17_23",
                "condWidthPx": args.image_size,
                "patchSize": 14,
                "embedDim": 1024,
                "depth": 24,
                "numHeads": 16,
                "mlpRatio": 4.0,
                "numRegisterTokens": 4,
                "outLayerIndices": [4, 11, 17, 23],
                "dinoNormalizeTokens": False,
                "dinoNormalizeConcatTokens": True,
                "dinoUseCLS": True,
                "dinoUseRegisters": True,
                "learnableInputTypes": ["rgb", "alpha"],
                "learnableModelFirstTransformsRGB": True,
                "learnableAddLayerNorm": False,
                "learnableAddJointLayerNorm": False,
                "appendPatchCenterPinhole": False,
                "appendPatchCenterPlucker": False,
                "rgbaConvDim": 1024,
                "concatDim": 5120,
                "useCameraEmbedder": False,
                "cameraMode": "ray",
                "cameraEmbedDim": 0,
                "numPaddings": num_paddings,
            },
        ),
        "generator": gen_cfg,
        "voxelDecoder": base_cfg.get(
            "voxelDecoder",
            {
                "dimLatent": gen_cfg["dimLatent"],
                "resSSLatent": 16,
                "dimSSLatent": 8,
                "numBlocks": 4,
                "dimPerceiver": 512,
                "dimQKV": 1024,
                "numSelfAttn": 2,
                "numSelfHeads": 8,
                "numCrossHeads": 8,
                "useRMSNorm": True,
                "mlpRatio": 4.0,
                "addInputLinear": True,
                "dimInputLinear": 512,
                "occThreshold": 0.0,
                "maxCellsForGaussianDecoder": None,
            },
        ),
        "sparseStructureDecoder": base_cfg.get(
            "sparseStructureDecoder",
            {
                "outChannels": 1,
                "latentChannels": 8,
                "numResBlocks": 2,
                "numResBlocksMiddle": 2,
                "channels": [512, 128, 32],
                "normEps": 1e-5,
                "voxelResolution": 64,
            },
        ),
        "gaussianDecoder": base_cfg.get(
            "gaussianDecoder",
            {
                "dimLatent": gen_cfg["dimLatent"],
                "givenPointInputs": ["xyz", "xyz_encoded"],
                "numGivenMLPLayers": 1,
                "perceiverDim": 512,
                "perceiverNumBlocks": 6,
                "perceiverNumSelfAttn": 2,
                "perceiverMLPRatio": 4.0,
                "crossAttnType": "global",
                "selfAttnType": "localized_voxel",
                "selfCellWidths": [0.25],
                "maxCellsPerChunk": 30000,
                "numHeads": 8,
                "mlpType": "swiglu",
                "linearInAttnAddBias": True,
                "mlpAddBias": False,
                "addKVLinear": has_kv_linear,
                "gsExpansionRatio": 64,
                "gsNumOutputMLPLayers": 1,
                "gsShapeOutputs": ["xyz_w", "quaternion_prenorm", "scaling_logit"],
                "gsColorOutputs": ["opacity_logit", "rgb_sh"],
                "regionScaling": 0.05,
                "rgbSHDegree": 3,
                "boundOutputRGB": False,
                "fixedBoundOutputRGBBug": True,
                "useUnitOpacity": False,
                "opacityLogitBias": 0.1,
                "opacityLogitScale": 1.0,
                "scalingActivation": "sigmoid",
                "scalingScalar": 0.01,
                "scalingLogitBias": 0.0,
                "minScaling": 0.001,
                "posEncMinFreqLog2": 0,
                "posEncMaxFreqLog2": 12,
                "posEncNumFreqs": 32,
                "posEncIncludeInput": False,
                "posEncLogSampling": True,
                "clampSplatOpacityMin": 0.01,
            },
        ),
    }

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(full_cfg, indent=2) + "\n", encoding="utf-8")

    parts = {
        "spatial_dino": spatial_dino,
        "generator": generator,
        "voxel_decoder": voxel_decoder,
        "ss_decoder": ss_decoder,
        "gaussian_decoder": gaussian_decoder,
    }
    gen_dtype = getattr(args, "generator_dtype", "float32")
    if args.single_file:
        unified: Dict[str, Any] = {}
        for prefix, sub in parts.items():
            for k, v in sub.items():
                unified[f"{prefix}.{k}"] = v
        _save_safetensors_numpy(out_dir / "model.safetensors", unified, dtype=gen_dtype if gen_dtype != "float32" else "float32")
    else:
        for name, sub in parts.items():
            part_dtype = gen_dtype if name == "generator" else "float32"
            _save_safetensors_numpy(out_dir / f"{name}.safetensors", sub, dtype=part_dtype)

    print(f"Converted FLiTo bundle written to {out_dir}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert FLiTo & TRELLIS checkpoints for FLiToRuntime")
    parser.add_argument("--generator-ckpt", required=True, help="Path to FLiTo generator checkpoint (.ckpt/.safetensors)")
    parser.add_argument(
        "--tokenizer-ckpt",
        default=None,
        help="Optional LITO tokenizer checkpoint (e.g. lito_new_ft_voxel.ckpt); falls back to pretrained_tokenizer inside generator ckpt if omitted",
    )
    parser.add_argument("--ss-decoder-ckpt", required=True, help="Path to TRELLIS ss_dec_conv3d_16l8_fp16 checkpoint")
    parser.add_argument("--dino-ckpt", default=None, help="Optional standalone DINOv2 ViT-L/14+reg checkpoint")
    parser.add_argument(
        "--variant",
        default="flito_1step",
        choices=("flito_1step", "flito_4step_mfinit", "flito_4step_dmdinit", "flito_teacher_fm"),
        help="FLiTo model variant identifier",
    )
    parser.add_argument("--image-size", type=int, default=518, help="Target conditioning image size (default: 518)")
    parser.add_argument(
        "--generator-dtype",
        default="float32",
        choices=("float32", "float16", "bfloat16"),
        help="Output storage dtype for generator.safetensors (default: float32)",
    )
    parser.add_argument("--config", default=None, help="Optional JSON overrides for FLiToConfiguration")
    parser.add_argument("--no-ema", dest="use_ema", action="store_false", help="Use non-EMA weights instead of EMA")
    parser.add_argument("--single-file", action="store_true", help="Write model.safetensors instead of split archives")
    parser.add_argument("--output", required=True, help="Destination bundle directory")
    parser.set_defaults(use_ema=True)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    convert_checkpoints(args)


if __name__ == "__main__":
    main()
