#!/usr/bin/env python3
"""Unit tests for scripts/convert_weights.py using pure stdlib mock tensors."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import convert_weights as cw  # noqa: E402


class MockTensor:
    """Minimal array stub supporting `.shape`, `.permute()`, and slicing without third-party deps."""

    def __init__(self, shape, tag="tensor"):
        self.shape = tuple(shape)
        self.tag = tag

    def permute(self, *dims):
        return MockTensor([self.shape[d] for d in dims], tag=f"{self.tag}@permute{dims}")

    def contiguous(self):
        return self

    def __getitem__(self, item):
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            new_len = max(0, (stop - start + (step - 1)) // step)
            return MockTensor((new_len,) + self.shape[1:], tag=f"{self.tag}[{start}:{stop}]")
        raise TypeError("Unexpected slice")


class ConvertWeightsTests(unittest.TestCase):
    def test_spatial_dino_remaps_and_transposes_convs(self):
        src = {
            "dinov2_model.model.cls_token": MockTensor((1, 1, 1024)),
            "dinov2_model.model.pos_embed": MockTensor((1, 1370, 1024)),
            "dinov2_model.model.register_tokens": MockTensor((1, 4, 1024)),
            "dinov2_model.model.mask_token": MockTensor((1, 1024)),
            "dinov2_model.model.patch_embed.proj.weight": MockTensor((1024, 3, 14, 14)),
            "dinov2_model.model.patch_embed.proj.bias": MockTensor((1024,)),
            "dinov2_model.model.blocks.0.attn.qkv.weight": MockTensor((3072, 1024)),
            "dinov2_model.model.blocks.0.attn.proj.weight": MockTensor((1024, 1024)),
            "learnable_model.weight": MockTensor((1024, 4, 14, 14)),
            "learnable_paddings": MockTensor((5, 1024)),
        }
        out = cw.convert_spatial_dino_state_dict(src)
        self.assertNotIn("dinov2_model.model.mask_token", out)
        self.assertEqual(out["dinov2_model.model.patch_embed.proj.weight"].shape, (1024, 14, 14, 3))
        self.assertEqual(out["learnable_model.weight"].shape, (1024, 14, 14, 4))
        self.assertIn("dinov2_model.model.blocks.0.attn.linear_qkv.weight", out)
        self.assertIn("dinov2_model.model.blocks.0.attn.linear_out.weight", out)

    def test_dit_state_dict_remaps_sequential_and_drops_non_affine_norms(self):
        src = {
            "pos_mtx": MockTensor((64, 128)),
            "z_proj.weight": MockTensor((128, 32)),
            "t_embedder.freq_bands": MockTensor((32,)),
            "t_proj.0.weight": MockTensor((128, 64)),
            "t_proj.1.dummy": MockTensor((1,)),
            "t_proj.2.weight": MockTensor((128, 128)),
            "t0_proj.1.weight": MockTensor((768, 128)),
            "blocks.0.norm1.weight": MockTensor((128,)),
            "blocks.0.attn.rmsnorm_q.scale": MockTensor((128,)),
            "blocks.0.mlp.fc1.weight": MockTensor((512, 128)),
            "final_layer.norm_final.weight": MockTensor((128,)),
            "final_layer.adaLN_modulation.0.weight": MockTensor((128, 128)),
            "final_layer.adaLN_modulation.2.weight": MockTensor((256, 128)),
            "final_layer.linear.weight": MockTensor((32, 128)),
        }
        out = cw.convert_dit_state_dict(src)
        self.assertNotIn("t_embedder.freq_bands", out)
        self.assertNotIn("blocks.0.norm1.weight", out)
        self.assertNotIn("final_layer.norm_final.weight", out)
        self.assertIn("t_proj_linear1.weight", out)
        self.assertIn("t_proj_linear2.weight", out)
        self.assertIn("t0_proj_linear.weight", out)
        self.assertIn("final_layer.adaLN_linear1.weight", out)
        self.assertIn("final_layer.adaLN_linear2.weight", out)
        self.assertIn("blocks.0.attn.rmsnorm_q.scale", out)

    def test_dit_imf_state_dict_remaps_embedders_and_modality_blocks(self):
        src = {
            "pos_mtx": MockTensor((8192, 1536)),
            "cond_pos_mtx": MockTensor((96, 1536)),
            "z_proj.weight": MockTensor((1536, 32)),
            "cond_embedder.y_proj.fc1.weight": MockTensor((1536, 5120)),
            "time_embedder_dict.time_start.freqs": MockTensor((128,)),
            "time_embedder_dict.time_start.mlp.0.weight": MockTensor((1536, 256)),
            "time_embedder_dict.time_start.mlp.2.bias": MockTensor((1536,)),
            "time_embedder_dict.time_end.mlp.0.weight": MockTensor((1536, 256)),
            "time_embedder_dict.time_delta.mlp.0.weight": MockTensor((1536, 256)),
            "adaln_mlp_dict.time_start.1.weight": MockTensor((9216, 1536)),
            "shared_blocks.0.norm1.scale": MockTensor((1536,)),
            "shared_blocks.0.attn.linear_qkv.weight": MockTensor((4608, 1536)),
            "shared_blocks.0.attn.rmsnorm_q.scale": MockTensor((1536,)),
            "shared_blocks.0.mlp.w1.weight": MockTensor((3072, 1536)),
            "modality_blocks.0.0.norm1.scale": MockTensor((1536,)),
            "modality_final_layers.0.linear.weight": MockTensor((32, 1536)),
        }
        out = cw.convert_dit_imf_state_dict(src)
        self.assertNotIn("time_embedder_dict.time_start.freqs", out)
        self.assertIn("time_embedder_dict.time_start.mlp_linear1.weight", out)
        self.assertIn("time_embedder_dict.time_start.mlp_linear2.bias", out)
        self.assertIn("adaln_mlp_dict.time_start.weight", out)
        self.assertIn("modality_blocks.0.blocks.0.norm1.scale", out)

        cfg = cw.infer_generator_config(out, variant="flito_1step")
        self.assertEqual(cfg["architecture"], "dit_imf")
        self.assertEqual(cfg["mlpType"], "swiglu")
        self.assertEqual(cfg["normType"], "rmsnorm")
        self.assertEqual(cfg["numTimeStartTokens"], 32)
        self.assertEqual(cfg["numTimeEndTokens"], 32)
        self.assertEqual(cfg["numTimeDeltaTokens"], 32)

    def test_ss_decoder_remaps_out_layer_and_transposes_conv3d(self):
        src = {
            "ss_decoder.input_layer.weight": MockTensor((512, 8, 3, 3, 3)),
            "ss_decoder.blocks.0.conv1.weight": MockTensor((512, 512, 3, 3, 3)),
            "ss_decoder.blocks.2.conv.weight": MockTensor((1024, 512, 3, 3, 3)),
            "ss_decoder.out_layer.0.weight": MockTensor((32,)),
            "ss_decoder.out_layer.0.bias": MockTensor((32,)),
            "ss_decoder.out_layer.2.weight": MockTensor((1, 32, 3, 3, 3)),
            "ss_decoder.out_layer.2.bias": MockTensor((1,)),
        }
        out = cw.convert_ss_decoder_state_dict(src)
        self.assertEqual(out["input_layer.weight"].shape, (512, 3, 3, 3, 8))
        self.assertEqual(out["blocks.2.conv.weight"].shape, (1024, 3, 3, 3, 512))
        self.assertIn("out_norm.weight", out)
        self.assertEqual(out["out_conv.weight"].shape, (1, 3, 3, 3, 32))

    def test_gaussian_decoder_splits_w12_and_remaps_sequential(self):
        src = {
            "xyz_encoding.freq_bands": MockTensor((32,)),
            "point_linear.weight": MockTensor((512, 195)),
            "point_mlp.0.weight": MockTensor((512,)),
            "point_mlp.1.w12.weight": MockTensor((4096, 512)),
            "point_mlp.2.norm_final.weight": MockTensor((512,)),
            "point_mlp.2.linear.weight": MockTensor((512, 512)),
            "perceiver.blocks.0.kv_linear.weight": MockTensor((32, 32)),
            "perceiver.blocks.0.ca_mlp.w12.weight": MockTensor((4096, 512)),
            "perceiver.blocks.0.ca_layer.rmsnorm_q.scale": MockTensor((512,)),
            "gs_output_shape_mlp.0.weight": MockTensor((512,)),
            "gs_output_shape_mlp.1.w12.weight": MockTensor((4096, 512)),
            "gs_output_shape_mlp.2.linear.weight": MockTensor((640, 512)),
            "gs_output_color_mlp.0.weight": MockTensor((512,)),
            "gs_output_color_mlp.1.fc1.weight": MockTensor((512, 512)),
            "gs_output_color_mlp.2.linear.weight": MockTensor((3136, 512)),
        }
        out = cw.convert_gaussian_decoder_state_dict(src)
        self.assertNotIn("xyz_encoding.freq_bands", out)
        self.assertIn("perceiver.blocks.0.kv_linear.weight", out)
        self.assertIn("point_mlp.norms.0.weight", out)
        self.assertEqual(out["point_mlp.mlps.0.w1.weight"].shape, (2048, 512))
        self.assertEqual(out["point_mlp.mlps.0.w2.weight"].shape, (2048, 512))
        self.assertIn("point_mlp.final_layer.linear.weight", out)
        self.assertEqual(out["perceiver.blocks.0.ca_mlp.w1.weight"].shape, (2048, 512))
        self.assertEqual(out["perceiver.blocks.0.ca_mlp.w2.weight"].shape, (2048, 512))
        self.assertIn("gs_output_shape_mlp.norms.0.weight", out)
        self.assertEqual(out["gs_output_shape_mlp.mlps.0.w1.weight"].shape, (2048, 512))
        self.assertIn("gs_output_shape_mlp.final_layer.linear.weight", out)
        self.assertIn("gs_output_color_mlp.mlps.0.fc1.weight", out)
        self.assertIn("gs_output_color_mlp.final_layer.linear.weight", out)

    def test_real_prefixes_and_chunked_dino_keys(self):
        gen_raw = {
            "velocity_estimator.z_proj.weight": MockTensor((1, 1), tag="non_ema"),
            "velocity_estimator_ema.module.z_proj.weight": MockTensor((1536, 32), tag="ema"),
            "pretrained_tokenizer.gs_decoder.point_linear.weight": MockTensor((512, 195), tag="tok_fallback"),
        }
        tok_raw = {
            "voxel_decoder.input_linear.weight": MockTensor((512, 32), tag="ft_voxel"),
            "gs_decoder.point_linear.weight": MockTensor((512, 195), tag="ft_gs"),
        }
        gen_src = cw._strip_matching_prefix(
            gen_raw, ("velocity_estimator_ema.module.", "ema_velocity_estimator.", "velocity_estimator.")
        )
        gs_src = cw._strip_matching_prefix(
            tok_raw, ("gs_decoder_ema.module.", "ema_gs_decoder.", "gs_decoder.", "pretrained_tokenizer.gs_decoder.")
        )
        fallback_gs = cw._strip_matching_prefix(
            gen_raw, ("gs_decoder_ema.module.", "ema_gs_decoder.", "gs_decoder.", "pretrained_tokenizer.gs_decoder.")
        )
        self.assertEqual(gen_src["z_proj.weight"].tag, "ema")
        self.assertEqual(gs_src["point_linear.weight"].tag, "ft_gs")
        self.assertEqual(fallback_gs["point_linear.weight"].tag, "tok_fallback")

        self.assertEqual(
            cw._normalize_dino_backbone_key("blocks.0.5.attn.qkv.weight"),
            "dinov2_model.model.blocks.5.attn.qkv.weight",
        )
        self.assertIsNone(cw._normalize_dino_backbone_key("mask_token"))

        chunked = {"dinov2_model.model.cls_token": MockTensor((1, 1, 1024))}
        nk = cw._normalize_dino_backbone_key("blocks.1.17.attn.proj.weight")
        chunked[nk] = MockTensor((1024, 1024))
        converted = cw.convert_spatial_dino_state_dict(chunked)
        self.assertIn("dinov2_model.model.blocks.17.attn.linear_out.weight", converted)

    def test_pure_python_safetensors_and_zip_ckpt_round_trip(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is required for safetensors and zip ckpt binary round-trip tests")

        import collections
        import io
        import pickle
        import tempfile
        import types
        import zipfile
        from pathlib import Path

        arr_f32 = np.array([[1.25, -2.5], [3.75, 0.5]], dtype=np.float32)
        arr_f16 = np.array([1.0, -0.5, 0.25], dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            for dtype in ("float32", "float16", "bfloat16"):
                st_path = tmp_dir / f"test_{dtype}.safetensors"
                cw._save_safetensors_numpy(st_path, {"w": arr_f32, "b": arr_f16}, dtype=dtype)
                loaded = cw._load_safetensors_numpy(st_path)
                atol = 1e-6 if dtype == "float32" else 2e-2
                np.testing.assert_allclose(loaded["w"].astype(np.float32), arr_f32, rtol=0, atol=atol)
                np.testing.assert_allclose(loaded["b"].astype(np.float32), arr_f16, rtol=0, atol=atol)

            class _StorageRef:
                def __init__(self, stype_cls, key, n):
                    self.stype_cls = stype_cls
                    self.key = key
                    self.n = n

            FloatStorage = type("FloatStorage", (), {"__module__": "torch", "__qualname__": "FloatStorage"})
            fake_torch = types.ModuleType("torch")
            fake_torch.FloatStorage = FloatStorage
            fake_torch_utils = types.ModuleType("torch._utils")

            def _rebuild_tensor_v2(storage, offset, size, stride, rg, hooks):
                return (storage, offset, size, stride, rg, hooks)

            _rebuild_tensor_v2.__module__ = "torch._utils"
            _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
            fake_torch_utils._rebuild_tensor_v2 = _rebuild_tensor_v2

            class _TensorProxy:
                def __init__(self, sref, shape, stride):
                    self.sref = sref
                    self.shape = shape
                    self.stride = stride

            orig_torch = sys.modules.get("torch")
            orig_utils = sys.modules.get("torch._utils")
            sys.modules["torch"] = fake_torch
            sys.modules["torch._utils"] = fake_torch_utils
            try:
                class _CkptPickler(pickle.Pickler):
                    def persistent_id(self, obj):
                        if isinstance(obj, _StorageRef):
                            return ("storage", obj.stype_cls, obj.key, "cpu", obj.n)
                        return None

                    def reducer_override(self, obj):
                        if isinstance(obj, _TensorProxy):
                            return (fake_torch_utils._rebuild_tensor_v2, (obj.sref, 0, obj.shape, obj.stride, False, None))
                        return NotImplemented

                s0 = _StorageRef(FloatStorage, "0", arr_f32.size)
                s1 = _StorageRef(FloatStorage, "1", arr_f16.size)
                sd = collections.OrderedDict(
                    [
                        ("velocity_estimator_ema.module.z_proj.weight", _TensorProxy(s0, arr_f32.shape, (2, 1))),
                        ("velocity_estimator.z_proj.weight", _TensorProxy(s1, arr_f16.shape, (1,))),
                    ]
                )
                buf = io.BytesIO()
                _CkptPickler(buf).dump({"state_dict": sd})

                ckpt_path = tmp_dir / "synthetic.ckpt"
                with zipfile.ZipFile(ckpt_path, "w") as zf:
                    zf.writestr("archive/data.pkl", buf.getvalue())
                    zf.writestr("archive/data/0", arr_f32.astype("<f4").tobytes())
                    zf.writestr("archive/data/1", arr_f16.astype("<f4").tobytes())

                lazy_sd = cw._load_checkpoint(ckpt_path)
                self.assertIn("velocity_estimator_ema.module.z_proj.weight", lazy_sd)
                extracted = cw._strip_matching_prefix(lazy_sd, ("velocity_estimator_ema.module.",))
                mat = cw._materialize_tensors(extracted)
                np.testing.assert_allclose(mat["z_proj.weight"], arr_f32, rtol=0, atol=1e-6)
            finally:
                if orig_torch is not None:
                    sys.modules["torch"] = orig_torch
                else:
                    sys.modules.pop("torch", None)
                if orig_utils is not None:
                    sys.modules["torch._utils"] = orig_utils
                else:
                    sys.modules.pop("torch._utils", None)


if __name__ == "__main__":
    unittest.main()
