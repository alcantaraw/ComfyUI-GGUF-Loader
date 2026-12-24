# (c) City96 || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
import os
import gguf
import torch
import logging

import comfy.ops
import comfy.lora
import comfy.model_management
from .dequant import dequantize_tensor, is_quantized

_LTX_W4A8_MODES = {
    "0",
    "ff",
    "maxfit",
    "maxfit_w8",
    "maxfit_plus",
    "maxfit_plus_w8",
    "maxfit_ultra",
    "maxfit_ultra_w8",
    "maxfit_v3",
    "maxfit_v3_hq",
    "maxfit_v3_hq_audio",
    "hero_w8a8",
    "all",
}
_LTX_W4A8_DEFAULT = "maxfit_v3_hq"
_CK_SMEM_PATCHED = False
_EMPTY_PROBES = {}


def _get_empty_probe(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    key = (device, dtype)
    t = _EMPTY_PROBES.get(key)
    if t is None:
        t = torch.empty(0, device=device, dtype=dtype)
        _EMPTY_PROBES[key] = t
    return t


def _to_cpu_cached(t, pin=True):
    if t is None:
        return None
    c = t if t.device.type == "cpu" else t.to("cpu", non_blocking=False)
    if pin and c.numel() > 0 and not c.is_pinned():
        try:
            c = c.pin_memory()
        except Exception:
            pass
    return c


def _ltx_fused_gelu_enabled() -> bool:
    val = os.environ.get("LTX_FUSED_GELU", "").strip()
    if not val and os.path.exists("/tmp/ltx_fused_gelu.txt"):
        try:
            with open("/tmp/ltx_fused_gelu.txt", "r", encoding="utf-8") as f:
                val = f.read().strip()
        except OSError:
            val = ""
    return val != "0"


def _get_ltx_w4a8_mode() -> str:
    mode = os.environ.get("LTX_W4A8_MODE", "").strip()
    if not mode and os.path.exists("/tmp/ltx_w4a8_mode.txt"):
        try:
            with open("/tmp/ltx_w4a8_mode.txt", "r", encoding="utf-8") as f:
                mode = f.read().strip()
        except OSError:
            mode = _LTX_W4A8_DEFAULT
    return mode if mode in _LTX_W4A8_MODES else _LTX_W4A8_DEFAULT


def _ensure_ck_smem_patched(device: torch.device):
    global _CK_SMEM_PATCHED
    if _CK_SMEM_PATCHED:
        return
    import comfy_kitchen.backends.cuda as ck_cuda

    idx = device.index if device.index is not None else 0
    if idx not in ck_cuda._max_shared_memory_cache:
        props = torch.cuda.get_device_properties(idx)
        ck_cuda._max_shared_memory_cache[idx] = getattr(
            props, "shared_memory_per_block_optin", 99 * 1024
        )
    _CK_SMEM_PATCHED = True


def _quantize_w4a8_safe(ck, w_bf16: torch.Tensor):
    n, k = w_bf16.shape
    chunk_rows = max(1, (4 * 1024 * 1024) // max(k, 1))
    if n <= chunk_rows:
        qd, sr, sc, _, _ = ck.quantize_w4a8_int8_weight(
            w_bf16, codebook=False, scale_dtype=torch.float8_e4m3fn
        )
        return qd, sr, sc
    qd_parts, sr_parts, sc_parts = [], [], []
    for r0 in range(0, n, chunk_rows):
        qd_c, sr_c, sc_c, _, _ = ck.quantize_w4a8_int8_weight(
            w_bf16[r0 : r0 + chunk_rows].contiguous(),
            codebook=False,
            scale_dtype=torch.float8_e4m3fn,
        )
        qd_parts.append(qd_c)
        sr_parts.append(sr_c.view(torch.uint8))
        sc_parts.append(sc_c)
    return (
        torch.cat(qd_parts, dim=0),
        torch.cat(sr_parts, dim=0).view(torch.float8_e4m3fn),
        torch.cat(sc_parts, dim=0),
    )


def _select_ltx_ck_mode(prefix: str, out_f: int, in_f: int, mode: str, tensor_type=None):
    if not prefix or (
        "transformer_blocks." not in prefix
        and "adaln_single." not in prefix
        and "diffusion_model." not in prefix
    ):
        return None
    if min(out_f, in_f) < 512 or (in_f % 256) != 0 or (out_f % 16) != 0:
        return None
    tt = int(tensor_type) if tensor_type is not None else -1
    if mode == "ff":
        return "w4a8" if ".ff." in prefix else None
    if mode == "maxfit":
        return "w4a8" if (".ff." in prefix or ".attn1." in prefix or "adaln_single." in prefix) else None
    if mode == "maxfit_w8":
        if "adaln_single." in prefix:
            return "w8a8"
        return "w4a8" if (".ff." in prefix or ".attn1." in prefix) else None
    if mode == "maxfit_plus":
        return (
            "w4a8"
            if (".ff." in prefix or ".attn1." in prefix or ".attn2." in prefix or "adaln_single." in prefix)
            else None
        )
    if mode == "maxfit_plus_w8":
        if "adaln_single." in prefix:
            return "w8a8"
        return "w4a8" if (".ff." in prefix or ".attn1." in prefix or ".attn2." in prefix) else None
    if mode in ("maxfit_ultra", "maxfit_ultra_w8", "maxfit_v3"):
        if "adaln_single." in prefix:
            return "w8a8" if mode == "maxfit_ultra_w8" else "w4a8"
        if ".ff." in prefix or ".attn1." in prefix or ".attn2." in prefix:
            return "w4a8"
        if ".audio_ff." in prefix and tt >= 11:
            return "w4a8"
        if (
            ".audio_attn1." in prefix
            or ".audio_attn2." in prefix
            or ".audio_to_video_attn." in prefix
            or ".video_to_audio_attn." in prefix
        ) and tt >= 12:
            return "w4a8"
        return None
    if mode == "maxfit_v3_hq":
        if "adaln_single." in prefix:
            return "w8a8"
        if ".attn2.to_k." in prefix or ".attn2.to_v." in prefix:
            return None
        if ".ff." in prefix or ".attn1." in prefix or ".attn2." in prefix:
            return "w4a8"
        if ".audio_ff." in prefix and tt >= 11:
            return "w4a8"
        if (
            ".audio_to_video_attn.to_q." in prefix
            or ".audio_to_video_attn.to_out." in prefix
            or ".video_to_audio_attn.to_k." in prefix
            or ".video_to_audio_attn.to_v." in prefix
        ) and tt >= 12:
            return "w4a8"
        return None
    if mode == "hero_w8a8":
        if (
            ".ff." in prefix
            or ".attn1." in prefix
            or ".attn2." in prefix
            or ".audio_ff." in prefix
            or ".audio_attn1." in prefix
            or ".audio_attn2." in prefix
            or ".audio_to_video_attn." in prefix
            or ".video_to_audio_attn." in prefix
            or "adaln_single." in prefix
        ):
            return "w8a8"
        return None
    if mode == "all":
        return "w4a8"
    return None

try:
    import comfy.weight_adapter as wadapter
except (ImportError, ModuleNotFoundError):
    wadapter = None

def chained_hasattr(obj, chained_attr):
    probe = obj
    for attr in chained_attr.split('.'):
        if hasattr(probe, attr):
            probe = getattr(probe, attr)
        else:
            return False
    return True

# A bakcward and forward compatible way to get `torch.compiler.disable`.
def get_torch_compiler_disable_decorator():
    def dummy_decorator(*args, **kwargs):
        def noop(x):
            return x
        return noop

    from packaging import version

    if not chained_hasattr(torch, "compiler.disable"):
        logging.info("ComfyUI-GGUF: Torch too old for torch.compile - bypassing")
        return dummy_decorator # torch too old
    elif version.parse(torch.__version__) >= version.parse("2.8"):
        logging.info("ComfyUI-GGUF: Allowing full torch compile")
        return dummy_decorator # torch compile works
    if chained_hasattr(torch, "_dynamo.config.nontraceable_tensor_subclasses"):
        logging.info("ComfyUI-GGUF: Allowing full torch compile (nightly)")
        return dummy_decorator # torch compile works, nightly before 2.8 release
    else:
        logging.info("ComfyUI-GGUF: Partial torch compile only, consider updating pytorch")
        return torch.compiler.disable

torch_compiler_disable = get_torch_compiler_disable_decorator()

class GGMLTensor(torch.Tensor):
    """
    Main tensor-like class for storing quantized weights
    """
    def __init__(self, *args, tensor_type, tensor_shape, patches=None, **kwargs):
        super().__init__()
        self.tensor_type = tensor_type
        self.tensor_shape = tensor_shape
        self.patches = [] if patches is None else patches

    def __new__(cls, *args, tensor_type, tensor_shape, patches=None, **kwargs):
        return super().__new__(cls, *args, **kwargs)

    def to(self, *args, **kwargs):
        new = super().to(*args, **kwargs)
        new.tensor_type = getattr(self, "tensor_type", None)
        new.tensor_shape = getattr(self, "tensor_shape", new.data.shape)
        new.patches = getattr(self, "patches", []).copy()
        return new

    def pin_memory(self, *args, **kwargs):
        if self.is_pinned():
            return self
        new_tensor = super().pin_memory(*args, **kwargs)
        return GGMLTensor(
            new_tensor,
            tensor_type=getattr(self, "tensor_type", None),
            tensor_shape=getattr(self, "tensor_shape", new_tensor.shape),
            patches=getattr(self, "patches", []).copy(),
        )

    def clone(self, *args, **kwargs):
        # Returning self only makes sense for packed quantized weights: copying
        # those would duplicate gigabytes and every caller treats the result as
        # read-only. Everything else must be a real copy. This subclass also
        # leaks onto activations whenever a model uses a bare nn.Parameter for a
        # GGUF weight (comfy's llama RMSNorm does), and callers that snapshot an
        # activation with .clone() before writing the buffer in place — comfy's
        # per-layer `all_intermediate` capture, which the LTX-AV/Scenema text
        # encoder depends on — silently get 49 aliases of the final layer.
        if is_quantized(self):
            return self
        return super().clone(*args, **kwargs).as_subclass(torch.Tensor)

    def detach(self, *args, **kwargs):
        return self

    def copy_(self, *args, **kwargs):
        # fixes .weight.copy_ in comfy/clip_model/CLIPTextModel
        try:
            return super().copy_(*args, **kwargs)
        except Exception as e:
            logging.warning(f"ignoring 'copy_' on tensor: {e}")

    def new_empty(self, size, *args, **kwargs):
        # Intel Arc fix, ref#50
        new_tensor = super().new_empty(size, *args, **kwargs)
        return GGMLTensor(
                new_tensor,
                tensor_type = getattr(self, "tensor_type", None),
                tensor_shape = size,
                patches = getattr(self, "patches", []).copy()
        )

    @property
    def shape(self):
        if not hasattr(self, "tensor_shape"):
            self.tensor_shape = self.size()
        return self.tensor_shape

    @property
    def dtype(self):
        # PR #456: quantized weights are packed uint8; models that do
        # `x.to(weight.dtype)` (Ideogram-4 / MPS path) would corrupt activations.
        # Report a float compute dtype for quantized tensors.
        tt = getattr(self, "tensor_type", None)
        if tt not in (None, gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            return getattr(self, "compute_dtype", None) or torch.bfloat16
        return torch.Tensor.dtype.__get__(self)

    def dequantize(self, dtype=None):
        # PR #468: let Comfy core's generic cast path dequantize GGMLTensor
        # the same way GGMLLayer.get_weight already does.
        dt = dtype if dtype is not None else torch.float32
        w = dequantize_tensor(self, dt, None)
        return torch.Tensor(w)

class GGMLLayer(torch.nn.Module):
    """
    This (should) be responsible for de-quantizing on the fly
    """
    comfy_cast_weights = True
    dequant_dtype = None
    patch_dtype = None
    largest_layer = False
    torch_compatible_tensor_types = {None, gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16}

    def is_ggml_quantized(self, *, weight=None, bias=None):
        if weight is None:
            weight = self.weight
        if bias is None:
            bias = self.bias
        # Packed K-quants *and* any leftover GGMLTensor (F16 convs when the
        # loader still wrapped them). Native conv/linear will not cast that
        # subclass to the activation dtype.
        return (
            is_quantized(weight) or is_quantized(bias)
            or isinstance(weight, GGMLTensor) or isinstance(bias, GGMLTensor)
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        weight, bias = state_dict.get(f"{prefix}weight"), state_dict.get(f"{prefix}bias")
        # NOTE: using modified load for linear due to not initializing on creation, see GGMLOps todo
        if self.is_ggml_quantized(weight=weight, bias=bias) or isinstance(self, torch.nn.Linear):
            return self.ggml_load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if isinstance(self, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)) and isinstance(weight, GGMLTensor):
            return self.ggml_load_from_state_dict(state_dict, prefix, *args, **kwargs)
        # Not strictly required, but fixes embedding shape mismatch. Threshold set in loader.py
        if isinstance(self, torch.nn.Embedding) and self.weight.shape[0] >= (64 * 1024):
            return self.ggml_load_from_state_dict(state_dict, prefix, *args, **kwargs)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def ggml_load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        self._ggml_prefix = prefix
        cache = self.__dict__.setdefault("_v3_cache", {})
        prefix_len = len(prefix)
        for k,v in state_dict.items():
            if k[prefix_len:] == "weight":
                self.weight = torch.nn.Parameter(v, requires_grad=False)
                if getattr(v, "device", None) is not None and v.device.type == "cpu":
                    cache["weight_cpu"] = v
            elif k[prefix_len:] == "bias" and v is not None:
                self.bias = torch.nn.Parameter(v, requires_grad=False)
                if getattr(v, "device", None) is not None and v.device.type == "cpu":
                    cache["bias_cpu"] = v
            else:
                unexpected_keys.append(k)

        # For Linear layer with missing weight
        if self.weight is None and isinstance(self, torch.nn.Linear):
            # nn.Linear weights are (out_features, in_features); the transposed
            # placeholder blows up in the matmul for any non-square layer.
            v = torch.zeros(self.out_features, self.in_features)
            self.weight = torch.nn.Parameter(v, requires_grad=False)
            missing_keys.append(prefix+"weight")

        # for vram estimation (TODO: less fragile logic?)
        if getattr(self.weight, "is_largest_weight", False):
            self.largest_layer = True

    def _apply(self, fn, recurse=True):
        if (
            len(self._modules) > 0
            or getattr(self.weight, "patches", None)
            or getattr(self.bias, "patches", None)
        ):
            return super()._apply(fn, recurse=recurse)

        qd = self._buffers.get("_w4a8_qd", None)
        qw = self._buffers.get("_w8a8_q", None)
        w = self._parameters.get("weight", None)
        b = self._parameters.get("bias", None)
        if qd is not None:
            cur_dev = qd.device
        elif qw is not None:
            cur_dev = qw.device
        elif w is not None:
            cur_dev = w.device
        elif b is not None:
            cur_dev = b.device
        else:
            return super()._apply(fn, recurse=recurse)

        try:
            probe = fn(_get_empty_probe(cur_dev))
        except Exception:
            return super()._apply(fn, recurse=recurse)

        target_dev = probe.device
        if target_dev == cur_dev:
            if (b is None or b.device == target_dev) and (w is None or w.device == target_dev):
                return self

        cache = self.__dict__.setdefault("_v3_cache", {})

        if target_dev.type == "cpu" and cur_dev.type == "cuda":
            if qd is not None:
                w4_cpu = cache.get("w4a8_cpu")
                if w4_cpu is None:
                    w4_cpu = (
                        _to_cpu_cached(qd, pin=True),
                        _to_cpu_cached(self._buffers["_w4a8_sr"], pin=False),
                        _to_cpu_cached(self._buffers["_w4a8_sc"], pin=False),
                    )
                    cache["w4a8_cpu"] = w4_cpu
                self._buffers["_w4a8_qd"], self._buffers["_w4a8_sr"], self._buffers["_w4a8_sc"] = w4_cpu
            elif qw is not None:
                w8_cpu = cache.get("w8a8_cpu")
                if w8_cpu is None:
                    w8_cpu = (
                        _to_cpu_cached(qw, pin=True),
                        _to_cpu_cached(self._buffers["_w8a8_s"], pin=False),
                    )
                    cache["w8a8_cpu"] = w8_cpu
                self._buffers["_w8a8_q"], self._buffers["_w8a8_s"] = w8_cpu

            if w is not None:
                w_p_cpu = cache.get("weight_param_cpu")
                if w_p_cpu is None:
                    if w.numel() == 0:
                        w_p_cpu = torch.nn.Parameter(
                            _get_empty_probe(target_dev, w.dtype), requires_grad=False
                        )
                    else:
                        w_c = cache.get("weight_cpu")
                        if w_c is None:
                            w_c = _to_cpu_cached(w, pin=False)
                            cache["weight_cpu"] = w_c
                        w_p_cpu = torch.nn.Parameter(w_c, requires_grad=False)
                    cache["weight_param_cpu"] = w_p_cpu
                self._parameters["weight"] = w_p_cpu

            if b is not None:
                b_p_cpu = cache.get("bias_param_cpu")
                if b_p_cpu is None:
                    b_c = cache.get("bias_cpu")
                    if b_c is None:
                        b_c = _to_cpu_cached(b, pin=False)
                        cache["bias_cpu"] = b_c
                    b_p_cpu = torch.nn.Parameter(b_c, requires_grad=False)
                    cache["bias_param_cpu"] = b_p_cpu
                self._parameters["bias"] = b_p_cpu
            return self

        if target_dev.type == "cuda" and cur_dev.type == "cpu":
            if qd is not None:
                qd_c, sr_c, sc_c = cache.get("w4a8_cpu") or (
                    qd,
                    self._buffers["_w4a8_sr"],
                    self._buffers["_w4a8_sc"],
                )
                self._buffers["_w4a8_qd"] = qd_c.to(target_dev, non_blocking=True)
                self._buffers["_w4a8_sr"] = sr_c.to(target_dev, non_blocking=True)
                self._buffers["_w4a8_sc"] = sc_c.to(target_dev, non_blocking=True)
            elif qw is not None:
                q_c, s_c = cache.get("w8a8_cpu") or (qw, self._buffers["_w8a8_s"])
                self._buffers["_w8a8_q"] = q_c.to(target_dev, non_blocking=True)
                self._buffers["_w8a8_s"] = s_c.to(target_dev, non_blocking=True)

            if w is not None:
                if w.numel() == 0:
                    w_p_cuda = cache.get("weight_param_cuda")
                    if w_p_cuda is None or w_p_cuda.device != target_dev:
                        w_p_cuda = torch.nn.Parameter(
                            _get_empty_probe(target_dev, w.dtype), requires_grad=False
                        )
                        cache["weight_param_cuda"] = w_p_cuda
                    self._parameters["weight"] = w_p_cuda
                else:
                    w_c = cache.get("weight_cpu")
                    if w_c is None:
                        w_c = _to_cpu_cached(w, pin=False)
                        cache["weight_cpu"] = w_c
                    self._parameters["weight"] = torch.nn.Parameter(
                        w_c.to(target_dev, non_blocking=True), requires_grad=False
                    )

            if b is not None:
                b_c = cache.get("bias_cpu")
                if b_c is None:
                    b_c = _to_cpu_cached(b, pin=False)
                    cache["bias_cpu"] = b_c
                self._parameters["bias"] = torch.nn.Parameter(
                    b_c.to(target_dev, non_blocking=True), requires_grad=False
                )
            return self

        return super()._apply(fn, recurse=recurse)

    def _save_to_state_dict(self, *args, **kwargs):
        if (
            self.is_ggml_quantized()
            or getattr(self, "_w4a8_qd", None) is not None
            or getattr(self, "_w8a8_q", None) is not None
        ):
            return self.ggml_save_to_state_dict(*args, **kwargs)
        return super()._save_to_state_dict(*args, **kwargs)

    def ggml_save_to_state_dict(self, destination, prefix, keep_vars):
        # This is a fake state dict for vram estimation
        if getattr(self, "_w4a8_qd", None) is not None:
            destination[prefix + "weight"] = torch.zeros_like(
                self._w4a8_qd, device=torch.device("meta")
            )
            if self.bias is not None:
                destination[prefix + "bias"] = torch.zeros_like(
                    self.bias, device=torch.device("meta")
                )
            return
        if getattr(self, "_w8a8_q", None) is not None:
            destination[prefix + "weight"] = torch.zeros_like(
                self._w8a8_q, device=torch.device("meta")
            )
            if self.bias is not None:
                destination[prefix + "bias"] = torch.zeros_like(
                    self.bias, device=torch.device("meta")
                )
            return
        weight = torch.zeros_like(self.weight, device=torch.device("meta"))
        destination[prefix + "weight"] = weight
        if self.bias is not None:
            bias = torch.zeros_like(self.bias, device=torch.device("meta"))
            destination[prefix + "bias"] = bias

        # Take into account space required for dequantizing the largest tensor
        if self.largest_layer:
            shape = getattr(self.weight, "tensor_shape", self.weight.shape)
            dtype = self.dequant_dtype if self.dequant_dtype and self.dequant_dtype != "target" else torch.float16
            temp = torch.empty(*shape, device=torch.device("meta"), dtype=dtype)
            destination[prefix + "temp.weight"] = temp

        return

    def get_weight(self, tensor, dtype):
        if tensor is None:
            return

        # consolidate and load patches to GPU in async
        patch_list = []
        device = tensor.device
        for patches, key in getattr(tensor, "patches", []):
            patch_list += move_patch_to_device(patches, device)

        # dequantize tensor while patches load
        weight = dequantize_tensor(tensor, dtype, self.dequant_dtype)

        # prevent propagating custom tensor class
        if isinstance(weight, GGMLTensor):
            weight = torch.Tensor(weight)

        # apply patches
        if len(patch_list) > 0:
            if self.patch_dtype is None:
                weight = comfy.lora.calculate_weight(patch_list, weight, key)
            else:
                # for testing, may degrade image quality
                patch_dtype = dtype if self.patch_dtype == "target" else self.patch_dtype
                weight = comfy.lora.calculate_weight(patch_list, weight, key, patch_dtype)
        return weight

    @torch_compiler_disable()
    def cast_bias_weight(s, input=None, dtype=None, device=None, bias_dtype=None):
        if input is not None:
            if dtype is None:
                dtype = getattr(input, "dtype", torch.float32)
            if bias_dtype is None:
                bias_dtype = dtype
            if device is None:
                device = input.device

        bias = None
        non_blocking = comfy.model_management.device_supports_non_blocking(device)
        if getattr(s, "bias", None) is not None:
            bias = s.get_weight(s.bias.to(device), dtype)
            bias = comfy.ops.cast_to(bias, bias_dtype, device, non_blocking=non_blocking, copy=False)

        weight = s.get_weight(s.weight.to(device), dtype)
        weight = comfy.ops.cast_to(weight, dtype, device, non_blocking=non_blocking, copy=False)
        return weight, bias

    def forward_comfy_cast_weights(self, input, *args, **kwargs):
        if self.is_ggml_quantized():
            out = self.forward_ggml_cast_weights(input, *args, **kwargs)
        else:
            out = super().forward_comfy_cast_weights(input, *args, **kwargs)

        # non-ggml forward might still propagate custom tensor class
        if isinstance(out, GGMLTensor):
            out = torch.Tensor(out)
        return out

    def forward_ggml_cast_weights(self, input):
        raise NotImplementedError

class GGMLOps(comfy.ops.manual_cast):
    """
    Dequantize weights on the fly before doing the compute
    """
    class Linear(GGMLLayer, comfy.ops.manual_cast.Linear):
        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
            torch.nn.Module.__init__(self)
            # TODO: better workaround for reserved memory spike on windows
            # Issue is with `torch.empty` still reserving the full memory for the layer
            # Windows doesn't over-commit memory so without this 24GB+ of pagefile is used
            self.in_features = in_features
            self.out_features = out_features
            self.weight = None
            self.bias = None
            self.register_buffer("_w4a8_qd", None, persistent=False)
            self.register_buffer("_w4a8_sr", None, persistent=False)
            self.register_buffer("_w4a8_sc", None, persistent=False)
            self.register_buffer("_w8a8_q", None, persistent=False)
            self.register_buffer("_w8a8_s", None, persistent=False)
            self._ck_tried = False
            self._ggml_prefix = ""

        def _ck_resolve_bias(self, input):
            if getattr(self, "bias", None) is None:
                return None
            if is_quantized(self.bias) or isinstance(self.bias, GGMLTensor):
                b = self.get_weight(self.bias.to(input.device), input.dtype)
                return b.to(device=input.device, dtype=input.dtype)
            return self.bias.to(device=input.device, dtype=input.dtype)

        def _ck_run_w4a8(self, input, input_act=None):
            import comfy_kitchen as ck

            _ensure_ck_smem_patched(input.device)
            qd = self._w4a8_qd
            sr = self._w4a8_sr
            sc = self._w4a8_sc
            if qd.device != input.device:
                qd = qd.to(input.device)
                sr = sr.to(input.device)
                sc = sc.to(input.device)
            bias = self._ck_resolve_bias(input)
            if input.ndim > 3:
                orig_shape = input.shape
                x = input.reshape(-1, orig_shape[-1])
                y = ck.w4a8_int8_linear(
                    x, qd, sr, sc, codebook=None, correction=None, bias=bias, out_dtype=input.dtype, input_act=input_act
                )
                return y.reshape(*orig_shape[:-1], y.shape[-1])
            return ck.w4a8_int8_linear(
                input, qd, sr, sc, codebook=None, correction=None, bias=bias, out_dtype=input.dtype, input_act=input_act
            )

        def _ck_run_w8a8(self, input):
            import comfy_kitchen as ck

            qw = self._w8a8_q
            sw = self._w8a8_s
            if qw.device != input.device:
                qw = qw.to(input.device)
                sw = sw.to(input.device)
            bias = self._ck_resolve_bias(input)
            if input.ndim > 3:
                orig_shape = input.shape
                x = input.reshape(-1, orig_shape[-1])
                y = ck.int8_linear(x, qw, sw, bias=bias, out_dtype=input.dtype)
                return y.reshape(*orig_shape[:-1], y.shape[-1])
            return ck.int8_linear(input, qw, sw, bias=bias, out_dtype=input.dtype)

        def _maybe_prepare_ck(self, input):
            if getattr(self, "_ck_tried", False) or self.weight is None or not input.is_cuda:
                return
            self._ck_tried = True
            mode = _get_ltx_w4a8_mode()
            if mode == "0" or getattr(self.weight, "patches", None):
                return
            kind = _select_ltx_ck_mode(
                getattr(self, "_ggml_prefix", ""),
                self.out_features,
                self.in_features,
                mode,
                getattr(self.weight, "tensor_type", None),
            )
            if kind is None:
                return
            try:
                import comfy_kitchen as ck

                _ensure_ck_smem_patched(input.device)
                w_bf16, _ = self.cast_bias_weight(input, dtype=torch.bfloat16)
                cache = self.__dict__.setdefault("_v3_cache", {})
                if kind == "w4a8":
                    qd, sr, sc = _quantize_w4a8_safe(ck, w_bf16)
                    self.register_buffer("_w4a8_qd", qd, persistent=True)
                    self.register_buffer("_w4a8_sr", sr, persistent=True)
                    self.register_buffer("_w4a8_sc", sc, persistent=True)
                    del w_bf16
                    cache.pop("w4a8_cpu", None)
                    cache.pop("weight_cpu", None)
                    cache.pop("weight_param_cpu", None)
                    w_p_cuda = torch.nn.Parameter(
                        _get_empty_probe(input.device, torch.bfloat16),
                        requires_grad=False,
                    )
                    cache["weight_param_cuda"] = w_p_cuda
                    self.weight = w_p_cuda
                elif kind == "w8a8":
                    qw, sw = ck.quantize_int8_rowwise(w_bf16)
                    self.register_buffer("_w8a8_q", qw, persistent=True)
                    self.register_buffer("_w8a8_s", sw, persistent=True)
                    del w_bf16
                    cache.pop("w8a8_cpu", None)
                    cache.pop("weight_cpu", None)
                    cache.pop("weight_param_cpu", None)
                    w_p_cuda = torch.nn.Parameter(
                        _get_empty_probe(input.device, torch.bfloat16),
                        requires_grad=False,
                    )
                    cache["weight_param_cuda"] = w_p_cuda
                    self.weight = w_p_cuda
            except Exception as exc:
                logging.warning(
                    "[LTX-W4A8] Fallback to GGML for %s (%s): %s",
                    getattr(self, "_ggml_prefix", ""),
                    kind,
                    exc,
                )

        def forward_input_act(self, input, input_act, act_weight=None, act_eps=0.0):
            if input_act != "gelu_tanh" or act_weight is not None or not input.is_cuda or not _ltx_fused_gelu_enabled():
                return NotImplemented
            self._maybe_prepare_ck(input)
            if getattr(self, "_w4a8_qd", None) is not None:
                return self._ck_run_w4a8(input, input_act=input_act)
            return NotImplemented

        def forward_comfy_cast_weights(self, input, *args, **kwargs):
            if getattr(self, "_w4a8_qd", None) is not None:
                return self._ck_run_w4a8(input)
            if getattr(self, "_w8a8_q", None) is not None:
                return self._ck_run_w8a8(input)

            self._maybe_prepare_ck(input)
            if getattr(self, "_w4a8_qd", None) is not None:
                return self._ck_run_w4a8(input)
            if getattr(self, "_w8a8_q", None) is not None:
                return self._ck_run_w8a8(input)

            return super().forward_comfy_cast_weights(input, *args, **kwargs)

        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.linear(input, weight, bias)

    class Conv2d(GGMLLayer, comfy.ops.manual_cast.Conv2d):
        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return self._conv_forward(input, weight, bias)

    class Embedding(GGMLLayer, comfy.ops.manual_cast.Embedding):
        def forward_ggml_cast_weights(self, input, out_dtype=None):
            # Token ids have no compute dtype. GGMLTensor.dtype for Q4_K reports
            # bfloat16, so the old "already a float, wipe out_dtype" branch
            # dequantized to float32 (getattr(self, "dtype")). SenseNova's
            # language_model.embed_tokens prefix was then fp32 while the image
            # stream is bf16 — attention mixed them and samples melted.
            if out_dtype is None:
                if is_quantized(self.weight):
                    out_dtype = self.weight.dtype
                elif self.weight.dtype in (torch.float16, torch.bfloat16):
                    out_dtype = self.weight.dtype
                else:
                    out_dtype = torch.float32
            weight, _bias = self.cast_bias_weight(device=input.device, dtype=out_dtype)
            return torch.nn.functional.embedding(
                input, weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse
            ).to(dtype=out_dtype)

    class LayerNorm(GGMLLayer, comfy.ops.manual_cast.LayerNorm):
        def forward_ggml_cast_weights(self, input):
            if self.weight is None:
                return super().forward_comfy_cast_weights(input)
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.layer_norm(input, self.normalized_shape, weight, bias, self.eps)

    class GroupNorm(GGMLLayer, comfy.ops.manual_cast.GroupNorm):
        def forward_ggml_cast_weights(self, input):
            weight, bias = self.cast_bias_weight(input)
            return torch.nn.functional.group_norm(input, self.num_groups, weight, bias, self.eps)

def move_patch_to_device(item, device, *, dtype=None):
    # PR #461: handle WeightAdapters + optional dtype cast when moving patches
    if device is None:
        return item
    if isinstance(item, torch.Tensor):
        cast = getattr(comfy.model_management, "cast_to_device", None)
        if cast is not None:
            return cast(item, device, dtype, copy=True)
        return item.to(device, non_blocking=True)
    if isinstance(item, (tuple, list)):
        return item.__class__(
            move_patch_to_device(seqitem, device, dtype=dtype) for seqitem in item
        )
    if (
        wadapter is not None
        and isinstance(item, wadapter.WeightAdapterBase)
        and hasattr(item, "loaded_keys")
        and isinstance(getattr(item, "weights", None), (tuple, list))
    ):
        cast = getattr(comfy.model_management, "cast_to_device", None)
        def _move_w(wi):
            if not isinstance(wi, torch.Tensor):
                return wi
            if cast is not None:
                return cast(wi, device, dtype, copy=True)
            return wi.to(device, non_blocking=True)
        return item.__class__(
            item.loaded_keys,
            item.weights.__class__(_move_w(wi) for wi in item.weights),
        )
    return item

# Auto-injection Triton Dequantizer
try:
    from .triton_dequant import install as install_triton_dequant
    install_triton_dequant()
except Exception as _e:
    import logging
    logging.warning('Falha ao instalar triton_dequant: %s', _e)

# Auto-injection Inter-step RoPE Cache (comfy.quant_ops.ck C++/CUDA RoPE is already active)
try:
    from .rope_cache import install as install_rope_cache
    install_rope_cache()
except Exception as _e:
    import logging
    logging.warning('Falha ao instalar rope_cache: %s', _e)

# Auto-injection DiT Clone Bounce Guard
try:
    from .prevent_dit_bounce import install_clone_reuse_guard
    install_clone_reuse_guard()
except Exception as _e:
    import logging
    logging.warning('Falha ao instalar clone_reuse_guard: %s', _e)


def w4a8_linear_shared_input(x, layers):
    """Quantize activation `x` once into INT8+ConvRot and execute multiple W4A8 Linear layers."""
    import os
    if os.environ.get("LTX_SHARED_X_W4A8", "1") == "0":
        return None
    if not layers or len(layers) < 2 or not isinstance(x, torch.Tensor) or not x.is_cuda:
        return None
    if x.ndim < 2 or x.shape[-1] < 256 or (x.shape[-1] % 256) != 0:
        return None

    for layer in layers:
        if not hasattr(layer, "_maybe_prepare_ck") or not hasattr(layer, "_ck_resolve_bias"):
            return None
        if getattr(layer, "_forward_hooks", None) or getattr(layer, "_forward_pre_hooks", None):
            return None
        if getattr(layer, "weight_function", None) or getattr(layer, "bias_function", None):
            return None
        layer._maybe_prepare_ck(x)
        if (
            getattr(layer, "_w4a8_qd", None) is None
            or getattr(layer, "_w4a8_sr", None) is None
            or getattr(layer, "_w4a8_sc", None) is None
            or getattr(getattr(layer, "weight", None), "patches", None)
        ):
            return None

    import comfy_kitchen.backends.cuda as ckc

    out_dtype = x.dtype
    output_dtype_code = ckc.DTYPE_TO_CODE.get(out_dtype)
    if output_dtype_code is None or not getattr(ckc, "_W4A8_CHUNKED", False):
        return None

    orig_shape = x.shape
    k = orig_shape[-1]
    x_2d = x.reshape(-1, k)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    if not ckc._w4a8_fast_act_ok(x_2d, m, k, 256):
        return None

    layer_specs = []
    dev_idx = x_2d.get_device()
    max_ws_rows = 0
    for layer in layers:
        qd = layer._w4a8_qd
        sr = layer._w4a8_sr
        sc = layer._w4a8_sc
        if sr.dtype != torch.float8_e4m3fn or qd.ndim != 2 or qd.shape[1] * 2 != k:
            return None
        n = sc.numel()
        if qd.shape[0] != n:
            return None
        chunk_cols = ckc._w4a8_weight_chunk_cols(m, n, dev_idx)
        ws_rows = min(chunk_cols, n)
        if ws_rows > max_ws_rows:
            max_ws_rows = ws_rows
        layer_specs.append((layer, qd, sr, sc, n, chunk_cols, ws_rows))

    _ensure_ck_smem_patched(x_2d.device)
    xq, xs = ckc.quantize_int8_rowwise_convrot64(x_2d, 256)
    xs_1d = xs.reshape(m)
    workspace_pool = torch.empty(max_ws_rows, k, dtype=torch.int8, device=x_2d.device)
    stream_ptr = torch.cuda.current_stream(x_2d.device).cuda_stream
    wrap = ckc._wrap_for_dlpack

    outputs = []
    for layer, qd, sr, sc, n, chunk_cols, ws_rows in layer_specs:
        if qd.device != x_2d.device:
            qd = qd.to(x_2d.device)
            sr = sr.to(x_2d.device)
            sc = sc.to(x_2d.device)
        bias = layer._ck_resolve_bias(x_2d)
        bias_arg = ckc._gemm_vector_arg(bias, x_2d.device, out_dtype) if bias is not None else None
        out = torch.empty(m, n, dtype=out_dtype, device=x_2d.device)
        used = ckc._C.w4a8_codebook_gemm_chunked(
            wrap(xq),
            wrap(qd),
            wrap(sr.view(torch.uint8)),
            None,
            wrap(sc),
            wrap(xs_1d),
            wrap(bias_arg) if bias_arg is not None else None,
            wrap(workspace_pool[:ws_rows]),
            wrap(out),
            16,
            chunk_cols,
            output_dtype_code,
            stream_ptr,
            False,
        )
        if used:
            outputs.append(out.reshape(*orig_shape[:-1], n))
        else:
            outputs.append(layer(x))
    del xq, xs, xs_1d, workspace_pool
    return outputs


torch._ltx_w4a8_shared_linear = w4a8_linear_shared_input

