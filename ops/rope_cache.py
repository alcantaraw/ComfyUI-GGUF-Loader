# /opt/apps/ComfyUI/ops/rope_cache.py
import os
import logging
import torch

logger = logging.getLogger("ltx_rope_cache")


class ScopedRoPECache:
    """
    Guarda as 4 tabelas RoPE do estagio ativo (video_pe, audio_pe, av_cross_video, av_cross_audio)
    indexadas por metadados O(1) na CPU (zero cudaStreamSynchronize) e liberta 100% da VRAM
    no bloco finally do LTXV25KSampler.
    Singleton global em torch._ltx_rope_cache para evitar duplicacao por custom_nodes symlink!
    """
    def __init__(self, max_entries: int = 8):
        self._store: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        self.max_entries = max_entries
        self.hits: int = 0
        self.misses: int = 0

    def get(self, key: tuple):
        val = self._store.get(key)
        if val is not None:
            self.hits += 1
            return val
        return None

    def put(self, key: tuple, freqs_cis: tuple[torch.Tensor, torch.Tensor]):
        if len(self._store) >= self.max_entries and key not in self._store:
            self._store.clear()
        self._store[key] = freqs_cis
        self.misses += 1

    def clear(self):
        self._store.clear()
        self.hits = 0
        self.misses = 0


if not hasattr(torch, "_ltx_rope_cache_singleton"):
    torch._ltx_rope_cache_singleton = ScopedRoPECache(max_entries=8)

ROPE_CACHE = torch._ltx_rope_cache_singleton


def install() -> bool:
    if os.environ.get("LTX_ROPE_CACHE", "1") == "0":
        logger.info("ltx_rope_cache desativado via LTX_ROPE_CACHE=0")
        return False

    import comfy.ldm.lightricks.model as ltx_model

    cls_obj = getattr(ltx_model, "LTXBaseModel", None)
    if cls_obj is None or not hasattr(cls_obj, "_precompute_freqs_cis"):
        logger.warning("LTXBaseModel._precompute_freqs_cis nao localizado em comfy.ldm.lightricks.model")
        return False

    orig_m = getattr(cls_obj, "_precompute_freqs_cis")
    if getattr(orig_m, "_is_rope_cached", False):
        return True

    def _cached_precompute_freqs_cis(
        self,
        indices_grid,
        dim,
        out_dtype,
        theta=10000.0,
        max_pos=[20, 2048, 2048],
        use_middle_indices_grid=False,
        num_attention_heads=32,
        *args,
        **kwargs,
    ):
        if not indices_grid.is_cuda or torch.is_grad_enabled():
            return orig_m(
                self,
                indices_grid,
                dim,
                out_dtype,
                theta=theta,
                max_pos=max_pos,
                use_middle_indices_grid=use_middle_indices_grid,
                num_attention_heads=num_attention_heads,
                *args,
                **kwargs,
            )
        sig = (
            id(self),
            tuple(indices_grid.shape),
            indices_grid.device,
            indices_grid.dtype,
            int(dim),
            out_dtype,
            float(theta),
            tuple(max_pos) if isinstance(max_pos, (list, tuple)) else max_pos,
            bool(use_middle_indices_grid),
            int(num_attention_heads),
        )
        cache = torch._ltx_rope_cache_singleton
        hit = cache.get(sig)
        if hit is not None:
            return hit
        res = orig_m(
            self,
            indices_grid,
            dim,
            out_dtype,
            theta=theta,
            max_pos=max_pos,
            use_middle_indices_grid=use_middle_indices_grid,
            num_attention_heads=num_attention_heads,
            *args,
            **kwargs,
        )
        cache.put(sig, res)
        return res

    _cached_precompute_freqs_cis._is_rope_cached = True
    setattr(cls_obj, "_precompute_freqs_cis", _cached_precompute_freqs_cis)
    logger.info("Cache inter-passos de freqs_cis ativo em LTXBaseModel._precompute_freqs_cis()!")
    return True
