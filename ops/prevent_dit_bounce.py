# /opt/apps/ComfyUI/ops/prevent_dit_bounce.py
import logging
import comfy.model_management as mm

logger = logging.getLogger("dit_bounce_guard")


def prepare_sampler_vram_no_bounce(model_patcher, device):
    """
    Substitui o antigo free_memory(11.0 * 1024**3, dev, keep_loaded=[model]).
    Mantem o DiT 100% intacto se um clone equivalente ja estiver na VRAM
    e descarrega APENAS modelos estranhos (VideoVAE / AudioVAE / TextEncoder).
    """
    keep_lms = []
    for i in range(len(mm.current_loaded_models) - 1, -1, -1):
        lm = mm.current_loaded_models[i]
        if lm.device != device or lm.model is None:
            continue
        if lm.model is model_patcher or (hasattr(model_patcher, "is_clone") and model_patcher.is_clone(lm.model)):
            keep_lms.append(lm)
        else:
            # Descarrega imediatamente VideoVAE/AudioVAE residuais sem tocar no DiT
            if lm.model_unload():
                mm.current_loaded_models.pop(i)

    if not keep_lms:
        mm.free_memory(int(11.0 * (1024 ** 3)), device)
    else:
        mm.soft_empty_cache()


def install_clone_reuse_guard() -> bool:
    orig_load = mm.load_models_gpu
    if getattr(orig_load, "_bounce_guarded", False):
        return True

    def _guarded_load_models_gpu(models, *args, **kwargs):
        import gc
        import torch
        if any("LTXAVTEModel" in type(getattr(x, "model", None)).__name__ for x in models):
            _evicted_for_te = 0
            for _i in range(len(mm.current_loaded_models) - 1, -1, -1):
                _lm = mm.current_loaded_models[_i]
                if _lm.model not in models:
                    try:
                        _lm.model_unload()
                    except Exception:
                        pass
                    mm.current_loaded_models.pop(_i)
                    _evicted_for_te += 1
            if _evicted_for_te:
                gc.collect()
                mm.soft_empty_cache()
                torch.cuda.empty_cache()
                logger.info("Unloaded %d model(s) before loading LTXAVTEModel", _evicted_for_te)
        def _safe_same_weights(a, b):
            if set(getattr(a, "callbacks", {}).keys()) != set(getattr(b, "callbacks", {}).keys()):
                return False
            try:
                return bool(a.clone_has_same_weights(b))
            except KeyError:
                return False

        for x in models:
            for lm in mm.current_loaded_models:
                if (
                    lm.model is not None
                    and lm.model is not x
                    and hasattr(x, "is_clone")
                    and x.is_clone(lm.model)
                    and _safe_same_weights(x, lm.model)
                    and lm.model_offloaded_memory() == 0
                ):
                    # Reaponta o LoadedModel 100% residente para o novo clone do CFGGuider!
                    lm._set_model(x)
                    break
        return orig_load(models, *args, **kwargs)

    _guarded_load_models_gpu._bounce_guarded = True
    mm.load_models_gpu = _guarded_load_models_gpu
    logger.info("Guard contra bounce de clones CFGGuider instalado em load_models_gpu!")
    return True
