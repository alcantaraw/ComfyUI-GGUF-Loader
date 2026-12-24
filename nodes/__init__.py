import logging as _logging
logger = _logging.getLogger(__name__)

from .gguf import (GGUFModelPatcher, UnetLoaderGGUF, UnetLoaderGGUFAdvanced,
                    CLIPLoaderGGUF, DualCLIPLoaderGGUF, TripleCLIPLoaderGGUF,
                    QuadrupleCLIPLoaderGGUF, NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)

from .extra import (NODE_CLASS_MAPPINGS as _EXTRA_CLASSES,
                     NODE_DISPLAY_NAME_MAPPINGS as _EXTRA_NAMES)

NODE_CLASS_MAPPINGS.update(_EXTRA_CLASSES)
NODE_DISPLAY_NAME_MAPPINGS.update(_EXTRA_NAMES)

# Primary modules
for _mod in ("scenema", "minimax_music", "stems", "minimax_h3", "ltx25", "zimage", "ltx23", "lmstudio", "ltx_reference"):
    try:
        _m = __import__(f"{__name__}.{_mod}", fromlist=["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"])
        NODE_CLASS_MAPPINGS.update(_m.NODE_CLASS_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(_m.NODE_DISPLAY_NAME_MAPPINGS)
    except Exception as e:
        logger.warning(f"Could not load module {_mod}: {e}")

# Optional/Heavy modules guarded
for _family in ("qwen_tts", "omnivoice", "krea2", "qwen_image", "flux_klein", "triposg", "unirig", "trellis2"):
    try:
        _module = __import__(f"{__name__}.{_family}", fromlist=["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"])
        NODE_CLASS_MAPPINGS.update(_module.NODE_CLASS_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)
    except Exception:
        logger.warning(f"Optional CCTech {_family} nodes disabled: failed to import.")
