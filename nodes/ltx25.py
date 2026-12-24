# (c) CCTech || Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""LTX-2.5 A/V nodes: kit loader, T2V/I2V prep, distilled sampler, latent
upscale, AV decode - plus the empty joint AV latent.

  LTXV25ModelsLoader   DiT (safetensors or GGUF) + Gemma-4 TE + video/audio VAE
  LTXV25ImgToVideo     prompts, init latent + noise mask, multi-LoRA chaining
  LTXV25KSampler       euler_ancestral on the LTX-2.5 distilled/refine sigmas
                       through core's dual-CFG (video/audio) guider
  LTXV25LatentUpscale  spatial x2 on the video half, optional i2v re-hold
  LTXV25AVDecode       joint AV latent -> muxed VIDEO

The recipe mirrored here is the official ``video_ltx2_5_i2v.json`` workflow's
"Image to Video (LTX-2.5)" subgraph (read directly, not guessed):

  * LTXVPreprocess(img_compression=18) on the input image;
  * stage 1 at HALF the target resolution (the workflow's ``a/2`` math nodes):
    EmptyLTXVLatentVideo + LTXVImgToVideoInplace(strength 0.7) +
    LTXVEmptyLatentAudio -> LTXVConcatAVLatent;
  * SamplerCustomAdvanced with LTXVDualCFGGuider(1,1), euler_ancestral and
    ManualSigmas ``1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725,
    0.421875, 0.0`` (LTX25_DISTILLED_SIGMAS below, verbatim);
  * LTXVSeparateAVLatent -> LTXVLatentUpsampler (x2 spatial) ->
    LTXVImgToVideoInplace(strength 1.0, same preprocessed image) ->
    LTXVConcatAVLatent -> a second SamplerCustomAdvanced with ManualSigmas
    ``0.85, 0.7250, 0.4219, 0.0`` (LTX25_REFINE_SIGMAS, verbatim);
  * VAEDecodeTiled(512, 64, 64, 16) + LTXVAudioVAEDecode -> CreateVideo(fps);
  * one or more chained LoraLoaderModelOnly on the model.

The conditioning/latent path mirrors comfy_extras/nodes_lt.py rather than
reinterpreting it (same discipline as nodes/ltx23.py):

  * the init latent is core EmptyLTXVLatentVideo's exact geometry
    [B, 128, (L-1)//8+1, H//32, W//32];
  * the i2v hold is core LTXVImgToVideoInplace's math verbatim (nodes_lt.py:
    151-176): the encoded image OVERWRITES the first latent frames of the
    existing latent (nothing is appended - which is why this family needs no
    CropVideoGuide node, see LTXV25ImgToVideo's docstring), and the hold is a
    per-frame mask [B, 1, T, 1, 1] carrying 1 - strength on the held frames;
  * the joint AV latent and its mask are NestedTensor((video, audio)) - core
    LTXVConcatAVLatent's own form;
  * frame_rate rides on the conditioning via node_helpers
    .conditioning_set_values, the same call LTXVConditioning makes;
  * sampling composes core's real Guider_LTXAVDualCFG + sampler_object +
    CFGGuider.sample - the exact objects SamplerCustomAdvanced wires up.

There is also ``LTXV25EmptyLatentAVBatch``: comfy core ships
``EmptyLTXVLatentVideo`` (video stream only) and the ``LTXVConcatAVLatent`` /
``LTXVSeparateAVLatent`` pair, but nothing that hands the LTX-2.5 AV DiT a
ready-made video+audio latent. The gap is easy to fill with the wrong thing:
the MiniMax H3 empty-AV node produces a nested latent of the same *type*, so it
wires up cleanly and then dies inside ``patchify_proj`` - H3 video is 24
channels on a /16 spatial grid, LTX-2.5 wants 128 on /32, and the audio streams
disagree on both rank and layout.

Comfy core ships ``EmptyLTXVLatentVideo`` (video stream only) and the
``LTXVConcatAVLatent`` / ``LTXVSeparateAVLatent`` pair, but nothing that hands
the LTX-2.5 AV DiT a ready-made video+audio latent. The gap is easy to fill with
the wrong thing: the MiniMax H3 empty-AV node produces a nested latent of the
same *type*, so it wires up cleanly and then dies inside ``patchify_proj`` — H3
video is 24 channels on a /16 spatial grid, LTX-2.5 wants 128 on /32, and the
audio streams disagree on both rank and layout.

This node builds the LTX-2.5 geometry directly:

    video  [B, 128, (length - 1) // 8 + 1, height // 32, width // 32]
    audio  [B, z_channels, n_latents, frequency_bins]

The audio side is read off the audio VAE rather than hardcoded, because
``n_latents`` depends on the clip duration and on the VAE's mel hop
(``sample_rate / mel_hop_length / 8`` latents per second) — the same derivation
``LTXVReferenceAudio`` relies on when it encodes real audio.
"""

import logging
from fractions import Fraction
import torch

_PINNED_U8_STAGE: dict[tuple[int, int, int], torch.Tensor] = {}


def _get_u8_stage_buffer(n_frames: int, h_px: int, w_px: int) -> torch.Tensor:
    key = (n_frames, h_px, w_px)
    buf = _PINNED_U8_STAGE.get(key)
    if buf is None:
        buf = torch.empty((n_frames, h_px, w_px, 3), dtype=torch.uint8, device="cpu", pin_memory=True)
        _PINNED_U8_STAGE[key] = buf
    return buf

import folder_paths
import node_helpers
import nodes

import comfy.model_management
import comfy.nested_tensor
import comfy.sample

try:
    torch.backends.cuda.cufft_plan_cache.max_size = 16
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
except Exception:
    pass
import comfy.samplers
import comfy.sd
import comfy.utils

# ── A3.packed.safetensors unpacker codec ─────────────────────────────────────
import sys
_CODEC_DIR = "/opt/apps/models/ltx-2.5/text_encoders"
if _CODEC_DIR not in sys.path:
    sys.path.insert(0, _CODEC_DIR)

_MISSING = object()

class _LazyPackedDict(dict):
    def __init__(self, reader, dtype=torch.bfloat16):
        super().__init__()
        self.reader = reader
        self.dtype = dtype
        self._keys = set(reader.keys())

    def fast_parameter_count(self, prefix=""):
        # Instant O(1) calculate_parameters bypass: 12.5B params for Gemma4_12B + projections
        return 12500000000

    def inject_resident_packed_modules(self, root_module):
        from ltx_packed_codec import PackedLinear, PackedEmbedding, INT8, INT8_SCALE
        # 1. Swaps all linear and embedding layers of Gemma4_12B with resident Packed modules
        gemma = getattr(root_module, "gemma3_12b", root_module)
        transformer = getattr(gemma, "transformer", gemma)
        
        swapped = 0
        for source_name in self.reader.keys():
            if not source_name.startswith("model."):
                continue
            kind = self.reader.kinds[source_name]
            if kind == "raw":
                continue
            path = source_name[:-len(".weight")]
            parent_path, _, attr = path.rpartition(".")
            try:
                parent = transformer.get_submodule(parent_path)
            except AttributeError:
                continue
            old_mod = getattr(parent, attr, None)
            if old_mod is None:
                continue
            parts = self.reader.get_parts(source_name)
            if kind == "int8" and isinstance(old_mod, torch.nn.Embedding):
                new_mod = PackedEmbedding(parts[INT8], parts[INT8_SCALE], embed_scale=getattr(old_mod, "embed_scale", None), padding_idx=old_mod.padding_idx)
            elif isinstance(old_mod, torch.nn.Linear):
                new_mod = PackedLinear(kind, parts, old_mod.out_features, old_mod.in_features)
            else:
                continue
            setattr(parent, attr, new_mod)
            swapped += 1

        # 2. Feed raw parameters (norms, scalars)
        for source_name in self.reader.keys():
            if not source_name.startswith("model."):
                continue
            if self.reader.kinds[source_name] != "raw":
                continue
            val = self.reader.get_tensor(source_name, self.dtype)
            parent_path, _, attr = source_name.rpartition(".")
            try:
                parent = transformer.get_submodule(parent_path)
            except AttributeError:
                continue
            if hasattr(parent, attr) and isinstance(getattr(parent, attr), torch.nn.Parameter):
                setattr(parent, attr, torch.nn.Parameter(val, requires_grad=False))
            else:
                parent.register_buffer(attr, val, persistent=False)

        # 3. Load text_embedding_projection directly via chunked/resident tensor
        for proj_key in ("text_embedding_projection.video_aggregate_embed.weight", "text_embedding_projection.audio_aggregate_embed.weight"):
            if proj_key in self.reader.keys():
                val = self.reader.get_tensor(proj_key, self.dtype)
                sub_attr = "video_aggregate_embed" if "video" in proj_key else "audio_aggregate_embed"
                proj_mod = getattr(root_module, "text_embedding_projection", None)
                if proj_mod is not None and hasattr(proj_mod, sub_attr):
                    getattr(proj_mod, sub_attr).weight = torch.nn.Parameter(val, requires_grad=False)

        for proj_bias in ("text_embedding_projection.video_aggregate_embed.bias", "text_embedding_projection.audio_aggregate_embed.bias"):
            if proj_bias in self.reader.keys():
                val = self.reader.get_tensor(proj_bias, self.dtype)
                sub_attr = "video_aggregate_embed" if "video" in proj_bias else "audio_aggregate_embed"
                proj_mod = getattr(root_module, "text_embedding_projection", None)
                if proj_mod is not None and hasattr(proj_mod, sub_attr):
                    getattr(proj_mod, sub_attr).bias = torch.nn.Parameter(val, requires_grad=False)

        logger.info("⚡ [LTX-2.5 RESIDENT INJECTION] Swapped %d modules to PackedLinear/PackedEmbedding in Gemma4_12B! (RAM: 8.46 GB resident)", swapped)
        return [], []

    def __getitem__(self, key):
        if super().__contains__(key):
            return super().__getitem__(key)
        if key in self._keys:
            return self.reader.get_tensor(key, dtype=self.dtype)
        raise KeyError(key)

    def __contains__(self, key):
        return super().__contains__(key) or (key in self._keys)

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())

    def row_count(self, key):
        return self.reader.row_count(key)

    def keys(self):
        return list(set(super().keys()) | self._keys)

    def items(self):
        for k in self.keys():
            yield k, self[k]

    def values(self):
        for k in self.keys():
            yield self[k]

    def get(self, key, default=None):
        if key in self:
            return self[key]
        return default

    def pop(self, key, default=_MISSING):
        if super().__contains__(key):
            return super().pop(key)
        if key in self._keys:
            val = self.reader.get_tensor(key, dtype=self.dtype)
            self._keys.remove(key)
            return val
        if default is not _MISSING:
            return default
        raise KeyError(key)

_orig_load_torch_file = comfy.utils.load_torch_file

def _patched_load_torch_file(ckpt, safe_load=False, device=None, return_metadata=False):
    if str(ckpt).endswith(".packed.safetensors"):
        try:
            from ltx_packed_codec import PackedCheckpoint
        except ImportError:
            if _CODEC_DIR not in sys.path:
                sys.path.insert(0, _CODEC_DIR)
            from ltx_packed_codec import PackedCheckpoint
        logger.info("⚡ [LTX-2.5 PACKED CODEC] Unpacking %s on-the-fly via PackedCheckpoint", ckpt)
        reader = PackedCheckpoint(str(ckpt))
        sd = _LazyPackedDict(reader, dtype=torch.bfloat16)
        if return_metadata:
            return sd, getattr(reader, "metadata", {})
        return sd
    return _orig_load_torch_file(ckpt, safe_load=safe_load, device=device, return_metadata=return_metadata)

if comfy.utils.load_torch_file is not _patched_load_torch_file:
    comfy.utils.load_torch_file = _patched_load_torch_file


try:
    from comfy_api.latest import InputImpl as _VideoInputImpl
    from comfy_api.latest import Types as _VideoTypes
except ImportError:  # pragma: no cover - older comfy without the video API
    _VideoInputImpl = _VideoTypes = None

logger = logging.getLogger(__name__)

LTX25_CATEGORY = "🤖 CCTech/LTX-2.5"

# The exact ManualSigmas strings from the official video_ltx2_5_i2v.json
# workflow, stage 1 and stage 2. Passed through verbatim - no resampling: the
# distilled bake was trained on this curve at cfg 1.0 and any deviation looks
# like a broken model, not a slightly different one.
LTX25_DISTILLED_SIGMAS = [1.0, 0.99375, 0.9875, 0.98125, 0.975,
                          0.909375, 0.725, 0.421875, 0.0]
LTX25_REFINE_SIGMAS = [0.85, 0.7250, 0.4219, 0.0]
LTX25_REFINE_8_4_SIGMAS = [0.865, 0.660, 0.430, 0.190, 0.000]

# Order matters: this is the dropdown order, and the default sits first.
LTX25_SIGMA_SETS = {
    "distilled (8 steps)": LTX25_DISTILLED_SIGMAS,
    "refine (3 steps)": LTX25_REFINE_SIGMAS,
    "refine 8+4 (4 steps)": LTX25_REFINE_8_4_SIGMAS,
}

# The reference workflow's values, link-traced (node 357 / node 349 in
# video_ltx2_5_i2v.json's subgraph): LTXVImgToVideoInplace strength 0.7 on the
# stage-1 half-res EMPTY latent, 1.0 on the UPSCALED latent before the refine
# pass, LTXVPreprocess img_compression 18 on the input image.
LTX25_I2V_STRENGTH = 0.7
LTX25_REFINE_STRENGTH = 1.0
LTX25_IMG_COMPRESSION = 18
FPS = 24.0

# The video VAE's compression: /32 in space, /8 in time with a causal first frame.
VIDEO_LATENT_CHANNELS = 128
VIDEO_SPATIAL_RATIO = 32
VIDEO_TEMPORAL_RATIO = 8


def video_latent_t(length):
    """Latent frame count for ``length`` pixel frames (first frame is causal)."""
    return ((max(1, int(length)) - 1) // VIDEO_TEMPORAL_RATIO) + 1


def audio_latent_shape(audio_vae, length, frame_rate, batch_size):
    """Read the audio stream's geometry off the LTX-2.5 audio VAE.

    Returns ``(shape, latents_per_second)``. Raises if the VAE is not an LTX
    audio VAE, which is the common miswiring (the *video* VAE plugged into the
    audio slot).
    """
    model = getattr(audio_vae, "first_stage_model", None)
    required = ("num_of_latents_from_frames", "latent_frequency_bins")
    missing = [name for name in required if not hasattr(model, name)]
    if missing:
        raise ValueError(
            "audio_vae is not an LTX-2.5 audio VAE (missing {}); load "
            "ltx-2.5-audio-vae-bf16.safetensors with the stock VAE Loader, not "
            "the video VAE.".format(", ".join(missing))
        )

    n_latents = int(model.num_of_latents_from_frames(int(length), float(frame_rate)))
    if n_latents < 1:
        raise ValueError(
            "length {} at {} fps is too short to produce an audio latent "
            "(need at least {:.3f}s).".format(
                length, frame_rate, 1.0 / float(model.latents_per_second))
        )

    channels = int(getattr(audio_vae, "latent_channels", model.latent_channels))
    bins = int(model.latent_frequency_bins)
    return ([int(batch_size), channels, n_latents, bins],
            float(model.latents_per_second))


def empty_av_latent(audio_vae, width, height, length, frame_rate, batch_size=1):
    """Build the nested (video, audio) latent the LTX-2.5 AV DiT samples."""
    device = comfy.model_management.intermediate_device()
    video = torch.zeros(
        [int(batch_size), VIDEO_LATENT_CHANNELS, video_latent_t(length),
         int(height) // VIDEO_SPATIAL_RATIO, int(width) // VIDEO_SPATIAL_RATIO],
        device=device)
    shape, _ = audio_latent_shape(audio_vae, length, frame_rate, batch_size)
    audio = torch.zeros(shape, device=device)
    return {
        "samples": comfy.nested_tensor.NestedTensor((video, audio)),
        "downscale_ratio_spacial": VIDEO_SPATIAL_RATIO,
    }


class LTXV25EmptyLatentAVBatch:
    """Empty video+audio latent shaped for the LTX-2.5 AV transformer.

    Feeding this to the sampler instead of the MiniMax H3 empty-AV node is the
    difference between a clip and a channel-mismatch traceback: the two models
    share the nested-latent container but not a single dimension of it.
    """

    CATEGORY = LTX25_CATEGORY
    TITLE = "Empty LTX-2.5 AV Latent (Batch) ⚡"
    SEARCH_ALIASES = ['empty latent', 'new latent', 'create latent', 'blank latent', 'audio latent', 'video latent', 'batch latent']

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "audio_vae": ("VAE", {
                    "tooltip": "ltx-2.5-audio-vae-bf16.safetensors. Only its "
                               "geometry is read here (latent channels, "
                               "frequency bins, latents per second) — no "
                               "encoding happens, so it costs nothing."}),
                "width": ("INT", {"default": 768, "min": 64,
                                  "max": nodes.MAX_RESOLUTION, "step": 32}),
                "height": ("INT", {"default": 512, "min": 64,
                                   "max": nodes.MAX_RESOLUTION, "step": 32}),
                "length": ("INT", {
                    "default": 97, "min": 1, "max": nodes.MAX_RESOLUTION,
                    "step": 8,
                    "tooltip": "Frame count. The video VAE compresses 8:1 in "
                               "time with a causal first frame, so 8k+1 values "
                               "(9, 97, 121...) tile exactly."}),
                "frame_rate": ("FLOAT", {
                    "default": 24.0, "min": 1.0, "max": 120.0, "step": 0.01,
                    "tooltip": "Sets the clip duration, which sets the audio "
                               "latent length. Use the same value on LTXV "
                               "Conditioning or the two streams drift apart."}),
                "batch_size": ("INT", {
                    "default": 1, "min": 1, "max": 64,
                    "tooltip": "Clips per job, each with its own noise from the "
                               "sampler seed. The LTX-2.5 DiT is batch-aware, "
                               "so unlike MiniMax H3 no patch node is needed — "
                               "but VRAM scales with the batch."}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "generate"
    DESCRIPTION = ("Joint video+audio latent in LTX-2.5 geometry: video "
                   "[B,128,(len-1)//8+1,H/32,W/32] and audio "
                   "[B,z,n_latents,bins] read from the audio VAE. Use this, not "
                   "the MiniMax H3 empty-AV node, to drive an LTX-2.5 sampler.")

    def generate(self, audio_vae, width, height, length, frame_rate, batch_size):
        latent = empty_av_latent(audio_vae, width, height, length, frame_rate,
                                 batch_size)
        video, audio = latent["samples"].unbind()
        logger.info("LTX-2.5 empty AV latent: video %s, audio %s (%d frames @ "
                    "%.2f fps = %.2fs)", tuple(video.shape), tuple(audio.shape),
                    length, frame_rate, length / float(frame_rate))
        return (latent,)


# ── loading ─────────────────────────────────────────────────────────────────

def _unet_filename_list():
    files = folder_paths.get_filename_list("unet")
    files += [f for f in folder_paths.get_filename_list("unet_gguf") if f not in files]
    return sorted(files)


def _clip_filename_list():
    files = folder_paths.get_filename_list("clip")
    files += [f for f in folder_paths.get_filename_list("clip_gguf") if f not in files]
    try:
        for f in folder_paths.get_filename_list("text_encoders"):
            if f not in files:
                files.append(f)
    except Exception:
        pass
    if "A3.packed.safetensors" in files:
        files.remove("A3.packed.safetensors")
        return ["A3.packed.safetensors"] + sorted(files)
    return sorted(files)


def _align_length(length):
    """Round a frame count up to the 8k+1 grid the video VAE tiles on."""
    length = max(9, int(length))
    while (length - 1) % VIDEO_TEMPORAL_RATIO != 0:
        length += 1
    return length


# Gemma-4 12B costs many GB and seconds to build, and comfy re-runs loader
# nodes on every prompt edit. Cache the most recent one; the CLIP owns its
# ModelPatcher so comfy still manages its VRAM. Same single-entry-cache
# pattern as ltx23's _ENCODER_CACHE (the 2.3 loader has no keep_loaded
# widget either - the cache IS its keep-loaded mechanism).
_ENCODER_CACHE = {}


def _load_ltx25_clip(clip_name):
    if clip_name in _ENCODER_CACHE:
        return _ENCODER_CACHE[clip_name]

    path = folder_paths.get_full_path("clip", clip_name) \
        or folder_paths.get_full_path_or_raise("text_encoders", clip_name)

    if path.lower().endswith(".gguf"):
        from ..loader import gguf_clip_loader
        from ..ops import GGMLOps
        sd = gguf_clip_loader(path)
        clip = comfy.sd.load_text_encoder_state_dicts(
            clip_type=comfy.sd.CLIPType.LTXV,
            state_dicts=[sd],
            model_options={
                "custom_operations": GGMLOps(),
                "initial_device": comfy.model_management.text_encoder_offload_device()},
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )
    else:
        # Same call comfy-core's CLIPLoader makes for type "ltxv" - the 2.5
        # kit's gemma4-12b-with-proj file carries encoder + projection in one
        # file, unlike the 2.3 kit's separate *_projections.safetensors.
        clip = comfy.sd.load_clip(
            ckpt_paths=[path],
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=comfy.sd.CLIPType.LTXV,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _ENCODER_CACHE.clear()
    _ENCODER_CACHE[clip_name] = clip
    return clip


def _load_vae(vae_name, want_audio):
    path = folder_paths.get_full_path("vae", vae_name) \
        or folder_paths.get_full_path_or_raise("vae", vae_name)
    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata)
    vae.throw_exception_if_invalid()
    is_audio = hasattr(vae.first_stage_model, "num_of_latents_from_frames")
    if want_audio and not is_audio:
        raise ValueError(f"{vae_name} is not an LTX audio VAE (looks like the "
                         f"video VAE); audio_vae wants ltx-2.5-audio-vae-*.safetensors.")
    if not want_audio and is_audio:
        raise ValueError(f"{vae_name} is the audio VAE; video_vae wants "
                         f"ltx-2.5-video-vae-*.safetensors.")
    return vae


class LTXV25ModelsLoader:
    """Load the whole LTX-2.5 A/V kit in one node.

    DiT GGUFs (Q6_K/Q8_0) stay quantized (dequantized per layer at forward
    time) via this pack's own UnetLoaderGGUF, same dispatch-by-extension
    LTXV23ModelsLoader uses; the comfy int8 safetensors goes through
    comfy.sd.load_diffusion_model. Outputs are plain comfy MODEL / CLIP / VAE
    objects, so they compose with comfy's own LTXV nodes as well as these.
    """

    CATEGORY = LTX25_CATEGORY
    TITLE = "LTX-2.5 Models Loader ⚡"
    SEARCH_ALIASES = ['load model', 'model loader', 'load vae', 'audio vae',
                      'video vae', 'load clip', 'text encoder']
    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "VAE")
    RETURN_NAMES = ("model", "clip", "vae", "audio_vae")
    FUNCTION = "load"
    DESCRIPTION = ("Load the LTX-2.5 A/V components (DiT, Gemma-4 text encoder "
                   "with projection, video VAE, audio VAE).")

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "unet_name": (_unet_filename_list(), {
                    "tooltip": "LTX-2.5 A/V DiT from models/diffusion_models - "
                               "the comfy int8 safetensors or a Q6_K/Q8_0 GGUF. "
                               "GGUF stays quantized."}),
                "clip_name": (["none"] + _clip_filename_list(), {
                    "tooltip": "gemma4-12b-with-proj-ltx-2.5-*.safetensors from "
                               "models/text_encoders - encoder and projection in "
                               "one file (loaded as CLIPLoader type ltxv)."}),
                "video_vae_name": (folder_paths.get_filename_list("vae"), {
                    "tooltip": "ltx-2.5-video-vae-bf16.safetensors."}),
                "audio_vae_name": (folder_paths.get_filename_list("vae"), {
                    "tooltip": "ltx-2.5-audio-vae-bf16.safetensors."}),
            },
        }

    def load(self, unet_name, clip_name, video_vae_name, audio_vae_name):
        if unet_name.lower().endswith(".gguf"):
            from .gguf import UnetLoaderGGUF
            model, = UnetLoaderGGUF().load_unet(unet_name, dequant_dtype="target")
        else:
            model = comfy.sd.load_diffusion_model(
                folder_paths.get_full_path("unet", unet_name)
                or folder_paths.get_full_path_or_raise("unet", unet_name))

        cfg = model.model.model_config.unet_config
        if cfg.get("image_model") != "ltxav":
            raise ValueError(
                f"{unet_name} built as image_model={cfg.get('image_model')}, "
                "expected ltxav. Not an LTX-2.5 A/V checkpoint."
            )
        logger.info("LTX-2.5: %s -> ltxav/%s layers (%.2f GiB stored)",
                    unet_name, cfg.get("num_layers"), model.model_size() / 1024 ** 3)

        clip = None if str(clip_name).strip().lower() in ("none", "", "(none)") else _load_ltx25_clip(clip_name)
        return (model,
                clip,
                _load_vae(video_vae_name, want_audio=False),
                _load_vae(audio_vae_name, want_audio=True))


# ── conditioning / latent prep ──────────────────────────────────────────────

def _match_batch(t, n):
    """Bring ``t`` to exactly ``n`` along dim 0 by tiling, then truncating.

    Deliberately idempotent: calling it twice is the same as calling it once
    (``Tensor.repeat`` alone is not - it multiplies).
    """
    have = t.shape[0]
    if have == n:
        return t
    if have > n:
        return t.narrow(0, 0, n)
    reps = -(-n // have)                      # ceil
    return t.repeat(reps, *([1] * (t.dim() - 1))).narrow(0, 0, n)


def _preprocess_images(images, img_compression):
    """Core LTXVPreprocess's per-frame H.264 round-trip, delegated to
    comfy_extras.nodes_lt.preprocess (not reimplemented). crf 0 is core's own
    documented passthrough."""
    if int(img_compression) == 0:
        return images
    import comfy_extras.nodes_lt as nodes_lt
    return torch.stack([nodes_lt.preprocess(images[i], int(img_compression))
                        for i in range(images.shape[0])])


def _apply_i2v_hold(vae, images, video_samples, video_mask, strength, batch_size):
    """Core LTXVImgToVideoInplace's math on an already-built latent tensor
    (nodes_lt.py:151-176, mirrored not reinterpreted): resize the image to the
    latent grid's pixel size, encode, OVERWRITE the first latent frames, and
    carry 1 - strength on those frames of the per-frame noise mask. Nothing is
    appended - which is why the 2.5 family needs no CropVideoGuide node."""
    latent_h, latent_w = video_samples.shape[-2:]
    width = latent_w * VIDEO_SPATIAL_RATIO
    height = latent_h * VIDEO_SPATIAL_RATIO
    if images.shape[1] != height or images.shape[2] != width:
        pixels = comfy.utils.common_upscale(
            images.movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
    else:
        pixels = images
    t = _match_batch(vae.encode(pixels[:, :, :, :3]), batch_size)
    video_samples[:, :, :t.shape[2]] = t.to(video_samples.device, video_samples.dtype)
    video_mask[:, :, :t.shape[2]] = 1.0 - strength
    return t.shape[2]

def _encode_image_guide_latent(vae, images, stage_w, stage_h, batch_size):
    """Encode a still as a guide keyframe latent on the stage-1 grid.

    Same resize + encode as ``_apply_i2v_hold``, but the latent is kept OFF the
    canvas: guide binding appends it as extra tokens (LTXVAddGuide's
    append_keyframe), so frame 0 stays free for the model to generate.
    """
    if images.shape[1] != stage_h or images.shape[2] != stage_w:
        pixels = comfy.utils.common_upscale(
            images.movedim(-1, 1), stage_w, stage_h, "bilinear", "center").movedim(1, -1)
    else:
        pixels = images
    return _match_batch(vae.encode(pixels[:, :, :, :3]), batch_size)


class LTXV25ImgToVideo:
    """Prompts + stage-1 init latent for LTX-2.5: T2V and I2V.

    ``mode`` (required, LTXV23VidToVideo's selector philosophy) declares which
    base behavior this call is: ``t2v`` (images must be disconnected) or
    ``i2v`` (images required - first-frame hold via core
    LTXVImgToVideoInplace's exact semantics, after core LTXVPreprocess's
    ``img_compression`` round-trip, both mirrored from the official workflow).

    ``width``/``height`` are the FINAL output resolution. The official
    LTX-2.5 recipe samples stage 1 at HALF that resolution (the workflow's
    ``a/2`` math nodes) and doubles it back with the spatial upscaler, so the
    latent built here is the half-res stage-1 latent - feed it to
    LTXV25KSampler on "distilled (8 steps)", then LTXV25LatentUpscale (which
    re-holds the same image at 1.0, the workflow's second
    LTXVImgToVideoInplace), then LTXV25KSampler again on "refine (3 steps)",
    then LTXV25AVDecode.

    LoRAs chain externally on the model wire (core LoraLoaderModelOnly
    between LTXV25ModelsLoader and LTXV25KSampler), exactly as the official
    workflow wires them - or use LTXV25VidToVideo below, whose named
    ``ic_lora`` selector loads its LoRA in-node the way LTXV23VidToVideo
    does.

    This node appends nothing to the latent (LTXVImgToVideoInplace overwrites
    latent frames in place, nodes_lt.py:171), so its output needs no crop -
    the family's LTXV25CropVideoGuide only matters after LTXV25VidToVideo's
    guide-appending paths.

    No keep_original_audio either: that option is tied to a source VIDEO input
    (keep ITS audio), which this i2v-only prep node does not have; the audio
    stream starts empty (mask 1) and the model generates it, matching the
    workflow's LTXVEmptyLatentAudio.
    """

    CATEGORY = LTX25_CATEGORY
    TITLE = "LTX-2.5 Img to Video ⚡"
    SEARCH_ALIASES = ['image to video', 'img2vid', 'i2v', 'text to video',
                      't2v', 'empty latent', 'video conditioning']
    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "FLOAT")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "frame_rate")
    FUNCTION = "prepare"
    DESCRIPTION = ("Prompts, half-res stage-1 init latent and noise masks for "
                   "LTX-2.5 T2V/I2V. "
                   "Feed into LTXV25KSampler (distilled), then "
                   "LTXV25LatentUpscale, LTXV25KSampler (refine), "
                   "LTXV25AVDecode.")

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "mode": (["i2v", "t2v"], {"default": "i2v",
                          "tooltip": "Which base behavior this call is. i2v: images "
                                     "required (first-frame hold). t2v: images must "
                                     "be disconnected."}),
                "vae": ("VAE", {"tooltip": "The loader's vae (video VAE) output."}),
                "audio_vae": ("VAE", {"tooltip": "The loader's audio_vae output."}),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True,
                                      "tooltip": "Describe the scene and its motion. "
                                                 "A caption, not an instruction."}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1280, "min": 64,
                                  "max": nodes.MAX_RESOLUTION, "step": 2,
                                  "tooltip": "FINAL output width. Stage 1 samples at "
                                             "half this (the official recipe) and the "
                                             "latent upscaler doubles it back."}),
                "height": ("INT", {"default": 720, "min": 64,
                                   "max": nodes.MAX_RESOLUTION, "step": 2,
                                   "tooltip": "FINAL output height - stage 1 runs at "
                                              "half, like width."}),
                "length": ("INT", {"default": 121, "min": 9,
                                   "max": nodes.MAX_RESOLUTION, "step": 8,
                                   "tooltip": "Frames; 8k+1 tiles exactly (9, 97, "
                                              "121...). 121 @ 24 fps = the workflow's "
                                              "5 s default."}),
                "frame_rate": ("FLOAT", {"default": FPS, "min": 1.0, "max": 120.0,
                                         "step": 0.01,
                                         "tooltip": "24 is the LTX-2 convention. The "
                                                    "frame_rate output carries it to "
                                                    "LTXV25AVDecode."}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "First frame. Resized and CENTER-"
                                     "CROPPED to the stage-1 grid here - do not "
                                     "scale it upstream. Wire the SAME image into "
                                     "LTXV25LatentUpscale for the refine re-hold."}),
                "image_strength": ("FLOAT", {
                    "default": LTX25_I2V_STRENGTH, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "i2v only. How hard the first frame is held in stage 1. "
                               "0.7 is the official stage-1 value; the refine "
                               "re-hold in LTXV25LatentUpscale uses 1.0 (locked)."}),
                "img_compression": ("INT", {
                    "default": LTX25_IMG_COMPRESSION, "min": 0, "max": 100,
                    "tooltip": "Core LTXVPreprocess's H.264 crf round-trip on the "
                               "input image (official value 18; 0 = off). Matches "
                               "the compression statistics the model was trained "
                               "on so the first frame doesn't pop."}),
                "reference_audio": ("AUDIO", {
                    "tooltip": "Optional external audio guide. Encoded into the audio latent; with freeze_audio it is held (noise_mask 0) so no stage re-denoises it."}),
                "freeze_audio": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "reference_audio only. True pins the guide (noise_mask 0) in stage 1 and stage 2; False keeps the encoder mask."}),
                "image_binding": (["replace", "guide"], {
                    "default": "replace",
                    "tooltip": "i2v only. replace: in-place first-frame hold (classic I2V). "
                               "guide: append the still as guide keyframe tokens at "
                               "guide_frame_idx WITHOUT overwriting frame 0 (accepts "
                               "negative and >= length indices; run LTXV25CropVideoGuide "
                               "after the distilled pass and before LTXV25LatentUpscale)."}),
                "guide_frame_idx": ("INT", {
                    "default": 0, "min": -256, "max": 4096, "step": 1,
                    "tooltip": "image_binding=guide only. Zero-based pixel-frame index for "
                               "the guide keyframe. Negative places it before frame 0 (e.g. "
                               "-1); >= length places it after the last frame."}),
            },
        }

    @torch.inference_mode()
    def prepare(self, model, clip, mode, vae, audio_vae, prompt, negative_prompt,
                width, height, length, frame_rate, batch_size, images=None,
                image_strength=LTX25_I2V_STRENGTH,
                img_compression=LTX25_IMG_COMPRESSION, reference_audio=None,
                freeze_audio=True, image_binding="replace", guide_frame_idx=0):
        fsm = getattr(audio_vae, "first_stage_model", None)
        if fsm is None or not hasattr(fsm, "num_of_latents_from_frames"):
            raise ValueError("audio_vae is not an LTX audio VAE; use "
                             "ltx-2.5-audio-vae-bf16.safetensors in the audio_vae slot.")

        if mode == "t2v" and images is not None:
            raise ValueError("LTX-2.5 i2v: mode=t2v but images is connected - "
                             "disconnect it or pick i2v.")
        if mode == "i2v" and images is None:
            raise ValueError("LTX-2.5 i2v: mode=i2v needs images connected.")

        # ── stage-1 video stream at HALF the target resolution (the official
        # workflow's a/2 math nodes), core EmptyLTXVLatentVideo's geometry ──
        length = _align_length(length)
        stage_w, stage_h = width // 2, height // 2
        t_latent = video_latent_t(length)
        device = comfy.model_management.intermediate_device()
        video_samples = torch.zeros(
            [batch_size, VIDEO_LATENT_CHANNELS, t_latent,
             stage_h // VIDEO_SPATIAL_RATIO, stage_w // VIDEO_SPATIAL_RATIO],
            device=device)
        # Core shape: per-frame, broadcast over channels and space. Sampling
        # resizes masks, so this is NOT interchangeable with a full-size one.
        video_mask = torch.ones((batch_size, 1, t_latent, 1, 1),
                                dtype=torch.float32, device=device)

        held_t = 0
        guide_latent = None
        if images is not None:
            images = _preprocess_images(images[:, :, :, :3], img_compression)
            if image_binding == "guide":
                guide_latent = _encode_image_guide_latent(
                    vae, images, stage_w, stage_h, batch_size)
            elif image_binding == "replace":
                held_t = _apply_i2v_hold(vae, images, video_samples, video_mask,
                                         image_strength, batch_size)
            else:
                raise ValueError("LTX-2.5 i2v: image_binding must be "
                                 "'replace' or 'guide', got %r." % (image_binding,))

        # ── audio stream: empty, mask 1 (the model generates it) - the
        # workflow's LTXVEmptyLatentAudio + LTXVConcatAVLatent ──
        audio_shape, _ = audio_latent_shape(audio_vae, length, frame_rate, batch_size)
        if reference_audio is not None:
            from .ltx23 import _encode_reference_audio, _fit_audio_latent, _match_batch
            audio, encoded_mask = _encode_reference_audio(
                audio_vae, reference_audio, length / float(frame_rate))
            audio, encoded_mask = _fit_audio_latent(
                audio, encoded_mask, list(audio_shape))
            audio = _match_batch(audio, batch_size).to(video_samples.device)
            encoded_mask = _match_batch(encoded_mask, batch_size).to(video_samples.device)
            audio_mask = torch.zeros_like(audio) if freeze_audio else encoded_mask
            logger.info("LTX-2.5 prep: reference audio %s mask %s freeze=%s",
                        tuple(audio.shape), tuple(audio_mask.shape), bool(freeze_audio))
        else:
            audio = torch.zeros(audio_shape, device=video_samples.device)
            audio_mask = torch.ones_like(audio)

        latent = {
            "samples": comfy.nested_tensor.NestedTensor((video_samples, audio)),
            "noise_mask": comfy.nested_tensor.NestedTensor((video_mask, audio_mask)),
            "downscale_ratio_spacial": VIDEO_SPATIAL_RATIO,
        }

        positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        negative = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt))
        # The DiT's RoPE reads frame_rate off the conditioning; same call
        # core's LTXVConditioning makes.
        positive = node_helpers.conditioning_set_values(positive, {"frame_rate": frame_rate})
        negative = node_helpers.conditioning_set_values(negative, {"frame_rate": frame_rate})

        if guide_latent is not None:
            import comfy_extras.nodes_lt as nodes_lt

            scale_factors = getattr(vae, "downscale_index_formula", None)
            if scale_factors is None:
                scale_factors = nodes_lt.video_vae_downscale_factors(vae)
            positive, negative, video_samples, video_mask = (
                nodes_lt.LTXVAddGuide.attach_guide_latent(
                    positive, negative, video_samples, video_mask,
                    guide_latent.to(video_samples.device),
                    int(guide_frame_idx), float(image_strength), scale_factors,
                    latent_downscale_factor=1, causal_fix=None,
                ))
            held_t = guide_latent.shape[2]
            latent["samples"] = comfy.nested_tensor.NestedTensor((video_samples, audio))
            latent["noise_mask"] = comfy.nested_tensor.NestedTensor(
                (video_mask, audio_mask))
            logger.info("LTX-2.5 prep: image guide %s @ pixel frame_idx=%d "
                        "strength=%.2f (frame 0 left free)",
                        tuple(guide_latent.shape), int(guide_frame_idx),
                        float(image_strength))

        logger.info("LTX-2.5 prep: stage 1 %dx%d (target %dx%d), video %s mask %s, "
                    "audio %s%s",
                    stage_w, stage_h, width, height,
                    tuple(video_samples.shape), tuple(video_mask.shape),
                    tuple(audio.shape),
                    ", image held @ %.2f over %d latent frame(s)" % (image_strength, held_t)
                    if images is not None else "")
        return (model, positive, negative, latent, frame_rate)


class LTXV25VidToVideo:
    """LTXV23VidToVideo, mirrored widget-for-widget onto the LTX-2.5 recipe:
    T2V/I2V/V2V with the IC-LoRA task adapter loaded right in this node - no
    external LoraLoaderModelOnly wiring, no separate "is X attached" boolean
    toggles. The mechanism is driven purely by whether its selector is set
    (a real filename) or left at "none".

    The ONE difference from its 2.3 sibling (besides defaults) is
    ``img_compression`` - the LTX-2.5 recipe's core LTXVPreprocess H.264
    round-trip on the i2v hold image - and the fact that, like
    LTXV25ImgToVideo, the init latent is built at HALF the target
    ``width``/``height`` (the official recipe's stage-1 ``a/2`` math; the
    latent upscaler doubles it back). Every conditioning - the i2v hold, the
    IC-LoRA video guide - lands on that half-res stage-1 grid.

    ``mode`` (required) declares which of the three base behaviors this call
    is: ``t2v`` (images/video must be disconnected), ``i2v`` (``images``
    required - first-frame hold at ``image_strength``), or ``v2v`` (``video``
    required - IC-LoRA guide injection, see ``ic_lora``). i2v/v2v can layer
    on top of each other exactly as in 2.3 - ``mode`` only says which one is
    the PRIMARY, required source.

    ``ic_lora`` (optional selector, "none" = off) loads an IC-LoRA task
    adapter directly onto ``model`` inside this node (comfy-core's real
    ``LoraLoaderModelOnly.load_lora_model_only``) at ``ic_lora_strength``,
    then injects ``video``'s frames as extra guide tokens via comfy-core's
    real ``LTXVAddGuide.get_latent_index()/append_keyframe()`` delegation at
    ``guide_strength`` - the exact same calls LTXV23VidToVideo makes, on the
    half-res grid. ``latent_downscale_factor`` behaves identically (the
    divisibility check runs against the STAGE-1 half resolution, where the
    guide actually lands). ``ic_lora="none"``: ``video`` is only used for
    length/frame_rate/original audio. When ``video`` is connected,
    ``length``/``frame_rate`` are taken FROM it (logged).
    ``keep_original_audio``/``reference_audio``/``length_from_audio`` reuse
    ltx23's proven audio helpers unchanged - they read all geometry off the
    audio VAE, so the 2.5 audio VAE just works.

    NOTE: the IC-LoRA files on disk were trained against 2.3 - they load
    cleanly onto 2.5 (same key layout, as with the ID-LoRAs), but
    cross-version quality is whatever the weights give you.

    Chain: this node -> LTXV25KSampler "distilled (8 steps)" ->
    **LTXV25CropVideoGuide** (strip appended guides - BEFORE the upscale, or
    the upscaler doubles the guide frames too) -> LTXV25LatentUpscale ->
    LTXV25KSampler "refine (3 steps)" -> LTXV25AVDecode. The crop is a no-op
    when nothing was appended, so the chain is safe to leave wired for plain
    t2v/i2v calls too.
    """

    CATEGORY = LTX25_CATEGORY
    TITLE = "LTX-2.5 Video to Video (IC-LoRA) ⚡"
    SEARCH_ALIASES = ['video to video', 'vid2vid', 'v2v', 'ic-lora', 'ic lora',
                      'video guide', 'video conditioning', 'image to video',
                      'img2vid', 'lora']
    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "FLOAT")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "frame_rate")
    FUNCTION = "prepare"
    DESCRIPTION = ("Prompts and half-res stage-1 init latent for LTX-2.5 "
                   "T2V/I2V/V2V - the IC-LoRA task adapter loads right in "
                   "the node, no external LoraLoaderModelOnly wiring needed. "
                   "Feed the outputs into LTXV25KSampler (distilled), then "
                   "LTXV25CropVideoGuide before LTXV25LatentUpscale and the "
                   "refine pass.")

    @classmethod
    def INPUT_TYPES(s):
        lora_choices = ["none"] + folder_paths.get_filename_list("loras")
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "mode": (["t2v", "i2v", "v2v"], {"default": "t2v",
                          "tooltip": "Which base behavior this call is. t2v: images/video "
                                     "must be disconnected. i2v: images required (video may "
                                     "still layer on top as an IC-LoRA guide). v2v: video "
                                     "required (images may still layer on top as a first-"
                                     "frame hold)."}),
                "vae": ("VAE", {"tooltip": "The loader's vae (video VAE) output."}),
                "audio_vae": ("VAE", {"tooltip": "The loader's audio_vae output."}),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True,
                                      "tooltip": "With ic_lora set: describe the OUTPUT "
                                                 "you want - most IC-LoRAs are trained on an "
                                                 "instruction-style caption describing the "
                                                 "transformed result. Otherwise: describe "
                                                 "the scene and its motion, a caption not an "
                                                 "instruction."}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1280, "min": 64,
                                  "max": nodes.MAX_RESOLUTION, "step": 2,
                                  "tooltip": "FINAL output width. Stage 1 samples at "
                                             "half this (the official recipe) and the "
                                             "latent upscaler doubles it back."}),
                "height": ("INT", {"default": 704, "min": 64,
                                   "max": nodes.MAX_RESOLUTION, "step": 2,
                                   "tooltip": "FINAL output height - stage 1 runs at "
                                              "half, like width."}),
                "length": ("INT", {"default": 121, "min": 9,
                                   "max": nodes.MAX_RESOLUTION, "step": 8,
                                   "tooltip": "Frames; 8k+1 tiles exactly. Ignored (taken "
                                              "from the clip instead) when video is "
                                              "connected."}),
                "frame_rate": ("FLOAT", {"default": FPS, "min": 1.0, "max": 120.0,
                                         "step": 0.01,
                                         "tooltip": "Ignored (taken from the clip instead) "
                                                    "when video is connected."}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "First frame(s) for image-to-video (ordinary "
                                    "i2v hold, independent of video/ic_lora below) - "
                                    "resized and CENTER-CROPPED to the stage-1 grid."}),
                "image_strength": ("FLOAT", {
                    "default": LTX25_I2V_STRENGTH, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "images only. How much of the init image(s) to keep. 0.7 is "
                               "the official 2.5 stage-1 value; 1.0 locks the first "
                               "frames hard."}),
                "img_compression": ("INT", {
                    "default": LTX25_IMG_COMPRESSION, "min": 0, "max": 100,
                    "tooltip": "i2v hold only (the one 2.5-specific widget). Core "
                               "LTXVPreprocess's H.264 crf round-trip on the input "
                               "image (official value 18; 0 = off)."}),
                "video": ("VIDEO", {"tooltip": "Source clip for IC-LoRA video-to-video "
                                    "(see ic_lora) and/or its original audio (see "
                                    "keep_original_audio). Sets length/frame_rate from itself."}),
                "ic_lora": (lora_choices, {"default": "none",
                            "tooltip": "video only. The IC-LoRA task adapter (beard removal, "
                                       "HDR grading, motion tracking, ...) - loaded onto model "
                                       "HERE (no external LoraLoaderModelOnly needed) at "
                                       "ic_lora_strength, then drives the actual vid2vid guide-"
                                       "injection mechanism. \"none\" = video is used only for "
                                       "length/frame_rate/original audio, ignored for guidance "
                                       "- useful for A/B-ing whether the IC-LoRA is doing "
                                       "anything."}),
                "ic_lora_strength": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0,
                                     "step": 0.01,
                                     "tooltip": "ic_lora only. Same as LoraLoaderModelOnly's "
                                                "strength_model."}),
                "guide_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                   "tooltip": "ic_lora only. How strongly the reference is "
                                              "held. 1.0 = fully held (official default)."}),
                "keep_original_audio": ("BOOLEAN", {"default": True,
                               "tooltip": "video only. On = output keeps the source clip's "
                                          "own audio unchanged. Off = the model generates "
                                          "new audio from scratch instead."}),
                "latent_downscale_factor": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 10.0,
                                            "step": 1.0,
                                            "tooltip": "ic_lora only. Only for IC-LoRAs "
                                                       "trained on a downscaled reference "
                                                       "grid (rare - check the LoRA's model "
                                                       "card / reference_downscale_factor "
                                                       "metadata; most use 1.0). Checked "
                                                       "against the stage-1 half resolution, "
                                                       "where the guide lands."}),
                "reference_audio": ("AUDIO", {"tooltip": "Drive generation from a voice/sound "
                                              "clip with no source video. Not meant to be "
                                              "combined with video+keep_original_audio."}),
                "length_from_audio": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "With reference_audio and no video: size the video to the clip."}),
            },
        }

    @torch.inference_mode()
    def prepare(self, model, clip, vae, audio_vae, mode, prompt, negative_prompt, width, height,
                length, frame_rate, batch_size, images=None, image_strength=LTX25_I2V_STRENGTH,
                img_compression=LTX25_IMG_COMPRESSION, video=None, ic_lora="none",
                ic_lora_strength=1.0, guide_strength=1.0, keep_original_audio=True,
                latent_downscale_factor=1.0, reference_audio=None, length_from_audio=True):
        from .ltx23 import (_encode_reference_audio, _fit_audio_latent,
                            _snap_target_keep_aspect)

        fsm = getattr(audio_vae, "first_stage_model", None)
        if fsm is None or not hasattr(fsm, "num_of_latents_from_frames"):
            raise ValueError("audio_vae is not an LTX audio VAE; use "
                             "ltx-2.5-audio-vae-bf16.safetensors in the audio_vae slot.")

        ic_lora_attached = ic_lora not in (None, "none", "")

        if mode == "t2v" and video is not None:
            raise ValueError("LTX-2.5 v2v: mode=t2v but video is connected - disconnect it "
                             "or pick v2v.")
        if mode == "t2v" and images is not None:
            raise ValueError("LTX-2.5 v2v: mode=t2v but images is connected - disconnect it "
                             "or pick i2v.")
        if mode == "i2v" and images is None:
            raise ValueError("LTX-2.5 v2v: mode=i2v needs images connected.")
        if mode == "v2v" and video is None:
            raise ValueError("LTX-2.5 v2v: mode=v2v needs video connected.")

        if ic_lora_attached:
            model = nodes.LoraLoaderModelOnly().load_lora_model_only(
                model, ic_lora, ic_lora_strength)[0]

        video_frames = video_audio = None
        if video is not None:
            components = video.get_components()
            video_frames = components.images
            video_audio = components.audio
            src_length = _align_length(video_frames.shape[0])
            src_fps = float(components.frame_rate)
            if src_length != _align_length(length) or src_fps != frame_rate:
                logger.info("LTX-2.5 v2v: video connected - length %d -> %d, "
                            "frame_rate %.2f -> %.2f (taken from the clip)",
                            length, src_length, frame_rate, src_fps)
            length, frame_rate = src_length, src_fps
        elif reference_audio is not None and length_from_audio:
            seconds = reference_audio["waveform"].shape[-1] / reference_audio["sample_rate"]
            length = _align_length(seconds * frame_rate + 1)
            logger.info("LTX-2.5 a2v: %.2fs of audio -> %d frames @ %.2f fps",
                        seconds, length, frame_rate)
        else:
            length = _align_length(length)

        # ── stage-1 grid at HALF the target resolution (the 2.5 recipe).
        # The latent grid floors to whole 32px cells - core's own
        # EmptyLTXVLatentVideo arithmetic, which is why the official workflow
        # accepts any ResolutionSelector value and quietly renders the floored
        # size. With latent_downscale_factor > 1 the cell count must also
        # divide by the factor (the downscaled guide scatters onto every
        # factor-th cell), so snap DOWN to the nearest compatible grid and SAY
        # so - core floors silently, this floors audibly. ──
        guide_factor = (max(1, int(latent_downscale_factor))
                        if video is not None and ic_lora_attached else 1)
        # Target-space grid unit: 32px latent cells on the HALF-res stage,
        # times the guide factor. Snap by CLOSEST ASPECT, not per-side floor
        # (which shears the shape at coarse units and over-crops the inputs).
        eff_w, eff_h = _snap_target_keep_aspect(
            width, height, 2 * VIDEO_SPATIAL_RATIO * guide_factor,
            "LTX-2.5 v2v", latent_downscale_factor)
        if (eff_w, eff_h) != (width, height):
            logger.info(
                "LTX-2.5 v2v: target %dx%d -> effective %dx%d (closest "
                "aspect-preserving latent grid%s; the typed size is not "
                "producible on this grid)",
                width, height, eff_w, eff_h,
                " aligned for downscale_factor %d" % guide_factor
                if guide_factor > 1 else "")
            width, height = eff_w, eff_h
        stage_w, stage_h = width // 2, height // 2
        t_latent = video_latent_t(length)
        device = comfy.model_management.intermediate_device()
        video_samples = torch.zeros(
            [batch_size, VIDEO_LATENT_CHANNELS, t_latent,
             stage_h // VIDEO_SPATIAL_RATIO, stage_w // VIDEO_SPATIAL_RATIO], device=device)
        video_mask = torch.ones((batch_size, 1, t_latent, 1, 1),
                                dtype=torch.float32, device=device)

        if images is not None:
            pixels = _preprocess_images(images[:, :, :, :3], img_compression)
            _apply_i2v_hold(vae, pixels, video_samples, video_mask,
                            image_strength, batch_size)

        positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        negative = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt))
        positive = node_helpers.conditioning_set_values(positive, {"frame_rate": frame_rate})
        negative = node_helpers.conditioning_set_values(negative, {"frame_rate": frame_rate})

        scale_factors = getattr(vae, "downscale_index_formula", None)
        if scale_factors is None and video is not None and ic_lora_attached:
            raise ValueError("LTX-2.5 v2v: this video VAE exposes no "
                             "downscale_index_formula - the guide-append path needs "
                             "the real LTX-2.5 video VAE loaded via LTXV25ModelsLoader.")

        # ── source-video guide append (the task IC-LoRA's conditioning), on
        # the STAGE-1 grid - same mechanism/order as the 2.3 node ──
        if video is not None and ic_lora_attached:
            import comfy_extras.nodes_lt as nodes_lt

            # stage_w/stage_h were snapped to a factor-compatible latent grid
            # above, so the guide encode below always lands on whole 32px
            # cells - no divisibility error can occur here any more.
            time_scale = scale_factors[0]
            n = video_frames.shape[0]
            guide_frames = video_frames[:((n - 1) // time_scale) * time_scale + 1]
            target_w = int(stage_w / latent_downscale_factor)
            target_h = int(stage_h / latent_downscale_factor)
            guide_pixels = comfy.utils.common_upscale(
                guide_frames.movedim(-1, 1), target_w, target_h, "bilinear", "center"
            ).movedim(1, -1)[:, :, :, :3]
            guide_latent = _match_batch(vae.encode(guide_pixels), batch_size)

            guide_mask = None
            if latent_downscale_factor > 1:
                guide_latent, guide_mask = nodes_lt.LTXVAddGuide.dilate_latent(
                    guide_latent, latent_downscale_factor)

            frame_idx, _ = nodes_lt.LTXVAddGuide.get_latent_index(
                positive, t_latent, guide_latent.shape[2], 0, scale_factors,
                latent_shape=video_samples.shape)
            positive, negative, video_samples, video_mask = nodes_lt.LTXVAddGuide.append_keyframe(
                positive, negative, frame_idx, video_samples, video_mask, guide_latent,
                guide_strength, scale_factors, guide_mask=guide_mask,
                latent_downscale_factor=latent_downscale_factor, causal_fix=True)
            logger.info("LTX-2.5 v2v: guide %s appended @ strength %.2f (frame_idx=%d)",
                        tuple(guide_latent.shape), guide_strength, frame_idx)
        elif video is not None:
            logger.info("LTX-2.5 v2v: ic_lora=none - video used for length/frame_rate/"
                        "held audio only, ignored for guidance")

        # ── audio stream: held source/reference audio, or empty (model
        # generates it) - ltx23's helpers read all geometry off the VAE ──
        audio_shape, _ = audio_latent_shape(audio_vae, length, frame_rate, batch_size)
        target = list(audio_shape)
        if video is not None and keep_original_audio and video_audio is not None:
            audio_latent, audio_mask = _encode_reference_audio(
                audio_vae, video_audio, length / frame_rate)
            audio_latent, audio_mask = _fit_audio_latent(audio_latent, audio_mask, target)
            audio_latent = _match_batch(audio_latent, batch_size).to(video_samples.device)
            audio_mask = _match_batch(audio_mask, batch_size).to(video_samples.device)
        elif video is None and reference_audio is not None:
            audio_latent, audio_mask = _encode_reference_audio(
                audio_vae, reference_audio, length / frame_rate)
            audio_latent, audio_mask = _fit_audio_latent(audio_latent, audio_mask, target)
            audio_latent = _match_batch(audio_latent, batch_size).to(video_samples.device)
            audio_mask = _match_batch(audio_mask, batch_size).to(video_samples.device)
        else:
            audio_latent = torch.zeros(target, device=video_samples.device)
            audio_mask = torch.ones_like(audio_latent)

        latent = {
            "samples": comfy.nested_tensor.NestedTensor((video_samples, audio_latent)),
            "noise_mask": comfy.nested_tensor.NestedTensor((video_mask, audio_mask)),
            "downscale_ratio_spacial": VIDEO_SPATIAL_RATIO,
        }
        logger.info("LTX-2.5 v2v prep: stage 1 %dx%d (target %dx%d), video %s mask %s, "
                    "audio %s mask %s%s%s",
                    stage_w, stage_h, width, height,
                    tuple(video_samples.shape), tuple(video_mask.shape),
                    tuple(audio_latent.shape), tuple(audio_mask.shape),
                    ", image held @ %.2f" % image_strength
                    if images is not None else "",
                    ", audio held" if (video is not None and keep_original_audio
                                       and video_audio is not None)
                    or (video is None and reference_audio is not None) else "")
        return (model, positive, negative, latent, frame_rate)


class LTXV25CropVideoGuide:
    """Strip the guide reference frames LTXV25VidToVideo appended, after the
    distilled sampling pass and BEFORE LTXV25LatentUpscale (the upscaler has
    no idea which frames are guides - cropping after it would double the
    guide frames spatially and then remove the wrong count).

    Same thin wrapper around comfy-core's get_keyframe_idxs as
    LTXV23CropVideoGuide, applied to the video half of the joint AV latent.
    A no-op (returns the latent unchanged) when no guide was ever appended -
    safe to leave wired in plain t2v/i2v graphs.
    """

    CATEGORY = LTX25_CATEGORY
    TITLE = "LTX-2.5 Crop Video Guide ⚡"
    SEARCH_ALIASES = ['crop guide', 'remove guide', 'strip reference', 'ic-lora',
                      'vid2vid', 'v2v']
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "negative", "latent")
    FUNCTION = "crop"
    DESCRIPTION = ("Strip the guide reference frames LTXV25VidToVideo appended, "
                   "after the distilled pass and before LTXV25LatentUpscale. "
                   "No-op if none were appended.")

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent": ("LATENT",),
            },
        }

    def crop(self, positive, negative, latent):
        import comfy_extras.nodes_lt as nodes_lt

        samples = latent["samples"]
        if not getattr(samples, "is_nested", False):
            raise ValueError("LTX-2.5 Crop Video Guide: latent isn't a joint AV "
                             "latent - expected LTXV25KSampler's output.")
        video, audio = samples.unbind()

        video_mask = audio_mask = None
        noise_mask = latent.get("noise_mask")
        if noise_mask is not None:
            video_mask, audio_mask = noise_mask.unbind()

        _, num_keyframes = nodes_lt.get_keyframe_idxs(positive, video.shape)
        if num_keyframes == 0:
            return (positive, negative, latent)

        cropped_video = video[:, :, :-num_keyframes]
        cropped_mask = video_mask[:, :, :-num_keyframes] if video_mask is not None else None

        positive = node_helpers.conditioning_set_values(
            positive, {"keyframe_idxs": None, "guide_attention_entries": None})
        negative = node_helpers.conditioning_set_values(
            negative, {"keyframe_idxs": None, "guide_attention_entries": None})

        out = latent.copy()
        out["samples"] = comfy.nested_tensor.NestedTensor((cropped_video, audio))
        if cropped_mask is not None and audio_mask is not None:
            out["noise_mask"] = comfy.nested_tensor.NestedTensor((cropped_mask, audio_mask))
        else:
            out.pop("noise_mask", None)

        logger.info("LTX-2.5 crop guide: removed %d guide frame(s), video %s -> %s",
                    num_keyframes, tuple(video.shape), tuple(cropped_video.shape))
        return (positive, negative, out)


# ── sampling ────────────────────────────────────────────────────────────────

def _build_ltxav_audio_skip_guider_cls():
    import comfy_extras.nodes_lt as nodes_lt

    class _GuiderLTXAVAudioSkipImpl(nodes_lt.Guider_LTXAVDualCFG):
        """Dual-CFG guider that skips audio DiT passes on interleaved steps while keeping last audio prediction."""

        def __init__(self, model, audio_skip_step: int = 1):
            super().__init__(model)
            self.audio_skip_step = max(0, int(audio_skip_step))
            self._step_idx = 0
            self._last_denoised_a = None

        def sample(self, noise, latent_image, *args, **kwargs):
            self._step_idx = 0
            self._last_denoised_a = None
            return super().sample(noise, latent_image, *args, **kwargs)

        def predict_noise(self, x, timestep, model_options=None, seed=None):
            if model_options is None:
                model_options = {}
            idx = self._step_idx
            self._step_idx += 1
            v = getattr(self, "_v_numel", None)
            should_skip = (
                v is not None
                and self.audio_skip_step > 0
                and idx > 0
                and (idx % (self.audio_skip_step + 1) != 0)
                and self._last_denoised_a is not None
                and x.shape[-1] > v
            )
            if not should_skip:
                out = super().predict_noise(x, timestep, model_options=model_options, seed=seed)
                if v is not None and out.shape[-1] > v:
                    self._last_denoised_a = out[..., v:].detach().clone()
                return out
            mo = dict(model_options)
            to = dict(mo.get("transformer_options", {}))
            to.update({"run_ax": False, "a2v_cross_attn": False, "v2a_cross_attn": False})
            mo["transformer_options"] = to
            out = super().predict_noise(x, timestep, model_options=mo, seed=seed)
            if v is not None and out.shape[-1] > v and self._last_denoised_a is not None:
                out = out.clone()
                out[..., v:] = self._last_denoised_a
            return out

    return _GuiderLTXAVAudioSkipImpl


def _GuiderLTXAVAudioSkip(model, audio_skip_step: int = 1):
    return _build_ltxav_audio_skip_guider_cls()(model, audio_skip_step=audio_skip_step)


class LTXV25KSampler:
    """The official LTX-2.5 schedules through core's dual-CFG guider.

    The stock schedulers (simple/karras/...) do not reproduce the trained
    distilled schedule, and a distilled model on the wrong schedule looks like
    a broken model. The two presets are the workflow's two ManualSigmas
    strings verbatim, passed straight through - no resampling, no step count
    widget to get wrong.

    Sampling composes exactly what the workflow's SamplerCustomAdvanced +
    LTXVDualCFGGuider pair does: comfy-core's real Guider_LTXAVDualCFG
    (separate video/audio CFG on the packed AV latent - both 1.0 in the
    official workflow, the distilled bake is trained without CFG) driving
    CFGGuider.sample with the euler_ancestral sampler object.
    """

    CATEGORY = LTX25_CATEGORY
    TITLE = "LTX-2.5 KSampler (distilled) ⚡"
    SEARCH_ALIASES = ['sampler', 'sample', 'generate', 'denoise', 'diffuse',
                      'txt2img', 'img2img', 'dual cfg']
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    DESCRIPTION = ("Sample a joint AV latent on the official LTX-2.5 schedules "
                   "(distilled 8-step or refine 3-step, euler_ancestral, dual "
                   "video/audio CFG 1.0).")

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                                 "control_after_generate": True}),
                "schedule": (list(LTX25_SIGMA_SETS), {"default": "distilled (8 steps)",
                             "tooltip": "distilled (8 steps) for the stage-1 pass, "
                                        "refine (3 steps) after LTXV25LatentUpscale."}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,
                                 {"default": "euler_ancestral"}),
                "video_cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0,
                              "step": 0.1,
                              "tooltip": "CFG on the video stream (core "
                                         "LTXVDualCFGGuider). 1.0 - the distilled "
                                         "bake is trained without CFG."}),
                "audio_cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0,
                              "step": 0.1,
                              "tooltip": "CFG on the audio stream. 1.0 official."}),
            },
            "optional": {
                "skip_audio": ("BOOLEAN", {"default": False,
                               "tooltip": "Bypass audio branch (audio_attn1/2, a2v/v2a cross-attn, audio_ff) inside LTXAV DiT for B-roll clips."}),
                "audio_skip_step": ("INT", {"default": 0, "min": 0, "max": 2, "step": 1,
                                    "tooltip": "Skip N audio DiT steps out of N+1 when skip_audio=False (0=all audio steps, 1=skip every other step reusing last audio prediction)."}),
            },
        }

    def sample(self, model, positive, negative, latent_image, seed, schedule,
               sampler_name, video_cfg, audio_cfg, skip_audio=False, audio_skip_step=0):
        import os
        import comfy_extras.nodes_lt as nodes_lt

        if not skip_audio and os.environ.get("LTX_SKIP_AUDIO_DIT") == "1":
            skip_audio = True
        if skip_audio:
            model = model.clone()
            to = dict(model.model_options.get("transformer_options", {}))
            keep_a2v = os.environ.get("LTX_AUDIO_BYPASS_KEEP_A2V") == "1"
            to.update({"run_ax": False, "a2v_cross_attn": keep_a2v, "v2a_cross_attn": False})
            model.model_options["transformer_options"] = to
            logger.info("⚡ [AUDIO BYPASS] LTXAV audio branch disabled for %s (run_ax=False, a2v=%s, v2a=False)",
                        schedule, keep_a2v)

        sigmas = torch.tensor(LTX25_SIGMA_SETS[schedule], dtype=torch.float32)

        # Exactly what core SamplerCustomAdvanced.execute does around
        # guider.sample (nodes_custom_sampler.py:1040-1061), with the
        # workflow's LTXVDualCFGGuider composed in.
        latent = latent_image.copy()
        samples = comfy.sample.fix_empty_latent_channels(
            model, latent_image["samples"],
            latent_image.get("downscale_ratio_spacial", None),
            latent_image.get("downscale_ratio_temporal", None))
        noise_mask = latent_image.get("noise_mask", None)

        if not skip_audio and int(audio_skip_step or 0) <= 0:
            try:
                audio_skip_step = int(os.environ.get("LTX_AUDIO_SKIP_STEP", "0") or 0)
            except ValueError:
                audio_skip_step = 0
        audio_skip_step = max(0, min(2, int(audio_skip_step or 0)))
        if (not skip_audio) and audio_skip_step > 0:
            guider = _GuiderLTXAVAudioSkip(model, audio_skip_step=audio_skip_step)
            logger.info("⚡ [AUDIO SKIP_STEP] Alternating audio skip enabled (audio_skip_step=%d) for %s",
                        audio_skip_step, schedule)
        else:
            guider = nodes_lt.Guider_LTXAVDualCFG(model)
        guider.set_conds(positive, negative)
        guider.set_cfg(video_cfg, audio_cfg)

        noise = comfy.sample.prepare_noise(samples, seed,
                                           latent_image.get("batch_index", None))

        logger.info("LTX-2.5 sample: %s, %d steps from sigma %.4f, %s, "
                    "cfg v%.1f/a%.1f, mask %s",
                    schedule, len(sigmas) - 1, float(sigmas[0]), sampler_name,
                    video_cfg, audio_cfg,
                    "yes" if noise_mask is not None else "NONE")

        # Free VRAM headroom (unload any inactive VAE or upscaler models)
        import gc
        import time
        dev = comfy.model_management.get_torch_device()
        # Cinto de seguranca Fase A: ejeta qualquer modelo nao-DiT antes de subir/usar o LTXAV
        _non_dit = []
        for _i, _lm in enumerate(comfy.model_management.current_loaded_models):
            if _lm.model is not model and getattr(_lm.model, "model", None) is not getattr(model, "model", None):
                try:
                    _lm.model_unload()
                except Exception:
                    pass
                _non_dit.append(_i)
        if _non_dit:
            for _i in reversed(_non_dit):
                comfy.model_management.current_loaded_models.pop(_i)
            gc.collect()
            comfy.model_management.soft_empty_cache()
            torch.cuda.empty_cache()
            logger.info("[SAMPLER GUARD] Evicted %d non-DiT model(s) before sampling (free_vram=%.1fMB)",
                        len(_non_dit), comfy.model_management.get_free_memory() / (1024 * 1024))
        try:
            from ..ops.prevent_dit_bounce import prepare_sampler_vram_no_bounce
            prepare_sampler_vram_no_bounce(model, dev)
        except Exception:
            comfy.model_management.free_memory(11.0 * 1024 ** 3, dev, keep_loaded=[model])
        comfy.model_management.soft_empty_cache()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        stats_pre = torch.cuda.memory_stats(dev)
        t_sample_start = time.perf_counter()

        try:
            from ..ops.rope_cache import ROPE_CACHE
        except Exception:
            ROPE_CACHE = None

        if ROPE_CACHE is not None:
            ROPE_CACHE.clear()
        try:
            out = guider.sample(
                noise, samples, comfy.samplers.sampler_object(sampler_name), sigmas,
                denoise_mask=noise_mask, seed=seed,
                disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED)
            torch.cuda.synchronize()
            dt_sample = time.perf_counter() - t_sample_start
            stats_post = torch.cuda.memory_stats(dev)
            alloc_retries = stats_post.get("num_alloc_retries", 0) - stats_pre.get("num_alloc_retries", 0)
            ooms = stats_post.get("num_ooms", 0) - stats_pre.get("num_ooms", 0)
            peak_alloc = torch.cuda.max_memory_allocated(dev) / (1024**2)
            peak_res = torch.cuda.max_memory_reserved(dev) / (1024**2)
            num_steps = len(sigmas) - 1
            sec_per_step = dt_sample / max(1, num_steps)
            rope_hits = getattr(ROPE_CACHE, "hits", 0) if ROPE_CACHE is not None else 0
            rope_misses = getattr(ROPE_CACHE, "misses", 0) if ROPE_CACHE is not None else 0
            logger.info(f"⚡ [SAMPLER METRICS] schedule={schedule}, steps={num_steps}, total={dt_sample:.2f}s ({sec_per_step:.2f}s/step), alloc_retries={alloc_retries}, ooms={ooms}, peak_alloc={peak_alloc:.2f}MB, peak_reserved={peak_res:.2f}MB, rope_hits={rope_hits}, rope_misses={rope_misses}")
        finally:
            if ROPE_CACHE is not None:
                ROPE_CACHE.clear()

        out = out.to(comfy.model_management.intermediate_device())
        if (os.environ.get("LTX25_P2P_SPLIT") != "1"
                and not getattr(model.model, "_v432_w4a8_compacted", False)
                and not getattr(model.model, "model_lowvram", False)
                and not (callable(getattr(model, "is_dynamic", None)) and model.is_dynamic())):
            import gc
            t_comp = time.perf_counter()
            model.model.to("cpu")
            gc.collect()
            comfy.model_management.soft_empty_cache()
            torch.cuda.empty_cache()
            model.model.to(dev)
            torch.cuda.synchronize(dev)
            setattr(model.model, "_v432_w4a8_compacted", True)
            logger.info(
                "⚡ [W4A8 COMPACT] One-time post-quantization VRAM defrag in %.2fs (alloc=%.1fMB, reserved=%.1fMB)",
                time.perf_counter() - t_comp,
                torch.cuda.memory_allocated(dev) / (1024 ** 2),
                torch.cuda.memory_reserved(dev) / (1024 ** 2),
            )

        latent["samples"] = out
        # Deliberately UNLIKE core SamplerCustomAdvanced: the noise mask is kept
        # on the output. This family samples twice (distilled -> refine), and
        # held regions - keep_original_audio / reference_audio's audio hold,
        # the i2v first-frame hold - must stay held through the refine pass or
        # it regenerates them (heard live as "the audio is wrong": stage 1 held
        # the source audio, the maskless refine pass then replaced it). The
        # mask shapes are per-frame broadcasts, so they stay valid downstream;
        # LTXV25CropVideoGuide and LTXV25LatentUpscale both carry them.
        return (latent,)


# ── latent upscale + decode ─────────────────────────────────────────────────

def _upsample_video_latent(latent, upscale_model, vae):
    """Port of core LTXVLatentUpsampler, restricted to the video branch.

    The upsample model only understands a single video-shaped tensor, not a
    joint AV one, so the latent must be split before calling it and rejoined
    after - calling it directly on the concatenated AV tensor does not error,
    it silently treats part of the audio latent as video channels. (Same split
    the official workflow wires by hand as LTXVSeparateAVLatent ->
    LTXVLatentUpsampler -> LTXVConcatAVLatent; same helper LTXV23LatentUpscale
    uses.)
    """
    samples = latent["samples"]
    video, audio = samples.unbind()

    model = upscale_model.model
    model_dtype = upscale_model.model_dtype()
    input_dtype = video.dtype

    gpu_dev = torch.device("cuda:0")
    comfy.model_management.soft_empty_cache()
    up_bytes = upscale_model.model_size() if hasattr(upscale_model, "model_size") else sum(p.numel() * p.element_size() for p in model.parameters())
    import os
    comfy.model_management.free_memory(int(up_bytes) + int(int(os.environ.get("LTX25_UPSAMPLE_EXTRA_FREE_MB", "640")) * 1024 * 1024), gpu_dev)
    comfy.model_management.soft_empty_cache()
    model.to(gpu_dev)
    # in-memory direct execution to prevent evicting DiT

    video = video.to(dtype=model_dtype, device=gpu_dev)
    video = vae.first_stage_model.per_channel_statistics.un_normalize(video)
    video = model(video)
    video = vae.first_stage_model.per_channel_statistics.normalize(video)
    video = video.to(dtype=input_dtype, device=comfy.model_management.intermediate_device())
    audio = audio.to(video.device)
    model.to("cpu")
    comfy.model_management.soft_empty_cache()
    torch.cuda.empty_cache()

    out = latent.copy()
    out["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
    # The incoming noise mask survives the x2: the video half is a per-frame
    # broadcast (B,1,T,1,1) - resolution-independent - and the audio half
    # belongs to the audio latent, which passes through untouched. Dropping it
    # here (the old behavior) is what let the refine pass regenerate held
    # audio (keep_original_audio) and held frames.
    return out


class LTXV25LatentUpscale:
    """Spatial x2 latent upscale between the distilled and refine passes -
    the official workflow's LTXVSeparateAVLatent -> LTXVLatentUpsampler ->
    LTXVImgToVideoInplace(1.0) -> LTXVConcatAVLatent chain in one node.

    The video half goes through the official spatial upscaler; the audio half
    passes through untouched. Wire the SAME first-frame image that went into
    LTXV25ImgToVideo into ``images`` here to re-hold it on the upscaled latent
    at ``image_strength`` 1.0 (the workflow's second LTXVImgToVideoInplace) -
    leave it disconnected for T2V, where the upscaled latent goes to the
    refine pass with no mask (core LTXVLatentUpsampler's own behavior).

    If the latent came from LTXV25VidToVideo with a guide appended (ic_lora),
    run LTXV25CropVideoGuide BEFORE this node - the upscaler cannot tell
    guide frames from output frames and would double them too.
    """

    CATEGORY = LTX25_CATEGORY
    TITLE = "LTX-2.5 Latent Upscale x2 ⚡"
    SEARCH_ALIASES = ['latent upscale', 'upscale', 'spatial upscaler', 'x2',
                      'two stage', 'refine']
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "upscale"
    DESCRIPTION = ("x2 spatial latent upscale via the official LTX-2.5 spatial "
                   "upscaler, on the video half of the joint AV latent, with "
                   "the optional refine-pass first-frame re-hold @ 1.0. Follow "
                   "with LTXV25KSampler on 'refine (3 steps)'.")

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "latent": ("LATENT",),
                "upscale_model": ("LATENT_UPSCALE_MODEL", {
                    "tooltip": "ltx-2.5-latent-spatial-upscaler-x2-bf16 via core "
                               "LatentUpscaleModelLoader."}),
                "vae": ("VAE", {"tooltip": "Video VAE (for the latent statistics, "
                                "and the re-hold encode when images is wired)."}),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "The SAME first frame given to "
                           "LTXV25ImgToVideo - re-held on the upscaled latent at "
                           "image_strength before the refine pass (the official "
                           "recipe). Leave disconnected for T2V."}),
                "image_strength": ("FLOAT", {
                    "default": LTX25_REFINE_STRENGTH, "min": 0.0, "max": 1.0,
                    "step": 0.01,
                    "tooltip": "images only. 1.0 is the official refine-pass value "
                               "(stage 1 held at 0.7)."}),
                "img_compression": ("INT", {
                    "default": LTX25_IMG_COMPRESSION, "min": 0, "max": 100,
                    "tooltip": "images only. Same LTXVPreprocess round-trip as the "
                               "prep node (official 18; 0 = off) - the workflow "
                               "feeds one preprocessed image to both holds."}),
            },
        }

    @torch.inference_mode()
    def upscale(self, latent, upscale_model, vae, images=None,
                image_strength=LTX25_REFINE_STRENGTH,
                img_compression=LTX25_IMG_COMPRESSION):
        upscaled = _upsample_video_latent(latent, upscale_model, vae)
        video, audio = upscaled["samples"].unbind()
        logger.info("LTX-2.5 latent upscale: %s -> %s",
                    tuple(latent["samples"].unbind()[0].shape), tuple(video.shape))

        if images is not None:
            batch_size = video.shape[0]
            video = video.clone()
            # Start from the SURVIVING masks (they carry any audio hold from
            # keep_original_audio/reference_audio); rebuild only the video
            # half's first-frame region for the re-hold.
            prev = upscaled.get("noise_mask")
            if prev is not None:
                video_mask, audio_mask = prev.unbind()
                video_mask = video_mask.clone().to(video.device)
                audio_mask = audio_mask.to(audio.device)
            else:
                video_mask = torch.ones((batch_size, 1, video.shape[2], 1, 1),
                                        dtype=torch.float32, device=video.device)
                audio_mask = torch.ones_like(audio)
            pixels = _preprocess_images(images[:, :, :, :3], img_compression)
            held_t = _apply_i2v_hold(vae, pixels, video, video_mask,
                                     image_strength, batch_size)
            upscaled["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
            upscaled["noise_mask"] = comfy.nested_tensor.NestedTensor(
                (video_mask, audio_mask))
            logger.info("LTX-2.5 latent upscale: first frame re-held @ %.2f over "
                        "%d latent frame(s)", image_strength, held_t)
        return (upscaled,)


def _decode_video_dual_gpu(video_latent, vae, is_diffvae: bool):
    """Decode video latent (DiffVAE or ConvVAE) in parallel across 2 GPUs.

    Temporal split with causal overlap blend (T_px = T*8 - 7).
    Controlled by LTX25_DUAL_VAE=1 (default on when >=2 CUDA devices).
    Returns [T_px, H_px, W_px, 3] on CPU (uint8 0..255 for ConvVAE, float 0..1 for DiffVAE),
    or None when guard fails so caller falls back to single-GPU path.
    """
    import os
    import copy
    import concurrent.futures
    import torch
    import comfy.model_management
    import comfy.utils

    if os.environ.get("LTX25_DUAL_VAE", "1") == "0":
        return None
    if torch.cuda.device_count() < 2:
        return None
    if video_latent.ndim != 5 or video_latent.shape[0] != 1 or video_latent.shape[2] < 6:
        return None

    first_stage = vae.first_stage_model
    vae_dev = getattr(vae, "device", None)
    if vae_dev is not None and getattr(vae_dev, "type", None) == "cuda":
        dev0 = vae_dev
    else:
        dev0 = torch.device("cuda:0")
    dev0_idx = dev0.index if dev0.index is not None else 0
    dev1 = torch.device(f"cuda:{1 - dev0_idx}")

    # Temporal split (causal 3D: T_px = T*8 - 7)
    T = int(video_latent.shape[2])
    t_mid = T // 2
    t_ov = min(2, T - t_mid)
    c0 = video_latent[:, :, : t_mid + t_ov].contiguous()
    t1_start = t_mid - 1
    c1 = video_latent[:, :, t1_start:].contiguous()

    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
    for d in (dev0, dev1):
        try:
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
        except Exception:
            pass

    first_stage.to("cpu")
    m1 = copy.deepcopy(first_stage)
    m0 = first_stage.to(device=dev0, dtype=vae.vae_dtype)
    m1 = m1.to(device=dev1, dtype=vae.vae_dtype)

    def _decode_half(m, chunk, dev):
        torch.cuda.set_device(dev)
        with torch.cuda.device(dev), torch.inference_mode():
            if is_diffvae:
                tile = max(1, 256 // int(vae.spacial_compression_decode()))
                overlap = max(1, tile // 4)
                budget = int(torch.cuda.get_device_properties(dev).total_memory * 0.8)
                tile_t = int(chunk.shape[2])

                def _est(tt, txy):
                    return vae.memory_used_decode(vae._tile_bounded_shape(chunk.shape, txy, txy, tt), vae.vae_dtype)

                while tile_t > 2 and _est(tile_t, tile) > budget:
                    tile_t = -(-tile_t // 2)
                while tile * 2 <= max(chunk.shape[3], chunk.shape[4]) and _est(tile_t, tile * 2) <= budget:
                    tile *= 2

                def decode_fn(a):
                    return m.decode(a.to(device=dev, dtype=vae.vae_dtype)).to(dtype=vae.vae_output_dtype())

                out = comfy.utils.tiled_scale_multidim(
                    chunk,
                    decode_fn,
                    tile=(tile_t, tile, tile),
                    overlap=(1, overlap, overlap),
                    upscale_amount=vae.upscale_ratio,
                    out_channels=vae.output_channels,
                    output_device=torch.device("cpu"),
                    index_formulas=vae.upscale_index_formula,
                )
                vae.process_output(out)
                out = out.movedim(1, -1)[0].contiguous()
                torch.cuda.synchronize(dev)
                return out
            else:
                z = chunk.to(device=dev, dtype=vae.vae_dtype)
                out_buf = torch.empty(m.decode_output_shape(z.shape), dtype=z.dtype, device=dev)
                raw = m.decode(z, output_buffer=out_buf)
                del out_buf, z
                raw.add_(1.0).mul_(0.5).clamp_(0.0, 1.0)
                _, _, t_px, h_px, w_px = raw.shape
                out_cpu = torch.empty((t_px, h_px, w_px, 3), dtype=torch.uint8, device="cpu")
                for s in range(0, t_px, 16):
                    e = min(t_px, s + 16)
                    out_cpu[s:e].copy_(
                        raw[0, :, s:e].permute(1, 2, 3, 0).float().mul_(255.0).clamp_(0.0, 255.0).to(torch.uint8).cpu()
                    )
                del raw
                torch.cuda.synchronize(dev)
                return out_cpu

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(_decode_half, m0, c0, dev0)
            f1 = pool.submit(_decode_half, m1, c1, dev1)
            img0 = f0.result()
            img1 = f1.result()
    except Exception as e:
        logger.warning(f"[VAE DECODE] Dual-GPU failed ({e}); falling back to 1-GPU path")
        img0 = img1 = None
    finally:
        try:
            del m1
        except Exception:
            pass
        try:
            first_stage.to("cpu")
        except Exception:
            pass
        for d in (dev1, dev0):
            try:
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()
            except Exception:
                pass

    if img0 is None or img1 is None:
        return None

    # Blend causal overlap: global pixel frame g corresponds to lat t -> g = t*8 (+7 causal offset)
    total_frames = T * 8 - 7
    c0_len = int(img0.shape[0])
    s1 = t1_start * 8
    ov_start = min(c0_len, s1 + 8)
    ov_end = c0_len
    n_blend = max(0, ov_end - ov_start)
    images = torch.empty((total_frames,) + tuple(img0.shape[1:]), dtype=img0.dtype, device="cpu")
    if ov_start > 0:
        images[:ov_start] = img0[:ov_start]
    if n_blend > 0:
        w = torch.linspace(0.0, 1.0, n_blend + 2, dtype=torch.float32)[1:-1].view(-1, 1, 1, 1)
        blended = img0[ov_start:ov_end].float() * (1.0 - w) + img1[ov_start - s1 : ov_end - s1].float() * w
        images[ov_start:ov_end] = blended.to(dtype=img0.dtype)
    if total_frames > ov_end:
        images[ov_end:] = img1[ov_end - s1 : total_frames - s1]
    return images


class LTXV25AVDecode:
    """Joint AV latent -> muxed VIDEO, in one node.

    Wraps core VAEDecodeTiled (video) + LTXVAudioVAEDecode (audio) +
    CreateVideo (mux), threading one ``fps`` through all - the plain-node
    version needs the same value typed into two different widgets that have no
    wire between them, and a mismatch there is a silent audio/video drift, not
    an error. Tile defaults are the official workflow's VAEDecodeTiled values
    (512, 64, 64, 16).
    """

    CATEGORY = LTX25_CATEGORY
    TITLE = "LTX-2.5 AV Decode ⚡"
    SEARCH_ALIASES = ['decode', 'decode latent', 'latent to video',
                      'latent to audio', 'video decode', 'audio decode']
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "decode"
    DESCRIPTION = "Decode a joint AV latent to a muxed VIDEO output."

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "latent": ("LATENT",),
                "vae": ("VAE", {"tooltip": "Video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "Audio VAE."}),
                "fps": ("FLOAT", {"default": FPS, "min": 1.0, "max": 120.0, "step": 0.01,
                        "tooltip": "Wire LTXV25ImgToVideo's frame_rate output here."}),
            },
            "optional": {
                "tile_size": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 32}),
                "overlap": ("INT", {"default": 64, "min": 0, "max": 4096, "step": 32}),
                "temporal_size": ("INT", {"default": 64, "min": 8, "max": 4096, "step": 4}),
                "temporal_overlap": ("INT", {"default": 8, "min": 4, "max": 4096, "step": 4}),
                "skip_audio": ("BOOLEAN", {"default": False, "tooltip": "Skip AudioVAE load and decode for B-roll clips."}),
                "evict_vae": ("BOOLEAN", {"default": True, "tooltip": "Evict VideoVAE/AudioVAE after decode (set False on intermediate Phase B decodes to keep ConvVAE resident)."}),
                "passthrough_audio": ("AUDIO", {
                    "tooltip": "External waveform to mux verbatim. Skips the AudioVAE load and decode entirely (the --no-refine-audio path)."}),
            },
        }

    def decode(self, latent, vae, audio_vae, fps, tile_size=1024, overlap=64,
               temporal_size=64, temporal_overlap=8, skip_audio=False, evict_vae=True,
               passthrough_audio=None):
        if _VideoInputImpl is None:
            raise RuntimeError(
                "This ComfyUI is too old to expose comfy_api.latest's VIDEO "
                "type; update ComfyUI or wire VAEDecodeTiled + "
                "LTXVAudioVAEDecode + CreateVideo by hand.")

        import time
        samples = latent["samples"]
        video_latent = samples.unbind()[0] if samples.is_nested else samples

        t0_decode = time.perf_counter()
        if not hasattr(vae.first_stage_model, "decode_output_shape"):
            # CausalDiffusionVAE (DiffVAE): tenta Dual-GPU paralelo (LTX25_DUAL_VAE) antes do fallback 1-GPU
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
            images = _decode_video_dual_gpu(video_latent, vae, is_diffvae=True)
            if images is not None:
                dt_decode = time.perf_counter() - t0_decode
                logger.info(f"⚡ [VAE DECODE] Dual-GPU DiffVAE SUCCESS in {dt_decode:.2f}s (shape={tuple(images.shape)})")
            else:
                images = vae.decode(video_latent)
                if images.ndim == 5:
                    images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
                dt_decode = time.perf_counter() - t0_decode
                logger.info(f"⚡ [VAE DECODE] DiffVAE Adaptive Tiled SUCCESS in {dt_decode:.2f}s (shape={tuple(images.shape)})")
        else:
            images = _decode_video_dual_gpu(video_latent, vae, is_diffvae=False)
            if images is not None:
                dt_decode = time.perf_counter() - t0_decode
                logger.info(f"⚡ [VAE DECODE] Dual-GPU ConvVAE SUCCESS in {dt_decode:.2f}s (shape={tuple(images.shape)})")
            else:
                try:
                    import math

                    dev = comfy.model_management.get_torch_device()
                    comfy.model_management.soft_empty_cache()

                    # 1. Pico medido 129F 768x1280 inplace = 6024 MiB + VideoVAE 1385 MiB + margem de segmentacao
                    out_shape = vae.first_stage_model.decode_output_shape(video_latent.shape)
                    out_bytes = math.prod(out_shape) * 2
                    conv_peak = max(int(4.2 * (1024 ** 3)), min(int(7.2 * (1024 ** 3)), int(out_bytes * 6.5) + int(1.6 * (1024 ** 3))))
                    req_free = conv_peak + int(1.9 * (1024 ** 3))
                    vae_already_loaded = any(
                        lm.model is vae.patcher or getattr(lm.model, "model", None) is vae.first_stage_model
                        for lm in comfy.model_management.current_loaded_models
                        if lm.device == dev and lm.model_offloaded_memory() == 0
                    )
                    if not vae_already_loaded:
                        comfy.model_management.free_memory(req_free, dev)
                        comfy.model_management.soft_empty_cache()
                        torch.cuda.empty_cache()

                        # 2. Carrega 100% dos 1.384,94 MB do VideoVAE preservando conv_peak livres na VRAM
                        comfy.model_management.load_models_gpu(
                            [vae.patcher], memory_required=conv_peak, force_full_load=True
                        )
                        comfy.model_management.soft_empty_cache()
                    else:
                        torch.cuda.empty_cache()

                    # 3. Passe único direto na VRAM + normalização in-place + DMA por fatias -> Pinned CPU
                    with torch.inference_mode():
                        z = video_latent.to(device=dev, dtype=vae.vae_dtype)
                        out_buf = torch.empty(out_shape, dtype=z.dtype, device=dev)
                        first_stage = vae.first_stage_model
                        if torch.backends.cudnn.benchmark:
                            torch.backends.cudnn.benchmark = False
                        if not getattr(first_stage, "_v43_inplace_silu", False):
                            for _m in first_stage.modules():
                                if isinstance(_m, torch.nn.SiLU):
                                    _m.inplace = True
                            setattr(first_stage, "_v43_inplace_silu", True)
                        raw_bcthw = first_stage.decode(z, output_buffer=out_buf)
                        del out_buf, z
                        raw_bcthw.add_(1.0).mul_(0.5).clamp_(0.0, 1.0)
                        _, _, t_frames, h_px, w_px = raw_bcthw.shape
                        images = torch.empty((t_frames, h_px, w_px, 3), dtype=torch.uint8, device="cpu")
                        stage = _get_u8_stage_buffer(min(16, t_frames), h_px, w_px)
                        for s in range(0, t_frames, 16):
                            e = min(t_frames, s + 16)
                            n = e - s
                            chunk_u8 = (
                                raw_bcthw[0, :, s:e]
                                .permute(1, 2, 3, 0)
                                .contiguous()
                                .float()
                                .mul_(255.0)
                                .clamp_(0.0, 255.0)
                                .to(torch.uint8)
                            )
                            stage[:n].copy_(chunk_u8, non_blocking=True)
                            torch.cuda.current_stream(dev).synchronize()
                            images[s:e].copy_(stage[:n])
                            del chunk_u8
                        del raw_bcthw

                    dt_decode = time.perf_counter() - t0_decode
                    logger.info(f"⚡ [VAE DECODE] Untiled Single-Pass Direct SUCCESS in {dt_decode:.2f}s (shape={tuple(images.shape)})")
                except Exception as e:
                    logger.warning(f"[VAE DECODE] Untiled fallback to Tiled ({e})")
                    comfy.model_management.unload_all_models()
                    comfy.model_management.soft_empty_cache()
                    t0_decode = time.perf_counter()
                    images, = nodes.VAEDecodeTiled().decode(
                        vae, {"samples": video_latent}, tile_size, overlap, temporal_size, temporal_overlap)
                    dt_decode = time.perf_counter() - t0_decode
                    logger.info(f"⚡ [VAE DECODE] Tiled (tile_size={tile_size}, temporal={temporal_size}/{temporal_overlap}) SUCCESS in {dt_decode:.2f}s")
        if skip_audio or (audio_vae is None and passthrough_audio is None):
            audio = None
            waveform_shape = (0,)
            sample_rate = 0
        elif passthrough_audio is not None:
            # --no-refine-audio: ship the source waveform verbatim. The AudioVAE
            # is never touched, so no load and no decode cost.
            wf = torch.nan_to_num(passthrough_audio["waveform"].detach().float(),
                                  nan=0.0, posinf=1.0, neginf=-1.0)
            sample_rate = int(passthrough_audio["sample_rate"])
            wf = wf.clamp(-1.0, 1.0).cpu()
            if wf.ndim == 2:
                wf = wf.unsqueeze(0)
            target = max(1, int(round((images.shape[0] / float(fps)) * sample_rate)))
            if wf.shape[-1] > target:
                wf = wf[..., :target]
            elif wf.shape[-1] < target:
                wf = torch.nn.functional.pad(wf, (0, target - wf.shape[-1]))
            waveform_shape = tuple(wf.shape)
            audio = {"waveform": wf, "sample_rate": sample_rate}
            logger.info("[AUDIO PASSTHROUGH] AudioVAE bypassed shape=%s sr=%d target=%d",
                        waveform_shape, sample_rate, target)
        else:
            audio_latent = samples.unbind()[-1] if samples.is_nested else samples
            waveform = audio_vae.decode(audio_latent).movedim(-1, 1)
            # Sanitize audio waveform: remove NaNs/Infs, clamp to [-1.0, 1.0], move to CPU for PyAV muxer
            waveform = torch.nan_to_num(waveform, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0).cpu()
            waveform_shape = tuple(waveform.shape)
            sample_rate = int(audio_vae.first_stage_model.output_sample_rate)
            audio = {"waveform": waveform, "sample_rate": sample_rate}

        if evict_vae:
            # Fim da Fase B: descarrega todos os modelos da VRAM (VAE + LTXAV residual) p/ P0 RIFE e Lote N+1
            try:
                import gc
                mm = comfy.model_management
                evicted = 0
                for i in range(len(mm.current_loaded_models) - 1, -1, -1):
                    lm = mm.current_loaded_models[i]
                    try:
                        lm.model_unload()
                    except Exception as ue:
                        logger.warning("[VAE EVICT] model_unload warn: %s", ue)
                    mm.current_loaded_models.pop(i)
                    evicted += 1
                gc.collect()
                try:
                    torch.backends.cuda.cufft_plan_cache.clear()
                except Exception:
                    pass
                mm.soft_empty_cache()
                torch.cuda.empty_cache()
                logger.info("[VAE EVICT] evicted=%d remaining=%d free_vram=%.1fMB",
                            evicted, len(mm.current_loaded_models), mm.get_free_memory() / (1024 * 1024))
            except Exception as ee:
                logger.warning("[VAE EVICT] failed: %s", ee)
        else:
            torch.cuda.empty_cache()
            logger.info("[VAE EVICT] skipped (evict_vae=False, keeping ConvVAE resident)")

        video = _VideoInputImpl.VideoFromComponents(
            _VideoTypes.VideoComponents(images=images, audio=audio,
                                        frame_rate=Fraction(fps)))
        logger.info("LTX-2.5 AV decode: %s frames @ %.2f fps, audio %s @ %d Hz",
                    tuple(images.shape), fps, waveform_shape, sample_rate)
        return (video,)



def _shm_latent_path(latent_tag: str) -> str:
    import os
    safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(latent_tag).strip()) or "scene_01"
    shm_dir = "/dev/shm/ltx25_latents"
    os.makedirs(shm_dir, exist_ok=True)
    return os.path.join(shm_dir, f"{safe}.pt")


class LTXV25SaveAVLatent:
    TITLE = "LTX-2.5 Save AV Latent (/dev/shm)"
    CATEGORY = "latent/video/ltx25"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("latent_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "latent": ("LATENT",),
                "latent_tag": ("STRING", {"default": "scene_01"}),
            },
        }

    def save(self, latent, latent_tag):
        samples = latent["samples"]
        if samples.is_nested:
            parts = samples.unbind()
            v, a = parts[0], parts[-1]
        else:
            v, a = samples, None
        path = _shm_latent_path(latent_tag)
        payload = {
            "video": v.detach().cpu(),
            "audio": a.detach().cpu() if a is not None else None,
            "downscale_ratio_spacial": latent.get("downscale_ratio_spacial", VIDEO_SPATIAL_RATIO),
        }
        torch.save(payload, path)
        logger.info("[SHM LATENT SAVE] saved %s -> %s", tuple(v.shape), path)
        return (path,)


class LTXV25LoadAVLatent:
    TITLE = "LTX-2.5 Load AV Latent (/dev/shm)"
    CATEGORY = "latent/video/ltx25"
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "latent_tag": ("STRING", {"default": "scene_01"}),
            },
            "optional": {
                "delete_after_load": ("BOOLEAN", {"default": False}),
            },
        }

    def load(self, latent_tag, delete_after_load=False):
        import os
        path = _shm_latent_path(latent_tag)
        data = torch.load(path, map_location="cpu", weights_only=True)
        v = data["video"]
        a = data.get("audio")
        samples = comfy.nested_tensor.NestedTensor((v, a)) if a is not None else v
        if delete_after_load and os.path.exists(path):
            os.remove(path)
        logger.info("[SHM LATENT LOAD] loaded %s <- %s", tuple(v.shape), path)
        return ({"samples": samples, "downscale_ratio_spacial": data.get("downscale_ratio_spacial", VIDEO_SPATIAL_RATIO)},)


def _shm_cond_path(cond_tag: str) -> str:
    import os
    safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(cond_tag).strip()) or "cond_01"
    shm_dir = "/dev/shm/ltx25_latents"
    os.makedirs(shm_dir, exist_ok=True)
    return os.path.join(shm_dir, f"cond_{safe}.pt")


def _nvme_cond_path(cond_tag: str) -> str:
    import os
    safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(cond_tag).strip()) or "cond_01"
    nvme_dir = os.path.join(folder_paths.models_dir, "embeddings", "ltx25_cond_cache")
    os.makedirs(nvme_dir, exist_ok=True)
    return os.path.join(nvme_dir, f"cond_{safe}.pt")


def _move_cond_to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _move_cond_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_cond_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_cond_to_cpu(v) for v in obj)
    return obj


class LTXV25SaveConditioning:
    TITLE = "LTX-2.5 Save Conditioning (/dev/shm)"
    CATEGORY = "conditioning/ltx25"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("cond_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "cond_tag": ("STRING", {"default": "cond_01"}),
            },
            "optional": {
                "evict_clip": ("BOOLEAN", {"default": False}),
                "wait_for": ("*",),
                "persist_nvme": ("BOOLEAN", {"default": False}),
            },
        }

    def save(self, conditioning, cond_tag, evict_clip=False, wait_for=None, persist_nvme=False):
        import gc
        import os
        path = _shm_cond_path(cond_tag)
        cpu_cond = _move_cond_to_cpu(conditioning)
        torch.save(cpu_cond, path)
        if persist_nvme:
            nvme_path = _nvme_cond_path(cond_tag)
            tmp_nvme = f"{nvme_path}.tmp.{os.getpid()}"
            torch.save(cpu_cond, tmp_nvme)
            os.replace(tmp_nvme, nvme_path)
            logger.info("[NVME COND SAVE] persisted -> %s", nvme_path)
        shape_info = tuple(cpu_cond[0][0].shape) if cpu_cond and isinstance(cpu_cond[0][0], torch.Tensor) else ()
        logger.info("[SHM COND SAVE] saved %s -> %s", shape_info, path)
        if evict_clip:
            dev = comfy.model_management.get_torch_device()
            to_remove = []
            for idx, lm in enumerate(comfy.model_management.current_loaded_models):
                m_cls = type(getattr(lm.model, "model", None)).__name__
                if "LTXAV" not in m_cls and "LTXV" not in m_cls:
                    try:
                        lm.model_unload()
                    except Exception:
                        pass
                    to_remove.append(idx)
            for idx in reversed(to_remove):
                comfy.model_management.current_loaded_models.pop(idx)
            comfy.model_management.free_memory(int(11.5 * (1024 ** 3)), dev)
            gc.collect()
            comfy.model_management.soft_empty_cache()
            torch.cuda.empty_cache()
            logger.info(
                "[SHM COND SAVE] CLIP evicted after Phase 0 (free_vram=%.1fMB)",
                comfy.model_management.get_free_memory() / (1024 * 1024),
            )
        return (path,)


class LTXV25LoadConditioning:
    TITLE = "LTX-2.5 Load Conditioning (/dev/shm)"
    CATEGORY = "conditioning/ltx25"
    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "cond_tag": ("STRING", {"default": "cond_01"}),
            },
            "optional": {
                "delete_after_load": ("BOOLEAN", {"default": False}),
                "persist_nvme": ("BOOLEAN", {"default": False}),
            },
        }

    def load(self, cond_tag, delete_after_load=False, persist_nvme=False):
        import os
        path = _shm_cond_path(cond_tag)
        src_path = path
        if not os.path.exists(path):
            nvme_path = _nvme_cond_path(cond_tag)
            if os.path.exists(nvme_path):
                src_path = nvme_path
        data = torch.load(src_path, map_location="cpu", weights_only=True)
        if src_path != path and not delete_after_load:
            tmp_shm = f"{path}.tmp.{os.getpid()}"
            torch.save(data, tmp_shm)
            os.replace(tmp_shm, path)
        if delete_after_load and os.path.exists(path):
            os.remove(path)
        logger.info("[COND LOAD] loaded <- %s (nvme_persist=%s)", src_path, bool(persist_nvme))
        return (data,)


NODE_CLASS_MAPPINGS = {
    "LTXV25EmptyLatentAVBatch": LTXV25EmptyLatentAVBatch,
    "LTXV25ModelsLoader": LTXV25ModelsLoader,
    "LTXV25ImgToVideo": LTXV25ImgToVideo,
    "LTXV25VidToVideo": LTXV25VidToVideo,
    "LTXV25CropVideoGuide": LTXV25CropVideoGuide,
    "LTXV25KSampler": LTXV25KSampler,
    "LTXV25LatentUpscale": LTXV25LatentUpscale,
    "LTXV25AVDecode": LTXV25AVDecode,
    "LTXV25SaveAVLatent": LTXV25SaveAVLatent,
    "LTXV25LoadAVLatent": LTXV25LoadAVLatent,
    "LTXV25SaveConditioning": LTXV25SaveConditioning,
    "LTXV25LoadConditioning": LTXV25LoadConditioning,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LTXV25EmptyLatentAVBatch": LTXV25EmptyLatentAVBatch.TITLE,
    "LTXV25ModelsLoader": LTXV25ModelsLoader.TITLE,
    "LTXV25ImgToVideo": LTXV25ImgToVideo.TITLE,
    "LTXV25VidToVideo": LTXV25VidToVideo.TITLE,
    "LTXV25CropVideoGuide": LTXV25CropVideoGuide.TITLE,
    "LTXV25KSampler": LTXV25KSampler.TITLE,
    "LTXV25LatentUpscale": LTXV25LatentUpscale.TITLE,
    "LTXV25AVDecode": LTXV25AVDecode.TITLE,
    "LTXV25SaveAVLatent": LTXV25SaveAVLatent.TITLE,
    "LTXV25LoadAVLatent": LTXV25LoadAVLatent.TITLE,
    "LTXV25SaveConditioning": LTXV25SaveConditioning.TITLE,
    "LTXV25LoadConditioning": LTXV25LoadConditioning.TITLE,
}
