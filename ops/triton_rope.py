# /opt/apps/ComfyUI/ops/triton_rope.py
import os
import logging
import torch
import triton
import triton.language as tl

logger = logging.getLogger("triton_rope")

@triton.jit
def _rope_interleaved_inplace_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    stride_xb, stride_xh, stride_xs,
    stride_cb, stride_ch, stride_cs,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    EAGER_BF16_ROUND: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_d = tl.program_id(2)

    b = pid_bh // H
    h = pid_bh % H

    pair_offs = pid_d * BLOCK_HALF + tl.arange(0, BLOCK_HALF)
    mask = pair_offs < HALF_D

    even_offs = 2 * pair_offs
    odd_offs = even_offs + 1

    x_base = x_ptr + b * stride_xb + h * stride_xh + pid_s * stride_xs
    c_base = cos_ptr + b * stride_cb + h * stride_ch + pid_s * stride_cs
    s_base = sin_ptr + b * stride_cb + h * stride_ch + pid_s * stride_cs

    x_even_raw = tl.load(x_base + even_offs, mask=mask, other=0.0)
    x_odd_raw = tl.load(x_base + odd_offs, mask=mask, other=0.0)

    x_even = x_even_raw.to(tl.float32)
    x_odd = x_odd_raw.to(tl.float32)

    c_even = tl.load(c_base + even_offs, mask=mask, other=1.0).to(tl.float32)
    c_odd = tl.load(c_base + odd_offs, mask=mask, other=1.0).to(tl.float32)
    s_even = tl.load(s_base + even_offs, mask=mask, other=0.0).to(tl.float32)
    s_odd = tl.load(s_base + odd_offs, mask=mask, other=0.0).to(tl.float32)

    if EAGER_BF16_ROUND:
        # Reproduz o arredondamento intermédio exato do PyTorch eager em BF16
        p0 = (x_even * c_even).to(tl.bfloat16).to(tl.float32)
        p1 = ((-x_odd) * s_even).to(tl.bfloat16).to(tl.float32)
        y_even = p0 + p1

        q0 = (x_odd * c_odd).to(tl.bfloat16).to(tl.float32)
        q1 = (x_even * s_odd).to(tl.bfloat16).to(tl.float32)
        y_odd = q0 + q1
    else:
        y_even = x_even * c_even - x_odd * s_even
        y_odd = x_odd * c_odd + x_even * s_odd

    tl.store(x_base + even_offs, y_even.to(x_even_raw.dtype), mask=mask)
    tl.store(x_base + odd_offs, y_odd.to(x_odd_raw.dtype), mask=mask)


@triton.jit
def _rope_split_inplace_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    stride_xb, stride_xh, stride_xs,
    stride_cb, stride_ch, stride_cs,
    H: tl.constexpr,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_r = tl.program_id(2)

    b = pid_bh // H
    h = pid_bh % H

    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    mask = offs_r < R

    x_base = x_ptr + b * stride_xb + h * stride_xh + pid_s * stride_xs
    c_base = cos_ptr + b * stride_cb + h * stride_ch + pid_s * stride_cs
    s_base = sin_ptr + b * stride_cb + h * stride_ch + pid_s * stride_cs

    x1_raw = tl.load(x_base + offs_r, mask=mask, other=0.0)
    x2_raw = tl.load(x_base + R + offs_r, mask=mask, other=0.0)

    x1 = x1_raw.to(tl.float32)
    x2 = x2_raw.to(tl.float32)

    c = tl.load(c_base + offs_r, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(s_base + offs_r, mask=mask, other=0.0).to(tl.float32)

    # Equivalente em registos FP32 a split_input * cos + addcmul_(+-sin, half)
    y1 = tl.math.fma(-s, x2, x1 * c)
    y2 = tl.math.fma(s, x1, x2 * c)

    tl.store(x_base + offs_r, y1.to(x1_raw.dtype), mask=mask)
    tl.store(x_base + R + offs_r, y2.to(x2_raw.dtype), mask=mask)


def _bcast_stride(t: torch.Tensor, dim: int) -> int:
    return 0 if t.shape[dim] == 1 else t.stride(dim)


def apply_rope_triton_inplace(
    input_tensor: torch.Tensor,
    freqs_cis: tuple[torch.Tensor, torch.Tensor],
    is_split: bool = False,
) -> torch.Tensor:
    cos_freqs, sin_freqs = freqs_cis

    if not input_tensor.is_contiguous():
        input_tensor = input_tensor.contiguous()
    if cos_freqs.stride(-1) != 1:
        cos_freqs = cos_freqs.contiguous()
    if sin_freqs.stride(-1) != 1:
        sin_freqs = sin_freqs.contiguous()

    if is_split or (cos_freqs.shape[-1] != input_tensor.shape[-1]):
        # Layout SPLIT: unifica 3D [B, S, H*2*R] e 4D [B, H, S, 2*R] numa vista 5D
        if input_tensor.ndim == 3 and cos_freqs.ndim == 4:
            B, S, _ = input_tensor.shape
            H = cos_freqs.shape[1]
            R = cos_freqs.shape[3]
            # Vista 5D sem swapaxes físico na VRAM: (B, H, S, 2, R)
            x5 = input_tensor.view(B, S, H, 2, R).permute(0, 2, 1, 3, 4)
            c4, s4 = cos_freqs, sin_freqs
        elif input_tensor.ndim == 4:
            B, H, S, D = input_tensor.shape
            R = D // 2
            x5 = input_tensor.view(B, H, S, 2, R)
            c4 = cos_freqs if cos_freqs.ndim == 4 else cos_freqs.unsqueeze(1)
            s4 = sin_freqs if sin_freqs.ndim == 4 else sin_freqs.unsqueeze(1)
        else:
            B, S, D = input_tensor.shape
            H, R = 1, D // 2
            x5 = input_tensor.view(B, 1, S, 2, R)
            c4 = cos_freqs.unsqueeze(1)
            s4 = sin_freqs.unsqueeze(1)

        BLOCK_R = min(256, triton.next_power_of_2(R))
        grid = (S, B * H, triton.cdiv(R, BLOCK_R))
        _rope_split_inplace_kernel[grid](
            input_tensor, c4, s4,
            x5.stride(0), x5.stride(1), x5.stride(2),
            _bcast_stride(c4, 0), _bcast_stride(c4, 1), _bcast_stride(c4, 2),
            H=H, R=R, BLOCK_R=BLOCK_R,
            num_warps=4 if BLOCK_R >= 128 else 2,
        )
        return input_tensor

    # Layout INTERLEAVED: [B, S, D] ou [B, H, S, D]
    if input_tensor.ndim == 3:
        B, S, D = input_tensor.shape
        H = 1
        x4 = input_tensor.view(B, 1, S, D)
        c4 = cos_freqs.unsqueeze(1) if cos_freqs.ndim == 3 else cos_freqs
        s4 = sin_freqs.unsqueeze(1) if sin_freqs.ndim == 3 else sin_freqs
    else:
        B, H, S, D = input_tensor.shape
        x4 = input_tensor
        c4 = cos_freqs if cos_freqs.ndim == 4 else cos_freqs.unsqueeze(1)
        s4 = sin_freqs if sin_freqs.ndim == 4 else sin_freqs.unsqueeze(1)

    HALF_D = D // 2
    BLOCK_HALF = min(256, triton.next_power_of_2(HALF_D))
    eager_bf16 = (input_tensor.dtype == torch.bfloat16 and cos_freqs.dtype == torch.bfloat16)
    grid = (S, B * H, triton.cdiv(HALF_D, BLOCK_HALF))

    _rope_interleaved_inplace_kernel[grid](
        input_tensor, c4, s4,
        x4.stride(0), x4.stride(1), x4.stride(2),
        _bcast_stride(c4, 0), _bcast_stride(c4, 1), _bcast_stride(c4, 2),
        H=H, HALF_D=HALF_D, BLOCK_HALF=BLOCK_HALF,
        EAGER_BF16_ROUND=eager_bf16,
        num_warps=4 if BLOCK_HALF >= 128 else 2,
    )
    return input_tensor


def _selftest(orig_fn) -> bool:
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    # 1. Teste Interleaved BF16 + Zero Extra VRAM
    x_ref = torch.randn(1, 512, 4096, device=device, dtype=torch.bfloat16)
    x_tst = x_ref.clone()
    cos_i = torch.randn(1, 512, 4096, device=device, dtype=torch.bfloat16)
    sin_i = torch.randn(1, 512, 4096, device=device, dtype=torch.bfloat16)

    out_ref = orig_fn(x_ref, (cos_i, sin_i))
    _ = apply_rope_triton_inplace(x_tst.clone(), (cos_i, sin_i), is_split=False)  # warmup

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    base_mem = torch.cuda.memory_allocated(device)
    out_tst = apply_rope_triton_inplace(x_tst, (cos_i, sin_i), is_split=False)
    torch.cuda.synchronize()
    extra_bytes = torch.cuda.max_memory_allocated(device) - base_mem
    max_diff = (out_ref.float() - out_tst.float()).abs().max().item()

    if extra_bytes != 0 or max_diff > 1e-2:
        logger.error(f"Selftest falhou: extra_bytes={extra_bytes}, max_diff={max_diff}")
        return False

    logger.info(
        f"triton_rope ativo (in-place 0 bytes extras, bit_exact={torch.equal(out_ref, out_tst)})"
    )
    return True


def install() -> bool:
    if os.environ.get("LTX_TRITON_ROPE", "1") == "0":
        logger.info("triton_rope desativado via LTX_TRITON_ROPE=0")
        return False

    import comfy.ldm.lightricks.model as ltx_model
    orig_apply = ltx_model.apply_rotary_emb
    if getattr(orig_apply, "_is_triton_rope", False):
        return True

    if not _selftest(orig_apply):
        return False

    def _patched_apply_rotary_emb(input_tensor, freqs_cis, rope_type=None, *args, **kwargs):
        if (
            not input_tensor.is_cuda
            or input_tensor.requires_grad
            or comfy.model_management.in_training
        ):
            return orig_apply(input_tensor, freqs_cis, rope_type, *args, **kwargs)
        is_split = (rope_type is not None and "split" in str(rope_type).lower())
        return apply_rope_triton_inplace(input_tensor, freqs_cis, is_split=is_split)

    _patched_apply_rotary_emb._is_triton_rope = True
    ltx_model.apply_rotary_emb = _patched_apply_rotary_emb
    return True

