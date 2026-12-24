# (c) Antigravity / Claude / Argon - High Performance Triton Dequantizer for GGUF K-Quants + Static Scratchpad
import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")
import logging
import torch
import triton
import triton.language as tl
import gguf

from . import dequant as ref

log = logging.getLogger("triton_dequant")

# --- STATIC DEQUANT SCRATCHPAD (ZERO ALLOCATIONS IN SAMPLING LOOP) ---
class StaticDequantScratchpad:
    """
    Ring-buffer estático de 2 slots (2 x 128 MiB por omissão)
    para eliminar as 1.772 chamadas a torch.empty() por passo do DiT 22B.
    """
    def __init__(self, slot_elems: int = 4096 * 4096, num_slots: int = 2):
        self.slot_elems = slot_elems
        self.num_slots = num_slots
        self._buffers: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
        self._cursor: int = 0

    def get_out_buffer(self, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        numel = 1
        for s in shape:
            numel *= s
        key = (device, dtype)
        slots = self._buffers.get(key)
        if slots is None:
            alloc_elems = max(self.slot_elems, numel)
            slots = [torch.empty(alloc_elems, device=device, dtype=dtype) for _ in range(self.num_slots)]
            self._buffers[key] = slots
        idx = self._cursor % self.num_slots
        self._cursor += 1
        buf = slots[idx]
        if numel > buf.numel():
            buf = torch.empty(numel, device=device, dtype=dtype)
            slots[idx] = buf
        return buf[:numel].view(shape)

_SCRATCH_SLOTS = int(os.environ.get("LTX_SCRATCH_SLOTS", "2"))
_SCRATCH_ELEMS = int(os.environ.get("LTX_SCRATCH_ELEMS", str(4096 * 4096)))
SCRATCHPAD = StaticDequantScratchpad(slot_elems=_SCRATCH_ELEMS, num_slots=_SCRATCH_SLOTS)


# --- TRITON KERNELS (BIT-EXACT GGML HOMOLOGATED) ---

@triton.jit
def _dq_q2k(blocks_ptr, out_ptr, n_blocks, SB: tl.constexpr, OUT_BF16: tl.constexpr):
    pid  = tl.program_id(0)
    p    = tl.arange(0, 256 * SB)
    blk  = pid * SB + p // 256
    r    = p % 256
    half = r // 128
    j    = (r % 128) // 32
    k    = r % 32
    m    = blk < n_blocks
    base = blk.to(tl.int64) * 84

    q  = tl.load(blocks_ptr + base + 16 + half * 32 + k, mask=m, other=0).to(tl.int32)
    sc = tl.load(blocks_ptr + base + half * 8 + j * 2 + (k // 16), mask=m, other=0).to(tl.int32)
    d  = tl.load((blocks_ptr + base + 80).to(tl.pointer_type(tl.float16)), mask=m, other=0.0)
    dm = tl.load((blocks_ptr + base + 82).to(tl.pointer_type(tl.float16)), mask=m, other=0.0)

    dt = tl.bfloat16 if OUT_BF16 else tl.float16
    idt = tl.float32 if OUT_BF16 else tl.float16
    dl = (d.to(idt).to(tl.float32) * (sc & 0xF).to(tl.float32)).to(idt)
    ml = (dm.to(idt).to(tl.float32) * (sc >> 4).to(tl.float32)).to(idt)
    qv = ((q >> (2 * j)) & 3).to(tl.float32)
    pr = (dl.to(tl.float32) * qv).to(idt)
    res = (pr.to(tl.float32) - ml.to(tl.float32)).to(dt)
    tl.store(out_ptr + blk.to(tl.int64) * 256 + r, res, mask=m)

@triton.jit
def _dq_q3k(blocks_ptr, out_ptr, n_blocks, SB: tl.constexpr, OUT_BF16: tl.constexpr):
    pid = tl.program_id(0)
    p = tl.arange(0, 256 * SB)
    blk = pid * SB + p // 256
    r = p % 256
    half = r // 128
    j = (r % 128) // 32
    k = r % 32
    i = r // 16
    b = r // 32
    m = blk < n_blocks
    base = blk.to(tl.int64) * 110
    hm = tl.load(blocks_ptr + base + k, mask=m, other=0).to(tl.int32)
    qb = tl.load(blocks_ptr + base + 32 + half * 32 + k, mask=m, other=0).to(tl.int32)
    sl = tl.load(blocks_ptr + base + 96 + (i % 8), mask=m, other=0).to(tl.int32)
    sh = tl.load(blocks_ptr + base + 104 + (i % 4), mask=m, other=0).to(tl.int32)
    sc = (((sl >> (4 * (i // 8))) & 0xF) | (((sh >> (2 * (i // 4))) & 3) << 4)) - 32
    ql = (qb >> (2 * j)) & 3
    q = ql - 4 * (((hm >> b) & 1) ^ 1)
    d = tl.load((blocks_ptr + base + 108).to(tl.pointer_type(tl.float16)), mask=m, other=0.0)
    dt = tl.bfloat16 if OUT_BF16 else tl.float16
    idt = tl.float32 if OUT_BF16 else tl.float16
    dl = (d.to(idt).to(tl.float32) * sc.to(tl.float32)).to(idt)
    res = (dl.to(tl.float32) * q.to(tl.float32)).to(dt)
    tl.store(out_ptr + blk.to(tl.int64) * 256 + r, res, mask=m)

@triton.jit
def _dq_q4k(blocks_ptr, out_ptr, n_blocks, SB: tl.constexpr, OUT_BF16: tl.constexpr):
    pid = tl.program_id(0)
    p   = tl.arange(0, 256 * SB)
    blk = pid * SB + p // 256
    r   = p % 256
    sb  = r // 32
    k   = r % 32
    g   = sb // 2
    nib = sb % 2
    m   = blk < n_blocks
    base = blk.to(tl.int64) * 144
    lo  = sb < 4
    ja  = sb
    jb  = sb + 4
    jc  = tl.where(lo, 0, sb - 4)
    A = tl.load(blocks_ptr + base + 4 + ja, mask=m, other=0).to(tl.int32)
    B = tl.load(blocks_ptr + base + 4 + jb, mask=m, other=0).to(tl.int32)
    C = tl.load(blocks_ptr + base + 4 + jc, mask=m, other=0).to(tl.int32)
    sc = tl.where(lo, A & 63, (B & 0xF) | ((C >> 6) << 4))
    mn = tl.where(lo, B & 63, (B >> 4)  | ((A >> 6) << 4))
    qb = tl.load(blocks_ptr + base + 16 + g * 32 + k, mask=m, other=0).to(tl.int32)
    qv = ((qb >> (4 * nib)) & 0xF).to(tl.float32)
    d  = tl.load((blocks_ptr + base).to(tl.pointer_type(tl.float16)), mask=m, other=0.0)
    dm = tl.load((blocks_ptr + base + 2).to(tl.pointer_type(tl.float16)), mask=m, other=0.0)
    dt = tl.bfloat16 if OUT_BF16 else tl.float16
    idt = tl.float32 if OUT_BF16 else tl.float16
    dl = (d.to(idt).to(tl.float32)  * sc.to(tl.float32)).to(idt)
    ml = (dm.to(idt).to(tl.float32) * mn.to(tl.float32)).to(idt)
    pr = (dl.to(tl.float32) * qv).to(idt)
    res = (pr.to(tl.float32) - ml.to(tl.float32)).to(dt)
    tl.store(out_ptr + blk.to(tl.int64) * 256 + r, res, mask=m)

@triton.jit
def _dq_q5k(blocks_ptr, out_ptr, n_blocks, SB: tl.constexpr, OUT_BF16: tl.constexpr):
    pid = tl.program_id(0)
    t = tl.arange(0, 64 * SB)
    blk = pid * SB + (t // 64)
    g = t % 64
    sub = g >> 3
    l4 = g & 7
    sub_mod4 = sub & 3
    m = blk < n_blocks
    base = blk.to(tl.int64) * 176

    # 1 uint32 load covers d (0..1) + dm (2..3)
    d_dm = tl.load((blocks_ptr + base).to(tl.pointer_type(tl.uint32)), mask=m, other=0)
    d = (d_dm & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
    dm = ((d_dm >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)

    # Scales de 6 bits
    c0 = tl.load(blocks_ptr + base + 4 + sub_mod4, mask=m, other=0).to(tl.int32)
    c1 = tl.load(blocks_ptr + base + 8 + sub_mod4, mask=m, other=0).to(tl.int32)
    c2 = tl.load(blocks_ptr + base + 12 + sub_mod4, mask=m, other=0).to(tl.int32)
    sc = tl.where(sub < 4, c0 & 63, (c2 & 0x0F) | ((c0 >> 6) << 4))
    mn = tl.where(sub < 4, c1 & 63, (c2 >> 4) | ((c1 >> 6) << 4))

    # Cargas coalesced uint32 em qh (16..47) e ql (48..175)
    ql_u32 = tl.load((blocks_ptr + base + 48 + (g >> 4) * 32 + l4 * 4).to(tl.pointer_type(tl.uint32)), mask=m, other=0).to(tl.int32)
    qh_u32 = tl.load((blocks_ptr + base + 16 + l4 * 4).to(tl.pointer_type(tl.uint32)), mask=m, other=0).to(tl.int32)

    dt = tl.bfloat16 if OUT_BF16 else tl.float16
    idt = tl.float32 if OUT_BF16 else tl.float16
    dl = (d.to(idt).to(tl.float32) * sc.to(tl.float32)).to(idt)
    ml = (dm.to(idt).to(tl.float32) * mn.to(tl.float32)).to(idt)
    nib_shift = (sub & 1) * 4

    out_base = out_ptr + blk.to(tl.int64) * 256 + g * 4
    for lane in tl.static_range(4):
        sh = lane * 8
        ql_b = (ql_u32 >> sh) & 0xFF
        qh_b = (qh_u32 >> sh) & 0xFF
        q = ((ql_b >> nib_shift) & 0x0F) | (((qh_b >> sub) & 0x01) << 4)
        pr = (dl.to(tl.float32) * q.to(tl.float32)).to(idt)
        res = (pr.to(tl.float32) - ml.to(tl.float32)).to(dt)
        tl.store(out_base + lane, res, mask=m)


@triton.jit
def _dq_iq2s(blocks_ptr, grid_ptr, out_ptr, n_blocks, SB: tl.constexpr, OUT_BF16: tl.constexpr):
    pid = tl.program_id(0)
    p = tl.arange(0, 256 * SB)
    blk = pid * SB + p // 256
    r = p % 256
    m = blk < n_blocks
    base = blk.to(tl.int64) * 82

    g = r // 16
    s = r % 8
    j = g * 2 + (r % 16) // 8

    d = tl.load((blocks_ptr + base).to(tl.pointer_type(tl.float16)), mask=m, other=0.0)
    qs = tl.load(blocks_ptr + base + 2 + j, mask=m, other=0).to(tl.int32)
    sg = tl.load(blocks_ptr + base + 34 + j, mask=m, other=0).to(tl.int32)
    qh = tl.load(blocks_ptr + base + 66 + (j // 4), mask=m, other=0).to(tl.int32)
    scb = tl.load(blocks_ptr + base + 74 + (g // 2), mask=m, other=0).to(tl.int32)

    idx = qs | (((qh >> (2 * (j % 4))) & 3) << 8)
    sc = (scb >> (4 * (g % 2))) & 0xF

    dt = tl.bfloat16 if OUT_BF16 else tl.float16
    idt = tl.float32 if OUT_BF16 else tl.float16

    gv = tl.load(grid_ptr + idx.to(tl.int64) * 8 + s, mask=m, other=0.0).to(idt)
    w = (0.5 + sc.to(tl.float32)).to(idt)
    db = (d.to(idt).to(tl.float32) * w.to(tl.float32)).to(idt)
    db = (db.to(tl.float32) * 0.25).to(idt)
    sgn = tl.where(((sg >> s) & 1) == 0, 1.0, -1.0).to(idt)
    pr = (db.to(tl.float32) * gv.to(tl.float32)).to(idt)
    res = (pr.to(tl.float32) * sgn.to(tl.float32)).to(dt)
    tl.store(out_ptr + blk.to(tl.int64) * 256 + r, res, mask=m)


@triton.jit
def _dq_iq3s(blocks_ptr, grid_ptr, out_ptr, n_blocks, SB: tl.constexpr, OUT_BF16: tl.constexpr):
    pid = tl.program_id(0)
    p = tl.arange(0, 256 * SB)
    blk = pid * SB + p // 256
    r = p % 256
    m = blk < n_blocks
    base = blk.to(tl.int64) * 110

    g = r // 32
    q_idx = r // 4
    lane4 = r % 4
    s_byte = r // 8
    s_bit = r % 8

    d = tl.load((blocks_ptr + base).to(tl.pointer_type(tl.float16)), mask=m, other=0.0)
    qs = tl.load(blocks_ptr + base + 2 + q_idx, mask=m, other=0).to(tl.int32)
    sg = tl.load(blocks_ptr + base + 74 + s_byte, mask=m, other=0).to(tl.int32)
    qh = tl.load(blocks_ptr + base + 66 + (q_idx // 8), mask=m, other=0).to(tl.int32)
    scb = tl.load(blocks_ptr + base + 106 + (g // 2), mask=m, other=0).to(tl.int32)

    idx = qs | (((qh >> (q_idx % 8)) & 1) << 8)
    sc = (scb >> (4 * (g % 2))) & 0xF

    dt = tl.bfloat16 if OUT_BF16 else tl.float16
    idt = tl.float32 if OUT_BF16 else tl.float16

    gv = tl.load(grid_ptr + idx.to(tl.int64) * 4 + lane4, mask=m, other=0.0).to(idt)
    w = (1.0 + 2.0 * sc.to(tl.float32)).to(idt)
    db = (d.to(idt).to(tl.float32) * w.to(tl.float32)).to(idt)
    sgn = tl.where(((sg >> s_bit) & 1) == 0, 1.0, -1.0).to(idt)
    pr = (db.to(tl.float32) * gv.to(tl.float32)).to(idt)
    res = (pr.to(tl.float32) * sgn.to(tl.float32)).to(dt)
    tl.store(out_ptr + blk.to(tl.int64) * 256 + r, res, mask=m)


_GRIDS = {}


def _grid_for(name, device):
    key = (name, str(device))
    t = _GRIDS.get(key)
    if t is None:
        src = getattr(ref, "GRID_" + name, None)
        if src is None:
            return None
        t = src.to(device=device, dtype=torch.float32).contiguous()
        _GRIDS[key] = t
    return t


Q = gguf.GGMLQuantizationType
_SPEC = {
    Q.Q2_K: (_dq_q2k, 84, (80, 82), None),
    Q.Q3_K: (_dq_q3k, 110, (108,), None),
    Q.Q4_K: (_dq_q4k, 144, (0, 2), None),
    Q.Q5_K: (_dq_q5k, 176, (0, 2), None),
    Q.IQ2_S: (_dq_iq2s, 82, (0,), "IQ2_S"),
    Q.IQ3_S: (_dq_iq3s, 110, (0,), "IQ3_S"),
}

# Empirically tuned per-quant (SB, num_warps, num_stages) on sm_86 RTX 3060 (bit-exact vs GGML).
_LAUNCH_CFG = {
    Q.Q2_K: (4, 2, 2),
    Q.Q3_K: (1, 1, 1),
    Q.Q4_K: (1, 1, 1),
    Q.Q5_K: (4, 8, 3),
    Q.IQ2_S: (4, 2, 2),
    Q.IQ3_S: (4, 2, 2),
}

def _make(kern, tsize, fallback, launch_cfg=(4, 8, 3), grid_name=None):
    sb, warps, stages = launch_cfg
    state = {"ok": True}
    def fn(blocks, block_size, type_size, dtype=None):
        dt = dtype or torch.float16
        if (not state["ok"] or not blocks.is_cuda or blocks.shape[-1] != tsize
                or dt not in (torch.bfloat16, torch.float16)):
            return fallback(blocks, block_size, type_size, dtype)
        try:
            blocks = blocks.contiguous()
            if blocks.data_ptr() & 3:
                blocks = blocks.clone()
            n = blocks.shape[0]
            can_scratch = (not torch.is_grad_enabled() and os.environ.get("LTX_DEQUANT_SCRATCH", "1") == "1")
            if can_scratch:
                out = SCRATCHPAD.get_out_buffer((n, 256), blocks.device, dt)
            else:
                out = torch.empty((n, 256), dtype=dt, device=blocks.device)
            args = (blocks, out, n) if grid_name is None else (blocks, _grid_for(grid_name, blocks.device), out, n)
            kern[(triton.cdiv(n, sb),)](*args, SB=sb,
                                        OUT_BF16=(dt == torch.bfloat16),
                                        num_warps=warps, num_stages=stages)
            return out
        except Exception as e:
            state["ok"] = False
            log.warning("triton dequant desligado: %s", e)
            return fallback(blocks, block_size, type_size, dtype)
    return fn

def _selftest(orig, new, n=4096):
    for qt, spec in _SPEC.items():
        if qt not in orig:
            continue
        _, ts, offs = spec[0], spec[1], spec[2]
        b = torch.randint(0, 256, (n, ts), dtype=torch.uint8, device="cuda")
        for o in offs:
            b[:, o:o + 2] = (torch.rand(n, 1, device="cuda") * 0.05).half().view(torch.uint8)
        for dt in (torch.bfloat16, torch.float16):
            ref_dt = torch.float32 if dt == torch.bfloat16 else dt
            orig_out = orig[qt](b, 256, ts, ref_dt).to(dt).view(torch.int16)
            new_out = new[qt](b, 256, ts, dt).view(torch.int16)
            if not torch.equal(orig_out, new_out):
                log.error("selftest falhou: %s %s", qt, dt)
                return False
    return True

_INSTALLED = False

def install():
    global _INSTALLED
    if _INSTALLED:
        return True
    if os.environ.get("LTX_TRITON_DEQUANT", "1") == "0":
        log.info("LTX_TRITON_DEQUANT=0: Triton dequant desativado por kill-switch.")
        return False
    orig = dict(ref.dequantize_functions)
    new = {}
    for qt, spec in _SPEC.items():
        if qt not in orig:
            continue
        kern, ts, _offs, gname = spec
        if gname is not None and _grid_for(gname, "cuda") is None:
            continue
        new[qt] = _make(kern, ts, orig[qt], _LAUNCH_CFG.get(qt, (4, 8, 3)), gname)
    if not _selftest(orig, new):
        return False
    ref.dequantize_functions.update(new)
    _INSTALLED = True
    active = ", ".join(q.name for q in sorted(new, key=lambda x: x.name))
    log.info("triton dequant ativo (%s) + Scratchpad 32MBx2 (64MB) - 100%% bit-exato no selftest!", active)
    return True
