"""MXFP4 weight quantization, group 32, RTN (compressed-tensors ``mxfp4-pack-quantized``).

The rules reproduce compressed-tensors 0.18 (the reference artefact
``yetalabs/apex-flash-1-mxfp4-experts@70e86a0`` declares 0.19.0) for
``num_bits=4, type=float, strategy=group, group_size=32, scale_dtype=uint8``:

* Groups are 32 consecutive input columns of one output row.
* Shared scale (E8M0, uint8, bias 127): take the group ``amax`` in BF16, round
  it to a power of two with the mantissa threshold 1.75 (``round_to_power_2``:
  add ``1 << 5`` to the BF16 bits, keep sign and exponent), then subtract 2
  (``floor(log2(6))``, the FP4 E2M1 maximum) from the exponent. The code is
  clamped below at 0, so codes lie in ``[0, 252]``; an all-zero group gets
  code 0. A group whose amax rounds to infinity (``>= 1.75 * 2**127``) is
  refused; compressed-tensors would store code 255 (E8M0 NaN) there.
* Element (FP4 E2M1): ``w / 2**(code - 127)`` rounded to the nearest value of
  ``{0, 0.5, 1, 1.5, 2, 3, 4, 6}``, ties to even mantissa, saturating at 6. The
  sign bit is set for ``w < 0``, so a negative value that rounds to zero is
  stored as code ``0b1000`` (``-0``) while an input ``-0.0`` is stored as code 0,
  as ``cast_to_fp4`` + ``pack_fp4_to_uint8`` do.
* Packing: two codes per byte along the input dimension, the even column in the
  low nibble. ``weight_packed`` is ``uint8 [out, in / 2]``, ``weight_scale`` is
  ``uint8 [out, in / 32]``.

No calibration data and no smoothing: round to nearest only (RTN). Each output
row is quantized on its own, so any row slice of a weight gives the same rows
as the whole weight (the basis for per-rank quantization).

Evidence (CPU, 2026-10-19): the BF16 layer-10 routed experts of
``apex-flash-1`` (288 ``down_proj``, 4 ``gate_proj`` / ``up_proj``; native
layout copy on Modal) quantized with this module equal the reference artefact
in every FP4 code (2.48e9, 1.2e8 of them ``-0``) and every E8M0 code (7.8e7).
``tests/test_rl_quant_mxfp4.py`` also cross-checks compressed-tensors itself
where it is installed.
"""

from __future__ import annotations

import hashlib

import torch

GROUP_SIZE = 32
E8M0_BIAS = 127
# floor(log2(FP4_E2M1_MAX)) with FP4_E2M1_MAX = 6.0.
_ELEM_EXP_OFFSET = 2
# BF16: 7 mantissa bits; FP4 E2M1: 1. Adding 1 << (7 - 1 - 1) carries every
# mantissa >= 1.75 into the next exponent before the mantissa is dropped.
_BF16_ROUND_ADD = 1 << 5
_BF16_EXP_MASK = 0x7F80

# Magnitude code k (0..7) decodes to FP4_VALUES[k]; bit 3 is the sign.
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_MAX = 6.0
# Miles raw exporter (miles/utils/mxfp4.py) floors block amax at 6 * 2**-126 so
# every block gets a normal E8M0 scale >= 2**-126 (code >= 1) and no element saturates.
MILES_AMAX_FLOOR = FP4_MAX * (2.0**-126)
# Rounding boundaries between neighbouring magnitudes and whether the boundary
# value itself goes up (True) or down (False): ties to the even mantissa.
_BOUNDARIES = ((0.25, False), (0.75, True), (1.25, False), (1.75, True), (2.5, False), (3.5, True), (5.0, False))
_SIGN_BIT = 0x8

ROUNDING_RTN = "rtn"
ROUNDING_SR = "sr"
ROUNDING_MODES = (ROUNDING_RTN, ROUNDING_SR)
SCALE_RULE_CT = "ct"
SCALE_RULE_MILES = "miles"
SCALE_RULES = (SCALE_RULE_CT, SCALE_RULE_MILES)
SR_SCOPE_QAT_AND_EXPORT = "qat_and_export"
SR_SCOPE_EXPORT_ONLY = "export_only"
SR_SCOPES = (SR_SCOPE_QAT_AND_EXPORT, SR_SCOPE_EXPORT_ONLY)


def e8m0_codes(amax: torch.Tensor) -> torch.Tensor:
    """Group ``amax`` (non-negative BF16) -> E8M0 scale code (uint8), as described in the module doc."""
    if amax.dtype != torch.bfloat16:
        raise TypeError(f"amax must be bfloat16, got {amax.dtype}")
    if not torch.isfinite(amax).all():
        raise ValueError("weight has non-finite values; refusing to quantize")
    bits = amax.view(torch.int16).to(torch.int32) & 0xFFFF
    biased_exp = ((bits + _BF16_ROUND_ADD) & _BF16_EXP_MASK) >> 7
    if (biased_exp == 0xFF).any():
        # amax >= 1.75 * 2**127 rounds to infinity; compressed-tensors would store code 255 (E8M0 NaN).
        raise ValueError("group amax too large for an E8M0 scale; refusing to quantize")
    # biased_exp == 0 means amax rounded to zero (all-zero or tiny subnormal group):
    # compressed-tensors computes log2(0) = -inf there and clamps the code to 0.
    codes = torch.where(biased_exp == 0, 0, biased_exp - _ELEM_EXP_OFFSET)
    return codes.clamp_(min=0).to(torch.uint8)


def e8m0_codes_miles(amax: torch.Tensor) -> torch.Tensor:
    """Group ``amax`` (non-negative BF16 or FP32) -> E8M0 scale code (uint8) using the Miles ceil rule.

    Matches ``miles/utils/mxfp4.py`` (``quantize_mxfp4``) and
    ``miles/kernels/quant/fake_quant.py`` (``_ceil_pow2``):
    ``scale = 2 ** ceil(log2(max(amax, 6 * 2**-126) / 6))`` in exact FP32 bit
    arithmetic, so no element saturates above 6.0 and all-zero blocks receive
    code 1 (``2**-126``).
    """
    if amax.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"amax must be bfloat16 or float32, got {amax.dtype}")
    if not torch.isfinite(amax).all():
        raise ValueError("weight has non-finite values; refusing to quantize")
    scaled_amax = amax.float().clamp_min(MILES_AMAX_FLOOR) * (1.0 / FP4_MAX)
    bits = scaled_amax.contiguous().view(torch.int32)
    biased_exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    if (biased_exp >= 0xFF).any():
        raise ValueError("group amax too large for an E8M0 scale; refusing to quantize")
    return biased_exp.to(torch.uint8)


def e8m0_to_scale(codes: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """E8M0 code -> power-of-two scale ``2 ** (code - 127)``."""
    if codes.dtype != torch.uint8:
        raise TypeError(f"E8M0 codes must be uint8, got {codes.dtype}")
    return torch.exp2(codes.to(torch.float32) - E8M0_BIAS).to(dtype)


def mxfp4_step_seed(*, base_seed: int = 0, step: int, tensor_name: str, rank: int = 0) -> int:
    """Deterministic 63-bit RNG seed bound to ``(base_seed, step, tensor_name, rank)``.

    Uses BLAKE2b so the same step/tensor/rank replays identically across runs and
    processes while consecutive steps draw independent rounding streams.
    """
    payload = f"{int(base_seed)}:{int(step)}:{tensor_name}:{int(rank)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) & ((1 << 63) - 1)


def make_mxfp4_generator(
    *,
    base_seed: int = 0,
    step: int,
    tensor_name: str,
    rank: int = 0,
    device: str | torch.device = "cpu",
) -> torch.Generator:
    """Create a ``torch.Generator`` seeded by :func:`mxfp4_step_seed`."""
    gen = torch.Generator(device=device)
    gen.manual_seed(mxfp4_step_seed(base_seed=base_seed, step=step, tensor_name=tensor_name, rank=rank))
    return gen


def fp4_encode(x: torch.Tensor) -> torch.Tensor:
    """Round already-scaled values to FP4 E2M1 codes (uint8, 0..15), as described in the module doc."""
    mag = x.abs()
    k = torch.zeros(x.shape, dtype=torch.uint8, device=x.device)
    for bound, tie_up in _BOUNDARIES:
        k += (mag >= bound) if tie_up else (mag > bound)
    return k | ((x < 0).to(torch.uint8) << 3)


def fp4_encode_sr(x: torch.Tensor, *, generator: torch.Generator | None = None) -> torch.Tensor:
    """Unbiased stochastic rounding of already-scaled values to FP4 E2M1 codes (uint8, 0..15).

    For each element ``x`` with magnitude ``m = min(|x|, 6.0)`` bracketed by adjacent
    E2M1 grid levels ``[g_lo, g_hi]``, rounds up to ``g_hi`` with probability
    ``(m - g_lo) / (g_hi - g_lo)`` and down to ``g_lo`` otherwise, so
    ``E[decode(encode_sr(x))] == clip(x, -6, 6)`` and values already on the grid
    stay unchanged. Normalizes ``-0.0`` to ``+0.0`` (code ``0x0``).
    """
    mag = x.float().abs().clamp_max(FP4_MAX)
    table = torch.tensor(FP4_VALUES, dtype=torch.float32, device=x.device)
    # lo_idx in [0, 6]: largest grid index with table[lo_idx] <= mag (clamped to 6 at mag == 6.0).
    lo_idx = (torch.bucketize(mag, table, right=True) - 1).clamp(min=0, max=len(FP4_VALUES) - 2)
    hi_idx = lo_idx + 1
    g_lo = table[lo_idx]
    g_hi = table[hi_idx]
    prob = (mag - g_lo) / (g_hi - g_lo)
    u = torch.rand(mag.shape, dtype=torch.float32, device=x.device, generator=generator)
    k = torch.where(u < prob, hi_idx, lo_idx).to(torch.uint8)
    # Canonicalize -0.0 -> +0.0: only set the sign bit on strictly negative non-zero codes.
    return k | (((x < 0) & (k > 0)).to(torch.uint8) << 3)


def fp4_decode(codes: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """FP4 E2M1 codes (uint8, 0..15) -> values."""
    table = torch.tensor(FP4_VALUES, dtype=torch.float32, device=codes.device)
    mag = table[(codes & 0x7).long()]
    return torch.where((codes & _SIGN_BIT).bool(), -mag, mag).to(dtype)


def pack_fp4(codes: torch.Tensor) -> torch.Tensor:
    """``uint8 [out, in]`` codes -> ``uint8 [out, in / 2]``; the even column goes to the low nibble."""
    if codes.dim() != 2 or codes.shape[1] % 2:
        raise ValueError(f"need a 2-D code tensor with an even column count, got {tuple(codes.shape)}")
    if codes.dtype != torch.uint8 or (codes > 0xF).any():
        raise ValueError("FP4 codes must be uint8 in [0, 15]")
    return codes[:, 0::2] | (codes[:, 1::2] << 4)


def unpack_fp4(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_fp4`."""
    if packed.dtype != torch.uint8 or packed.dim() != 2:
        raise ValueError(f"expected uint8 [out, in / 2], got {packed.dtype} {tuple(packed.shape)}")
    return torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(packed.shape[0], -1)


def quantize_mxfp4(
    weight: torch.Tensor,
    *,
    rounding: str = ROUNDING_RTN,
    scale_rule: str = SCALE_RULE_CT,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16 weight ``[out, in]``; returns ``(weight_packed [out, in/2], weight_scale [out, in/32])``.

    ``rounding``: ``"rtn"`` (default, bit-identical to compressed-tensors / Miles RTN) or
    ``"sr"`` (unbiased stochastic rounding with ``-0.0 -> +0.0`` canonicalization).
    ``scale_rule``: ``"ct"`` (default, compressed-tensors 0.18 ``round_to_power_2``) or
    ``"miles"`` (Miles raw exporter ``2 ** ceil(log2(max(amax, 6 * 2**-126) / 6))``).
    ``generator``: optional ``torch.Generator`` used when ``rounding == "sr"``.

    The division by a power of two is exact in FP32 for every BF16 input, so
    the result does not depend on the compute dtype.
    """
    if rounding not in ROUNDING_MODES:
        raise ValueError(f"unsupported MXFP4 rounding {rounding!r}; expected one of {ROUNDING_MODES}")
    if scale_rule not in SCALE_RULES:
        raise ValueError(f"unsupported MXFP4 scale_rule {scale_rule!r}; expected one of {SCALE_RULES}")
    if weight.dim() != 2:
        raise ValueError(f"MXFP4 needs a 2-D weight, got shape {tuple(weight.shape)}")
    if scale_rule == SCALE_RULE_CT:
        if weight.dtype != torch.bfloat16:
            raise TypeError(f"MXFP4 RTN reads the BF16 trainer weight, got {weight.dtype}")
    elif weight.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"MXFP4 Miles rule reads BF16 or FP32 weights, got {weight.dtype}")
    rows, cols = weight.shape
    if cols % GROUP_SIZE:
        raise ValueError(f"input dimension {cols} is not a multiple of the group size {GROUP_SIZE}")
    groups = weight.reshape(rows, cols // GROUP_SIZE, GROUP_SIZE)
    amax = groups.abs().amax(dim=-1)
    codes = e8m0_codes(amax) if scale_rule == SCALE_RULE_CT else e8m0_codes_miles(amax)
    scaled = groups.float() / e8m0_to_scale(codes).unsqueeze(-1)
    if rounding == ROUNDING_RTN:
        fp4_codes = fp4_encode(scaled)
    else:
        fp4_codes = fp4_encode_sr(scaled, generator=generator)
    return pack_fp4(fp4_codes.reshape(rows, cols)), codes


def dequantize_mxfp4(packed: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Inverse of :func:`quantize_mxfp4`: FP4 value times its group scale, in ``dtype``."""
    values = fp4_decode(unpack_fp4(packed))
    rows, cols = values.shape
    if scale.dtype != torch.uint8 or scale.shape != (rows, cols // GROUP_SIZE) or cols % GROUP_SIZE:
        raise ValueError(f"scale {scale.dtype} {tuple(scale.shape)} does not fit packed {tuple(packed.shape)}")
    groups = values.reshape(rows, -1, GROUP_SIZE) * e8m0_to_scale(scale).unsqueeze(-1)
    return groups.reshape(rows, cols).to(dtype)


def fake_quantize_mxfp4(
    weight: torch.Tensor,
    *,
    rounding: str = ROUNDING_RTN,
    scale_rule: str = SCALE_RULE_MILES,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Round-trip ``weight`` through :func:`quantize_mxfp4` and :func:`dequantize_mxfp4` in ``weight.dtype``."""
    packed, scale = quantize_mxfp4(weight, rounding=rounding, scale_rule=scale_rule, generator=generator)
    return dequantize_mxfp4(packed, scale, dtype=weight.dtype)
