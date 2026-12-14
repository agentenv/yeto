"""Process-wide hooks required by explicitly attested Yeto RL recipes."""

from __future__ import annotations

import importlib.util
import os
import sys
import time


def _miles_installed() -> bool:
    if "miles" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("miles") is not None
    except (ImportError, ValueError):
        return False


if _miles_installed():
    # Canonical LoRA on a non-gated linear_fc1 (Nemotron-H relu2 MLP): Miles names it
    # linear_fc1_up, which Megatron-Bridge adapts whole. Only a target Miles refused changes.
    from yeto.rl.adapters.miles.lora_non_gated_fc1 import install as _install_non_gated_fc1

    _install_non_gated_fc1()
    # The HF LoRA target layout of Nemotron-H: Miles' adapter save / export needs one per family
    # (a LoRA buffer trainer's --save-hf and its releases). Added only where Miles defines none.
    from yeto.rl.adapters.miles.lora_nemotron_h_layout import install as _install_nemotron_h_layout

    _install_nemotron_h_layout()

if os.environ.get("YETO_DSV4_EXPERT_CLONE") == "1":
    from yeto.rl.adapters.miles.models.deepseek_v4.sglang_clone import install

    install()

if os.environ.get("YETO_DSV4_CLONE_ONLY_LORA_PORTS") == "1":
    # Clone-only expert LoRA on the ports Miles layout.
    from yeto.rl.adapters.miles.models.deepseek_v4.ports_runtime import install_clone_only

    install_clone_only()

if os.environ.get("YETO_DSV4_EXPERT_FULL_PORTS") == "1":
    # Expert-full on the ports Miles layout.
    from yeto.rl.adapters.miles.models.deepseek_v4.ports_runtime import install

    install()


if os.environ.get("YETO_PARTIAL_EXPERTS_SELECTION"):
    # Generic partial experts (in-place selection): freeze all but the selected experts.
    from yeto.rl.adapters.miles.models.partial_experts.in_place import install as _install_partial_experts

    _install_partial_experts()


if os.environ.get("YETO_WEIGHT_UPDATE_NCCL_CHANNELS"):
    # The trainer's weight-update NCCL group takes the SGLang engines' pinned channel count.
    from yeto.rl.adapters.miles.weight_update_channels import install as _install_weight_update_channels

    _install_weight_update_channels()


if os.environ.get("YETO_SGLANG_MXFP4_INPLACE") == "1":
    # In-place reload of MXFP4 routed experts on SGLang's SM100 trtllm-gen path
    # (every SGLang process, including the spawned schedulers).
    from yeto.rl.adapters.sampler_engines.sglang_mxfp4_reload import install as _install_mxfp4_inplace

    _install_mxfp4_inplace()


if os.environ.get("YETO_SGLANG_PRM_V6") == "1":
    # PRM-V6 sampler image: SGLang learns the --enable-prm-v6 / --prm-* flags, RadixCache gets
    # the anti-poisoning key transform and Kimi-K3.x mounts the PRM overlay (every SGLang
    # process, including the spawned schedulers). The hooks stay inert without --enable-prm-v6.
    from yeto.sglang_prm_v6.site_hook import install_runtime_hooks as _install_prm_v6_runtime_hooks

    _install_prm_v6_runtime_hooks()


def _install_tms_post_pause_hold() -> None:
    """Hold a Miles trainer actor after TMS pause for crash attribution.

    ``TMS_INIT_ENABLE`` is injected only into offloaded Megatron trainer Ray
    workers.  Requiring it here avoids importing Miles in the controller,
    rollout actors, SGLang workers, or ordinary Yeto commands.  The wrapper is
    deliberately outside Miles' ``with_logs`` decorator: a successful
    ``sleep phase=end`` followed by ``hold phase=start`` proves pause returned,
    while the matching end marker proves the paused process survived the full
    diagnostic window before the Ray method returned.
    """

    raw = os.environ.get("YETO_TMS_POST_PAUSE_IDLE_S")
    if raw is None or os.environ.get("TMS_INIT_ENABLE") != "1":
        return
    seconds = float(raw)
    if not 0 <= seconds <= 300:
        raise RuntimeError("YETO_TMS_POST_PAUSE_IDLE_S must be in [0, 300]")

    from miles.backends.megatron_utils.actor import MegatronTrainRayActor

    original = MegatronTrainRayActor.sleep
    if getattr(original, "_yeto_post_pause_hold", False):
        return

    def sleep_with_post_pause_hold(self):
        result = original(self)
        rank = os.environ.get("RANK", "unknown")
        print(
            "[yeto-tms-post-pause] "
            f"phase=start pid={os.getpid()} rank={rank} seconds={seconds:g}",
            flush=True,
        )
        time.sleep(seconds)
        print(
            "[yeto-tms-post-pause] "
            f"phase=end pid={os.getpid()} rank={rank} seconds={seconds:g}",
            flush=True,
        )
        return result

    sleep_with_post_pause_hold._yeto_post_pause_hold = True
    sleep_with_post_pause_hold.__name__ = original.__name__
    sleep_with_post_pause_hold.__qualname__ = original.__qualname__
    MegatronTrainRayActor.sleep = sleep_with_post_pause_hold


_install_tms_post_pause_hold()
