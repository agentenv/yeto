"""Ordered DeepSeek-V4.1 overlay for the editable Miles checkout in the trainer image."""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

from ...pins import MILES_DSV41_PINS, MILES_DSV41_UPSTREAM_COMMIT


class OverlayPatch(NamedTuple):
    filename: str
    description: str
    sha256: str
    base_commit: str = MILES_DSV41_UPSTREAM_COMMIT


_PATCH_DIR = Path(__file__).resolve().parents[2] / "overlays" / "dsv41"
DSV41_OVERLAY_PATCHES = (
    OverlayPatch("02_p0_2_indexer_compact_candidates.patch",
                 "Bit-pack DSA candidate masks, including packed samples and pipeline transfers.",
                 "bf4343d383b1672c9a4075c15e475e830808140d4e29870f32690e472e7d9268"),
    OverlayPatch("03_p0_4_snapshot_preserve_engram.patch",
                 "Preserve and validate frozen Engram weights and scales in HF snapshots.",
                 "83067109a814a2905681839191ef4da7d8695fe227af3f8f7e0d99f7dce20352"),
    OverlayPatch("04_p0_5_entropy_guarantee.patch",
                 "Run actor forward scoring for entropy even when using rollout log-probs.",
                 "4dff4241adb487c021cfc6749abcc5e504e877251d8685f3f9dab743e87ee06c"),
    OverlayPatch("05_p0_9_omit_replay_from_debug_dumps.patch",
                 "Allow debug dumps to omit replay tensors and avoid retaining replay columns.",
                 "676466e1c6780529dd31251fa0ffd6673d55d5bcd666b6d5abd6f588920de1b9"),
    OverlayPatch("06_p0_6_dsv41_wraps_gpt_forward.patch",
                 "Preserve the GPTModel.forward signature through the V4.1 wrapper.",
                 "e915c17ad40d2f92cbe6f85bd521ac21f87215037469ecb4378eb87f535ce29e"),
    OverlayPatch("07_host_offload_drain_and_peak_hbm.patch",
                 "Reuse checkpoint slabs and Engram rows, rebuild carry layouts on CPU and fuse mHC.",
                 "d194b2951eb7dfedd0c08297c6b08e6f63972f358a9175ff51c0a130c7342796"),
    OverlayPatch("08_yeto_f1_surface.patch",
                 "Expose rank plugins, sliced extension config and rollout statistics.",
                 "d3b489a3d3cb5147fdca7efc49434439d9bf3ccabef114d66612889b7521fdc0"),
    OverlayPatch("09_swe_cp_boundary_gather.patch",
                 "Gather the packed CP boundary and its gradient on the existing group.",
                 "44f61ce4b568ad0c5babd1b49a697377810a3730a0d1242e0894292c65bdcd18"),
)
# git write-tree after applying the eight patches with --index. HEAD stays
# upstream, while the tree binds every file, including untouched sources.
DSV41_OVERLAY_TREE = "a473e64e58bef902c8abd866a2b69b9540d41403"


def patch_paths() -> tuple[Path, ...]:
    return tuple(_PATCH_DIR / patch.filename for patch in DSV41_OVERLAY_PATCHES)


def verify_patch_bundle() -> None:
    """Check the installed package data before touching the Miles checkout."""
    seen: set[tuple[str, str]] = set()
    for patch, path in zip(DSV41_OVERLAY_PATCHES, patch_paths(), strict=True):
        if patch.base_commit != MILES_DSV41_UPSTREAM_COMMIT or not path.is_file():
            raise ValueError(f"Missing or incorrectly targeted Miles patch: {patch.filename}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != patch.sha256:
            raise ValueError(f"SHA-256 mismatch for {patch.filename}")
        sections = data.decode().split("diff --git ")
        if sections[0] or len(sections) < 2:
            raise ValueError(f"Missing git diff header in {patch.filename}")
        for section in sections[1:]:
            header, *hunks = re.split(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@[^\n]*\n", section, flags=re.M)
            target = re.match(r"a/(\S+) b/\1\n", header)
            if target:
                path_name = target[1]
                source = "/dev/null" if "\nnew file mode " in header else f"a/{path_name}"
                if not header.endswith(f"--- {source}\n+++ b/{path_name}\n"):
                    target = None
            if not target or not hunks:
                raise ValueError(f"Invalid unified diff in {patch.filename}")
            for hunk in hunks:
                # Keep context to distinguish the same drain call before and after saving.
                key = target[1], hunk
                if not re.search(r"^[+-]", hunk, re.M) or key in seen:
                    raise ValueError(f"Empty or duplicate hunk in {patch.filename} for {target[1]}")
                seen.add(key)


def apply_command(miles_root: str = "/root/miles") -> list[str]:
    """Command for the image build or each node before starting Ray."""
    return ["python3", "-m", f"{__package__}.overlays", str(miles_root)]


def verify_overlay_tree(root: Path, *, apply: bool = False) -> None:
    """Accept only the pinned overlay. Optionally install it on a pristine base."""
    verify_patch_bundle()

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("rev-parse", "HEAD") != MILES_DSV41_UPSTREAM_COMMIT:
        raise RuntimeError("Wrong Miles base commit for the dsv41 overlay")
    if not MILES_DSV41_PINS.accepts_origin(git("config", "--get", "remote.origin.url")):
        raise RuntimeError("Wrong Miles origin for the dsv41 overlay")
    if apply and git("rev-parse", "--abbrev-ref", "HEAD") != "HEAD":
        git("checkout", "--detach", "HEAD")
    if apply and not git("status", "--porcelain", "--untracked-files=all"):
        git("apply", "--index", "--whitespace=error", *map(str, patch_paths()))
    if (git("write-tree") != DSV41_OVERLAY_TREE or git("diff", "--name-only")
            or git("ls-files", "--others", "--exclude-standard")):
        raise RuntimeError("Miles checkout does not match the pinned dsv41 overlay tree")


if __name__ == "__main__":
    verify_overlay_tree(Path(sys.argv[1]).expanduser().resolve(), apply=True)
