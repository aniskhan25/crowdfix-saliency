#!/usr/bin/env python3
"""
Convert a train.py checkpoint into a Hugging Face Hub model repo.

    # inspect only, no upload, no network
    python scripts/export_to_hub.py --ckpt checkpoints/dhf1k_finetune/best.pth --dry-run

    # write a local safetensors repo
    python scripts/export_to_hub.py --ckpt .../best.pth --out hf_export

    # write and upload
    python scripts/export_to_hub.py --ckpt .../best.pth --repo-id aniskhan25/densfilm-crowdfix --push

Requires: pip install huggingface_hub safetensors
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.densfilm_hub import DensFiLM  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, type=Path,
                   help="best.pth from train.py")
    p.add_argument("--out", type=Path, default=Path("hf_export"),
                   help="local dir for the converted repo")
    p.add_argument("--repo-id", default=None,
                   help="e.g. aniskhan25/densfilm-crowdfix (required with --push)")
    p.add_argument("--push", action="store_true", help="upload to the Hub")
    p.add_argument("--private", action="store_true", help="create repo as private")
    p.add_argument("--dry-run", action="store_true",
                   help="load and verify the checkpoint, then stop")
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--clip-len", type=int, default=8)
    p.add_argument("--frame-size", nargs=2, type=int, default=[224, 384])
    p.add_argument("--card", type=Path, default=Path("MODEL_CARD.md"),
                   help="model card copied in as README.md if present")
    return p.parse_args()


def extract_state_dict(ckpt: dict) -> tuple[dict, dict]:
    """Return (state_dict, metadata) from a train.py checkpoint."""
    if not isinstance(ckpt, dict):
        raise SystemExit("ERROR: checkpoint is not a dict — unexpected format.")

    # train.py saves {"epoch", "model", "optimizer", "scheduler", "best_val"}
    if "model" in ckpt:
        sd = ckpt["model"]
        meta = {k: ckpt[k] for k in ("epoch", "best_val") if k in ckpt}
    elif "state_dict" in ckpt:
        sd = ckpt["state_dict"]
        meta = {}
    else:
        # a bare state dict
        sd, meta = ckpt, {}

    # train.py already unwraps DDP via model.module, but strip defensively.
    if any(k.startswith("module.") for k in sd):
        print("  note: stripping 'module.' prefix (DDP-wrapped save)")
        sd = {k.removeprefix("module."): v for k, v in sd.items()}

    return sd, meta


def main():
    args = parse_args()

    if args.push and not args.repo_id:
        raise SystemExit("ERROR: --push requires --repo-id")
    if not args.ckpt.is_file():
        raise SystemExit(f"ERROR: checkpoint not found: {args.ckpt}")

    print(f"Loading {args.ckpt} ({args.ckpt.stat().st_size / 1e6:.1f} MB)")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd, meta = extract_state_dict(ckpt)
    if meta:
        print(f"  checkpoint metadata: {meta}")

    # pretrained_backbone=False: weights come from the checkpoint, so there is
    # no reason to download Kinetics-400 first.
    model = DensFiLM(
        dropout=args.dropout,
        pretrained_backbone=False,
        clip_len=args.clip_len,
        frame_size=tuple(args.frame_size),
    )

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"  MISSING {len(missing)} keys (first 10): {missing[:10]}")
    if unexpected:
        print(f"  UNEXPECTED {len(unexpected)} keys (first 10): {unexpected[:10]}")
    if missing or unexpected:
        raise SystemExit(
            "ERROR: state dict does not match DensFiLM. Refusing to publish a\n"
            "       partially-initialised model. Check --dropout and that this\n"
            "       checkpoint came from --model density_swin."
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  loaded cleanly: {n_params/1e6:.1f}M parameters")

    model.eval()
    with torch.no_grad():
        h, w = args.frame_size
        dummy = torch.zeros(1, 3, args.clip_len, h, w)
        sal, logits = model(dummy)                      # self-derived density
        sal_gt, _ = model(dummy, torch.zeros(1, dtype=torch.long))
    print(f"  forward OK: saliency {tuple(sal.shape)} "
          f"range [{sal.min():.3f}, {sal.max():.3f}], logits {tuple(logits.shape)}")
    assert sal.shape == (1, 1, h, w), f"unexpected output shape {sal.shape}"
    assert sal_gt.shape == sal.shape

    if args.dry_run:
        print("\nDry run complete — nothing written.")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    print(f"\nWrote {args.out}/ :")
    for f in sorted(args.out.iterdir()):
        print(f"  {f.name}  ({f.stat().st_size / 1e6:.1f} MB)")

    if args.card.is_file():
        (args.out / "README.md").write_text(args.card.read_text())
        print(f"  README.md  (from {args.card})")
    else:
        print(f"  WARNING: {args.card} not found — repo will have no model card.")

    if not args.push:
        print(f"\nNot pushing (no --push). To upload:\n"
              f"  hf upload <repo-id> {args.out} .")
        return

    print(f"\nPushing to https://huggingface.co/{args.repo_id}")
    model.push_to_hub(args.repo_id, private=args.private)

    if args.card.is_file():
        from huggingface_hub import upload_file
        upload_file(
            path_or_fileobj=str(args.card),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            commit_message="Add model card",
        )
    print(f"Done: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
