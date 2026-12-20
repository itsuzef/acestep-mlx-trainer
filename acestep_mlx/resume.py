"""Atomic, pickle-free MLX training snapshots."""
import hashlib
import json
from pathlib import Path
import tempfile

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(args, files):
    root = args.checkpoint
    return dict(version=1, model=digest(root/"model.safetensors"),
                config=digest(root/"config.json"),
                inputs=[[p.name, digest(p)] for p in files],
                batch_size=1, rank=args.rank, alpha=args.alpha, lr=args.lr,
                max_frames=args.max_frames, cfg=args.cfg_dropout, seed=args.seed)


def save(root, model, optimizer, step, identity, export):
    dest = root / f"step-{step:07d}"
    if dest.exists():
        raise FileExistsError(dest)
    temp = Path(tempfile.mkdtemp(prefix=".pending-", dir=root))
    tensors = {"adapter."+k: v for k, v in tree_flatten(model.trainable_parameters())}
    tensors.update({"optim."+k: v for k, v in tree_flatten(optimizer.state)})
    mx.save_safetensors(str(temp/"state.safetensors"), tensors)
    (temp/"state.json").write_text(json.dumps(dict(step=step, identity=identity), indent=2)+"\n")
    export(temp/"adapter")
    temp.rename(dest)
    return dest


def restore(path, model, optimizer, identity):
    meta = json.loads((path/"state.json").read_text())
    if meta["identity"] != identity:
        raise ValueError("Checkpoint input/model/config identity mismatch")
    data = mx.load(str(path/"state.safetensors"))
    flat = dict(tree_flatten(model.trainable_parameters()))
    new = {k.removeprefix("adapter."): v for k,v in data.items() if k.startswith("adapter.")}
    if set(new) != set(flat) or any(
        (v.shape, v.dtype) != (flat[k].shape, flat[k].dtype) for k,v in new.items()
    ):
        raise ValueError("Adapter state structure mismatch")
    optimizer.init(model.trainable_parameters())
    expected = dict(tree_flatten(optimizer.state))
    state = {k.removeprefix("optim."): v for k,v in data.items() if k.startswith("optim.")}
    if set(state) != set(expected) or any(
        (v.shape, v.dtype) != (expected[k].shape, expected[k].dtype) for k,v in state.items()
    ):
        raise ValueError("Optimizer state structure mismatch")
    if state["step"].item() != meta["step"]:
        raise ValueError("Optimizer/global step mismatch")
    model.update(tree_unflatten(list(new.items())))
    optimizer.state = tree_unflatten(list(state.items()))
    mx.eval(model.trainable_parameters(), optimizer.state)
    return meta["step"]
