"""
Iteration-2 targets for SHuBERT: k-means on one layer of the adapted model.

- fits k-means (256 clusters) on a random subset of frames of the TRAIN videos only
- writes the labels of the train and held-out videos (one line per video, one label per frame),
  the same targets for the 4 heads:
    out_dir/train_{stream}.km, out_dir/heldout_{stream}.km   (4 identical files per split)
    out_dir/kmeans_layer{L}.joblib
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("OMP_NUM_THREADS", "16")

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans

STREAMS = ["face", "left_hand", "right_hand", "body_posture"]


def read_tsv(path):
    vids, lengths = [], []
    with open(path) as f:
        for line in f:
            items = line.strip().split("\t")
            if len(items) == 5:
                vids.append(Path(items[0]).stem)
                lengths.append(int(items[4]))
    return vids, lengths


def load_layer(feat_dir, vid, n, layer):
    x = np.load(feat_dir / f"{vid}.npy", mmap_mode="r")
    assert x.shape[1] == n, f"{vid}: {x.shape[1]} frames vs {n} in tsv"
    return x, layer - 1


def main(args):
    data_dir, feat_dir, out_dir = Path(args.data_dir), Path(args.feat_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    splits = {name: read_tsv(data_dir / f"{name}.tsv") for name in ["train", "heldout"]}
    print({name: len(v[0]) for name, v in splits.items()}, f"videos, layer {args.layer}")

    # Fit on a random subset of train frames
    feats = []
    for vid, n in zip(*splits["train"]):
        x, l = load_layer(feat_dir, vid, n, args.layer)
        idx = np.sort(rng.choice(n, max(1, int(n * args.frac)), replace=False))
        feats.append(np.asarray(x[l, idx], dtype=np.float32))
    X = np.concatenate(feats)
    print(f"Fitting k-means on {X.shape[0]} frames, dim {X.shape[1]}")
    km = MiniBatchKMeans(n_clusters=args.n_clusters, init="k-means++", max_iter=100, batch_size=10000,
                         tol=0.0, max_no_improvement=100, n_init=3, reassignment_ratio=0.0,
                         random_state=args.seed, verbose=0)
    km.fit(X)
    joblib.dump(km, out_dir / f"kmeans_layer{args.layer}.joblib")

    # Labels for every frame of train and held-out videos
    for name, (vids, lengths) in splits.items():
        lines, used = [], set()
        for vid, n in zip(vids, lengths):
            x, l = load_layer(feat_dir, vid, n, args.layer)
            labels = km.predict(np.asarray(x[l], dtype=np.float32))
            used.update(np.unique(labels).tolist())
            lines.append(" ".join(map(str, labels)))
        text = "\n".join(lines) + "\n"
        for s in STREAMS:  # same targets for the 4 heads
            with open(out_dir / f"{name}_{s}.km", "w") as f:
                f.write(text)
        print(f"[{name}] {len(lines)} videos written, clusters used: {len(used)}/{args.n_clusters}")

    print(f"Done: labels in {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="dir with train.tsv and heldout.tsv")
    parser.add_argument("--feat_dir", required=True, help="SHuBERT features of the adapted model, (12, T, 768) per video")
    parser.add_argument("--out_dir", required=True, help="e.g. <data_dir>/labels_iter2")
    parser.add_argument("--layer", type=int, default=6, help="1-based layer number")
    parser.add_argument("--frac", type=float, default=0.15, help="fraction of train frames used to fit k-means")
    parser.add_argument("--n_clusters", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())