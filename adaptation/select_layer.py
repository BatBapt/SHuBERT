"""
Layer selection for the 2nd SHuBERT iteration (contextual k-means targets).

For each candidate layer of the adapted SHuBERT (features from shubert_inference.py, shape (12, T, 768)):
- fits a k-means (256 clusters) on a random subset of frames of the TRAIN videos only
- NMI with the video id        : lower = clusters encode less the video / signer
- NMI with the iteration-1 labels (DINOv2 clusters, per stream) : very high = little new information
Reference rows: NMI between the iteration-1 labels and the video id.

Outputs: printed table + out_csv
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("OMP_NUM_THREADS", "16")

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import normalized_mutual_info_score as nmi

STREAMS = ["face", "left_hand", "right_hand", "body_posture"]


def read_train(data_dir):
    vids, lengths = [], []
    with open(data_dir / "train.tsv") as f:
        for line in f:
            items = line.strip().split("\t")
            if len(items) == 5:
                vids.append(Path(items[0]).stem)
                lengths.append(int(items[4]))
    labels = {}
    for s in STREAMS:
        with open(data_dir / "labels" / f"train_{s}.km") as f:
            labels[s] = [np.array(l.split(), dtype=np.int64) for l in f]
        assert len(labels[s]) == len(vids), f"{s}: {len(labels[s])} label lines vs {len(vids)} videos"
    return vids, lengths, labels


def main(args):
    data_dir, feat_dir = Path(args.data_dir), Path(args.feat_dir)
    vids, lengths, labels = read_train(data_dir)
    rng = np.random.default_rng(args.seed)
    print(f"{len(vids)} train videos, layers {args.layers}, {args.frac:.0%} of frames")

    # Same sampled frames for every layer
    idx = {}
    for v, n in zip(vids, lengths):
        k = max(1, int(n * args.frac))
        idx[v] = np.sort(rng.choice(n, k, replace=False))
    video_id = np.concatenate([np.full(len(idx[v]), i) for i, v in enumerate(vids)])
    iter1 = {s: np.concatenate([labels[s][i][idx[v]] for i, v in enumerate(vids)]) for s in STREAMS}

    rows = []
    for s in STREAMS:
        rows.append({"layer": f"iter1_{s}", "nmi_video": nmi(video_id, iter1[s]),
                     **{f"nmi_iter1_{t}": (1.0 if t == s else nmi(iter1[t], iter1[s])) for t in STREAMS},
                     "clusters_used": len(np.unique(iter1[s]))})

    for layer in args.layers:
        feats = []
        for v, n in zip(vids, lengths):
            x = np.load(feat_dir / f"{v}.npy", mmap_mode="r")
            assert x.shape[1] == n, f"{v}: {x.shape[1]} frames vs {n} in train.tsv"
            feats.append(np.asarray(x[layer - 1, idx[v]], dtype=np.float32))
        X = np.concatenate(feats)
        print(f"[layer {layer}] k-means on {X.shape[0]} frames, dim {X.shape[1]}")
        km = MiniBatchKMeans(n_clusters=args.n_clusters, init="k-means++", max_iter=100, batch_size=10000,
                             tol=0.0, max_no_improvement=100, n_init=3, reassignment_ratio=0.0,
                             random_state=args.seed)
        pred = km.fit_predict(X)
        rows.append({"layer": f"layer_{layer}", "nmi_video": nmi(video_id, pred),
                     **{f"nmi_iter1_{s}": nmi(iter1[s], pred) for s in STREAMS},
                     "clusters_used": len(np.unique(pred))})

    keys = ["layer", "nmi_video"] + [f"nmi_iter1_{s}" for s in STREAMS] + ["clusters_used"]
    print("\n" + " ".join(f"{k:>18s}" for k in keys))
    for r in rows:
        print(" ".join(f"{r[k]:>18.3f}" if isinstance(r[k], float) else f"{r[k]:>18}" for k in keys))

    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {args.out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="dir with train.tsv and labels/train_*.km (iteration 1)")
    parser.add_argument("--feat_dir", required=True, help="SHuBERT features of the adapted model, (12, T, 768) per video")
    parser.add_argument("--layers", type=int, nargs="+", default=[4, 6, 9], help="1-based layer numbers")
    parser.add_argument("--frac", type=float, default=0.15)
    parser.add_argument("--n_clusters", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_csv", default="layer_selection.csv")
    main(parser.parse_args())