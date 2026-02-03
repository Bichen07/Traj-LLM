import argparse
import json
import os
import pickle
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from finetune.trajectory_encoder import TrajectoryEncoder, TrajectoryEncoderConfig


def load_data(path: str):
    if path.endswith(".json"):
        with open(path, "r") as f:
            return json.load(f)
    if path.endswith(".jsonl"):
        data = []
        with open(path, "r") as f:
            for line in f:
                data.append(json.loads(line))
        return data
    if path.endswith(".pkl") or path.endswith(".pickle"):
        with open(path, "rb") as f:
            return pickle.load(f)
    if path.endswith(".npz"):
        return dict(np.load(path, allow_pickle=True))
    if path.endswith(".npy"):
        return np.load(path, allow_pickle=True)
    raise ValueError(f"Unsupported file type: {path}")


def ensure_agents(traj):
    if len(traj) == 0:
        return []
    first = traj[0]
    if isinstance(first, (list, tuple)) and len(first) > 0 and isinstance(first[0], (list, tuple)):
        return traj  # already (N, T, F)
    return [traj]  # wrap to (1, T, F)


def batch_to_tensor(batch: List[List[List[List[float]]]], pad_value: float) -> Tuple[torch.Tensor, torch.Tensor]:
    # batch: List[agents][points][feat]
    max_agents = max(len(x) for x in batch)
    max_t = 0
    feat_dim = None
    for traj in batch:
        for agent in traj:
            max_t = max(max_t, len(agent))
            if feat_dim is None and len(agent) > 0:
                feat_dim = len(agent[0])
    if feat_dim is None:
        raise ValueError("Empty trajectory batch")

    pad_point = [pad_value] * feat_dim
    padded = []
    lengths = []
    for traj in batch:
        agents = []
        agent_lengths = []
        for agent in traj:
            agent_lengths.append(min(len(agent), max_t))
            pts = agent[:max_t]
            if len(pts) < max_t:
                pts = pts + [pad_point] * (max_t - len(pts))
            agents.append(pts)
        if len(agents) < max_agents:
            agents.extend([[pad_point] * max_t] * (max_agents - len(agents)))
            agent_lengths.extend([0] * (max_agents - len(agent_lengths)))
        padded.append(agents)
        lengths.append(agent_lengths)

    padded = torch.tensor(padded, dtype=torch.float32)
    lengths = torch.tensor(lengths, dtype=torch.long)
    return padded, lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to data file (.json/.jsonl/.pkl/.npz/.npy)")
    parser.add_argument("--traj-key", default="traj_points", help="Trajectory field key for json/jsonl")
    parser.add_argument("--id-key", default="id", help="ID field key for json/jsonl")
    parser.add_argument("--output-dir", default="output/traj_embeddings", help="Output dir")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--per-agent", action="store_true", help="Save per-agent embeddings (B,N,D)")
    parser.add_argument("--pad-value", type=float, default=-100.0)
    parser.add_argument("--input-dim", type=int, default=2)
    parser.add_argument("--model-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--pool", default="mean", choices=["mean", "max"])
    args = parser.parse_args()

    data = load_data(args.input)

    if isinstance(data, dict) and "trajectories" in data:
        trajectories = data["trajectories"]
        ids = data.get("ids", np.arange(len(trajectories)))
    elif isinstance(data, list):
        trajectories = [ensure_agents(d[args.traj_key]) for d in data]
        ids = [d.get(args.id_key, i) for i, d in enumerate(data)]
    elif isinstance(data, np.ndarray):
        trajectories = data
        ids = np.arange(len(trajectories))
    else:
        raise ValueError("Unsupported data structure")

    os.makedirs(args.output_dir, exist_ok=True)

    cfg = TrajectoryEncoderConfig(
        input_dim=args.input_dim,
        model_dim=args.model_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        max_len=args.max_len,
        pool=args.pool,
        pad_value=args.pad_value,
    )
    model = TrajectoryEncoder(cfg).to(args.device)
    model.eval()

    all_embeds = []
    all_ids = []
    with torch.no_grad():
        for i in range(0, len(trajectories), args.batch_size):
            batch = trajectories[i : i + args.batch_size]
            if isinstance(batch, np.ndarray):
                # assume shape (B, T, F) or (B, N, T, F)
                x = torch.tensor(batch, dtype=torch.float32)
                lengths = None
            else:
                batch = [ensure_agents(t) for t in batch]
                x, lengths = batch_to_tensor(batch, args.pad_value)

            x = x.to(args.device)
            if lengths is not None:
                lengths = lengths.to(args.device)

            embeds = model(x, lengths=lengths)
            if embeds.dim() == 3 and not args.per_agent:
                embeds = embeds.mean(dim=1)

            all_embeds.append(embeds.cpu().numpy())
            all_ids.extend(ids[i : i + args.batch_size])

    all_embeds = np.concatenate(all_embeds, axis=0)
    all_ids = np.array(all_ids)
    np.save(os.path.join(args.output_dir, "embeddings.npy"), all_embeds)
    np.save(os.path.join(args.output_dir, "ids.npy"), all_ids)


if __name__ == "__main__":
    main()
