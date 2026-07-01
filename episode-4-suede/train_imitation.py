"""POC imitation — Étape 3 : behavioral cloning (obs_57 -> action_2).

MLP supervisé sur imitation_dataset.npz. La policy entraînée expose `.predict()`
pour se brancher TELLE QUELLE dans team_env (`env.set_policy("field", policy)`)
à l'étape 4.

    python train_imitation.py   ->  bc_policy.pt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).parent
torch.manual_seed(0)


class MLP(nn.Module):
    def __init__(self, d_in=57, d_out=2, h=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, h), nn.ReLU(),
            nn.Linear(h, h), nn.ReLU(),
            nn.Linear(h, d_out), nn.Tanh(),     # actions dans [-1, 1]
        )

    def forward(self, x):
        return self.net(x)


class BCPolicy:
    """Wrapper compatible team_env : `.predict(obs, deterministic=True) -> (action, None)`."""

    def __init__(self, model):
        self.model = model.eval()

    def predict(self, obs, deterministic=True):
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs, np.float32)).unsqueeze(0)
            return self.model(x).squeeze(0).numpy(), None


def main():
    d = np.load(HERE / "imitation_dataset.npz")
    X = torch.as_tensor(d["X"], dtype=torch.float32)
    Y = torch.as_tensor(d["Y"], dtype=torch.float32)
    n = X.shape[0]
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(n, generator=g)
    ntr = int(n * 0.9)
    tr, va = idx[:ntr], idx[ntr:]
    Xtr, Ytr, Xva, Yva = X[tr], Y[tr], X[va], Y[va]

    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.MSELoss()
    bs, epochs = 1024, 40
    base = float((Yva ** 2).mean())            # MSE d'une policy "toujours immobile"
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(ntr, generator=g)
        tot = 0.0
        for i in range(0, ntr, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xtr[b]), Ytr[b])
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        if ep == 1 or ep % 5 == 0:
            model.eval()
            with torch.no_grad():
                vl = float(lossf(model(Xva), Yva))
            print(f"ep {ep:2d}  train {tot / ntr:.4f}  val {vl:.4f}  (baseline immobile = {base:.4f})")

    torch.save(model.state_dict(), HERE / "bc_policy.pt")
    print(f"[OK] modèle -> {HERE / 'bc_policy.pt'}")


if __name__ == "__main__":
    main()
