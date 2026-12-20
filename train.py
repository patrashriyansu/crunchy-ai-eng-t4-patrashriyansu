import argparse
import json
import math
from pathlib import Path
import time
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

ROOT = Path(__file__).resolve().parent


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        assert width % heads == 0
        self.heads, self.dim = heads, width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.dim).permute(2, 0, 3, 1, 4)
        weights = (q @ k.transpose(-2, -1) / math.sqrt(self.dim)).softmax(dim=-1)
        return self.out((weights @ v).transpose(1, 2).reshape(b, n, d))


class Layer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attn = Attention(width, heads)
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4*width), nn.ReLU(), nn.Linear(4*width, width))

    def forward(self, x):
        x = self.n1(x + self.attn(x))
        return self.n2(x + self.ff(x))


class Reverser(nn.Module):
    def __init__(self, positions=True, length=8, vocab=16):
        super().__init__()
        self.positions = positions
        self.emb = nn.Embedding(vocab, 64)
        self.pos = nn.Parameter(torch.randn(1, length, 64) * .2)
        self.layers = nn.Sequential(Layer(64, 4), Layer(64, 4))
        self.head = nn.Linear(64, vocab)

    def forward(self, x):
        h = self.emb(x)
        if self.positions:
            h = h + self.pos[:, :x.size(1)]
        return self.head(self.layers(h))


def experiment(positions, epochs):
    torch.manual_seed(42)
    model = Reverser(positions)
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    gen = torch.Generator().manual_seed(123)
    test = torch.randint(16, (1024, 8), generator=gen)
    start = time.perf_counter()
    history = []
    for epoch in range(epochs):
        model.train()
        for _ in range(32):
            x = torch.randint(16, (64, 8), generator=gen)
            opt.zero_grad()
            loss = F.cross_entropy(model(x).reshape(-1, 16), x.flip(1).reshape(-1))
            loss.backward(); opt.step()
        if epoch % 5 == 4 or epoch == epochs-1:
            model.eval()
            with torch.no_grad():
                pred = torch.cat([model(x).argmax(-1) for x in test.split(64)])
            history.append({"epoch": epoch+1, "token_accuracy": float((pred == test.flip(1)).float().mean()),
                            "sequence_accuracy": float((pred == test.flip(1)).all(1).float().mean())})
    if positions:
        np.savez_compressed(ROOT/"demo_model.npz",
                            **{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    return {"history": history, "seconds": time.perf_counter()-start}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=25)
    args = p.parse_args()
    torch.set_num_threads(2)
    results = {"with_positions": experiment(True, args.epochs),
               "without_positions": experiment(False, args.epochs)}
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
