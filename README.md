# T4 · Attention at toy scale

Variant digit: 6. Approved paper 13, *Attention Is All You Need*. See [SUMMARY.md](SUMMARY.md) for the problem and central idea and [REPRO_GAP.md](REPRO_GAP.md) for limits.

Install the pinned PyTorch version in a virtual environment, then run `python train.py`. The script trains two models on independently generated sequences and writes `results.json`. Both runs use the same seed and schedule. The model with positions uses learned position vectors. The control omits them.

This implementation builds attention from linear projections, matrix products and softmax. It uses two encoder blocks for sequence reversal. There is no decoder or translation pipeline. See the results and discussion for the scope of the comparison.

## Public demo

The public demo runs the saved trained model using NumPy. Training and evaluation scripts remain available locally.

Install `requirements-web.txt` and run `python web_demo.py`. Open port 8000 or the port set by `PORT`.

## Deployment

[Open the public demo](https://crunchy-ai-eng-t4-patrashriyansu.onrender.com)
