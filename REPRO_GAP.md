# Reproduction gap

The experiment tests the attention and position mechanism on synthetic reversal. The paper evaluates a full encoder–decoder on translation. Token accuracy here and BLEU in the paper measure different outcomes and cannot be subtracted.

## Reasons for differences, ranked

1. Task and data. Eight random tokens have a much simpler structure than natural-language translation.
2. Architecture and compute. Two small encoder blocks on CPU replace the paper’s larger encoder and decoder trained on GPUs.
3. Schedule and optimization. The experiment uses a constant learning rate and short training schedule. The original uses a warmup and decay schedule.
4. Position representation. Learned positions replace the paper’s sinusoidal encoding.
5. Implementation choices. Initialization and data generation differ. No suspected paper error is needed to explain the gap.

## Choices the paper does not specify for this experiment

The reversal vocabulary, length, random seed, number of synthetic examples, learned position initialization and control condition are choices made for this toy task. The paper does not prescribe them.

## Comparison

| Measurement | Published result | This experiment |
|---|---|---|
| WMT14 English–German BLEU | 28.4, Table 2 | Not measured |
| WMT14 English–French BLEU | 41.8, Table 2 | Not measured |
| Sequence reversal accuracy | Not reported | See results.json |

The original paper’s prose also gives 41.0 for English–French. The table above uses its Table 2 value. Source https://arxiv.org/html/1706.03762v7
