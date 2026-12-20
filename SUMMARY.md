# Attention Is All You Need

Vaswani and colleagues, 2017, https://arxiv.org/abs/1706.03762

Sequence models must relate information at different positions. Recurrent networks carry a state along the sequence, which makes processing successive positions difficult to parallelize. Convolutions can process positions together, but distant interactions require multiple layers. The paper asks whether attention can provide the main mechanism for relating positions in a translation model.

The Transformer projects token representations into queries, keys and values. A query scores each key using a dot product divided by the square root of the key dimension. Softmax converts those scores into weights for a weighted sum of values. Scaling helps keep the scores from saturating softmax as the dimension grows. Several attention heads use different learned projections, and their outputs are combined. Position information is added because attention alone cannot distinguish token order. Each block also includes a position-wise feed-forward network, residual connections and normalization.

The original model uses an encoder and an autoregressive decoder. Decoder self-attention masks future output positions, and cross-attention reads encoder representations. The authors report strong translation quality on WMT 2014 with comparatively low training cost. Their big model reports 28.4 BLEU for English–German and 41.8 in Table 2 for English–French. The prose also reports 41.0 for English–French, so the table and prose should be distinguished.

This experiment isolates multi-head self-attention in a two-layer encoder that reverses fixed-length token sequences. It tests whether position information enables the model to learn an ordering operation. A position-free control is trained with the same data and schedule. This is a test of a central mechanism at toy scale. It cannot establish translation quality or reproduce the original hardware efficiency claim.
