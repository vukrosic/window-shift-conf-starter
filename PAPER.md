# Shift the Window Start Each Epoch, and 16 Epochs Cost Like 10

## Abstract

When a model reads the same text many times, cutting that text into training windows at a new starting point each epoch makes the repeats hurt less, and the saving grows with the number of epochs. Muennighoff et al. (2023) showed that repeated text loses value after about 4 epochs, but every epoch used the same windows. We measure the gain from a new cut in epochs: how many epochs of identical windows cost the same loss. In 495 small-scale runs (0.13M-0.29M parameters, each point at its best learning rate), the gain is small up to 4 epochs. At 16 epochs over 1M training tokens, a new cut each epoch costs what about 10 epochs of identical windows cost. Two alternating cuts give the whole gain, so random new cuts are not needed. Window length from 32 to 128 tokens does not change the gain. Tuned weight decay closes the same gap in the smallest setting and the two do not add up there. The main limits are models under 0.3M parameters and no GPU check.

![](figs/fig1_main.png)

**Figure 1.** A new window cut each epoch buys more epochs the more often the text repeats. (a) Loss above the fresh-text run (1 epoch) at a fixed total number of training tokens, against how many times the same text is read. Dashed: the same windows every epoch; solid: the same text cut at a new random start each epoch. (b) Epochs gained: the epoch count of the solid curve minus the epoch count at which the dashed curve reaches the same loss. Blue: 0.13M parameters, 126k training tokens, windows of 32, 64 or 128 tokens. Orange: windows of 128 tokens, 1M training tokens, 0.18M and 0.29M parameters. Every point is the lowest loss over a learning-rate sweep.

## 1 Introduction

A language model trains on windows: fixed-length pieces of text, for example 64 tokens each. When the data runs out, the usual fix is to read it again. Most training code cuts the text into windows once, so every epoch shows the model the exact same windows in a new order. A second option costs nothing: cut the same text at a new starting point each epoch. With windows of 64 tokens and a start offset of 20, the window that held tokens 0-63 now holds tokens 20-83. The text is the same; the windows are new.

Muennighoff et al. (2023) measured how fast repeated text loses value: about 4 epochs are almost as good as new text, and the value of each later repeat decays. Their runs repeat the same windows. Recent work makes repeats worth more with heavier weight decay (Kim et al., 2025), dropout (Xue et al., 2023), token noise (Chen et al., 2026) or different tokenizations of the same text (Cosma et al., 2026). None of them reports the window start as a knob. Our earlier runs on learning rates under repetition used new cuts only as a check on its cause and did not measure the gain.

We measure the gain in epochs. We find:

1. **The gain grows with the number of epochs.** Below 4 epochs it is at most 0.6 epochs. At 16 epochs over 1M tokens, a new cut each epoch costs what 10.0-10.5 epochs of identical windows cost (Section 3.1).
2. **Two cuts are enough.** Alternating between two fixed cuts gives the same gain as a new random cut every epoch (Section 3.2).
3. **Window length does not change it.** Windows of 32, 64 and 128 tokens give the same gain at the same model and token count (Section 3.1).
4. **It matches tuned weight decay, and they do not add up** in the smallest setting (Section 3.3).

Who it is for: anyone who trains on a fixed corpus that has to be repeated and wants a free change to the data loader before tuning regularization.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens. Cosine learning-rate decay with 5% warmup, no weight decay unless stated.

**Repetition at a fixed token budget.** Each run trains on a fixed total number of tokens. We take the first U tokens of the training file, cut them into windows, and read them in a new random order each epoch, so the number of epochs is total tokens / U. Three cut modes: *same windows* (one cut for the whole run); *new cut each epoch* (from the second epoch on, the text is cut at a random start offset between 1 and the window length); *two cuts* (offset 0 and half the window length on alternating epochs). Loss is measured on 8,192 held-out tokens.

**Settings.** Five settings. Three use 2 layers, width 40 (125,720 parameters) and 126k training tokens, with windows of 32, 64 and 128 tokens. Two use 3 layers, windows of 128 tokens and 1M training tokens, at width 48 (181,680 parameters) and width 64 (291,360 parameters). Every point is the lowest loss over a sweep of 5-14 learning rates spaced 1.4x apart.

**Epochs gained.** For a run with a new cut at E epochs, we find the epoch count E' at which the same-windows curve reaches the same loss, by linear interpolation of loss against log epochs. The gain is E - E'.

**Runs.** 495 runs: 337 reused from our earlier learning-rate runs under repetition (same code, checked to reproduce two of its rows exactly) and 158 new. Runs in the 126k-token settings take about 2 s on a laptop CPU; the reused 1M-token runs take 40-55 s.

## 3 Results

### 3.1 The gain grows with epochs, not with window length

Figure 1 shows the main result. At 2-4 epochs a new cut changes the loss by 0.005-0.035 nats, near run-to-run noise, and buys at most 0.6 epochs. The gain then grows fast. At 1M training tokens and 16 epochs, a new cut each epoch lowers the loss above fresh text from 0.90 to 0.60 nats (0.18M parameters) and from 1.05 to 0.72 nats (0.29M parameters). The same identical-window loss is reached at 10.5 and 10.0 epochs, so the new cut buys 5.5-6.0 epochs.

In the 126k-token settings the gain is smaller: at 12 epochs a new cut costs what 9.8-10.1 epochs of identical windows cost, and at 16 epochs (windows of 64) what 12.6 epochs cost. Windows of 32, 64 and 128 tokens give the same gain within 0.3 epochs at every epoch count, though a longer window means fewer windows and fewer distinct start positions per token.

### 3.2 Two cuts are enough

![](figs/fig2_control.png)

**Figure 2.** (a) Windows of 64 tokens, 126k training tokens: two alternating cuts (offset 0 and 32) give the same loss as a new random cut every epoch. (b) Muon weight decay swept from 0 to 100 at 8 and 12 epochs, each value at its best learning rate: tuned weight decay brings identical windows to the loss of new cuts, and adds almost nothing to new cuts.

If the gain came from never showing the model the same window twice, more distinct cuts would help more. With two alternating cuts each exact window still appears E/2 times. Figure 2a shows two cuts match a new cut every epoch: at 8 epochs both cost what 6.9 epochs of identical windows cost, and at 12 epochs two cuts cost 10.3 epochs against 10.1. In this setting, what matters is that the window borders move at all, not that every epoch is new.

### 3.3 Compared with tuned weight decay

Heavier weight decay is the strongest published fix for repeated data that needs no extra model (Kim et al., 2025). We swept Muon weight decay from 0 to 100 at windows of 64 and 126k tokens. With identical windows, the best weight decay (30) lowers the loss from 5.549 to 5.482 at 8 epochs and from 5.796 to 5.690 at 12 epochs. A new cut each epoch with no weight decay reaches 5.473 and 5.689, the same within noise. Together they reach 5.468 and 5.687, at most 0.014 better than weight decay alone. In this small setting, the new cut is a free replacement for a weight-decay sweep rather than an extra gain. Whether they add up at 1M tokens, where the cut buys 6 epochs, is not tested.

## 4 Related work

Muennighoff et al. (2023) fit how the value of repeated text decays with epochs at large scale; we measure how a new window cut changes that decay at small scale. Hernandez et al. (2022) showed that repeating a small part of the data can hurt a model far more than its share. Kim et al. (2025) found that weight decay about 30 times larger than usual, plus ensembling, makes repeated data go further. Xue et al. (2023) found dropout helps under repetition. Chen et al. (2026) test token noise, sequence permutations and predicting tokens further ahead. Cosma et al. (2026) feed the same text in different tokenizations, which, like a new cut, changes the token sequence while keeping the text. A new cut is the simplest change of this kind: it keeps every token and only moves the window borders.

## 5 Limits

- **Scale.** Models have 0.13M-0.29M parameters and see at most 1M training tokens. The gain grew from the 126k-token to the 1M-token settings; whether it keeps growing at 20M parameters is open. No GPU check has been run.
- **Two causes mixed.** The 1M-token settings differ from the 126k-token ones in model size, depth, token count and batch at once, so which of these makes the gain larger is not separated.
- **Weight decay only in one setting.** The comparison in Section 3.3 uses windows of 64 and 126k tokens. Dropout, token noise and tokenization variants are not run here.
- **One schedule, one tokenizer.** All runs use cosine decay and BPE 1,024.

## References

- Muennighoff, N., Rush, A., Barak, B., Le Scao, T., Tazi, N., Piktus, A., Pyysalo, S., Wolf, T., and Raffel, C. Scaling data-constrained language models. NeurIPS, 2023. arXiv:2305.16264.
- Kim, K., Kotha, S., Liang, P., and Hashimoto, T. Pre-training under infinite compute. arXiv:2509.14786, 2025.
- Xue, F., Fu, Y., Zhou, W., Zheng, Z., and You, Y. To repeat or not to repeat: Insights from scaling LLM under token-crisis. NeurIPS, 2023. arXiv:2305.13230.
- Chen, M. K., Zhang, X., Bai, F., Hu, Z., and Wang, Z. Demystifying training-time augmentation for data-constrained language model pretraining. arXiv:2606.16246, 2026.
- Cosma, A., Ruseti, S., Radoi, E., and Dascalu, M. Training with subword variants delays overfitting in repeated-data language modeling. arXiv:2601.02867, 2026.
- Hernandez, D., Brown, T., Conerly, T., DasSarma, N., Drain, D., El-Showk, S., et al. Scaling laws and interpretability of learning from repeated data. arXiv:2205.10487, 2022.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
