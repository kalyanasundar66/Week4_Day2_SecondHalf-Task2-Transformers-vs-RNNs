# Transformers vs RNNs: LSTM and Transformer Encoder Comparison

A small PyTorch experiment comparing an LSTM classifier with a two-layer Transformer Encoder on a toy sequence-classification task: **predict whether a sequence of eight digits is in ascending (non-decreasing) order**.

The project includes dataset generation, model definitions, training and evaluation, a saved comparison table, and short conceptual notes about Transformers and recurrent networks.

## Experiment results

Both models were trained for 20 epochs on the same generated dataset and evaluated on the same held-out test split.

| Metric | LSTM | Transformer Encoder |
|---|---:|---:|
| Test accuracy | **99.75%** | 99.50% |
| Training time | **4.47 seconds** | 14.29 seconds |
| Epochs | 20 | 20 |
| Execution device | CPU | CPU |

**Observed in this run:** the LSTM achieved the slightly higher test accuracy and trained faster. The Transformer took 9.82 seconds longer, or about 3.20 times the LSTM's measured training time.

These are results from one small CPU experiment, not a general benchmark. Timing depends on the hardware, software environment, model configuration, and run conditions. The experiment does not establish that LSTMs are generally better than Transformers; it shows that a compact recurrent model can be a good fit for a very small sequence task.

## Task and dataset

The dataset is generated programmatically; no external dataset download is required.

- Total examples: 2,000
- Sequence length: 8 digits
- Digit values: 0 through 9
- Sorted examples: 1,000 (label `1`)
- Unsorted examples: 1,000 (label `0`)
- Training split: 1,600 examples (80%)
- Test split: 400 examples (20%)
- Random seed: 42

A sorted sequence is in ascending, non-decreasing order. For example, `[0, 1, 1, 4, 7, 7, 8, 9]` is sorted. A sequence such as `[0, 3, 2, 4, 5, 6, 7, 8]` is not sorted.

The generator creates equal numbers of sorted and unsorted samples, shuffles them, and returns PyTorch tensors. The training script makes an 80/20 split using a seeded generator.

## Model architectures

### LSTM classifier

- Token embedding size: 16
- LSTM hidden size: 32
- Batch-first `nn.LSTM`
- Final hidden state passed to a two-class linear classifier

### Transformer Encoder classifier

- Token embedding size: 32
- Learnable positional embeddings for up to 8 positions
- `nn.TransformerEncoderLayer` with 2 attention heads
- Feed-forward dimension: 64
- Dropout: 0.1
- `nn.TransformerEncoder` with **2 encoder layers**
- Mean pooling over sequence positions followed by a two-class linear classifier

Both models output two class scores (sorted and unsorted) and are trained with cross-entropy loss.

## Training configuration

| Setting | Value |
|---|---:|
| Framework | PyTorch |
| Device used in recorded run | CPU |
| Epochs | 20 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | CrossEntropyLoss |
| Random seed | 42 |

Training accuracy and average batch loss are printed for each epoch. Test accuracy is computed after training with the model in evaluation mode and gradient calculation disabled. Training time is measured around the training loop; evaluation time is not included.

## How to run

Use Python 3 with PyTorch installed. From the project directory, install the dependency:

```bash
pip install -r requirements.txt
```

Run the dataset generator and model shape checks:

```bash
python dataset.py
python models.py
```

Train both models and print the evaluation metrics:

```bash
python train.py
```

Display the saved comparison table:

```bash
python compare.py
```

`compare.py` reads `results/comparison_results.csv`. The CSV included in this project records the run summarized in the results table above. If you run training again and want the comparison file to reflect the new run, update the CSV with the newly measured accuracy and training-time values.

## Project structure

```text
Transformers-vs-RNNs/
├── dataset.py
├── models.py
├── train.py
├── compare.py
├── requirements.txt
├── README.md
└── results/
    └── comparison_results.csv
```

## Why Transformers became widely used instead of relying only on RNNs

1. **Parallelism during training:** An RNN processes sequence positions in order, so later positions depend on earlier hidden states. A Transformer can calculate self-attention for all input positions in parallel during training, making it easier to use modern accelerator hardware efficiently.
2. **Long-range relationships:** Self-attention allows a position to directly use information from other positions in the sequence. In recurrent models, information from distant positions has to pass through many recurrent steps.
3. **Scaling:** The Transformer design has proved effective when increasing model size, training data, and compute. This has made it a common foundation for large language and multimodal models.
4. **Transfer learning:** Large Transformer models can be pretrained on broad datasets and then adapted to other tasks through fine-tuning, prompting, or other adaptation methods. This reduces the need to train a separate model from scratch for every task.

The phrase “replaced RNNs” is a simplification: RNNs and LSTMs are still useful in some settings. Transformers became the dominant architecture for many large-scale language-model applications because of these practical advantages.

## Vanishing gradient problem (four lines)

1. During backpropagation, learning signals are passed backward through the network.
2. In a deep network or long recurrent sequence, repeated multiplication by small derivatives can make gradients shrink toward zero.
3. Early layers or earlier time steps then receive very small updates and may learn slowly or fail to capture useful dependencies.
4. LSTM gates help preserve information over time; Transformer architectures use attention and residual connections to support information flow along different paths.

## How ChatGPT-style models generate text (for a non-technical manager)

ChatGPT-style systems generate text by choosing one piece of text at a time. These pieces are called tokens; a token may be a word, part of a word, or punctuation. First, the system converts the user's message and conversation into tokens. It processes them to understand the context and estimate which token is most likely to come next. The model then selects a token based on its learned patterns and, depending on its settings, some controlled randomness. That token is added to the conversation. The model repeats the same process, using the updated text to predict the next token. This continues until it produces a stopping token or reaches a response limit. The result appears as an answer, even though it was created piece by piece. The model does not retrieve a fixed paragraph from a database; it generates a response from patterns learned during training and the context provided.

## Bonus: KV caching

**KV caching** means keeping the attention **Key** and **Value** tensors calculated for earlier tokens while an autoregressive Transformer generates a response. When the next token is generated, the model can reuse those stored tensors instead of recalculating the earlier tokens' keys and values from scratch. This reduces repeated computation and can make token-by-token inference faster, especially for longer prompts and outputs. The trade-off is additional memory use because the cached tensors must be stored during generation.

## Conclusion

On this toy sorted-sequence task, both models learned the classification rule and achieved test accuracy above 99%. The LSTM scored 99.75% in 4.47 seconds, while the two-layer Transformer Encoder scored 99.50% in 14.29 seconds on the recorded CPU run. The result is a useful reminder that architecture choice should be evaluated against the task and hardware: Transformers have important advantages for large-scale sequence modelling, but a small LSTM can be efficient for a compact problem.
