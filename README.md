# Transformers vs RNNs: LSTM and Transformer Encoder Comparison

## 1. Project Overview

This project compares two deep learning architectures:

- **LSTM (Long Short-Term Memory):** A recurrent neural network used for sequence processing.
- **Transformer Encoder:** An attention-based architecture that processes relationships between sequence positions.

Both models are trained using PyTorch on a toy sequence-classification task: predicting whether a sequence of eight digits is sorted in ascending (non-decreasing) order.

The project compares test accuracy and training time and explains important concepts related to Transformers, RNNs, and text generation.

## 2. Experiment Results

Both models were trained for 20 epochs using the same generated dataset and the same training/test split.

### Model Performance Comparison

| Metric | LSTM | Transformer Encoder |
|---|---:|---:|
| Test Accuracy | **98.00%** | 92.50% |
| Training Time | **2.51 seconds** | 9.36 seconds |
| Epochs | 20 | 20 |
| Execution Device | CPU | CPU |

### Experiment Observations

- **Best accuracy:** LSTM achieved 98.00% test accuracy.
- **Transformer accuracy:** The Transformer Encoder achieved 92.50%.
- **Fastest training:** LSTM completed training in 2.51 seconds.
- **Training time difference:** 6.85 seconds.
- **Relative training time:** The Transformer took approximately 3.73 times as long as the LSTM in this run.

### Interpretation

In this experiment, the LSTM achieved higher test accuracy and faster training than the two-layer Transformer Encoder.

These measurements represent one experiment using a small synthetic dataset and CPU execution. Training time can vary depending on hardware, software environment, and execution conditions.

The results do not establish that LSTMs are generally better than Transformers.

## 3. Task and Dataset

The dataset is generated programmatically using Python and PyTorch. No external dataset download is required.

### Dataset Details

| Property | Value |
|---|---:|
| Total Samples | 2,000 |
| Sequence Length | 8 |
| Digit Range | 0–9 |
| Sorted Samples | 1,000 |
| Unsorted Samples | 1,000 |
| Training Samples | 1,600 |
| Testing Samples | 400 |
| Training/Test Split | 80% / 20% |
| Random Seed | 42 |

### Class Labels

- Label `1`: Sorted sequence.
- Label `0`: Unsorted sequence.

Example of a sorted sequence:

`[0, 1, 1, 4, 7, 7, 8, 9]`

Example of an unsorted sequence:

`[0, 3, 2, 4, 5, 6, 7, 8]`

### Improved Dataset Design

To make the classification task more challenging, the unsorted samples contain two types:

- Approximately 500 near-sorted sequences, created by sorting the digits and swapping one adjacent pair.
- Approximately 500 randomly generated unsorted sequences.

The dataset is shuffled before being converted into PyTorch tensors.

### Dataset Limitation

This is a small synthetic dataset. The test split contains a mixture of near-sorted and randomly generated unsorted sequences.

Separate test accuracy measurements for near-sorted and randomly generated unsorted sequences have not been calculated. Therefore, the overall test accuracy should not be interpreted as the accuracy on either category individually.

## 4. Model Architectures

### Model 1: LSTM Classifier

The LSTM processes the input sequence recurrently and uses its final hidden state for classification.

Architecture configuration:

| Component | Configuration |
|---|---|
| Embedding Size | 16 |
| LSTM Hidden Size | 32 |
| Recurrent Layer | `nn.LSTM` |
| Batch First | True |
| Output Classes | 2 |
| Final Layer | Linear |

### Model 2: Transformer Encoder Classifier

The Transformer Encoder uses self-attention to learn relationships between sequence positions.

Architecture configuration:

| Component | Configuration |
|---|---|
| Embedding Size | 32 |
| Positional Encoding | Learnable |
| Attention Heads | 2 |
| Encoder Layers | **2** |
| Feed-Forward Dimension | 64 |
| Dropout | 0.1 |
| Output Classes | 2 |
| Pooling | Mean Pooling |

The Transformer uses:

- `nn.TransformerEncoderLayer`
- `nn.TransformerEncoder`

The encoder contains exactly two Transformer layers.

Both models produce two class scores representing sorted and unsorted sequences.

## 5. Training Configuration

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Programming Language | Python |
| Epochs | 20 |
| Batch Size | 32 |
| Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Execution Device | CPU |
| Random Seed | 42 |

The dataset is divided into:

- 80% training data (1,600 samples).
- 20% testing data (400 samples).

Training accuracy and loss are displayed for each epoch.

Final test accuracy is calculated using evaluation mode and disabled gradient calculation.

Training time is measured around the training loop. Evaluation time is not included.

## 6. Four Reasons Transformers Became Widely Used

### 1. Parallelism

RNNs process sequence elements one after another because each step depends on the previous hidden state.

Transformers can process all input positions in parallel during training using self-attention. This allows more efficient use of GPUs and other parallel computing hardware.

### 2. Long-Range Attention

RNNs pass information through successive recurrent steps. Learning relationships between distant elements can therefore be difficult.

Transformers use self-attention to connect different positions directly, helping models learn long-range relationships.

### 3. Scaling

Transformers have proved effective when increasing model size, training data, and computing resources.

This makes them suitable for large-scale language models and other complex AI applications.

### 4. Transfer Learning

Large Transformer models can be pretrained on extensive datasets and adapted to different tasks.

They can be adapted through fine-tuning, prompting, or other methods, reducing the need to train a completely new model for every task.

**Note:** Transformers did not completely eliminate RNNs. LSTMs and other recurrent architectures remain useful in some applications. Transformers became widely adopted for large-scale language modelling because of their practical advantages.

## 7. Vanishing Gradient Problem (Four Lines)

1. During backpropagation, learning signals travel backward through the network.
2. In deep networks or long recurrent sequences, repeated multiplication by small derivatives can make gradients shrink toward zero.
3. Earlier layers or time steps then receive very small updates and may struggle to learn useful relationships.
4. LSTM gates help preserve information over time, while Transformers use attention and residual connections to support information flow.

## 8. How ChatGPT-Style Models Generate Text

### Explanation for a Non-Technical Manager (150 Words)

ChatGPT-style systems generate responses one piece at a time. These pieces are called tokens; a token can be a word, part of a word, or punctuation. First, the system converts the user's message and conversation history into tokens. The model processes them and uses the context to estimate which token is most likely to come next. It selects a token, sometimes using controlled randomness. The selected token is added to the text already generated. The model repeats this process, considering the updated text each time. For example, after generating “The meeting starts”, it might predict “tomorrow” next. This continues until the model produces a stopping token or reaches a response limit. The final answer appears as a complete passage, although it was generated step by step. The model is not retrieving a prewritten paragraph; it generates text from patterns learned during training and the context provided for the current request.

## 9. Bonus Challenge: KV Caching

**KV caching** stands for Key-Value caching.

In an autoregressive Transformer, the attention mechanism calculates Key and Value representations for tokens.

During text generation, previously calculated Key and Value tensors can be stored in a cache.

When the model generates the next token, it can reuse the stored Key and Value tensors instead of recalculating them for all earlier tokens.

### Why Does KV Caching Improve Generation Speed?

- Avoids repeating some attention-related calculations for previous tokens.
- Reduces unnecessary computation during token-by-token generation.
- Can improve inference speed, especially with longer prompts and generated responses.
- Requires additional memory to store cached tensors.

KV caching is an inference optimization commonly used in decoder-based autoregressive Transformers.

This concept is explained here theoretically; KV caching is not implemented in this LSTM-versus-Transformer Encoder experiment.

## 10. Project Structure

```text
Transformers-vs-RNNs/
│
├── dataset.py
├── models.py
├── train.py
├── compare.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── results/
    └── comparison_results.csv
```

## 11. Installation and Execution

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Generate the Dataset

```bash
python dataset.py
```

### Step 3: Test Model Initialization

```bash
python models.py
```

### Step 4: Train Both Models

```bash
python train.py
```

### Step 5: View the Comparison Results

```bash
python compare.py
```

The comparison script reads the saved metrics from:

`results/comparison_results.csv`

If training is repeated, update the CSV with the newly measured accuracy and training-time values before running the comparison script.

## 12. Conclusion

This project compared an LSTM classifier with a two-layer Transformer Encoder on a toy sorted-sequence classification task.

The LSTM achieved 98.00% test accuracy with a training time of 2.51 seconds. The Transformer achieved 92.50% test accuracy with a training time of 9.36 seconds.

The improved dataset included near-sorted examples to make the classification task more challenging than using only random unsorted sequences.

For this particular experiment, the LSTM performed better in both measured accuracy and training time. However, these results should not be generalized to all sequence-modelling problems.

Transformers remain important because of their parallel processing capabilities, long-range attention, scalability, and transfer-learning potential.

The experiment demonstrates that model performance depends on the task, dataset, architecture, and computing environment.

---

**Technologies Used:** Python | PyTorch | LSTM | Transformer Encoder | Deep Learning | Sequence Classification
