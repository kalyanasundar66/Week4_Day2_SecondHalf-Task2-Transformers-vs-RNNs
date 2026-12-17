
import torch
import torch.nn as nn


# ==========================================
# MODEL 1: LSTM CLASSIFIER
# ==========================================

class LSTMClassifier(nn.Module):

    def __init__(self, vocab_size=10, embedding_dim=16,
                 hidden_dim=32, num_classes=2):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):

        embedded = self.embedding(x)

        output, (hidden, cell) = self.lstm(embedded)

        last_hidden = hidden[-1]

        logits = self.fc(last_hidden)

        return logits


# ==========================================
# MODEL 2: TRANSFORMER ENCODER CLASSIFIER
# ==========================================

class TransformerClassifier(nn.Module):

    def __init__(self, vocab_size=10, embedding_dim=32,
                 num_heads=2, num_layers=2,
                 num_classes=2, max_length=8):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        # Learnable positional encoding
        self.position_embedding = nn.Embedding(
            max_length, embedding_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.fc = nn.Linear(
            embedding_dim, num_classes
        )

    def forward(self, x):

        batch_size, seq_length = x.shape

        positions = torch.arange(
            seq_length, device=x.device
        ).unsqueeze(0).expand(batch_size, -1)

        embedded = self.embedding(x)

        positional = self.position_embedding(positions)

        combined = embedded + positional

        transformer_output = self.transformer(combined)

        # Mean pooling across sequence positions
        pooled = transformer_output.mean(dim=1)

        logits = self.fc(pooled)

        return logits


# ==========================================
# MODEL TESTING
# ==========================================

if __name__ == "__main__":

    sample_input = torch.tensor([
        [1, 2, 3, 4, 5, 6, 7, 8],
        [9, 7, 5, 3, 2, 1, 4, 6]
    ])

    lstm_model = LSTMClassifier()

    transformer_model = TransformerClassifier()

    lstm_output = lstm_model(sample_input)

    transformer_output = transformer_model(sample_input)

    print("LSTM Model")
    print("Output shape:", lstm_output.shape)

    print("\nTransformer Model")
    print("Output shape:", transformer_output.shape)

    print("\nTransformer layers:",
          len(transformer_model.transformer.layers))

    print("\nBoth models initialized successfully!")
