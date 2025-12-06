from constants.values import *
import torch.nn as nn
from torch.nn import BatchNorm1d


class BiRNNModel(nn.Module):
    """
    Bidirectional RNN model for Arabic diacritic restoration.
    
    Architecture:
        - Character embedding layer
        - Bidirectional RNN layers
        - Batch normalization
        - Linear output layer
    """
    
    def __init__(self, vocab_size, embedding_size, hidden_size, output_size, dropout_rate, num_layers=1):
        """
        Initialize the BiRNN diacritic restoration model.
        
        Args:
            vocab_size: Size of character vocabulary
            embedding_size: Dimension of character embeddings
            hidden_size: RNN hidden state dimension
            output_size: Number of diacritic classes
            dropout_rate: Dropout probability
            num_layers: Number of RNN layers
        """
        super(BiRNNModel, self).__init__()
        
        # Character embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_size)

        # Bidirectional RNN layers
        self.rnn = nn.RNN(
            input_size=embedding_size, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True, 
            bidirectional=True, 
            dropout=dropout_rate,
            nonlinearity='tanh'
        )

        # Batch normalization layer
        self.batchnorm = BatchNorm1d(MAX_SENTENCE_LENGTH)

        # Output projection layer (bidirectional RNN outputs 2*hidden_size)
        self.output = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x):
        """
        Forward pass of the model.
        
        Args:
            x: Input tensor of character indices (batch_size, seq_length)
        
        Returns:
            torch.Tensor: Diacritic predictions (batch_size, seq_length, output_size)
        """
        # Embed characters: (batch_size, seq_length, embedding_size)
        embedded = self.embedding(x)
        
        # BiRNN encoding: (batch_size, seq_length, 2*hidden_size)
        rnn_out, _ = self.rnn(embedded)
        
        # Batch normalization
        rnn_out = self.batchnorm(rnn_out)
        
        # Project to diacritic classes: (batch_size, seq_length, output_size)
        output = self.output(rnn_out)
        
        return output