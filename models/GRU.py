from constants.values import *
import torch.nn as nn
from torch.nn import BatchNorm1d


class BiGRUModel(nn.Module):
    """
    Bidirectional GRU model for Arabic diacritic restoration.
    
    Architecture:
        - Character embedding layer
        - Bidirectional GRU layers
        - Batch normalization
        - Linear output layer
    """
    
    def __init__(self, vocab_size, embedding_size, hidden_size, output_size, dropout_rate, num_layers=1):
        """
        Initialize the BiGRU diacritic restoration model.
        
        Args:
            vocab_size: Size of character vocabulary
            embedding_size: Dimension of character embeddings
            hidden_size: GRU hidden state dimension
            output_size: Number of diacritic classes
            dropout_rate: Dropout probability
            num_layers: Number of GRU layers
        """
        super(BiGRUModel, self).__init__()
        
        # Character embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_size)

        # Bidirectional GRU layers
        self.gru = nn.GRU(
            input_size=embedding_size, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True, 
            bidirectional=True, 
            dropout=dropout_rate
        )

        # Batch normalization layer
        self.batchnorm = BatchNorm1d(MAX_SENTENCE_LENGTH)

        # Output projection layer (bidirectional GRU outputs 2*hidden_size)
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
        
        # BiGRU encoding: (batch_size, seq_length, 2*hidden_size)
        gru_out, _ = self.gru(embedded)
        
        # Batch normalization
        gru_out = self.batchnorm(gru_out)
        
        # Project to diacritic classes: (batch_size, seq_length, output_size)
        output = self.output(gru_out)
        
        return output