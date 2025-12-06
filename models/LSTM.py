from constants.values import *
import torch.nn as nn
from torch.nn import BatchNorm1d


class BiLSTM(nn.Module):
    """
    Bidirectional LSTM model for Arabic diacritic restoration.
    
    Architecture:
        - Character embedding layer
        - Bidirectional LSTM layers
        - Batch normalization
        - Linear output layer
    """
    
    def __init__(self, vocab_size, embedding_size, hidden_size, output_size, dropout_rate, num_layers=1):
        
        super(BiLSTM, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_size)

        self.lstm = nn.LSTM(
            input_size=embedding_size, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True, 
            bidirectional=True, 
            dropout=dropout_rate
        )

        self.batchnorm = BatchNorm1d(MAX_SENTENCE_LENGTH)

        # Output projection layer (bidirectional LSTM outputs 2*hidden_size)
        self.output = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x):
        
        # Embed characters: (batch_size, seq_length, embedding_size)
        embedded = self.embedding(x)
        
        # BiLSTM encoding: (batch_size, seq_length, 2*hidden_size)
        lstm_out, _ = self.lstm(embedded)
        
        # Batch normalization
        lstm_out = self.batchnorm(lstm_out)
        
        # Project to diacritic classes: (batch_size, seq_length, output_size)
        output = self.output(lstm_out)
        
        return output

