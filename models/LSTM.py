from constants.values import *
import torch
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


class One_hot_BiLSTM(nn.Module):
    """
    Bidirectional LSTM model for Arabic diacritic restoration with one-hot encoding.
    
    Architecture:
        - Input: One-hot encoded characters
        - Bidirectional LSTM layers
        - Batch normalization
        - Linear output layer outputting one-hot labels
    """
    
    def __init__(self, vocab_size, hidden_size, output_size, dropout_rate, num_layers=5):
        
        super(One_hot_BiLSTM, self).__init__()
        
        self.vocab_size = vocab_size
        self.output_size = output_size

        self.lstm = nn.LSTM(
            input_size=vocab_size,  # Input is one-hot encoded, so input_size = vocab_size
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True, 
            bidirectional=True, 
            dropout=dropout_rate if num_layers > 1 else 0
        )

        self.batchnorm = BatchNorm1d(MAX_SENTENCE_LENGTH)

        # Output projection layer (bidirectional LSTM outputs 2*hidden_size)
        self.output = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x):
        """
        Args:
            x: (batch_size, seq_length) - character indices
        Returns:
            output: (batch_size, seq_length, output_size) - logits for one-hot labels
        """
        
        # Convert indices to one-hot encoding: (batch_size, seq_length, vocab_size)
        batch_size, seq_length = x.shape
        one_hot = torch.zeros(batch_size, seq_length, self.vocab_size, device=x.device)
        one_hot.scatter_(2, x.unsqueeze(2), 1)
        
        # BiLSTM encoding: (batch_size, seq_length, 2*hidden_size)
        lstm_out, _ = self.lstm(one_hot)
        
        # Batch normalization
        lstm_out = self.batchnorm(lstm_out)
        
        # Project to diacritic classes: (batch_size, seq_length, output_size)
        output = self.output(lstm_out)
        
        return output