from constants.values import * 
from training.data_loading import create_dataloader
from models.LSTM import BiLSTM, One_hot_BiLSTM
from models.GRU import BiGRUModel
from models.RNN import BiRNNModel
import pickle
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
import json
import os
from datetime import datetime

def train_model(model_type='bilstm', num_layers=5, embedding_size=300, hidden_size=256, 
                lr=0.001, num_epochs=19, dropout_rate=0.2, lr_step_size=5, lr_gamma=0.1,
                device=None):
    """    
    Args:
        model_type: Type of model ('bilstm', 'bigru', or 'birnn')
        lr_step_size: Epochs between learning rate decay
        lr_gamma: Learning rate decay factor
    
    Returns:
        tuple: (trained_model, training_history)
    
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Training {model_type.upper()} model")

    training_dataloader = create_dataloader(
        data_type='train', max_len=MAX_SENTENCE_LENGTH, batch_size=TRAINING_BATCH_SIZE, 
        dataset_path=DATASET_PATH, char_to_index=char_to_index, labels=labels, 
        device=device, with_labels=True
    )
    validation_dataloader = create_dataloader(
        data_type='val', max_len=MAX_SENTENCE_LENGTH, batch_size=VALIDATION_BATCH_SIZE, 
        dataset_path=DATASET_PATH, char_to_index=char_to_index, labels=labels, 
        device=device, with_labels=True
    )

    # Define model parameters
    vocab_size = len(char_to_index) + 1  # +1 for the 0 padding
    output_size = len(labels)

    # Initialize the appropriate model
    if model_type.lower() == 'bilstm':
        model = BiLSTM(
            vocab_size, embedding_size, hidden_size, output_size, dropout_rate, num_layers
        ).to(device)
    elif model_type.lower() == 'bigru':
        model = BiGRUModel(
            vocab_size, embedding_size, hidden_size, output_size, dropout_rate, num_layers
        ).to(device)
    elif model_type.lower() == 'birnn':
        model = BiRNNModel(
            vocab_size, embedding_size, hidden_size, output_size, dropout_rate, num_layers
        ).to(device)
    elif model_type.lower() == 'bilstm-onehot':
        model = One_hot_BiLSTM(
                vocab_size, hidden_size, output_size, dropout_rate, num_layers
        ).to(device)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose from 'bilstm', 'bigru', or 'birnn'.")

    
    criterion = nn.CrossEntropyLoss(ignore_index=15)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-08)

    # scheduler to decrease the learning rate every lr_step_size epochs
    # gamma: multiplicative factor of learning rate decay
    scheduler = StepLR(optimizer, step_size=lr_step_size, gamma=lr_gamma)

    # Initialize training history for logging
    training_history = []

    for epoch in range(num_epochs):
        print(f"\n===== Epoch {epoch+1}/{num_epochs} =====")
        # train the model for one epoch
        for batch_sequences, batch_labels in tqdm(training_dataloader, desc="Training", leave=False):
            # zero the gradients
            optimizer.zero_grad()
            outputs = model(batch_sequences) # batch_size * seq_length * output_size
            flat_outputs = outputs.view(-1, outputs.shape[-1])
            flat_labels = batch_labels.view(-1)
            mask = (flat_labels != 15)
            loss = criterion(flat_outputs[mask], flat_labels[mask])
            # backward pass
            loss.backward()
            # update parameters
            optimizer.step()

        last_loss = loss.item()

        # validate the model
        model.eval()
        correct_predictions = 0
        total_predictions = 0
        all_predictions = []
        all_targets = []
        all_masks = []
        
        with torch.no_grad():
            for validation_batch_sequences, validation_batch_labels in tqdm(validation_dataloader, desc="Validation", leave=False):
                # make the model predict
                outputs = model(validation_batch_sequences) # batch_size * seq_length * output_size
                # calculate accuracy
                predicted_labels = outputs.argmax(dim=2)  # Get the index with the maximum probability
                # ignore the padding index, and the chars like ' ', '؟', ...
                mask = (validation_batch_labels != PADDING_LABEL)
                for unwanted_idx in UNWANTED_CHAR_INDICES:
                    mask = mask & (validation_batch_sequences != unwanted_idx)
                
                # Store for WER calculation
                all_predictions.append(predicted_labels)
                all_targets.append(validation_batch_labels)
                all_masks.append(mask)
                
                # sum the correct predictions
                correct_predictions += ((predicted_labels == validation_batch_labels) & mask).sum().item()
                # sum the total predictions (without the padding index, and the chars like ' ', '؟', ...)
                total_predictions += mask.sum().item()

        # return the model to train mode
        model.train()

        # decrease the learning rate
        scheduler.step()

        # calculate accuracy of the epoch
        accuracy = correct_predictions / total_predictions
        
        # Calculate DER (Diacritic Error Rate)
        val_der = 1.0 - accuracy
        
        # Calculate WER (Word Error Rate)
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        all_masks = torch.cat(all_masks, dim=0)

        print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {last_loss:.7f}, Accuracy: {accuracy * 100:.3f}%, DER: {val_der:.6f}')
        
        # Save epoch results to training history
        epoch_log = {
            'epoch': epoch + 1,
            'train_loss': float(last_loss),
            'val_der': float(val_der),
            'val_accuracy': float(accuracy)
        }
        training_history.append(epoch_log)
    
    # Save training history to JSON file after all epochs
    os.makedirs(LOGS_PATH, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f'{LOGS_PATH}{model_type}_train_{timestamp}.json'
    with open(log_filename, 'w', encoding='utf-8') as f:
        json.dump(training_history, f, indent=2, ensure_ascii=False)
    print(f'\nTraining history saved to {log_filename}')

    # Save the best model only (using PyTorch best practice)
    models_dir = os.path.join(OUTPUT_BASE, 'models')
    os.makedirs(models_dir, exist_ok=True)
    best_model_path = os.path.join(models_dir, f"{model_type}_best.pth")
    
    # Save model state_dict with metadata
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_type': model_type,
        'vocab_size': vocab_size,
        'embedding_size': embedding_size,
        'hidden_size': hidden_size,
        'output_size': output_size,
        'dropout_rate': dropout_rate,
        'num_layers': num_layers,
        'final_accuracy': accuracy,
        'final_loss': last_loss,
        'training_history': training_history
    }, best_model_path)
    
    print(f'\nBest model saved to {best_model_path}')
    print(f'  Final Accuracy: {accuracy * 100:.2f}%')
    print(f'  Final Loss: {last_loss:.4f}')
    
    return model, training_history



def load_model(model_path, device=None):
    """
    Load a trained model from disk.
    
    Supports both new .pth format (recommended) and legacy .pkl format.
    
    Args:
        model_path: Path to the saved model file (.pth or .pkl)
        device: PyTorch device (None for auto-detect)
    
    Returns:
        model: Loaded model ready for inference
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Check file format
    if model_path.endswith('.pth'):
        # Load using PyTorch state_dict (recommended)
        checkpoint = torch.load(model_path, map_location=device)
        
        # Extract model parameters
        model_type = checkpoint.get('model_type', 'bilstm')
        vocab_size = checkpoint['vocab_size']
        embedding_size = checkpoint['embedding_size']
        hidden_size = checkpoint['hidden_size']
        output_size = checkpoint['output_size']
        dropout_rate = checkpoint['dropout_rate']
        num_layers = checkpoint['num_layers']
        
        # Initialize the appropriate model
        if model_type == 'bilstm':
            model = BiLSTM(
                vocab_size, embedding_size, hidden_size, output_size, dropout_rate, num_layers
            )
        elif model_type == 'bigru':
            model = BiGRUModel(
                vocab_size, embedding_size, hidden_size, output_size, dropout_rate, num_layers
            )
        elif model_type == 'birnn':
            model = BiRNNModel(
                vocab_size, embedding_size, hidden_size, output_size, dropout_rate, num_layers
            )
        elif model_type.lower() == 'bilstm-onehot':
            model = One_hot_BiLSTM(
                    vocab_size, hidden_size, output_size, dropout_rate, num_layers
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Load the state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        # print(f"Loaded {model_type.upper()} model from {model_path}")
        # if 'final_accuracy' in checkpoint:
            # print(f"  Trained Accuracy: {checkpoint['final_accuracy'] * 100:.2f}%")
        
    else:
        # Legacy: Load using pickle (backward compatibility)
        # print(f"Warning: Loading legacy .pkl format. Consider re-saving as .pth")
        with open(model_path, "rb") as file:
            model = pickle.load(file)
        model.to(device)
        model.eval()
    
    return model