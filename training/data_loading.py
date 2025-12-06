import torch
from torch.utils.data import TensorDataset, DataLoader
from preprocessing.preprocess import preprocess_data
from preprocessing.tokenize import _tokenize_into_sentences, text_to_indices, extract_diacritic_labels
from constants.values import PADDING_LABEL

def create_dataloader(data_type='train', max_len=400, batch_size=256, dataset_path='', 
                      char_to_index={}, labels={}, device='cpu', with_labels=True):
    """
    Create a PyTorch DataLoader for training or evaluation.
    
    Args:
        data_type: Dataset type ('train', 'test', or 'val')
        max_len: Maximum sentence length
        batch_size: Batch size for the dataloader
        dataset_path: Path to dataset folder
        char_to_index: Dictionary mapping characters to indices
        labels: Dictionary mapping diacritics to label indices
        with_labels: Whether to include diacritic labels
        device: PyTorch device ('cpu' or 'cuda')
    
    Returns:
        DataLoader: PyTorch DataLoader object
    """
    # Preprocess the data
    preprocess_data(data_type=data_type, dataset_path=dataset_path, with_labels=with_labels)

    # Tokenize into sentences
    data, data_with_diacritics = _tokenize_into_sentences(
        data_type=data_type, dataset_path=dataset_path, max_len=max_len, with_labels=with_labels
    )

    # Convert text to character indices
    data_sequences = text_to_indices(
        data=data, char_to_index=char_to_index, max_len=max_len, device=device
    )

    # Extract diacritic labels or create dummy labels
    if with_labels:
        data_labels = extract_diacritic_labels(
            data_with_diacritics=data_with_diacritics, labels=labels, max_len=max_len, device=device
        )
    else:
        data_labels = torch.tensor([[PADDING_LABEL] * max_len] * len(data_sequences)).to(device)

    print(f'{data_type} data shape: ', len(data))
    print(f'{data_type} data sequences shape: ', data_sequences.shape)

    # convert the data to tensors data loader
    dataset = TensorDataset(data_sequences, data_labels)

    dataloader = DataLoader(dataset, batch_size=batch_size)

    return dataloader