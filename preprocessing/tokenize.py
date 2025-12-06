from constants.values import *
import re
import textwrap
import torch

def _tokenize_into_sentences(data_type='test', dataset_path='.', max_len=200, with_labels=True):
    """
    Tokenize preprocessed data into fixed-length sentences.
    
    Args:
        data_type: Dataset type ('train', 'test', or 'val')
        dataset_path: Path to dataset folder
        max_len: Maximum sentence length
        with_labels: Whether to also tokenize diacritized data
    
    Returns:
        tuple: (sentences_without_diacritics, sentences_with_diacritics)
    """
    data = []
    spaces = []
    
    # Tokenize data without diacritics
    with open(f'{OUTPUT_BASE}{data_type}_without.txt', 'r', encoding='utf-8') as file:
        data_lines = file.readlines()
        for line in data_lines:
            # Normalize whitespace
            line = re.sub(r'[\n\r\t]', '', line)
            line = re.sub(r'\s+', ' ', line).strip()

            # Split into sentences without cutting words
            sentences = textwrap.wrap(line, max_len)

            for sentence in sentences:
                data.append(sentence)
                # Count spaces inline
                spaces.append(len(re.findall(r'\s', sentence)))

    data_with_diacritics = []

    if with_labels:
        spaces_index = 0
        # tokenize data with diacritics
        with open(f'{OUTPUT_BASE}{data_type}_with.txt', 'r', encoding='utf-8') as file:
            data_with_diacritics_lines = file.readlines()
            for i in range(len(data_with_diacritics_lines)):
                data_with_diacritics_lines[i] = re.compile(r'[\n\r\t]').sub('', data_with_diacritics_lines[i])
                data_with_diacritics_lines[i] = re.compile(r'\s+').sub(' ', data_with_diacritics_lines[i])
                data_with_diacritics_lines[i] = data_with_diacritics_lines[i].strip()

                remaining = data_with_diacritics_lines[i]
                remaining_length = len(remaining)
                while(remaining_length > 0):
                    spaces_to_include = spaces[spaces_index]
                    spaces_index += 1
                    words = remaining.split()
                    if len(words) <= spaces_to_include + 1:
                        data_with_diacritics.append(remaining.strip())
                        remaining_length = 0
                        break
                    else:
                        sentence = ' '.join(words[:spaces_to_include + 1])
                        data_with_diacritics.append(sentence.strip())
                        remaining = ' '.join(words[spaces_to_include + 1:]).strip()
                        remaining_length = len(remaining)

    return data, data_with_diacritics

def text_to_indices(data, char_to_index, max_len, device='cpu'):
    """
    Convert text sequences to padded sequences of character indices.
    """
    
    # Convert characters to indices
    data_sequences = [[char_to_index[char] for char in sentence] for sentence in data]
    
    # Pad sequences to max_len
    padding_idx = 0
    data_sequences = [seq + [padding_idx] * (max_len - len(seq)) for seq in data_sequences]
    
    return torch.tensor(data_sequences).to(device)

def extract_diacritic_labels(data_with_diacritics, labels, max_len, device='cpu'):
    
    data_labels = []
    size = len(data_with_diacritics)
    for sentence_index in range(size):
        sentence_labels = []
        sentence_size = len(data_with_diacritics[sentence_index])
        index = 0
        while index < sentence_size:
            if ord(data_with_diacritics[sentence_index][index]) not in labels:
                char_sequence = char_to_index[data_with_diacritics[sentence_index][index]]
                if char_sequence in UNWANTED_CHAR_INDICES:
                    # unwanted char
                    sentence_labels.append(NO_DIACRITIC_LABEL)
                    index += 1
                    continue
                # char is not a diacritic
                if (index + 1) < sentence_size and ord(data_with_diacritics[sentence_index][index + 1]) in labels:
                    # char has a diacritic
                    if ord(data_with_diacritics[sentence_index][index + 1]) == SHADDA_UNICODE:
                        # char has a shadd diacritic
                        if (index + 2) < sentence_size and ord(data_with_diacritics[sentence_index][index + 2]) in labels:
                            # char has a shadd and another diacritic
                            sentence_labels.append(labels[(SHADDA_UNICODE, ord(data_with_diacritics[sentence_index][index + 2]))])
                            # skip next 2 diacritics chars
                            index += 3  # increment by 3 to skip two diacritic chars
                            continue
                        else:
                            # char has a shadd and no other diacritic
                            sentence_labels.append(labels[SHADDA_UNICODE])
                            # skip next diacritic char
                            index += 2
                            continue
                    # char has a diacritic other than shadd
                    sentence_labels.append(labels[ord(data_with_diacritics[sentence_index][index + 1])])
                    # skip next diacritic char
                    index += 2  # increment by 2 to skip one diacritic char
                    continue
                else:
                    # char has no diacritic
                    sentence_labels.append(NO_DIACRITIC_LABEL)
            index += 1  # increment by 1 for normal iteration

        data_labels.append(sentence_labels)

    # pad sequences to the maximum length
    data_labels = [sequence + [PADDING_LABEL] * (max_len - len(sequence)) for sequence in data_labels]

    data_labels = torch.tensor(data_labels).to(device)

    return data_labels