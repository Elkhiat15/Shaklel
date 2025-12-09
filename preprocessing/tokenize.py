from constants.values import *
import re
import textwrap
import torch

def _tokenize_into_sentences(data_type='test', dataset_path='.', max_len=200, diacritized=True):
    """
    Tokenize preprocessed data into fixed-length sentences.
    
    Args:
        data_type: Dataset type ('train', 'test', or 'val')
        dataset_path: Path to dataset folder
        max_len: Maximum sentence length
        diacritized: Whether to also tokenize diacritized data
    
    Returns:
        tuple: (sentences_without_diacritics, sentences_with_diacritics)
    """
    data = []
    spaces = []
    
    with open(f'{OUTPUT_BASE}{data_type}_without.txt', 'r', encoding='utf-8') as file:
        data_lines = file.readlines()
        for line in data_lines:
            # Normalize whitespace and extraspace
            line = re.sub(r'[\n\r\t]', '', line)
            line = re.sub(r'\s+', ' ', line).strip()

            sentences = textwrap.wrap(line, max_len)

            for sentence in sentences:
                data.append(sentence)
                spaces.append(len(re.findall(r'\s', sentence)))

    diacritized_data = []

    if diacritized:
        spaces_idx = 0
        with open(f'{OUTPUT_BASE}{data_type}_with.txt', 'r', encoding='utf-8') as file:
            diacritized_lines = file.readlines()
            for i in range(len(diacritized_lines)):
                diacritized_lines[i] = re.compile(r'[\n\r\t]').sub('', diacritized_lines[i])
                diacritized_lines[i] = re.compile(r'\s+').sub(' ', diacritized_lines[i])
                diacritized_lines[i] = diacritized_lines[i].strip()

                final_line = diacritized_lines[i]
                final_line_length = len(final_line)
                while(final_line_length > 0):
                    spaces_to_include = spaces[spaces_idx]
                    spaces_idx += 1
                    words = final_line.split()
                    if len(words) <= spaces_to_include + 1:
                        diacritized_data.append(final_line.strip())
                        final_line_length = 0
                        break
                    else:
                        sentence = ' '.join(words[:spaces_to_include + 1])
                        diacritized_data.append(sentence.strip())
                        final_line = ' '.join(words[spaces_to_include + 1:]).strip()
                        final_line_length = len(final_line)

    return data, diacritized_data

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

def extract_diacritic_labels(diacritized_data, labels, max_len, device='cpu'):
    
    data_labels = []
    size = len(diacritized_data)
    for sentence_idx in range(size):
        sentence_labels = []
        sentence_size = len(diacritized_data[sentence_idx])
        idx = 0
        while idx < sentence_size:
            if ord(diacritized_data[sentence_idx][idx]) not in labels:
                char_sequence = char_to_index[diacritized_data[sentence_idx][idx]]
                if char_sequence in UNWANTED_CHAR_INDICES:
                    # unwanted char
                    sentence_labels.append(NO_DIACRITIC_LABEL)
                    idx += 1
                    continue
                # char is not a diacritic
                if (idx + 1) < sentence_size and ord(diacritized_data[sentence_idx][idx + 1]) in labels:
                    # shaddah case
                    if ord(diacritized_data[sentence_idx][idx + 1]) == SHADDA_UNICODE:
                        if (idx + 2) < sentence_size and ord(diacritized_data[sentence_idx][idx + 2]) in labels:
                            sentence_labels.append(labels[(SHADDA_UNICODE, ord(diacritized_data[sentence_idx][idx + 2]))])
                            idx += 3  
                            continue
                        else:
                            # char has a shaddah only 
                            sentence_labels.append(labels[SHADDA_UNICODE])
                            # skip next diacritic
                            idx += 2
                            continue
                    sentence_labels.append(labels[ord(diacritized_data[sentence_idx][idx + 1])])
                    # skip next diacritic
                    idx += 2  
                    continue
                else:
                    # char has no diacritic
                    sentence_labels.append(NO_DIACRITIC_LABEL)
            idx += 1 # move to the next char  

        data_labels.append(sentence_labels)

    # pad sequences to the maximum length
    data_labels = [sequence + [PADDING_LABEL] * (max_len - len(sequence)) for sequence in data_labels]

    data_labels = torch.tensor(data_labels).to(device)

    return data_labels