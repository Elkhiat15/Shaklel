import re
from constants.values import *
 
def _clean_text_lines(lines):
    cleaned_lines = []
    for line in lines:
        # 1. Vocabulary Filter
        filtered_chars = [char for char in line if char in char_to_index]
        line = "".join(filtered_chars)

        # 2. Re-include Essential Whitespace Normalization
        line = re.compile(r'\s+').sub(' ', line).strip()
        
        cleaned_lines.append(line)

    return cleaned_lines
    

# def _clean_text_lines(lines):
#     """
#     Clean text lines by removing unwanted characters and normalizing whitespace.
    
#     Args:
#         lines: List of text strings to clean
    
#     Returns:
#         list: Cleaned text strings
#     """
#     # Compile regex patterns once for efficiency
#     numbers_pattern = re.compile(r'\(\s*(\d+)\s*\)|\(\s*(\d+)\s*\/\s*(\d+)\s*\)|\d+')
#     brackets_pattern = re.compile(r'[\[\{\(\]\}\)]')
#     slashes_pattern = re.compile(r'[/\\-]')
#     special_chars_pattern = re.compile(r'[,»–\';«*\u200f"\\~`]')
#     non_arabic_non_pun = re.compile(r'[^\u0600-\u06FF\s\.\,\!\:\;؟]+')
#     whitespace_pattern = re.compile(r'\s+')
    
#     cleaned_lines = []
#     for line in lines:
#         # Remove numbers and brackets with numbers
#         line = numbers_pattern.sub('', line)
#         # Remove all bracket types
#         line = brackets_pattern.sub('', line)
#         # Remove slashes and hyphens
#         line = slashes_pattern.sub('', line)
#         # Remove other special characters
#         line = special_chars_pattern.sub('', line)
#         # Remove non arabic characters
#         line = non_arabic_non_pun.sub('', line)
#         # Normalize whitespace
#         line = whitespace_pattern.sub(' ', line)
#         cleaned_lines.append(line)
    
#     return cleaned_lines

def remove_diacritics(lines):
    
    diacritics_pattern = re.compile(r'[\u064B-\u065F\u0670\uFE70-\uFE7F]')
    return [diacritics_pattern.sub('', line) for line in lines]

def _preprocess_and_save(lines, data_type, dataset_path='', diacritized=False):
    """
    Clean text and save to files.
    
    Args:
        lines: List of text strings to preprocess
        data_type: Dataset type ('train', 'val', or 'test')
        dataset_path: Path to dataset directory
        diacritized: If True, save text with diacritics before removing them
    
    Returns:
        list: Cleaned text strings without diacritics
    """
    lines = _clean_text_lines(lines)
    if not lines:
        return lines
    
    if diacritized:
        with_file_path = f'{OUTPUT_BASE}{data_type}_with.txt'
        with open(with_file_path, 'a+', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
    
    lines = remove_diacritics(lines)
    
    without_file_path = f'{OUTPUT_BASE}{data_type}_without.txt'
    with open(without_file_path, 'a+', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    
    return lines

def preprocess_data(data_type, limit=None, dataset_path='.', diacritized=True):
    """
    Read raw data, clean it, and save to output files.
    
    Args:
        data_type: Dataset type ('train', 'val', or 'test')
        limit: Maximum number of lines to read (None for all)
        dataset_path: Path to dataset directory
        diacritized: If True, save intermediate files with diacritics
    
    Returns:
        list: Preprocessed sentences
    """
    # Clear output files
    with_file_path = f'{OUTPUT_BASE}{data_type}_with.txt'
    without_file_path = f'{OUTPUT_BASE}{data_type}_without.txt'
    
    open(with_file_path, 'w', encoding='utf-8').close()
    open(without_file_path, 'w', encoding='utf-8').close()
    
    # Read and preprocess data
    input_file_path = f'{dataset_path}{data_type}.txt'
    with open(input_file_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines()]
        
        if limit is not None:
            lines = lines[:limit]
        
        return _preprocess_and_save(lines, data_type, dataset_path, diacritized=diacritized)