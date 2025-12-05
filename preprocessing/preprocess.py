import re
import os

def clean_dataset(dataset_path, output_dir):
    '''
    dataset_path: str, path to the input dataset file
    output_dir: str, path to the directory to save the cleaned dataset
    '''
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    if not os.path.isfile(dataset_path):
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    all_cleaned = []
    all_plain = []
    
    for line in lines:
        cleaned_lines, plain_cleaned_lines = clean_text(line)
        all_cleaned.extend(cleaned_lines)
        all_plain.extend(plain_cleaned_lines)
    
    with open(os.path.join(output_dir, 'cleaned.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_cleaned) + '\n')
    
    with open(os.path.join(output_dir, 'plain_cleaned.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_plain) + '\n')

def clean_text(text):
    '''
    text: str, input text to be cleaned

    return: Tup[[str], [str]], ( cleaned text, plain cleaned text without diacritics )
    __________________________________________________________________________
    This function removes specific punctuation marks, digits, and outputs sentences from a single line.
    Suggestion: input one line at a time.
    '''
    text = re.sub(r':', '.', text).strip() # saying things start a new sentence
    text = re.sub(r'؟', '.', text).strip()
    text = re.sub(r'!', '.', text).strip()
    text = re.sub(r'[{}]', '.', text).strip() # referencing citations are considered separate sentences
    text = re.sub(r'\.(\s*\.)+', '.', text).strip() # replace multiple dots with a single dot as a result of the above two substitutions
    pattern = re.compile(r'[!\"\'\(\)\*,\\\-/;\[\]`{}\~«»؟،؛–0-9\u200f]', re.UNICODE) # remove unwanted punctuation and digits
    text = re.sub(pattern, '', text)
    text = re.sub(r'\s+', ' ', text).strip() # normalize whitespaces
    text = re.sub(r'\.+', '.', text).strip() # remove ellipses if any
    plain_text = re.sub(r'[\u064B-\u065F]', '', text) # remove Arabic diacritics for plain version
    inline_sentences = [s.strip() for s in text.split('.') if s.strip()] # split into sentences
    inline_plain_sentences = [s.strip() for s in plain_text.split('.') if s.strip()] # split into plain sentences
    return inline_sentences, inline_plain_sentences

def reconstruct_sentence(original_text, diacritized_sentences):

    diacritized_chars = list("".join(diacritized_sentences).replace(" ", ""))
    remove_pattern = re.compile(r'[!\"\'\(\)\*,\\\-/;\[\]`{}\~«»؟،؛–0-9\u200f:{}\.]', re.UNICODE)
    diacritic_pattern = re.compile(r'[\u064B-\u065F]')
    
    result = []
    diacritized_idx = 0
    for char in original_text:
        if remove_pattern.match(char) or char.isspace():
            result.append(char) # if original char is to be removed or space, keep it
        elif diacritic_pattern.match(char):
            result.append(char) # if original char is diacritic, keep it
        else:
            # This is a content character (base letter)
            if diacritized_idx < len(diacritized_chars):
                c_prime = diacritized_chars[diacritized_idx]
                
                if c_prime == char:
                    result.append(c_prime)
                    diacritized_idx += 1
                    
                    # After appending the character append following diacritics from diacritized_chars
                    while diacritized_idx < len(diacritized_chars) and diacritic_pattern.match(diacritized_chars[diacritized_idx]):
                        result.append(diacritized_chars[diacritized_idx])
                        diacritized_idx += 1
                else:
                    # Mismatch - fallback to original char (This should not happen ideally)
                    result.append(char)
            else:
                result.append(char)

    return "".join(result)