from constants.values import *
from preprocessing.preprocess import _clean_text_lines
from preprocessing.tokenize import text_to_indices
from training.train import load_model
from models.CRF import infer_crf
from torch.utils.data import TensorDataset, DataLoader
import torch
import re
import textwrap

def predict_sentence(model, original_sentence, max_len=400, char_to_index={}, 
                     indices_to_labels={}, batch_size=256):
    """
    Predict diacritics for a single sentence.
    
    Returns:
        str: Sentence with predicted diacritics
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Preprocess the sentence
    preprocessed_sentence = original_sentence.strip()
    preprocessed_sentence = _clean_text_lines([preprocessed_sentence])[0]
    # print(f"1: preprocessed_sentence: {preprocessed_sentence}\n\n")
    # tokenize the sentence
    preprocessed_sentence = re.compile(r'[\n\r\t]').sub('', preprocessed_sentence)
    # print(f"2: preprocessed_sentence: {preprocessed_sentence}\n\n")

    preprocessed_sentence = re.compile(r'\s+').sub(' ', preprocessed_sentence)
    preprocessed_sentence = preprocessed_sentence.strip()
    # print(f"3: preprocessed_sentence: {preprocessed_sentence}\n\n")


    tokenized_sentences = []

    # split the line into sentences by dot
    dot_splitted_list = preprocessed_sentence.split('.')
    # print(f"1: dot_splitted_list: {dot_splitted_list}\n")

    # remove last string if empty
    if dot_splitted_list[-1] == '':
        dot_splitted_list = dot_splitted_list[:-1]

    for dot_splitted in dot_splitted_list:
        dot_splitted = dot_splitted.strip()
        # Split the line into sentences of max_len, without cutting words
        sentences = textwrap.wrap(dot_splitted, max_len)
        # print(f"1: sentences: {sentences}\n")

        for sentence in sentences:
            tokenized_sentences.append(sentence)

    sentence_sequences = text_to_indices(data=tokenized_sentences, char_to_index=char_to_index, max_len=max_len, device=device)
    # print(f"1: sentence_sequences: {sentence_sequences}\n")
    dataset = TensorDataset(sentence_sequences, sentence_sequences)

    dataloader = DataLoader(dataset, batch_size=batch_size)

    predicted_labels = []

    # make the model predict
    model.eval()
    for batch_sequences, batch_labels in dataloader:
        outputs = model(batch_sequences) # batch_size * seq_length * output_size
        # Calculate accuracy
        batch_predicted_labels = outputs.argmax(dim=2)  # Get the index with the maximum probability
        mask = (batch_labels != PADDING_LABEL)
        for unwanted_idx in UNWANTED_CHAR_INDICES:
            mask = mask & (batch_sequences != unwanted_idx)
        batch_predicted_labels = batch_predicted_labels[mask]

        # extend these predictions to the predicted_labels list
        predicted_labels.extend(batch_predicted_labels.tolist())

    predicted_sentence = ""
    predicted_char_index = 0
    for char in original_sentence:
        predicted_sentence += char
        # if the char is an unknown char, ., space, ?, ... or :, then keep it as it is
        if char not in char_to_index:
            continue
        elif char_to_index[char] in UNWANTED_CHAR_INDICES:
            continue
        # get it predicted diacritic (char or tuple of chars)
        predicted_class = indices_to_labels[predicted_labels[predicted_char_index]]
        if type(predicted_class) is tuple:
            predicted_sentence += chr(predicted_class[0]) + chr(predicted_class[1])
            predicted_char_index += 1
        elif predicted_class == 0:
            # if the predicted diacritic is 0 (no diacritic), then keep the char as it is
            predicted_char_index += 1
        else:
            # else, add the predicted diacritic to the char
            predicted_sentence += chr(predicted_class)
            predicted_char_index += 1

    return predicted_sentence


def infer(model_type='bilstm', test_sentence=''):
    
    if model_type == 'crf':
        return infer_crf(test_sentence)
    
    models_dir = os.path.join(OUTPUT_BASE, 'best_models')
    model_path = os.path.join(models_dir, f"{model_type}_best.pth")
    
    if not os.path.exists(model_path):
        # Try legacy .pkl format
        model_path_legacy = os.path.join(models_dir, f"{model_type}_best.pkl")
        if os.path.exists(model_path_legacy):
            model_path = model_path_legacy
        else:
            model_path = MODEL_PATH
    model = load_model(model_path)

    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    predicted_sentence = predict_sentence(
        model=model,
        original_sentence=test_sentence,
        max_len=MAX_SENTENCE_LENGTH,
        char_to_index=char_to_index,
        indices_to_labels=indices_to_labels,
        batch_size=VALIDATION_BATCH_SIZE
    )
    
    return predicted_sentence