
import pickle
from tqdm import tqdm
import json
import os
from datetime import datetime
import sklearn_crfsuite
from sklearn_crfsuite import metrics
from constants.values import *
from preprocessing.preprocess import preprocess_data, _clean_text_lines, remove_diacritics

# Model path
crf_model_path = 'best_crf_model.pkl'

# Label names for CRF
label_names = {
    0: 'FATHA',
    1: 'TANWEEN_FATH',
    2: 'DAMMA',
    3: 'TANWEEN_DAMM',
    4: 'KASRA',
    5: 'TANWEEN_KASR',
    6: 'SUKUN',
    7: 'SHADDA',
    8: 'SHADDA_FATHA',
    9: 'SHADDA_TANWEEN_FATH',
    10: 'SHADDA_DAMMA',
    11: 'SHADDA_TANWEEN_DAMM',
    12: 'SHADDA_KASRA',
    13: 'SHADDA_TANWEEN_KASR',
    14: 'NO_DIAC',
}

# Use imported paths
dataset_path = DATASET_PATH


def extract_features_and_labels(text_without_diac, text_with_diac):
    """
    Extract character sequences and their corresponding diacritic labels.
    Returns list of (char, label) tuples.
    """
    features = []
    labels_list = []
    
    idx_with = 0
    idx_without = 0
    
    while idx_without < len(text_without_diac):
        char = text_without_diac[idx_without]
        
        # Skip unknown characters
        if char not in char_to_index:
            idx_without += 1
            continue
            
        char_idx = char_to_index[char]
        
        # For ignored characters (punctuation, spaces), assign no diacritic
        if char_idx in UNWANTED_CHAR_INDICES:
            features.append(char)
            labels_list.append(NO_DIACRITIC_LABEL)  # no diacritic
            idx_without += 1
            idx_with += 1
            continue
        
        # Find the same character in text_with_diac
        if idx_with >= len(text_with_diac):
            break
            
        if text_with_diac[idx_with] != char:
            idx_with += 1
            continue
        
        # Check for diacritics after the character
        label = NO_DIACRITIC_LABEL  # default: no diacritic
        next_idx = idx_with + 1
        
        if next_idx < len(text_with_diac):
            next_char_code = ord(text_with_diac[next_idx])
            
            # Check if next character is a diacritic
            if next_char_code in labels:
                if next_char_code == SHADDA_UNICODE:  # shadda
                    # Check for shadda + another diacritic
                    if next_idx + 1 < len(text_with_diac):
                        next_next_code = ord(text_with_diac[next_idx + 1])
                        if next_next_code in labels and next_next_code != SHADDA_UNICODE:
                            label = labels[(SHADDA_UNICODE, next_next_code)]
                            idx_with += 3  # skip char + shadda + diacritic
                        else:
                            label = labels[SHADDA_UNICODE]
                            idx_with += 2  # skip char + shadda
                    else:
                        label = labels[SHADDA_UNICODE]
                        idx_with += 2
                else:
                    label = labels[next_char_code]
                    idx_with += 2  # skip char + diacritic
            else:
                idx_with += 1  # just the character, no diacritic
        else:
            idx_with += 1
        
        features.append(char)
        labels_list.append(label)
        idx_without += 1
    
    return features, labels_list

def char2features(chars, i):
    """
    Extract features for character at position i.
    CRF uses rich feature engineering including context windows.
    
    Args:
        chars: List of characters in the sequence
        i: Current position
        
    Returns:
        Dictionary of features
    """
    char = chars[i]
    
    features = {
        'bias': 1.0,
        'char': char,
        'char_idx': str(char_to_index.get(char, 0)),
        'is_arabic': char in char_to_index,
        'is_space': char == ' ',
        'is_punctuation': char in ['؟', '،', '!', '؛', ':', '.'],
    }
    
    # Context features: previous character
    if i > 0:
        char_prev = chars[i-1]
        features.update({
            '-1:char': char_prev,
            '-1:char_idx': str(char_to_index.get(char_prev, 0)),
            '-1:is_space': char_prev == ' ',
        })
    else:
        features['BOS'] = True  # Beginning of sequence
    
    # Context features: next character
    if i < len(chars) - 1:
        char_next = chars[i+1]
        features.update({
            '+1:char': char_next,
            '+1:char_idx': str(char_to_index.get(char_next, 0)),
            '+1:is_space': char_next == ' ',
        })
    else:
        features['EOS'] = True  # End of sequence
    
    # Bigram features
    if i > 0:
        features['-1:char|char'] = f"{chars[i-1]}|{char}"
    if i < len(chars) - 1:
        features['char|+1:char'] = f"{char}|{chars[i+1]}"
    
    # Trigram features
    if i > 1:
        features['-2:char'] = chars[i-2]
        features['-2:char|-1:char'] = f"{chars[i-2]}|{chars[i-1]}"
    
    if i < len(chars) - 2:
        features['+2:char'] = chars[i+2]
        features['+1:char|+2:char'] = f"{chars[i+1]}|{chars[i+2]}"
    
    # Window features
    if i > 0 and i < len(chars) - 1:
        features['-1:char|char|+1:char'] = f"{chars[i-1]}|{char}|{chars[i+1]}"
    
    return features

def extract_crf_features(chars_list, labels_list):
    """
    Extract CRF features for all sequences.
    
    Args:
        chars_list: List of character sequences
        labels_list: List of label sequences
        
    Returns:
        X_features: List of feature sequences
        y_labels: List of label sequences (as strings)
    """
    X_features = []
    y_labels = []
    
    for chars, labels_seq in tqdm(zip(chars_list, labels_list), total=len(chars_list), desc="Extracting features"):
        if len(chars) != len(labels_seq):
            continue
        
        # Extract features for each character
        sent_features = [char2features(chars, i) for i in range(len(chars))]
        sent_labels = [label_names[label] for label in labels_seq]
        
        X_features.append(sent_features)
        y_labels.append(sent_labels)
    
    return X_features, y_labels

def load_training_data(data_type='train', dataset_path=None):
    """Load and extract features and labels from training data."""
    if dataset_path is None:
        dataset_path = DATASET_PATH
    print(f"Loading {data_type} data...")
    
    # Read data without diacritics
    with open(f'{OUTPUT_BASE}{data_type}_without.txt', 'r', encoding='utf-8') as f:
        lines_without = f.readlines()
    
    # Read data with diacritics
    with open(f'{OUTPUT_BASE}{data_type}_with.txt', 'r', encoding='utf-8') as f:
        lines_with = f.readlines()
    
    all_features = []
    all_labels = []
    
    for line_without, line_with in tqdm(zip(lines_without, lines_with), total=len(lines_without), desc=f"Processing {data_type} data"):
        line_without = line_without.strip()
        line_with = line_with.strip()
        
        if not line_without or not line_with:
            continue
        
        features, labels_seq = extract_features_and_labels(line_without, line_with)
        
        if features:
            all_features.append(features)
            all_labels.append(labels_seq)
    
    return all_features, all_labels

class CRFModel:
    
    def __init__(self, algorithm='lbfgs', c1=0.1, c2=0.1, max_iterations=120, all_possible_transitions=True):
        """
        Initialize CRF model.
        
        Args:
            algorithm: Training algorithm ('lbfgs', 'l2sgd', 'ap', 'pa', 'arow')
            c1: L1 regularization coefficient
            c2: L2 regularization coefficient
            max_iterations: Maximum number of iterations
            all_possible_transitions: Whether to include all possible label transitions
        """
        self.crf = sklearn_crfsuite.CRF(
            algorithm=algorithm,
            c1=c1,
            c2=c2,
            max_iterations=max_iterations,
            all_possible_transitions=all_possible_transitions,
            verbose=True
        )
        self.trained = False
    
    def train(self, X_train, y_train):
        
        print("Training CRF model...")
        print(f"Training sequences: {len(X_train)}")
        print(f"Training parameters:")
        print(f"  Algorithm: {self.crf.algorithm}")
        print(f"  C1 (L1): {self.crf.c1}")
        print(f"  C2 (L2): {self.crf.c2}")
        print(f"  Max iterations: {self.crf.max_iterations}")
        
        self.crf.fit(X_train, y_train)
        self.trained = True
        print("CRF training complete!")
    
    def predict(self, X):
        
        if not self.trained:
            raise ValueError("Model must be trained before prediction")
        
        return self.crf.predict(X)
    
    def evaluate(self, X_test, y_test):
        
        print("Evaluating CRF model...")
        
        y_pred = self.predict(X_test)
        
        # Calculate accuracy
        correct = 0
        total = 0
        
        for y_true_seq, y_pred_seq in zip(y_test, y_pred):
            for y_true, y_pred_label in zip(y_true_seq, y_pred_seq):
                # Skip ignored characters
                if y_true != 'NO_DIAC' or y_pred_label != 'NO_DIAC':
                    total += 1
                    if y_true == y_pred_label:
                        correct += 1
        
        accuracy = correct / total if total > 0 else 0
        der = 1.0 - accuracy
        
        return accuracy, der
    
    def save(self, filepath):
        """Save model to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self.crf, f)
        print(f"Model saved to {filepath}")
    
    @staticmethod
    def load(filepath):
        """Load model from file."""
        with open(filepath, 'rb') as f:
            crf_model = pickle.load(f)
        
        model = CRFModel()
        model.crf = crf_model
        model.trained = True
        
        print(f"Model loaded from {filepath}")
        return model

def train_crf():
    
    
    print("\n1. Preprocessing training data...")
    preprocess_data(data_type='train', dataset_path=dataset_path, with_labels=True)
    
    print("\n2. Preprocessing validation data...")
    preprocess_data(data_type='val', dataset_path=dataset_path, with_labels=True)
    
    # Load training data
    print("\n3. Loading training data...")
    train_chars, train_labels = load_training_data('train', dataset_path)
    print(f"Training sequences: {len(train_chars)}")
    
    print("\n4. Loading validation data...")
    val_chars, val_labels = load_training_data('val', dataset_path)
    print(f"Validation sequences: {len(val_chars)}")
    
    # Extract CRF features
    print("\n5. Extracting CRF features for training data...")
    X_train, y_train = extract_crf_features(train_chars, train_labels)
    
    print("\n6. Extracting CRF features for validation data...")
    X_val, y_val = extract_crf_features(val_chars, val_labels)
    
    # Train model
    print("\n7. Training CRF model...")
    model = CRFModel(
        algorithm='lbfgs',
        c1=0.1,
        c2=0.1,
        max_iterations=120,
        all_possible_transitions=True
    )
    model.train(X_train, y_train)
    
    # Evaluate on training data
    print("\n8. Evaluating on training data...")
    train_accuracy, train_der = model.evaluate(X_train, y_train)
    print(f"Training Accuracy: {train_accuracy * 100:.3f}%")
    print(f"Training DER: {train_der:.6f}")
    
    # Evaluate on validation data
    print("\n9. Evaluating on validation data...")
    val_accuracy, val_der = model.evaluate(X_val, y_val)
    print(f"Validation Accuracy: {val_accuracy * 100:.3f}%")
    print(f"Validation DER: {val_der:.6f}")
    
    # Save training history
    training_history = {
        'model': 'CRF',
        'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S"),
        'train_accuracy': float(train_accuracy),
        'train_der': float(train_der),
        'val_accuracy': float(val_accuracy),
        'val_der': float(val_der),
        'algorithm': model.crf.algorithm,
        'c1': model.crf.c1,
        'c2': model.crf.c2,
        'max_iterations': model.crf.max_iterations
    }
    
    os.makedirs('logs', exist_ok=True)
    log_filename = f'logs/crf_training_history_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(log_filename, 'w', encoding='utf-8') as f:
        json.dump(training_history, f, indent=2, ensure_ascii=False)
    print(f"\nTraining history saved to {log_filename}")
    
    # Save model
    models_dir = os.path.join(OUTPUT_BASE, 'best_models')
    model_path = os.path.join(models_dir, crf_model_path)
    model.save(model_path)
    
    print("\n" + "=" * 50)
    print("Training Complete!")
    print("=" * 50)
    
    return model, training_history

def predict_single_sentence(model, original_sentence):
    
    # Clean the sentence
    cleaned = _clean_text_lines([original_sentence.strip()])[0]
    cleaned = remove_diacritics([cleaned])[0]
    
    # Extract characters
    chars = []
    char_positions = []
    
    for i, char in enumerate(original_sentence):
        if char not in char_to_index:
            continue
        chars.append(char)
        char_positions.append(i)
    
    if not chars:
        return original_sentence
    
    # Extract features
    features = [char2features(chars, i) for i in range(len(chars))]
    
    # Predict
    pred_labels_str = model.predict([features])[0]
    
    # Convert label strings to indices
    label_str_to_idx = {v: k for k, v in label_names.items()}
    pred_labels = [label_str_to_idx[label] for label in pred_labels_str]
    
    # Reconstruct sentence with diacritics
    result = ""
    pred_idx = 0
    
    for i, char in enumerate(original_sentence):
        result += char
        
        # Check if this position has a prediction
        if pred_idx < len(char_positions) and i == char_positions[pred_idx]:
            if char not in char_to_index:
                pred_idx += 1
                continue
            
            char_idx = char_to_index[char]
            
            # Skip punctuation and spaces
            if char_idx in UNWANTED_CHAR_INDICES:
                pred_idx += 1
                continue
            
            # Add predicted diacritic
            if pred_idx < len(pred_labels):
                predicted_class = indices_to_labels[pred_labels[pred_idx]]
                
                if isinstance(predicted_class, tuple):
                    # Shadda + another diacritic
                    result += chr(predicted_class[0]) + chr(predicted_class[1])
                elif predicted_class != 0:
                    # Single diacritic
                    result += chr(predicted_class)
                # else: no diacritic (predicted_class == 0)
            
            pred_idx += 1
    
    return result

def predict_test(model):
    
    # Preprocess test data
    preprocess_data(data_type='test', dataset_path=dataset_path, with_labels=False)
    
    # Load test data
    with open(f'{OUTPUT_BASE}test_without.txt', 'r', encoding='utf-8') as f:
        test_lines = f.readlines()
    
    all_predictions = []
    
    for line in tqdm(test_lines, desc="Processing test data"):
        line = line.strip()
        if not line:
            continue
        
        # Extract characters
        chars = [char for char in line if char in char_to_index]
        
        if not chars:
            continue
        
        # Extract features
        features = [char2features(chars, i) for i in range(len(chars))]
        
        # Predict
        pred_labels_str = model.predict([features])[0]
        
        # Convert to indices
        label_str_to_idx = {v: k for k, v in label_names.items()}
        pred_labels = [label_str_to_idx[label] for label in pred_labels_str]
        
        # Filter out predictions for ignored characters
        for i, char in enumerate(chars):
            if i >= len(pred_labels):
                break
            char_idx = char_to_index.get(char, 0)
            if char_idx not in UNWANTED_CHAR_INDICES:
                all_predictions.append(pred_labels[i])
    
    # Save to CSV
    with open('submission_crf.csv', 'w', encoding='utf-8') as f:
        f.write('ID,label\n')
        for i, pred in enumerate(all_predictions):
            f.write(f'{i},{pred}\n')
    
    print(f"Predictions saved to submission_crf.csv")
    print(f"Total predictions: {len(all_predictions)}")
    
def infer_crf(test_sentence):
    """Infer diacritics for a single sentence using a trained CRF model."""
    # Load model
    models_dir = os.path.join(OUTPUT_BASE, 'best_models')
    model_path = os.path.join(models_dir, crf_model_path)
    model = CRFModel.load(model_path)
    
    # Predict diacritics
    predicted_sentence = predict_single_sentence(model, test_sentence)
    
    return predicted_sentence

def run_crf(option = 1):
    """Main function to run training and evaluation."""
    import sys
    
    if option==1: # 'test'
        # Test mode: load model and predict on test data
        print("Loading trained model...")
        models_dir = os.path.join(OUTPUT_BASE, 'best_models')
        model_path = os.path.join(models_dir, crf_model_path)
        model = CRFModel.load(model_path)
        predict_test(model)
    elif option==2: # 'train'
        # Training mode
        model, history = train_crf()

# if __name__ == "__main__":
#     run_crf(option = 2)