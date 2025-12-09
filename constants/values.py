import os
import pickle

# Detect if running on Kaggle
IS_KAGGLE = os.path.exists('/kaggle/input')

# Set base paths based on environment
if IS_KAGGLE:
    INPUT_BASE = '/kaggle/input/nlp-data/'
    OUTPUT_BASE = '/kaggle/working/'
    print("Running on Kaggle environment")
else:
    INPUT_BASE = ''
    OUTPUT_BASE = ''
    print("Running on local environment")

# Constants
MAX_SENTENCE_LENGTH = 400
TRAINING_BATCH_SIZE = 32
VALIDATION_BATCH_SIZE = 256

# Paths (adaptable to Kaggle or local)
DATASET_PATH = os.path.join(INPUT_BASE, 'data/')
UTILS_PATH = os.path.join(INPUT_BASE, 'utils/')
MODEL_PATH = os.path.join(OUTPUT_BASE, 'best_models/best.pth')
LOGS_PATH = os.path.join(OUTPUT_BASE, 'logs/')
OUTPUT_PATH = os.path.join(OUTPUT_BASE, 'output/')

# Diacritic constants
SHADDA_UNICODE = 1617
NO_DIACRITIC_LABEL = 14
PADDING_LABEL = 15
PADDING_CHAR = 0

with open(os.path.join(UTILS_PATH, 'diacritic2id.pickle'), 'rb') as f:
    diac2id = pickle.load(f)

id2diac = {idx: diacritic for diacritic, idx in diac2id.items()}

with open(os.path.join(UTILS_PATH, 'arabic_letters.pickle'), 'rb') as f:
    arabic_letters = pickle.load(f)

# Build character vocabulary
SPECIAL_CHARS = ['؟', '،', '!', ' ', '؛', ':', '.']
all_chars = sorted(list(arabic_letters)) + SPECIAL_CHARS
char_to_index = {char: idx + 1 for idx, char in enumerate(all_chars)}
index_to_char = {idx + 1: char for idx, char in enumerate(all_chars)}
# Define unwanted characters (punctuation that should not receive diacritics)
UNWANTED_CHARS = {'؟', '،', '!', ' ', '؛', ':', '.'}
UNWANTED_CHAR_INDICES = {char_to_index[char] for char in UNWANTED_CHARS if char in char_to_index}


# Create labels dictionary: diacritic unicode -> label index
labels = {}
for idx, diacritic in id2diac.items():
    if diacritic == '':  # no diacritic
        labels[0] = NO_DIACRITIC_LABEL
    elif len(diacritic) == 1:
        labels[ord(diacritic)] = idx
    elif len(diacritic) == 2:  # shadda combinations
        labels[(ord(diacritic[0]), ord(diacritic[1]))] = idx

labels[PADDING_LABEL] = PADDING_LABEL

indices_to_labels = {}
for idx, diacritic in id2diac.items():
    if diacritic == '':  # no diacritic
        indices_to_labels[NO_DIACRITIC_LABEL] = 0
    elif len(diacritic) == 1:
        indices_to_labels[idx] = ord(diacritic)
    elif len(diacritic) == 2:  # shadda combinations
        indices_to_labels[idx] = (ord(diacritic[0]), ord(diacritic[1]))

# Add padding label
indices_to_labels[PADDING_LABEL] = PADDING_LABEL
