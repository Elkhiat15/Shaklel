from constants.values import *
from training.data_loading import create_dataloader
import torch

def predict_test_set(model):
    """
    Generate predictions for the entire test dataset.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    test_dataloader = create_dataloader(
        data_type='test', max_len=MAX_SENTENCE_LENGTH, batch_size=VALIDATION_BATCH_SIZE, 
        dataset_path=DATASET_PATH, char_to_index=char_to_index, labels=labels, 
        device=device, diacritized=False
    )

    # Create output directory and open csv file to write the predictions
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    submission_path = os.path.join(OUTPUT_PATH, 'submission.csv')
    with open(submission_path, 'w', encoding='utf-8') as file:
        file.write('ID,label')

        predicted_labels = []

        # make the model predict
        model.eval()
        for test_batch_sequences, _ in test_dataloader:
            outputs = model(test_batch_sequences) # batch_size * seq_length * output_size
            batch_predicted_labels = outputs.argmax(dim=2)  
            mask = (test_batch_sequences != PADDING_CHAR)
            for unwanted_idx in UNWANTED_CHAR_INDICES:
                mask = mask & (test_batch_sequences != unwanted_idx)
            batch_predicted_labels = batch_predicted_labels[mask]
            predicted_labels.extend(batch_predicted_labels.tolist())

        print('predicted_labels length: ', len(predicted_labels))

        # write the predictions to the file
        for i in range(len(predicted_labels)):
            file.write(f'\n{i},{predicted_labels[i]}')