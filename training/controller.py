
from constants.values import *
from training.train import train_model, load_model
from inference.infer import predict_sentence
from testing.test import predict_test_set
import torch


def run_pipeline(model_type='bilstm', num_layers=5, embedding_size=300, hidden_size=256,
                 lr=0.001, num_epochs=19, dropout_rate=0.2, lr_step_size=5, lr_gamma=0.1,
                 train=True, test=False):
    """
    Master function to run the entire diacritization pipeline.
    
    Args:
        model_type: Type of model ('bilstm', 'bigru', or 'birnn')
        test: Whether to run prediction on test set
        predict_sample: Whether to predict on sample sentence
    
    Returns:
        dict: Results containing model, history, and predictions
        
    """
    results = {}
    
    print("="*80)
    print(f"DIACRITIC RESTORATION PIPELINE - {model_type.upper()}")
    print("="*80)
    
    # Training phase
    if train:
        print("\n[PHASE 1/3] Training Model...")
        model, training_history = train_model(
            model_type=model_type,
            num_layers=num_layers,
            embedding_size=embedding_size,
            hidden_size=hidden_size,
            lr=lr,
            num_epochs=num_epochs,
            dropout_rate=dropout_rate,
            lr_step_size=lr_step_size,
            lr_gamma=lr_gamma
        )
        results['model'] = model
        results['training_history'] = training_history
        print(f"\n✓ Training completed!")
        print(f"  Final Accuracy: {training_history[-1]['val_accuracy']*100:.3f}%")
        print(f"  Final DER: {training_history[-1]['val_der']:.6f}")
    else:
        # Load existing model
        print("\n[PHASE 1/3] Loading Existing Model...")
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
        results['model'] = model
        print(f"✓ Model loaded from {model_path}")
    
    # Test set prediction phase
    if test:
        print("\n[PHASE 2/3] Generating Test Set Predictions...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        predict_test_set(model)
        submission_path = os.path.join(OUTPUT_PATH, 'submission.csv')
        print(f"✓ Test predictions saved to {submission_path}")
    else:
        print("\n[PHASE 2/3] Skipping test set predictions...")
    
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("="*80)
    
    return results