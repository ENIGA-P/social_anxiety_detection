# Configuration for Social Anxiety Detection
# Modify these parameters according to your dataset and requirements

DATASET_CONFIG = {
    'dataset_root': 'dataset',
    'labels_file': 'dataset/TestLabels.csv',
    'batch_size': 4,  # Reduce if facing memory issues
    'num_workers': 2,
    'max_frames': 30,  # Maximum frames to extract per video
    'image_size': 224,
}

TRAINING_CONFIG = {
    'num_epochs': 50,
    'learning_rate': 1e-4,
    'weight_decay': 1e-4,
    'patience': 10,  # Early stopping patience
    'model_type': 'ensemble',  # Options: 'fer', 'sehgnn', 'ensemble', 'transformer'
}

MODEL_CONFIG = {
    'fer_backbone': 'resnet50',  # Options: 'resnet50', 'efficientnet', 'vit'
    'hidden_dim': 128,
    'num_classes': 2,  # Binary classification: anxiety vs no anxiety
    'dropout_rate': 0.3,
}
