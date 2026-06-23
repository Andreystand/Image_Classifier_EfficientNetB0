# Production-style Pet Image Classifier

## Project Overview

This project is a production-style image classification pipeline built with PyTorch.

The goal is to classify pet breeds from the Oxford-IIIT Pet Dataset using transfer learning. The model is based on EfficientNet-B0 pretrained on ImageNet.

This project was created as a checkpoint project for a Computer Vision learning roadmap.

## Dataset

The project uses the Oxford-IIIT Pet Dataset.

The dataset contains images of 37 pet breed classes.

Dataset split used in this project:

| Split      | Number of Images |
| ---------- | ---------------: |
| Train      |            2,944 |
| Validation |              736 |
| Test       |            3,669 |

## Model

The model used is EfficientNet-B0 pretrained on ImageNet.

The original classifier head was replaced with a new classifier for 37 pet breed classes.

```python
model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)

in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(
    in_features=in_features,
    out_features=37
)
```

## Training Strategy

The training process was divided into two stages.

### 1. Feature Extraction

In the first stage, the pretrained EfficientNet backbone was frozen.

Only the new classifier head was trained.

This allowed the model to reuse pretrained ImageNet features such as edges, textures, shapes, and object parts.

### 2. Fine-Tuning

In the second stage, the last EfficientNet blocks were unfrozen.

The model was trained with a smaller learning rate to carefully adapt the pretrained features to the pet classification task.

## Data Augmentation

The training pipeline used data augmentation to improve generalization.

Training transforms included:

* Random resized crop
* Random horizontal flip
* Color jitter
* Normalization with ImageNet mean and standard deviation

Validation and test transforms used deterministic preprocessing:

* Resize
* Center crop
* Normalization

## Results

| Stage              | Validation Accuracy |
| ------------------ | ------------------: |
| Feature Extraction |              87.77% |
| Fine-Tuning        |              90.76% |

Final test results:

| Metric        |  Value |
| ------------- | -----: |
| Test Loss     | 0.3349 |
| Test Accuracy | 90.08% |

## Inference

The project includes a single image prediction function.

The function loads an image, applies the same evaluation transforms, runs the model, and returns the predicted class with confidence.

```python
predicted_class, confidence = predict_image(
    image_path=sample_image_path,
    model=model,
    transform=eval_transform,
    class_names=class_names,
    device=device
)
```

## Project Structure

```text
.
├── d31_production_style_image_classifier.ipynb
├── best_efficientnet_b0_pet_classifier.pth
├── best_fine_tuned_efficientnet_b0_pet_classifier.pth
├── production_pet_classifier_checkpoint.pth
└── README.md
```

## What I Learned

In this project, I practiced:

* Building a complete computer vision training pipeline
* Using pretrained CNN architectures
* Replacing classifier heads
* Feature extraction
* Fine-tuning
* Data augmentation
* Model evaluation
* Saving and loading PyTorch models
* Running inference on single images
* Visualizing predictions

## Conclusion

This project demonstrates a complete image classification workflow using transfer learning.

The final EfficientNet-B0 model achieved 90.08% test accuracy on the Oxford-IIIT Pet Dataset.

The project is production-style because it includes not only training, but also validation, testing, best model saving, checkpointing, inference, and prediction visualization.
