# Handwritten Digit Recognition (Deep Learning)

This project implements a Convolutional Neural Network (CNN) to recognize handwritten digits (0–9) using the MNIST dataset. The model is built using TensorFlow and Keras and achieves approximately 98.5% classification accuracy.

The project demonstrates core deep learning concepts and provides a reproducible training pipeline for image classification tasks.

---

## Key Features

- CNN-based handwritten digit classification
- Trained on the standard MNIST dataset
- Achieves ~98.5% test accuracy
- Demonstrates convolution, pooling, and dropout layers
- Model training, evaluation, and prediction

---

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib

---

## Project Structure

handwritten-digit-recognition/
├── train_model.py
├── test_model.py
├── requirements.txt
├── README.md
├── .gitignore


---

## How It Works

- MNIST dataset is loaded and normalized
- Images are reshaped for CNN input
- CNN extracts spatial features using convolution layers
- Pooling reduces dimensionality
- Dropout prevents overfitting
- Softmax outputs digit probabilities

---

## How to Run

   # Train the model
    python train_model.py

   # Test the model
    python test_model.py

## Results

    Training Accuracy: ~99.12%
    Test Accuracy: ~99.23%

## Applications

- Optical Character Recognition (OCR)
- Document digitization
- Automated form processing
- Learning and experimentation with deep learning

## Future Enhancements

- Custom handwritten digit input
- Data augmentation
- Web-based deployment
- Improved accuracy with deeper architectures

## Author
Abhishek