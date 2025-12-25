# Self-Healing-Classification-DAG-with-Fine-Tuned-Model

Self-Healing Text Classification with Transformers
This project demonstrates a complete workflow for building a robust text classification system. It involves two main stages:

Fine-Tuning: A pre-trained DistilBERT model from Hugging Face is fine-tuned on the IMDB dataset for sentiment analysis (positive/negative).

Self-Healing Inference: An interactive command-line application uses the fine-tuned model. It includes a "self-healing" mechanism that detects low-confidence predictions and prompts the user for feedback to correct the output, making the system more reliable.

📋 Features
Model Fine-Tuning: Utilizes the Hugging Face transformers and datasets libraries to fine-tune distilbert-base-uncased.

Interactive Classification: Provides a simple command-line interface to classify text in real-time.

Confidence-Based Fallback: Checks the model's prediction confidence score.

Self-Healing Loop: If confidence is below a set threshold (e.g., 80%), the system asks the user for clarification or correction, ensuring higher accuracy for ambiguous inputs.

Clear Logging: Outputs the decision-making process of each node (Inference, Confidence Check, Fallback) to the console.

workflow
The project is divided into two distinct parts within the SELF_HEALING_CLASSIFICATION.ipynb notebook.

Part 1: Fine-Tuning the Sentiment Analysis Model
This part handles the training and saving of the classification model.

Load Data: The IMDB dataset is loaded from Hugging Face Datasets.

Preprocessing: The text data is tokenized using the DistilBertTokenizer.

Load Model: A pre-trained DistilBertForSequenceClassification model is loaded.

Train: The model is trained on the preprocessed dataset for one epoch using the Trainer API.

Save Artifacts: The fine-tuned model and its tokenizer are saved to the ./fine_tuned_model directory.

Part 2: Interactive Self-Healing Classification
This part uses the saved model to build an interactive application with a feedback loop.

Load Pipeline: The fine-tuned model is loaded into a text-classification pipeline.

User Input: The user is prompted to enter a sentence.

Inference: The model predicts the sentiment (Positive/Negative) and its confidence score.

Confidence Check:

If confidence >= 80%: The prediction is accepted and displayed as the final label.

If confidence < 80%: The system flags the prediction as low-confidence and initiates the fallback mechanism.

Fallback & User Correction:

The system asks the user to confirm the model's uncertain prediction (e.g., "Was this a negative review?").

The user can confirm with "yes" or provide the correct label ("Positive" or "Negative").

Final Output: The system displays the final, potentially user-corrected, label.

🚀 Getting Started
Prerequisites
Python 3.x

An NVIDIA GPU is recommended for faster fine-tuning.

Installation
Clone the repository or download the SELF_HEALING_CLASSIFICATION.ipynb file.

Install the required Python packages by running the installation cells at the top of the notebook or by using the command below in your terminal:

Bash

pip install transformers[torch] accelerate datasets scikit-learn rich langgraph
How to Run
Open the Notebook: Launch Jupyter Notebook or JupyterLab and open SELF_HEALING_CLASSIFICATION.ipynb.

Run Part 1 (Fine-Tuning):

Execute the cells under the fine-tuning section. This will download the dataset and model, run the training process, and save the fine-tuned model to a new directory named fine_tuned_model.

This step only needs to be run once.

Run Part 2 (Interactive Demo):

Execute the final cell in the notebook.

The application will load the fine-tuned model and prompt you for input.

Example Usage
Here are a few examples of how the interactive classifier works.

Example 1: High-Confidence Prediction
The model is certain about the sentiment, so it accepts the prediction directly.

Input: The movie was painfully slow and boring.
[InferenceNode] Predicted label: Negative | Confidence: 96%
[ConfidenceCheckNode] Confidence is high. Accepting prediction...
Final Label: Negative (High confidence)
Example 2: Low-Confidence Prediction & User Correction
The model is uncertain, so it asks for user feedback.

Input: The film was okay, not great but not terrible either.
[InferenceNode] Predicted label: Negative | Confidence: 65%
[ConfidenceCheckNode] Confidence too low. Triggering fallback...
[FallbackNode] Could you clarify your intent? Was this a negative review?
User: no
User: What is the correct label (POSITIVE/NEGATIVE)? Positive
Final Label: Positive (Corrected via user clarification)
⚙️ Configuration
The following variables can be adjusted in the notebook cells to modify the behavior:

MODEL_NAME: The base Hugging Face model to use for fine-tuning (default: "distilbert-base-uncased").

DATASET_NAME: The dataset to use for training (default: "imdb").

OUTPUT_DIR: The directory to save the fine-tuned model (default: "./fine_tuned_model").

NUM_TRAIN_SAMPLES: Number of samples to use for training (default: 2500).

CONFIDENCE_THRESHOLD: The confidence level (from 0.0 to 1.0) for the self-healing trigger (default: 0.80).

