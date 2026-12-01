
# AI-Based Early Detection of Depression from Twitter Data

<p align="center">
  <strong>A Comparative Study of Machine Learning, Deep Learning, and Transformer-Based NLP Models</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Research-Mental%20Health%20AI-blue" />
  <img src="https://img.shields.io/badge/Domain-Natural%20Language%20Processing-purple" />
  <img src="https://img.shields.io/badge/Models-8-orange" />
  <img src="https://img.shields.io/badge/Best%20Accuracy-86.48%25-success" />
  <img src="https://img.shields.io/badge/Institution-Daffodil%20International%20University-informational" />
</p>

---

## Overview

Depression is a major global mental health concern, and its early identification remains an important challenge. Social media platforms such as Twitter contain large amounts of user-generated text that may reflect emotional states, psychological distress, and depression-related expressions.

This research presents an **AI-based framework for early detection of depression-related patterns in Twitter text** using Natural Language Processing (NLP), Machine Learning, Deep Learning, and Transformer-based language models.

The study conducts a comparative evaluation of eight classification models across three major approaches:

- Classical Machine Learning
- Recurrent Deep Learning
- Pre-trained Transformer Models

Using a balanced dataset of 20,000 annotated tweets, the research investigates how different modeling approaches perform under a consistent experimental setup.

Among all evaluated models, **fine-tuned BERTweet achieved the best performance, with 86.48% accuracy and a 0.9470 ROC-AUC score**, demonstrating the value of domain-specific language pre-training for Twitter-based text classification.

## Research Highlights

- Comparative evaluation of **8 classification models**.
- Analysis of **20,000 balanced Twitter samples**.
- Three generations of NLP-based classification approaches.
- Negation-aware text preprocessing to preserve emotional meaning.
- Hashtag signal preservation for meaningful mental-health expressions.
- TF-IDF, sequential tokenization, and transformer-native representations.
- Evaluation using Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
- Linguistic analysis through word clouds, frequency plots, bigram analysis, and feature importance.
- Ethical discussion covering privacy, consent, bias, and misclassification risks.

## Research Objectives

1. Investigate whether NLP techniques can effectively classify Twitter text into depressed and non-depressed categories.
2. Prepare a balanced Twitter dataset for supervised binary classification.
3. Develop a preprocessing pipeline that preserves meaningful emotional and linguistic information.
4. Evaluate classical machine learning algorithms as baseline classifiers.
5. Investigate the effectiveness of BiLSTM-based neural networks in learning sequential text patterns.
6. Fine-tune transformer models, including DistilBERT and BERTweet, for depression-related text classification.
7. Compare all models using multiple performance metrics rather than accuracy alone.
8. Analyze linguistic patterns and discuss the limitations and ethical considerations of social-media-based mental health screening.

## Dataset

**Dataset:** Mental Health Twitter Dataset  
**Source:** Kaggle  
**Language:** English  
**Task:** Binary Text Classification

The dataset contains 20,000 Twitter text samples divided equally into two categories.

| Dataset Statistics | Value |
|---|---:|
| Total Samples | 20,000 |
| Depressed Samples | 10,000 (50%) |
| Non-Depressed Samples | 10,000 (50%) |
| Training Samples | 16,000 (80%) |
| Testing Samples | 4,000 (20%) |
| Original Features | 11 |
| Text Column | `post_text` |
| Target Column | `label` |

### Train-Test Strategy

The dataset was divided using an **80:20 stratified train-test split** with `random_state=42`.

- Training set: 16,000 tweets
- Testing set: 4,000 tweets
- The test set was kept separate from the training and validation process and used for final model evaluation.

The balanced class distribution supports a more consistent comparison between classification models.

## Methodology

The research follows a structured NLP pipeline consisting of dataset exploration, text preprocessing, feature representation, model development, and performance evaluation.

<img width="818" height="836" alt="image" src="https://github.com/user-attachments/assets/ef65dd26-0d63-4c49-b0e4-29476fa20744" />


### 1. Data Preprocessing

Twitter text contains informal expressions, hashtags, mentions, URLs, abbreviations, and other noisy elements. A dedicated preprocessing strategy was applied to retain meaningful linguistic information.

<img width="358" height="405" alt="image" src="https://github.com/user-attachments/assets/c8fdf37c-dc7d-412d-9241-8a923d926679" />


Key preprocessing operations include:

- Lowercase conversion.
- URL removal.
- User mention handling.
- Punctuation cleaning.
- Hashtag symbol removal while preserving hashtag words.
- Negation-aware stop-word handling.
- Lemmatization.
- Whitespace normalization.

**Important preprocessing decisions:**

- Negation words such as `not`, `no`, and `never` were retained because removing them can change the emotional meaning of a sentence.
- Hashtag words were preserved because terms related to depression, anxiety, loneliness, and emotional distress may provide useful classification signals.
- Transformer models used minimally cleaned text to retain more of the original linguistic context.

### 2. Feature Engineering and Text Representation

Three different text representation strategies were used according to the requirements of each model family.

| Model Family | Representation | Configuration |
|---|---|---|
| Classical ML | TF-IDF | 20,000 max features, unigram and bigram |
| BiLSTM | Padded Integer Sequences | Vocabulary: 15,000; Max Length: 50 |
| Transformers | Subword Tokenization | Maximum Sequence Length: 128 |

**TF-IDF configuration:**
- `max_features=20,000`
- `ngram_range=(1,2)`
- `sublinear_tf=True`
- `min_df=2`
- `max_df=0.95`

**BiLSTM configuration:**
- Keras Tokenizer
- Maximum vocabulary size: 15,000
- Maximum sequence length: 50
- Embedding dimension: 128
- Post-padding and post-truncation

**Transformer configuration:**
- Pre-trained Hugging Face tokenizers
- Maximum sequence length: 128
- Padding and truncation

### 3. Model Development

Eight models were implemented and evaluated across three model families.

**Classical Machine Learning**
- Logistic Regression
- Linear Support Vector Machine (SVM)
- Random Forest
- Naive Bayes

**Deep Learning**
- Bidirectional Long Short-Term Memory (BiLSTM)
- BiLSTM with Attention

**Transformer-Based Models**
- DistilBERT
- BERTweet (Twitter-domain Transformer)

This multi-model experimental design allows the study to compare traditional feature-based classifiers, recurrent neural networks, and pre-trained language models under a common evaluation framework.

## Experimental Results

All eight models were evaluated using the held-out test set.

### Overall Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 77.05% | 0.7708 | 0.7700 | 0.7704 | 0.8617 |
| Linear SVM | 77.33% | 0.7686 | 0.7820 | 0.7752 | 0.8643 |
| Random Forest | 74.58% | 0.7324 | 0.7745 | 0.7529 | 0.8378 |
| Naive Bayes | 78.23% | 0.7689 | 0.8070 | 0.7875 | 0.8695 |
| BiLSTM | 77.28% | 0.7715 | 0.7750 | 0.7733 | 0.8634 |
| BiLSTM + Attention | 69.83% | 0.6413 | 0.9000 | 0.7489 | 0.8226 |
| DistilBERT | 78.38% | 0.7756 | 0.7985 | 0.7869 | 0.8801 |
| **BERTweet (Fine-tuned)** | **86.48%** | **0.8643** | **0.8648** | **0.8646** | **0.9470** |

<img width="767" height="398" alt="image" src="https://github.com/user-attachments/assets/94813124-7dc7-4678-84b5-317d5985ca16" />
<img width="592" height="409" alt="image" src="https://github.com/user-attachments/assets/90957388-5683-4c97-b11f-124ccd49a954" />


### Best Performing Model: BERTweet

BERTweet achieved the highest overall performance among the eight evaluated models.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | **86.48%** |
| Precision | **86.43%** |
| Recall | **86.48%** |
| F1-Score | **86.46%** |
| ROC-AUC | **0.9470** |

The model was fine-tuned over four epochs. Its validation accuracy improved from 83.20% in the first epoch to 86.48% in the fourth epoch.

The result highlights the importance of domain-specific pre-training when processing informal social media language.

## Key Findings

1. **Domain-specific pre-training matters:** BERTweet outperformed DistilBERT by 8.10 percentage points in accuracy, suggesting that Twitter-domain language representations are beneficial for this classification task.

2. **Strong classical baseline:** Naive Bayes achieved 78.23% accuracy and the highest F1-score among the classical machine learning models.

3. **Attention model behavior:** BiLSTM with Attention achieved a high recall of 90.00%, but its overall accuracy and F1-score were lower than those of the other evaluated models.

4. **Balanced evaluation:** Using multiple metrics provides a more informative comparison than relying only on accuracy.

5. **Linguistic insights:** Word clouds, frequent-word analysis, bigram visualizations, and feature-importance analysis were used to investigate patterns in the dataset.

## Research Analysis and Visualization

The thesis includes several analytical and evaluation components:

- Dataset class distribution.
- Tweet-length distribution.
- Word cloud visualization.
- Frequent-word analysis.
- Frequent-bigram analysis.
- Random Forest feature-importance analysis.
- ROC curves.
- Training and validation history.
- Confusion matrices.
- Comparative model performance analysis.

These analyses provide additional insight into the classification behavior and the linguistic characteristics of depression-related and non-depression-related tweets.

## Data Flow Diagram
Data is fed from raw data of Twitter and fed through a series of processing steps. The raw
text is loaded up, checked and sanitised as the cleaned text. First, this cleaned text is then
transformed into features or tokens, depending on the kind of model. The models are then
used to make predictions of the test set once trained. The predictions are then compared
with the true labels to create the metrics, figures and final research outputs.

<img width="500" height="300" alt="image" src="https://github.com/user-attachments/assets/cadf5c40-2805-416a-b596-c4e75a0fa5d6" />


## Limitations

Despite the promising experimental results, several limitations should be considered:

- The dataset contains English-language Twitter text only.
- Dataset annotations are not equivalent to clinically confirmed depression diagnoses.
- The classification task is limited to two categories: depressed and non-depressed.
- Individual tweets may not capture the long-term emotional and behavioral patterns associated with depression.
- Transformer-based models have limited decision-level interpretability.
- The possibility of bias, misclassification, and domain-specific generalization issues remains.

Therefore, the reported results should be interpreted as research findings for text classification, not as evidence of clinical diagnostic accuracy.

## Future Research Directions

Potential directions for further development include:

- **Multi-class classification:** Extending binary classification to mild, moderate, and severe depression categories.
- **Longitudinal analysis:** Studying changes in users' language and emotional expressions over time.
- **Multimodal analysis:** Incorporating additional signals such as posting frequency, user activity, and other available social-media information.
- **Explainable AI:** Applying SHAP and LIME to improve model interpretability.
- **Multilingual support:** Exploring multilingual models such as mBERT and XLM-R.
- **Cross-platform evaluation:** Testing the framework on platforms such as Reddit, Facebook, and Instagram.
- **Real-time implementation:** Exploring a screening-support system that processes new social-media posts while maintaining appropriate ethical safeguards.
- **UI Design :** 
<img width="631" height="382" alt="image" src="https://github.com/user-attachments/assets/9f07ecf7-cda4-404b-a52e-2cc7640d3701" />


## Repository Contents

This repository contains the dataset and academic documentation associated with the research.

| File | Description |
|---|---|
| `Mental-Health-Twitter.csv` | Mental Health Twitter dataset |
| `Thesis Report (0242220005101915).pdf` | Complete research thesis |
| `Phase-I Progress Report (Sithi).docx` | Phase-I progress documentation |
| `Phase-I Evaluation Slide [Sithi].pptx` | Phase-I evaluation presentation |
| `Pre-Defense Slide _Sithi(1915).pptx` | Pre-defense presentation |
| `final Defense Slide _Sithi(1915).pptx` | Final defense presentation |

**Note:** The current repository contains research data and academic documentation. Model training notebooks and implementation source-code files are not included in the listed repository contents.

## Technology and Research Tools

The thesis methodology uses the following tools and frameworks:

- Python
- Pandas and NumPy
- Scikit-learn
- NLTK
- TensorFlow / Keras
- PyTorch
- Hugging Face Transformers
- Matplotlib and Seaborn
- Kaggle Notebook
- CUDA-enabled GPU environment

## Ethical Considerations

This research explores the potential of social-media text classification as a supportive approach to early identification of depression-related signals.

However, predictions from the proposed framework must not be treated as clinical diagnoses. Responsible real-world use would require:

- Informed consent and appropriate data protection.
- Privacy-preserving data handling.
- Bias and fairness evaluation.
- External validation using clinically relevant assessment methods.
- Human oversight and professional mental health involvement.

The framework is intended for academic research and potential screening-support applications, not as a replacement for qualified mental health professionals.

## Researcher

**Most. Sumaiya Akter Sithi**  
Department of Computer Science and Engineering  
Daffodil International University  
Dhaka, Bangladesh

## Academic Supervision

**Supervisor:** Dr. Arif Mahmud  
Associate Professor & Associate Head  
Department of Computer Science and Engineering  
Daffodil International University

**Co-Supervisor:** Mr. Md. Sadekur Rahman  
Assistant Professor  
Department of Computer Science and Engineering  
Daffodil International University

## Academic Information

| Information | Details |
|---|---|
| Project Title | AI-Based Early Detection of Depression from Twitter Data |
| Project Type | Final Year Design Project (FYDP) |
| Degree | B.Sc. in Computer Science and Engineering |
| Institution | Daffodil International University |
| Department | Computer Science and Engineering |
| Presentation Date | 12 July 2026 |

---

<p align="center">
  <strong>AI for Research. NLP for Understanding. Technology for Mental Health Awareness.</strong>
</p>
