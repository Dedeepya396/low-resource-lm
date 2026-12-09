# Low-Resource Small Language Models

Two decoder-only Transformer language models for two languages: Nepali and Telugu. Both models have approximately 25M parameters. This project focuses on building the complete pipeline, from dataset preparation and tokenization to model training and evaluation.

## Key Components

1. Dataset Preparation:
   Both manually collected and Kaggle datasets are used to train the models. For manually collected datasets, I used books such as the Gita, Ramayana, Mahabharata, and Bible, along with web crawls (news articles and Wikipedia articles) in the respective languages.

   After data collection, the text is preprocessed and cleaned (Unicode normalization and removal of garbage words).

2. Tokenization:
   We train a tokenizer based on the prepared training data.

3. Model Architecture:
   Decoder-only Transformer architecture with approximately 25M parameters per model. Implemented causal masking for autoregressive language modeling.

4. Model Training:
   Training separate models for Nepali and Telugu.

5. Fine-tuning:
   Fine-tuned both models on reasoning tasks using LoRA.
