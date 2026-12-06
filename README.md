# IMDb Sentiment Analysis

**Author:** Abdelrhman Mohamed

**GitHub:** https://github.com/abdelrhmanmohamedxx/imdb-sentiment-analysis-machine-learning-deep-learning
**Docker Hub:** https://hub.docker.com/r/abdelrhmanmohamed222323/imdb-sentiment-analysis

An educational binary sentiment classification project comparing scikit-learn Logistic Regression with PyTorch RNN and LSTM models on English movie reviews. The [notebook](notebooks/imdb_sentiment_analysis.ipynb) presents the complete analysis, TF, DF, IDF, TF-IDF, training, evaluation, and prediction workflow.

## Dataset and workflow

The [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) contains 25,000 labeled training and 25,000 labeled test reviews, balanced by sentiment, plus 50,000 unlabeled reviews. The notebook downloads the [official archive](https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz) if a valid local copy is unavailable, validates its MD5 checksum, and reads labeled reviews directly from the compressed tar archive without extracting files. Unlabeled reviews are excluded. The raw dataset and verbatim review excerpts are not redistributed in this project; saved example predictions use synthetic text.

EDA examines class balance, review length, word frequency and text quality. Cleaning decodes HTML entities, removes tags and URLs, lowercases, normalizes apostrophes and whitespace, and keeps negations and punctuation. The complete cleaning pipeline reduced whitespace-separated word counts by about 2.3 words per review on average.

The notebook explains term frequency (TF), document frequency (DF), inverse document frequency (IDF), and TF-IDF using a worked example. Unique cleaned training texts are stratified into an approximately 80/20 training/validation split; duplicates stay together. This produces 19,994 training and 5,006 validation rows. TF-IDF and the neural vocabulary are fitted only on the training subset. TF-IDF uses 20,000 unigram features, smoothed IDF, and L2 normalization.

Logistic Regression uses sparse TF-IDF features. Each neural model uses a 20,000-token vocabulary, a 128-dimensional embedding, one 128-unit recurrent layer, the output at the last real token, and a linear binary output. Reviews are truncated to the first 400 tokens and padded; empty token sequences use the unknown token. The neural models use Adam and binary cross-entropy with logits for five epochs, selecting the checkpoint with the lowest validation loss.

## Independently verified results

Positive-class metrics on the complete official 25,000-review test split:

| Model | Accuracy | Precision | Recall | F1 | Training time | Device | Trainable parameters |
|---|---:|---:|---:|---:|---:|---|---:|
| TF-IDF + Logistic Regression | 0.8838 | 0.8815 | 0.8868 | 0.8841 | 3.22 s | CPU | 20,001 |
| RNN | 0.7604 | 0.7755 | 0.7330 | 0.7536 | 17.58 s | CUDA | 2,593,153 |
| LSTM | 0.8516 | 0.8717 | 0.8245 | 0.8474 | 21.42 s | CUDA | 2,692,225 |

Confusion matrices use actual labels as rows and predictions as columns, ordered negative then positive:

| Model | Matrix: [[TN, FP], [FN, TP]] |
|---|---|
| TF-IDF + Logistic Regression | [[11010, 1490], [1415, 11085]] |
| RNN | [[9848, 2652], [3338, 9162]] |
| LSTM | [[10983, 1517], [2194, 10306]] |

Logistic Regression performed best in this experiment, not universally. The LSTM outperformed the RNN in this run. Both neural checkpoints were selected at epoch 4 by validation loss; epoch 5 achieved higher validation accuracy. Training times are observations from different implementations and devices, not hardware-independent benchmarks. [Saved metrics and histories](output/) give additional detail.

## Charts and findings

1. The training sentiment distribution is balanced.

   ![Sentiment distribution](output/01_sentiment_distribution.png)

2. Review lengths vary substantially.

   ![Review length distribution](output/02_review_length_distribution.png)

3. Both sentiment classes include short and long reviews.

   ![Review lengths by sentiment](output/03_review_length_by_sentiment.png)

4. Common words dominate overall frequency.

   ![Top words overall](output/04_top_words_overall.png)

5. Frequently used words overlap across sentiment classes.

   ![Top words by sentiment](output/05_top_words_by_sentiment.png)

6. Logistic Regression achieved 0.8871 validation accuracy.

   ![Logistic Regression validation confusion matrix](output/06_logreg_validation_confusion_matrix.png)

7. RNN validation loss was lowest at epoch 4.

   ![RNN training curves](output/07_rnn_training_curves.png)

8. LSTM validation loss was lowest at epoch 4.

   ![LSTM training curves](output/08_lstm_training_curves.png)

9. Logistic Regression led the test comparison in this run.

   ![Model performance comparison](output/09_model_performance_comparison.png)

10. Test errors are shown by actual and predicted class.

    ![Test confusion matrices](output/10_test_confusion_matrices.png)

11. The LSTM had lower validation loss in this experiment.

    ![RNN versus LSTM training curves](output/11_rnn_vs_lstm_training_curves.png)

12. The observed training times reflect different devices.

    ![Training time comparison](output/12_training_time_comparison.png)

13. Embeddings account for most neural-network parameters.

    ![Parameter count comparison](output/13_parameter_count_comparison.png)

## Environment

Both Dockerfiles use Python 3.11 and /app. The GPU environment requires a compatible NVIDIA driver and Docker GPU support.

| Direct dependency | CPU | GPU |
|---|---:|---:|
| PyTorch | 2.2.2+cpu | 2.2.2+cu121 |
| NumPy | 1.26.4 | 1.26.4 |
| pandas | 2.2.2 | 2.2.2 |
| scikit-learn | 1.4.2 | 1.4.2 |
| Matplotlib | 3.8.4 | 3.8.4 |
| Seaborn | 0.13.2 | 0.13.2 |
| JupyterLab | 4.2.5 | 4.2.5 |
| ipykernel | 6.29.5 | 6.29.5 |
| requests | 2.32.3 | 2.32.3 |

### Build and run

Run these commands from the project directory in PowerShell. Choose one image and use an unused container name.

CPU build:

    docker build -t imdb-sentiment-analysis:1.0 .

GPU build:

    docker build -f Dockerfile.gpu -t imdb-sentiment-analysis:2.0-gpu .

Generate a token in the current shell:

    $tokenBytes = New-Object byte[] 32
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    $rng.GetBytes($tokenBytes)
    $rng.Dispose()
    $env:JUPYTER_TOKEN = [Convert]::ToBase64String($tokenBytes).TrimEnd('=').Replace('+','-').Replace('/','_')

Start the CPU image:

    docker run -d --name imdb-sentiment-container -p 127.0.0.1:8891:8888 --mount "type=bind,source=$((Get-Location).Path),target=/app" -e JUPYTER_TOKEN imdb-sentiment-analysis:1.0

Alternatively, start the GPU image:

    docker run -d --gpus all --name imdb-sentiment-container -p 127.0.0.1:8891:8888 --mount "type=bind,source=$((Get-Location).Path),target=/app" -e JUPYTER_TOKEN imdb-sentiment-analysis:2.0-gpu

After starting either container, remove the shell copy of the token:

    Remove-Item Env:JUPYTER_TOKEN

Open http://127.0.0.1:8891/lab. To retrieve the token privately, run the following command in your own terminal and enter its output on the login page:

    docker exec imdb-sentiment-container printenv JUPYTER_TOKEN

Do not commit or share the token. Docker users with sufficient local access can inspect the container environment or process arguments. The container refuses to start with an empty token. Opening the executed notebook displays saved results; running its cells can download the dataset, train models, and overwrite generated artifacts.

## Saved models and inference

The six artifacts below are intended for a separate v1.0.0 release, not Git. Place the compatible files together in models/. Part 14 of the notebook demonstrates reloading and inference without retraining.

- Load the vectorizer and Logistic Regression with joblib.load. Apply the notebook's clean_text function, transform with the loaded vectorizer, then call predict_proba.
- Recreate RNNClassifier and LSTMClassifier using the notebook definitions and model_config.json; load their state dictionaries with torch.load using map_location=device and weights_only=True, and put them in evaluation mode.
- For neural inference, apply the same cleaning and saved token pattern, map tokens using vocabulary.json, use the unknown token for an empty sequence, retain the first 400 tokens, pad with index 0, pass the real length, and apply sigmoid to the output logit.

These artifacts require the notebook's architecture and preprocessing definitions; they are not standalone inference packages. Only load serialized artifacts from a trusted source. The saved models were independently tested on CPU and GPU.

### Proposed release inventory

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| logistic_regression.joblib | 160,863 | 9cf83811fefd46b51c56c12e4fb39b3f352f6af48428605b8ba16bd670480e27 |
| tfidf_vectorizer.joblib | 1,593,604 | 857397abb0aea31fd615e57ebd91a79c379ea660e4af8dcd90b30d799cbab8f7 |
| rnn_best.pt | 10,375,000 | 4515d5f042e941627e59b2c93a38788cbe8b156820ca84162b9302c514895c3a |
| lstm_best.pt | 10,771,296 | 56dab679123b133b607f97520f8f7ddf6138541c3a8668a8be1e8ca21c742600 |
| vocabulary.json | 347,924 | d1332b3c99eb481ed1f236633ebcce09f235c87fe5e1ac3a23f9c179cbff6baf |
| model_config.json | 2,005 | 2a17fe8059151a3d01aba3dee82ba27bf6e82ae5aa85b6308ccbcec7614593d8 |

## Project structure

    .
    ├── Dockerfile                  # CPU
    ├── Dockerfile.gpu              # CUDA 12.1
    ├── requirements.txt
    ├── requirements-gpu.txt
    ├── .gitignore
    ├── .dockerignore
    ├── README.md
    ├── notebooks/
    │   └── imdb_sentiment_analysis.ipynb
    ├── data/                       # local archive, excluded
    ├── models/                     # local/release artifacts, excluded
    └── output/
        ├── 01_*.png ... 13_*.png   # charts
        ├── evaluation_metrics.csv
        ├── evaluation_metrics.json
        ├── model_comparison.csv
        ├── prediction_examples.csv
        ├── rnn_training_history.csv
        └── lstm_training_history.csv

## Reproducibility and limitations

- The official training and test splits contain 123 exact overlapping review texts. The secondary evaluation removes 123 test rows, leaving 24,877. Near-duplicates were not assessed. Conflicting labels were checked within each original split; cross-split label agreement was not checked.
- EDA used the entire official training split before the internal validation split, so validation-set characteristics could indirectly inform design choices. TF-IDF, vocabulary, and model weights were fitted on the internal training subset.
- Comparing models and choosing a best model using the same official test set limits that set's independence as a final estimate after selection.
- Results come from a single training run and fixed split. Hardware, software, and numerical effects can change timings or predictions. The 3,168 test reviews reaching the 400-token limit include reviews with exactly 400 tokens, so this is an upper bound on reviews actually shortened.
- Independent verification loaded the saved artifacts and reproduced full-test confusion matrices and metrics but did not perform a clean full notebook rerun. Some execution counts are out of order after selective reruns.
- The notebook assumes the /app Docker mount; running elsewhere requires adapting paths. Direct dependencies are pinned, but transitive dependencies and the base-image digest are not locked.

## References

- [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) and [Maas et al., 2011](https://aclanthology.org/P11-1015/)
- [scikit-learn: text features and TF-IDF](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting)
- [scikit-learn: Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [PyTorch: RNN](https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html) and [LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
- [PyTorch: previous versions and CUDA wheels](https://pytorch.org/get-started/previous-versions/)
