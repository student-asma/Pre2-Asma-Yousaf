# End-to-End News Article Processing, Unsupervised Clustering & Transformer Classification Pipeline

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20FP16-orange.svg)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-96.40%25-brightgreen.svg)]()
[![Macro ROC-AUC](https://img.shields.io/badge/Macro%20ROC--AUC-99.67%25-brightgreen.svg)]()

A production-grade, modular end-to-end Natural Language Processing (NLP) pipeline that scrapes **77,000+ raw news articles**, cleans and deduplicates them to **72,493 articles**, summarizes 100% of articles via **Google Gemini API**, extracts Named Entities & **384-dimensional Sentence-BERT embeddings** (`all-MiniLM-L6-v2`), discovers semantic news categories via **Spherical K-Means clustering**, labels clusters via **Gemini API**, performs **Data-Centric Outlier Cleaning & Label Refinement**, and fine-tunes pre-trained **Encoder-Only Transformer** classifiers achieving **`96.40%` Test Accuracy**, **`96.34%` Macro-F1**, and **`99.67%` Macro ROC-AUC**.

> **Note for GitHub Visitors:** To keep this repository lightweight and GitHub-compliant (<100 MB), all CSV files in this repo contain **stratified sample previews (56–80 rows)** showing the exact schema, while all `summary.json`, `config.json`, logs, evaluation reports, and plots reflect the **full 77,000 → 59,779 production dataset**.

---

## 1. End-to-End Pipeline Architecture

![End-to-End Pipeline Architecture](Model_Result/architecture_diagram.png)

```text
Step 1: Scraping (77,000 raw articles, 7 RSS/web domains)
   ↓
Step 2: Data Cleaning & Deduplication (72,493 validated clean articles)
   ↓
Step 3-4: 100% Pure Google Gemini API Summarization (avg 2.95 sentences, 0 fallbacks)
   ↓
Step 5: Named Entity Extraction (99.91% coverage) + 384-Dim all-MiniLM-L6-v2 Embeddings (No TF-IDF, No PCA)
   ↓
Step 6: Unsupervised Spherical K-Means (K=7, 0% noise vs. DBSCAN >94% noise; zero data leakage)
   ↓
Step 7: Google Gemini API Cluster Labeling (7 unique categories, 100% held-out validation audit)
   ↓
Step 7B: Data-Centric Error Audit & Label Refinement (59,779 pure balanced articles, Ratio 2.11:1)
   ↓
Step 8: Stratified Dataset Splitting (70% Train: 41,845 | 15% Val: 8,967 | 15% Test: 8,967 | 0% overlap)
   ↓
Step 9: Transformer Fine-Tuning (roberta-base, 6 Epochs, Label Smoothing 0.05) → 96.40% Test Accuracy
```

---

## 2. Iterative Engineering & Data-Centric AI Journey (How We Went From `93.74%` → `96.40%`)

Rather than stopping at the first working model, this project followed a systematic **diagnose → hypothesize → experiment → refine** loop:

### Phase 1: Initial Baseline (72,493 Articles, Standard Cross-Entropy, `label_smoothing = 0.0`)
* Fine-tuned and compared **3 Encoder-Only Transformers** (`DistilBERT`, `BERT`, `RoBERTa`) for 6 epochs on `Title + Summary`:
  * `distilbert-base-uncased`: `94.11%` Val Acc | **`93.74%` Test Acc** | `93.75%` Macro-F1 | `99.70%` ROC-AUC
  * `bert-base-uncased`: `94.05%` Val Acc | **`93.85%` Test Acc** | `93.89%` Macro-F1
  * `roberta-base`: `93.91%` Val Acc | **`93.66%` Test Acc** | `93.61%` Macro-F1
* **Findings:** `Artificial Intelligence & Search` had the lowest recall (`89.58%`) and baseline models were slightly overconfident (`Mean Conf = 97.68%` vs. `93.74%` Acc).

### Phase 2: Class-Weighted Loss + Label Smoothing (`0.05`) & Ultra-Lightweight Model
* Tested **Mild Class-Weighted Cross-Entropy + Label Smoothing (`0.05`)** on:
  * **`google/electra-small-discriminator` (13.5M params — 8x smaller than BERT):** Achieved **`93.34%` Test Acc** and boosted `AI & Search` Recall from `89.58%` → **`90.83%` (+1.25%)**!
  * **`distilbert-base-uncased` (Direct Ablation `LS=0.0` vs `LS=0.05`):** Test Accuracy jumped **`93.74% → 93.93%`**, Boundary Accuracy jumped **`85.39% → 85.80%`**, and probability calibration became near-perfect (`Mean Conf = 93.64% ≈ 93.93% Test Acc`)!
  * *(Also tested `microsoft/deberta-v3-small`, which diagnosed a known mixed-precision `autocast` attention-mask overflow causing `Loss: NaN`.)*

### Phase 3: 4-Model Weighted Soft-Voting Ensemble & Live Prediction Discovery
* Combined all 4 trained models (`BERT 0.30 + DistilBERT 0.30 + RoBERTa 0.25 + ELECTRA-small 0.15`) at inference time (zero re-training):
  * **Hard Voting:** `94.23%` Test Acc
  * **Equal Soft Voting:** `94.41%` Test Acc (`99.75%` ROC-AUC)
  * **Weighted Soft Voting:** **`94.42%` Test Acc (`94.40%` Macro-F1, `99.76%` ROC-AUC)** — beating every single model!
* **Crucial Live-Testing Discovery:** When testing unseen live headlines (e.g., *Pakistan vs. India Cricket* and *NASA Space/Physical Exercise*), models showed disagreement (`~67%` confidence) and routed Cricket/Science headlines into `Cluster 0 (Music & Album Releases)`.

### Phase 4: Root-Cause Cluster Audit & Data-Centric Label Cleaning
* Auditing all 72,493 clustered rows exposed the exact root cause:
  * 6 clusters were `66%–99.6%` pure core members, **but `Cluster 0 (Music)` contained 55% (`7,196`) noisy boundary outliers**!
  * Inside the 16,332 low-confidence boundary outliers (`cluster_confidence < 0.30`), we discovered:
    * **`1,100` misplaced Sports articles** (*Cricket, Boxing, Tennis, Swimming, F1*) dumped inside `Cluster 0 (Music)`!
    * **`2,518` valid articles** belonging to `Geopolitics`, `Healthcare`, `Clean Energy`, `AI`, `Mobile`, and `Music`.
    * **`12,714` truly random out-of-domain outliers** (*Ancient Romans, Neolithic archaeology, Cat study, Reality TV*) that did not belong to any of the 7 categories.
* **Fix Applied:** Recovered all **`3,618` valid outliers** into their correct categories (broadening `C5` to **`Sports & Competitions`**) and removed the `12,714` random noise outliers → **`59,779` pure, well-balanced articles** (Max/Min Ratio improved from `2.44:1` → **`2.11:1`**, every class `>10%`).

### Phase 5: Final Model Training on Clean Dataset (`6 Epochs`, `label_smoothing = 0.05`)
| Encoder Model | Best Epoch | Train Acc | Val Acc | **Test Acc** | **Precision** | **Recall** | **Macro-F1** | **ROC-AUC** | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`roberta-base`** | **6/6** | 99.64% | **96.53%** | **`96.40%`** | **`96.33%`** | **`96.35%`** | **`96.34%`** | `99.67%` | **96.09%** |
| **`distilbert-base-uncased`** | 5/6 | 99.61% | 96.42% | **`96.24%`** | 96.05% | 96.14% | **`96.09%`** | **`99.71%`** | 95.71% |
| **`bert-base-uncased`** | 6/6 | 99.88% | 96.52% | **`96.23%`** | 96.05% | 96.11% | **`96.08%`** | `99.61%` | 95.71% |

---

## 3. Visualizations & Per-Class Performance (`roberta-base` — `96.40%` Test Accuracy)

| Category | Precision | Recall | F1-Score | Test Support |
| :--- | :---: | :---: | :---: | :---: |
| `Sports & Competitions` | 99.37% | **99.37%** | **99.37%** | 1,588 |
| `Healthcare & Pharmaceuticals` | 97.57% | **96.91%** | **97.24%** | 1,036 |
| `Music & Album Releases` | 98.10% | **96.74%** | **97.41%** | 1,013 |
| `Mobile Devices & Apps` | 96.43% | **96.34%** | **96.39%** | 1,038 |
| `Clean Energy & Electric Vehicles` | 95.51% | **95.32%** | **95.41%** | 1,965 |
| `Geopolitics & National Security` | 95.13% | **95.06%** | **95.09%** | 1,397 |
| `Artificial Intelligence & Search` | 94.63% | **94.73%** | **94.68%** | 930 |

### Confusion Matrix (Counts & Row-Normalized % Recall)
![Confusion Matrix](Model_Result/confusion_matrix.png)

### Multi-Class ROC-AUC Curves (`Macro-AUC = 99.67%`)
![ROC-AUC Curves](Model_Result/roc_auc_curves.png)

### 6-Epoch Training & Validation Curves
![Training Curves](Model_Result/training_curves.png)

---

## 4. Project Folder Structure

```text
news_scraping_project/
├── .env                       # API key template (placeholders only — no real keys!)
├── .gitignore                 # Excludes large weights (*.safetensors, *.npy) & caches
├── requirements.txt           # All Python dependencies
├── README.md                  # Complete setup, usage & experimental documentation
├── Scraper_Data/              # scrapped_data.csv (sample) + summary.json
├── Clean_Data/                # clean_data.csv (sample) + summary.json
├── Processed_Data/            # processed_data.csv (sample) + summary.json
├── Cluster_Data/              # cluster_data.csv (sample) + summary.json
├── Train-Test_Data/           # train.csv, val.csv, test.csv (samples) + summary.json
├── Model_Result/              # confusion_matrix.png, roc_auc_curves.png, training_curves.png,
│                              # train.log, test.log, test_report.txt, summary.json, test_predictions.csv
├── Scraping/                  # main.py, utils.py, feeds.py, selenium_scraper.py, request_scraper.py, config.json
├── Data_Clean/                # main.py, utils.py, config.json
├── Preprocessing/             # main.py, summarizer.py, features.py, split.py, config.json
├── Clustering/                # main.py, cluster.py, eval_cluster.py, label_cluster.py, utils.py, config.json,
│                              # clustering_and_labeling.ipynb
└── Model/                     # main.py, model.py, dataset.py, eval.py, train.py, test.py, config.json,
                               # roberta_news_classifier.ipynb
```

---

## 5. Step-by-Step Setup & Execution Guide

### Step 1: Clone the Repository & Navigate to the Folder
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### Step 2: Create & Activate a Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Required Packages
```bash
pip install -r requirements.txt
```

### Step 4: Configure Your API Key in `.env`
1. Get a free Google Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Open the `.env` file in the root folder and replace the placeholder:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```
3. *(Windows PowerShell alternative)*: `setx GEMINI_API_KEY "your_actual_gemini_api_key_here"`

### Step 5: Run Each Pipeline Stage Independently
```bash
# Stage 1: Scrape raw news articles
python Scraping/main.py

# Stage 2: Clean & deduplicate articles
python Data_Clean/main.py

# Stage 3, 4 & 5: Gemini Summarization, Named Entities & 384-Dim Embeddings
python Preprocessing/main.py

# Stage 6 & 7: Unsupervised K-Means Clustering & Gemini Cluster Labeling
python Clustering/main.py --stage all
# (Or open Clustering/clustering_and_labeling.ipynb)

# Stage 8: Stratified Train / Validation / Test Split (70/15/15)
python Preprocessing/split.py

# Stage 9: Fine-Tune & Evaluate roberta-base Classifier (End-to-End or Separately)
python Model/main.py             # Runs training + evaluation together
python Model/train.py            # Run training only (saves checkpoints + best_model.pt)
python Model/test.py             # Run test-set evaluation only (generates test_report.txt + plots)
# (Recommended on GPU: open Model/roberta_news_classifier.ipynb in Google Colab)
```

---

## 6. Input & Output Datasets Documentation

| Stage | Input File(s) | Output File(s) | Full Dataset Count | Key Columns / Structure |
| :--- | :--- | :--- | :---: | :--- |
| **1. Scraping** | `Scraping/config.json` (200 RSS feeds across 148 sources) | `Scraper_Data/scrapped_data.csv`, `summary.json` | **77,000** | `Title`, `Source`, `Origin`, `Content`, `Time`, `Author`, `Description`, `feed_category` |
| **2. Cleaning** | `Scraper_Data/scrapped_data.csv` | `Clean_Data/clean_data.csv`, `summary.json` | **72,493** *(4,507 removed)* | Adds SHA-256 `article_id`, `timezone` (UTC), `word_count`; NFKC-normalized & 3-level deduplicated |
| **3–5. Preprocessing** | `Clean_Data/clean_data.csv` | `Processed_Data/processed_data.csv`, `embeddings.npy`, `summary.json` | **72,493** (`72493 × 384` float32) | Adds `Summary` (avg 2.95 sentences, 0 > 5), `entities` (99.91% coverage), binary L2-normalized vectors in `embeddings.npy` (~106 MB) |
| **6–7B. Clustering & Labeling** | `Processed_Data/processed_data.csv`, `embeddings.npy` | `Cluster_Data/cluster_data.csv`, `summary.json` | **59,779** *(refined pure set)* | Drops `feed_category` (zero leakage); adds `cluster_id` (0–6), `cluster_label` (7 Gemini labels), `cluster_confidence`, `is_core_member` |
| **8. Dataset Splitting** | `Cluster_Data/cluster_data.csv` | `Train-Test_Data/train.csv`, `val.csv`, `test.csv`, `summary.json` | **41,845 / 8,967 / 8,967** | Stratified 70% / 15% / 15% split on `cluster_id` with `0%` overlap verified by `article_id` |
| **9. Model & Evaluation** | `Train-Test_Data/*.csv`, `Model/config.json` | `Model_Result/train.log`, `test.log`, `test_report.txt`, PNG plots *(+ `best_model.pt` in full ZIP)* | **8,967** test predictions | Trained weights, per-epoch logs, full classification report, confusion matrix, ROC-AUC & training curves |

---

## 7. Configuration Parameters Across All Pipeline Stages

All pipeline parameters are externalized into JSON configuration files for full reproducibility:

| Config File | Key Parameters & Values | Purpose |
| :--- | :--- | :--- |
| **`Scraping/config.json`** | `target_total_articles=77000`, `target_per_category=11000`, `max_workers=32`, `request_timeout_sec=10`, `max_retries=1`, `round_robin_wave_step=250`, `batch_save_size=100`, `respect_robots_txt=true`, `respect_rate_limits=true`, `min_content_length=250`, `min_ascii_ratio=0.92` | Controls multi-threaded RSS/request/Selenium scraping, polite rate limiting, crash-safe batch saving, and initial English quality filtering. |
| **`Data_Clean/config.json`** | `normalize_unicode_nfkc=true`, `fix_encoding_mojibake=true`, `strip_html_and_scripts=true`, `standardize_datetime_format="%Y-%m-%d %H:%M:%S"` (`UTC`), `check_canonical_origin_url=true`, `check_normalized_title=true`, `check_content_fingerprint_prefix_chars=250`, `min_content_words=50`, `min_content_sentences=3`, `min_alpha_char_ratio=0.70` | Enforces 3-level deduplication (URL, Title, 250-char MD5 content fingerprint), Unicode NFKC normalization, HTML/boilerplate removal, and strict length/language thresholds. |
| **`Preprocessing/config.json`** | **LLM Summarization:** `model_name="models/gemini-3.1-flash-lite"`, `temperature=0.1`, `articles_per_api_batch=60`, `parallel_workers=15`, `max_retries=8`, `max_sentences=5`, `single_method_pure_llm_api=true`. **Embeddings:** `embedding_model_name="sentence-transformers/all-MiniLM-L6-v2"`, `embedding_dimension=384`, `use_tfidf=false`, `apply_pca=false`, `pooling_strategy="mean_pooling"`, `apply_l2_normalization=true`, `batch_size=128`. **Split:** `train=0.70`, `val=0.15`, `test=0.15`, `random_seed=42`. | Governs 100% pure Gemini API parallel batch summarization, 384-D Sentence-BERT ONNX semantic feature generation, and reproducible stratified 70/15/15 splitting. |
| **`Clustering/config.json`** | `drop_predefined_category_column=true` (`feed_category`), `target_n_clusters=7`, `kmeans_parameter_sweep` (`k=[5..9]`, `n_init=15`, `max_iter=300`), `dbscan_parameter_sweep` (`eps=[0.68, 0.74, 0.80]`), `core_confidence_threshold=0.30`, `representative_articles_per_cluster=15` (`10` core + `5` diverse), `top_keywords_per_cluster=15`, `model_name="gemini-flash-lite-latest"`. | Guarantees zero data leakage, compares K-Means/MiniBatch/DBSCAN, sets cosine confidence thresholds for outlier auditing, and configures Gemini JSON cluster labeling. |
| **`Model/config.json`** | `model_name="roberta-base"` (125M), `max_length=192`, `loss="CrossEntropyLoss(label_smoothing=0.05)"`, `optimizer="AdamW"`, `lr=2e-5`, `weight_decay=0.01`, `warmup_ratio=0.10`, `train_batch_size=32`, `eval_batch_size=64`, `fp16=true`, `epochs=6`, `random_seed=42`. | Controls Encoder-Only Transformer fine-tuning, regularization, probability calibration, mixed-precision GPU throughput, and best-checkpoint selection by Validation Macro-F1. |

---

## 8. Key Technical Decisions & Justifications

| Pipeline Stage | Decision Made | Technical Justification |
| :--- | :--- | :--- |
| **Scraping** | Hybrid RSS + `requests` + Selenium/Playwright (`32` workers, round-robin waves) | RSS + `requests` handles 95%+ static news feeds at high speed with minimal blocking, while headless browser automation covers JS-rendered pages; round-robin waves ensure balanced 11,000-article coverage per domain. |
| **Cleaning** | Unicode NFKC + 3-Level Deduplication (Canonical URL, Title, 250-char MD5) | Syndicated news often republishes the same wire story under different URLs or headlines; 3-level deduplication catches exact and near-duplicates while NFKC fixes smart quotes and mojibake. |
| **Summarization** | 100% Pure Google Gemini API (0 extractive fallbacks) | Mixing extractive and abstractive summaries creates distribution shift for downstream embeddings and classifiers; unified Gemini batching guarantees consistent 2.95-sentence factual summaries (`0` > 5 sentences). |
| **Feature Engineering** | Named Entities + `all-MiniLM-L6-v2` (384-D ONNX, L2-normalized) — **No TF-IDF, No PCA** | TF-IDF misses semantic synonyms (*"AI"* vs *"neural network"*), and PCA discards subtle topic variance; L2-normalized 384-D dense vectors preserve full semantics and make Euclidean distance monotonic with Cosine similarity. |
| **Clustering** | Spherical K-Means (`K=7`) over DBSCAN | In 384-D space, DBSCAN suffered from the Curse of Dimensionality and marked `94.1%–100%` of articles as noise, whereas Spherical K-Means achieved `0%` noise, lowest Davies-Bouldin Index (`4.2168`), and clear semantic boundaries. |
| **Cluster Labeling** | Gemini API (Native JSON) on `15` representative articles + `15` keywords/cluster | Combining 10 centroid-core articles + 5 diverse high-confidence articles prevents bias from a single sub-topic and achieved `100%` topic alignment on 70 unseen held-out articles. |
| **Classification & Refinement** | `roberta-base` + `label_smoothing=0.05` + Data-Centric Outlier Audit | Encoder-only Transformers excel at discriminative NLU classification; label smoothing calibrated confidence (`96.09%` vs `96.40%` acc), and auditing/cleaning noisy `Cluster 0` outliers delivered the single largest accuracy gain (`+2.0%` over even a 4-model ensemble). |
