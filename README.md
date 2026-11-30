# Predicting Steam Review Recommendation Labels from Text

Given the text of a Steam review, the task is to predict whether its author marked the game **recommended** or **not recommended**.

The repository compares six classifiers on the same reviews. Naive Bayes is the main traditional approach, and DistilBERT is the neural extension. The original five classifiers’ outputs are included in `results/`. Each teammate can train a fresh DistilBERT model without downloading anyone else’s fine-tuned weights.

## 1. Open the project on the UNB NLP VM

On the lab desktop, open **Applications → FCS VMs → NLP VM**.

<!-- if you already have the unzipped folder skip to step 2 -->

Open firefox browser and Go to
https://github.com/Chimaobi098/steam-review-recommendation-prediction

Inside the VM, download the repository using **Code → Download ZIP** on GitHub and extract it in **Downloads**. If you already extracted it, reuse that folder. Open a terminal inside the VM and enter the project directory.

```bash
cd ~/Downloads/steam-review-recommendation-prediction-main
```

If you extracted it elsewhere, open a terminal in the folder containing `run_distilbert.py`.

| File or folder                 | Purpose                                                                        |
| ------------------------------ | ------------------------------------------------------------------------------ |
| `run.py`                       | Trains and evaluates the five traditional classifiers                          |
| `run_distilbert.py`            | Fine-tunes DistilBERT and produces the six-model comparison                    |
| `requirements-distilbert.txt`  | Python dependencies for all six classifiers                                    |
| `australian_user_reviews.json` | Original Steam review dataset                                                  |
| `results/`                     | Archived traditional results, dataset fingerprint, and exact split assignments |

Keep `results/` in place. The DistilBERT runner uses its split manifest to recover the same **36,287 training, 4,537 validation, and 4,535 test reviews**.

## 2. Activate the course environment

Use the VM's existing Python environment in the same terminal.

```bash
source ~/nlpfall2026venv/bin/activate
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
```

## 3. Verify the data

```bash
python run_distilbert.py --check-data
```

Expected output:

```text
Verified frozen reviews: {'train': 36287, 'validation': 4537, 'test': 4535}
```

This checks the dataset and split manifest before training. To run the project’s correctness tests as well:

```bash
python -m unittest discover -s tests -v
```

## 4. Train DistilBERT

Run this block in the VM’s Bash terminal. It trains on the full split for two epochs and writes each run to a timestamped folder.

```bash
output="results_distilbert_vm_$(date +%Y%m%d_%H%M%S)"
(
  TIMEFORMAT='Elapsed time: %3lR'
  time python run_distilbert.py --device cpu --output "$output"
)
```

After Python exits, Bash prints the elapsed wall-clock time in minutes and seconds. It includes data verification, any checkpoint download, training, validation, test evaluation and saving the outputs. A successful run prints the selected epoch and test scores immediately before the timing line.

The first run downloads the pinned English `distilbert-base-uncased` checkpoint and tokenizer. The weights download is approximately **268 MB**. If the VM has restricted internet access, see `DISTILBERT.md` for the offline setup.

Once the download reaches `100%`, training begins. A message about newly initialized classifier weights is expected because the classification head learns the Steam labels during this run. The script prints validation macro-F1 after each of the two epochs. It selects the better epoch using validation macro-F1, reloads that checkpoint, and evaluates it on the test set. The final terminal message reports the selected epoch, test macro-F1, test accuracy, and output directory.

## 5. Read your results

In the same terminal, open the comparison for the run you just completed. It combines your measured DistilBERT results with the five archived traditional results.

```bash
cat "$output/comparison.csv"
```

| Output inside your run directory               | What it contains                                                                          |
| ---------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `comparison.csv`                               | All six classifiers’ scores and confusion-matrix counts                                   |
| `test_metrics.json`                            | DistilBERT test macro-F1, accuracy, per-class precision, recall, F1, and confusion matrix |
| `test_predictions.json`                        | Actual and predicted labels for each test review                                          |
| `validation_metrics.json` and `selection.json` | Each epoch’s validation scores and the selected epoch                                     |
| `model/`                                       | Your fine-tuned weights and tokenizer, ready for predictions                              |
| `config.json` and `environment.json`           | Training settings, package versions, and data fingerprints                                |

### Reference scores

These are the **measured** scores from the original traditional runs and a two-epoch CPU run on the UNB NLP VM. Macro-F1 is the primary comparison metric because it gives both recommendation classes equal weight.

| Classifier                      | Validation macro-F1 | Test macro-F1 | Test accuracy |
| ------------------------------- | ------------------: | ------------: | ------------: |
| Majority baseline               |              0.4678 |        0.4678 |        87.92% |
| TF-IDF + logistic regression    |              0.7106 |        0.7056 |        90.58% |
| Naive Bayes, unigrams           |              0.7613 |        0.7332 |        89.77% |
| Naive Bayes, unigrams + bigrams |              0.8002 |        0.7639 |        89.61% |
| NB-SVM                          |              0.7545 |        0.7189 |        90.65% |
| DistilBERT                      |          **0.8110** |    **0.8130** |    **92.64%** |

The timed lab run completed in **52 min 38.212 s**. The review IDs and split sizes should match exactly. Neural scores can vary across devices and PyTorch versions even with the same seed. DistilBERT was added after the traditional test results had been inspected. Its checkpoint was selected using validation data only.

## Optional: reproduce the five traditional classifiers

To independently reproduce **all six** classifiers, also run the following from the same project directory:

```bash
classic_output="results_classic_vm_$(date +%Y%m%d_%H%M%S)"
(
  TIMEFORMAT='Elapsed time: %3lR'
  time python run.py --data australian_user_reviews.json --output "$classic_output"
) && python verify_results.py results "$classic_output"
```

The timer covers the traditional training and evaluation run. After it succeeds, `verify_results.py` compares your traditional run against the archived reference, including the split assignments, selected settings, metrics, and individual test predictions. It prints `PASS` when they match.
