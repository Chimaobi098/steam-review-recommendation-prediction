# DistilBERT for Steam recommendations

The sixth classifier reads a review and predicts the author's recommendation. It starts with the English uncased DistilBERT base encoder. A new two-output classification head learns the Steam labels, and training updates both that head and the encoder. An initial message about newly initialized classifier and pre-classifier weights is expected. [Base checkpoint and model card](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be) · [Hugging Face text-classification guide](https://huggingface.co/docs/transformers/v4.48.2/en/tasks/sequence_classification)

**Experimental status.** The full run started, but the training session disconnected before a Steam checkpoint or test result could be recovered. The archive contains the implementation, data and measured traditional-model results. Finishing a full run with the commands below produces the trained neural weights, predictions, metrics and six-model comparison.

## Run on the UNB NLP VM

1. Extract the ZIP and open its `steam_nlp` folder in a terminal. From an FCS lab computer, the course notes give the menu path **Applications → FCS VMs → NLP VM**.
2. Activate the course's Python 3.12 environment.

   ```bash
   source ~/nlpfall2026venv/bin/activate
   ```

3. Run the following commands from the extracted folder. The first checks the installed neural libraries. The second verifies the raw file and all 45,359 manifest entries. The last fine-tunes DistilBERT and evaluates the selected checkpoint.

   ```bash
   python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
   python run_distilbert.py --check-data
   python run_distilbert.py --output results_distilbert_unb
   ```

The VM notes list PyTorch, Transformers and distilled models. They give neither exact package versions nor a checkpoint path. Use the supplied libraries first. For an environment you manage that needs the reference dependencies, use the installation command below. The optional neural integration test in step 4 of the local setup exercises the library interfaces without downloading a model.

## Run in a fresh local environment

1. Install Python 3.12 if necessary. On an Intel Mac with Homebrew, `brew install python@3.12` makes the `python3.12` command available. Keep your existing traditional-model environment for previous runs.
2. From the extracted `steam_nlp` folder, create and activate a dedicated environment.

   ```bash
   python3.12 -m venv .venv-distilbert
   source .venv-distilbert/bin/activate
   ```

3. Install the dependencies for all six classifiers.

   ```bash
   python -m pip install -r requirements-distilbert.txt
   ```

   The dependency file selects PyTorch 2.2.2 and NumPy 1.26.4 on Intel macOS with Python 3.12. This avoids changing your Python 3.13 environment and uses an available Intel Mac wheel. The Linux reference pins PyTorch 2.8.0, Transformers 4.48.3 and NumPy 2.3.5. For a fresh **CPU-only Linux** installation, you can first install the CPU build with `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`, then run the requirements command. [Official Intel Mac wheel](https://pypi.org/project/torch/2.2.2/#files) · [PyTorch release installation commands](https://pytorch.org/get-started/previous-versions/)

4. Run the project checks, then train on the full split.

   ```bash
   python -m unittest discover -s tests -v
   python run_distilbert.py --output results_distilbert_local
   ```

Choose a fresh output directory each time. `--device auto` uses CUDA, then Apple MPS when available, then CPU. You can explicitly request CPU with `--device cpu`. Final run files appear together after successful evaluation. The original five fitted models and all their archived outputs are in `results/`. The same environment can also run `python run.py --data australian_user_reviews.json --output results_classic_local` to retrain those models.

## Initial checkpoint download and offline training

The first online training command downloads the model weights (about 268 MB), configuration, tokenizer and vocabulary from the public checkpoint into the Hugging Face cache. The code pins revision `12040accade4e8a0f71eabdb258fecc2e7e948be` and checks all five file hashes. A subsequent run can use the same cache with `--offline`.

To prepare for a VM with restricted internet access, run the following command on a connected computer with the neural dependencies installed. Copy the resulting `distilbert_base` directory to the VM alongside the project. A preinstalled VM copy containing the same five files can also be used.

```bash
python -c "from huggingface_hub import snapshot_download; from steam_nlp.distilbert import MODEL_ID, REVISION, BASE_FILES; snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=list(BASE_FILES), local_dir='distilbert_base')"
python run_distilbert.py --checkpoint-dir distilbert_base --offline --output results_distilbert_offline
```

The first line prepares the files. The second line runs on the destination machine. The upstream license is in `LICENSE-DistilBERT.txt`. Fine-tuning adds the Steam classification head and updates the pretrained encoder weights.

## What happens to a review

1. **Recover the original examples.** The first experiment saved record IDs, hashed user IDs, token-sequence hashes, labels and split names in `results/split_manifest.jsonl`. The raw file supplies the actual text. For example, the ID `1:0` means the first source line and its first review. The new loader verifies both file fingerprints. For every retained review it checks the user hash, text-key hash and Boolean label, then restores the original split order. The original program's language and duplicate decisions are already represented in that manifest.
2. **Tokenize the normalized text.** The same normalization lowercases the text, normalizes Unicode, standardizes curly apostrophes and collapses whitespace. The transformer receives that string with its punctuation. Its uncased WordPiece tokenizer can split an unfamiliar word into smaller pieces and adds `[CLS]` and `[SEP]`. Classical-model feature vectors, user IDs, game IDs and recommendation metadata never enter the encoder.
3. **Limit individual inputs.** The preset cap is **128 tokens including the two special tokens**, allowing up to 126 review pieces. Longer reviews keep their beginning. With the cap already fixed, a training-only token count found that **32,230 of 36,287 reviews (88.82%) fit in full**. The other 4,057 lost some ending text, which can include a reviewer’s final verdict. The median training review occupied 28 tokens including the special tokens. The base checkpoint supports 512 tokens. Tokenization preserves every review in its assigned split.
4. **Build each batch.** A batch uses right padding up to its longest encoded review. An attention mask distinguishes real tokens from padding. A seeded permutation groups similarly sized training examples and covers each one once per epoch, including the final partial batch. Validation and test predictions follow manifest order. [Hugging Face padding and truncation](https://huggingface.co/docs/transformers/main/pad_truncation)

| Split | Reviews | Not recommended (0) | Recommended (1) |
|---|---:|---:|---:|
| Training | 36,287 | 4,389 | 31,898 |
| Validation | 4,537 | 549 | 3,988 |
| Test | 4,535 | 548 | 3,987 |

## How the model is selected

There are two candidate checkpoints from **one continuous training run**. Both use a batch size of 16, seed 2026, full-precision training, unweighted cross-entropy, AdamW with a constant learning rate of 0.00002 and weight decay of 0.01, and gradient norm clipping at 1.0. Eager attention is used on each platform. All encoder and head parameters are trainable.

At the end of each epoch, the runner measures macro-F1 on the complete validation split with dropout disabled. The earlier epoch wins an exact tie. The runner saves the winning weights and selected epoch before creating transformer inputs for the test split. It reloads that model and tokenizer and evaluates the entire test split once, choosing the label with the larger logit. There is no train-plus-validation refit.

**Interpretation.** This neural comparison was added after the five traditional test results were known. Its settings were fixed before the neural experiment, and only validation macro-F1 chooses the checkpoint. The held-out rows are the same ones used in the earlier work. Report the comparison as a later extension on this shared test set. Small differences are descriptive on this split.

## Read a completed run

| Output | Contents |
|---|---|
| `model/` | Selected model weights in safetensors format, model configuration with the Steam label mapping, and the tokenizer files. Loads locally. |
| `config.json` and `environment.json` | Training settings, class mapping, software versions, selected device, dataset and manifest fingerprints, and hashes for the pinned base files. |
| `validation_metrics.json` and `selection.json` | All validation metrics for both epochs, winning epoch, and selection rule. |
| `validation_predictions.json` and `test_predictions.json` | One record per review, with its source ID, true label and DistilBERT prediction. Validation predictions belong to the selected epoch. |
| `test_metrics.json` | Macro-F1, accuracy, per-class precision, recall, F1 and support, plus the confusion matrix. Rows are actual labels and columns are predictions, both ordered 0 then 1. |
| `comparison.csv` | Side-by-side measured results for all six classifiers. Includes validation macro-F1, test metrics for both classes, and the four confusion-matrix counts. The runner checks test IDs and labels against all archived classical predictions before writing this file. |

Compare macro-F1 first, since it weights the minority and majority classes equally. For a more specific question, use the minority-class recall column to see what fraction of actual “not recommended” reviews each model found. The five original results and examples are discussed in [RESULTS.md](RESULTS.md) and [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).

The seed fixes the classification-head initialization and training order within the selected software stack. PyTorch numerical results can still vary with the device or library versions. Save each run in its own directory. The one-hour course check is performed separately on the permitted setup.

## Try one review after training

Set the directory to the completed run you want to use. After training you can make predictions with the saved weights and tokenizer entirely offline.

```python
from transformers import pipeline
from steam_nlp.data import normalize

directory = "results_distilbert_local/model"
classify = pipeline("text-classification", model=directory, tokenizer=directory, device=-1)
review = normalize("I liked the graphics, but the game kept crashing.")
print(classify(review, truncation=True, max_length=128))
```

The returned label is `recommended` or `not_recommended`. The score is the softmax value for that label.

## Checks performed for this package

- A fresh run of the five traditional classifiers reproduced the archived cleaning audit, split assignments, selections, validation and test scores, and every test prediction. All 19 files in the original `results/` directory were compared byte for byte with the source ZIP.
- All seven project tests passed on Linux with PyTorch 2.8.0 and NumPy 2.3.5. They also passed with the PyTorch 2.2.2 and NumPy 1.26.4 combination used in the Intel Mac instructions. The Intel macOS package dependencies were resolved separately for Python 3.12.
- The tests cover source IDs, labels and hashes, user separation, normalization, truncation, padding masks, full epoch membership, validation checkpoint selection, save/reload predictions, and comparison alignment. The neural integration test uses invented reviews and a small local encoder, so its scores have no place in the project results.
- A separate end-to-end check downloaded the exact public base checkpoint and used four invented training reviews. It verified that an encoder weight changed, that the selected model and tokenizer reloaded offline, and that the recorded predictions reproduced the metrics. It produced no Steam performance estimate.
- The full Steam fine-tuning run, the direct macOS and UNB VM executions, and the one-hour course check remain to be completed.
