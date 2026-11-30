# DistilBERT for Steam recommendations

The sixth classifier reads a review and predicts the author's recommendation. It starts with the English uncased DistilBERT base encoder. A new two-output classification head learns the Steam labels, and training updates both that head and the encoder. An initial message about newly initialized classifier and pre-classifier weights is expected. [Base checkpoint and model card](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be) · [Hugging Face text-classification guide](https://huggingface.co/docs/transformers/v4.48.2/en/tasks/sequence_classification)

## Run on the UNB NLP VM

Follow the [README](README.md) to activate the course environment, verify the frozen reviews and run the timed CPU training command. The README also gives the scores from a completed VM run.

## Initial checkpoint download and offline training

The first online training command downloads the model weights (about 268 MB), configuration, tokenizer and vocabulary from the public checkpoint into the Hugging Face cache. The code pins revision `12040accade4e8a0f71eabdb258fecc2e7e948be` and checks all five file hashes. A subsequent run can use the same cache with `--offline`.

To prepare for a VM with restricted internet access, run the following command on a connected computer with the neural dependencies installed. Copy the resulting `distilbert_base` directory into the VM project directory. A preinstalled VM copy containing the same five files can also be used.

```bash
python -c "from huggingface_hub import snapshot_download; from steam_nlp.distilbert import MODEL_ID, REVISION, BASE_FILES; snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=list(BASE_FILES), local_dir='distilbert_base')"
```

On the VM, add `--checkpoint-dir distilbert_base --offline` to the timed training command in the README. Place `distilbert_base/` in the project directory before running it. The upstream license is in `LICENSE-DistilBERT.txt`. Fine-tuning adds the Steam classification head and updates the pretrained encoder weights.

## What happens to a review

1. **Recover the original examples.** The first experiment saved record IDs, hashed user IDs, token-sequence hashes, labels and split names in `results/split_manifest.jsonl`. The raw file supplies the actual text. For example, the ID `1:0` means the first source line and its first review. The new loader verifies both file fingerprints. For every retained review it checks the user hash, text-key hash and Boolean label, then restores the original split order. The original program's language and duplicate decisions are already represented in that manifest.
2. **Tokenize the normalized text.** The same normalization lowercases the text, normalizes Unicode, standardizes curly apostrophes and collapses whitespace. The transformer receives that string with its punctuation. Its uncased WordPiece tokenizer can split an unfamiliar word into smaller pieces and adds `[CLS]` and `[SEP]`. Classical-model feature vectors, user IDs, game IDs and recommendation metadata never enter the encoder.
3. **Limit individual inputs.** The preset cap is **128 tokens including the two special tokens**, allowing up to 126 review pieces. Longer reviews keep their beginning. With the cap already fixed, a training-only token count found that **32,230 of 36,287 reviews (88.82%) fit in full**. The other 4,057 lost some ending text, which can include a reviewer’s final verdict. The median training review occupied 28 tokens including the special tokens. The base checkpoint supports 512 tokens. Tokenization preserves every review in its assigned split.
4. **Build each batch.** A batch uses right padding up to its longest encoded review. An attention mask distinguishes real tokens from padding. A seeded permutation groups similarly sized training examples and covers each one once per epoch, including the final partial batch. Validation and test predictions follow manifest order. [Hugging Face padding and truncation](https://huggingface.co/docs/transformers/main/pad_truncation)

| Split      | Reviews | Not recommended (0) | Recommended (1) |
| ---------- | ------: | ------------------: | --------------: |
| Training   |  36,287 |               4,389 |          31,898 |
| Validation |   4,537 |                 549 |           3,988 |
| Test       |   4,535 |                 548 |           3,987 |

## How the model is selected

There are two candidate checkpoints from **one continuous training run**. Both use a batch size of 16, seed 2026, full-precision training, unweighted cross-entropy, AdamW with a constant learning rate of 0.00002 and weight decay of 0.01, and gradient norm clipping at 1.0. Eager attention is used on each platform. All encoder and head parameters are trainable.

At the end of each epoch, the runner measures macro-F1 on the complete validation split with dropout disabled. The earlier epoch wins an exact tie. The runner saves the winning weights and selected epoch before creating transformer inputs for the test split. It reloads that model and tokenizer and evaluates the entire test split once, choosing the label with the larger logit. There is no train-plus-validation refit.

**Interpretation.** This neural comparison was added after the five traditional test results were known. Its settings were fixed before the neural experiment, and only validation macro-F1 chooses the checkpoint. The held-out rows are the same ones used in the earlier work. Report the comparison as a later extension on this shared test set. Small differences are descriptive on this split.

## Read a completed run

| Output                                                    | Contents                                                                                                                                                                                                                                                             |
| --------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model/`                                                  | Selected model weights in safetensors format, model configuration with the Steam label mapping, and the tokenizer files. Loads locally.                                                                                                                              |
| `config.json` and `environment.json`                      | Training settings, class mapping, software versions, selected device, dataset and manifest fingerprints, and hashes for the pinned base files.                                                                                                                       |
| `validation_metrics.json` and `selection.json`            | All validation metrics for both epochs, winning epoch, and selection rule.                                                                                                                                                                                           |
| `validation_predictions.json` and `test_predictions.json` | One record per review, with its source ID, true label and DistilBERT prediction. Validation predictions belong to the selected epoch.                                                                                                                                |
| `test_metrics.json`                                       | Macro-F1, accuracy, per-class precision, recall, F1 and support, plus the confusion matrix. Rows are actual labels and columns are predictions, both ordered 0 then 1.                                                                                               |
| `comparison.csv`                                          | Side-by-side measured results for all six classifiers. Includes validation macro-F1, test metrics for both classes, and the four confusion-matrix counts. The runner checks test IDs and labels against all archived classical predictions before writing this file. |

Compare macro-F1 first, since it weights the minority and majority classes equally. For a more specific question, use the minority-class recall column to see what fraction of actual “not recommended” reviews each model found. The five original results and examples are discussed in [RESULTS.md](RESULTS.md) and [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).

The seed fixes the classification-head initialization and training order within the selected software stack. PyTorch numerical results can still vary with the device or library versions. Save each run in its own directory. The one-hour course check is performed separately on the permitted setup.

## Try one review after training

Set the directory to the completed run you want to use. After training you can make predictions with the saved weights and tokenizer entirely offline.

```python
from transformers import pipeline
from steam_nlp.data import normalize

directory = input("Path to the completed run directory: ").strip() + "/model"
classify = pipeline("text-classification", model=directory, tokenizer=directory, device=-1)
review = normalize("I liked the graphics, but the game kept crashing.")
print(classify(review, truncation=True, max_length=128))
```

The returned label is `recommended` or `not_recommended`. The score is the softmax value for that label.
