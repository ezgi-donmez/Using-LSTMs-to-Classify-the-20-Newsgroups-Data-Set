# Using LSTMs to Classify the 20 Newsgroups Data Set

Text classification of Usenet posts into 20 newsgroups with recurrent neural networks in Keras. The notebook starts
from an LSTM on frozen GloVe word vectors, compares it with a SimpleRNN, tests learned embeddings, longer inputs and
larger hidden states, and ends with a bidirectional LSTM with attention, including a look at which words the attention
layer focuses on.

**Author:** Ezgi Dönmez, MSc in Data Science, Özyeğin University

## Problem

Each post must be assigned to one of the 20 newsgroups (for example `rec.autos`, `sci.space`, `talk.politics.guns`).
Several groups cover closely related topics (`comp.sys.ibm.pc.hardware` and `comp.sys.mac.hardware`, or the religion
and politics groups), so single words often give only part of the picture.

| | |
|---|---|
| Data | 20 Newsgroups, loaded with `sklearn.datasets.fetch_20newsgroups` |
| Size | 11,314 training posts and 7,532 test posts |
| Classes | 20, in roughly equal proportions (chance level about 5%) |
| Word vectors | GloVe 6B, 100 dimensions (`glove.6B.100d.txt`, 400,000 words) |

## Method

1. **Text to sequences.** A Keras `Tokenizer` keeps the 20,000 most frequent words. Each post becomes a sequence of
   token IDs, padded at the start or cut to its last 30 (or 50) tokens.
2. **Embedding layer.** Each token ID is mapped to its 100-dimensional GloVe vector. The embedding layer is frozen,
   except in the experiment that learns embeddings from scratch.
3. **Recurrent layer.** LSTM or SimpleRNN with dropout and recurrent dropout of 0.25.
4. **Output.** Dense layer with 20 softmax units, trained with categorical cross-entropy, Adam (learning rate
   0.001), batch size 32, 40 epochs.

Part 1 reports accuracy on the test set. From Part 2.2 on, all models are compared on the same stratified
validation split (9,051 training and 2,263 validation posts, 80/20, seed 42), so the comparisons use identical posts.

## Results

### Part 1 and 2.1: LSTM against SimpleRNN (test set, 30 tokens, 30 hidden units)

| Model | Test accuracy |
|---|---:|
| LSTM, frozen GloVe | **48.23%** |
| SimpleRNN, frozen GloVe | 23.59% |

With identical inputs and settings, the SimpleRNN scored 24.64 percentage points lower and reached only 24% training
accuracy, so it struggled to fit the posts at all.

### Part 2.2 and 2.3: embeddings, input length and hidden size (validation set)

| Model | Tokens | Hidden units | Embeddings | Validation accuracy |
|---|---:|---:|---|---:|
| SimpleRNN | 30 | 30 | Frozen GloVe | 26.60% |
| LSTM | 30 | 30 | Frozen GloVe | 50.73% |
| LSTM | 30 | 30 | Learned from scratch | 59.26% |
| LSTM | 50 | 30 | Frozen GloVe | 60.63% |
| LSTM | 50 | 80 | Frozen GloVe | **66.90%** |

- **Learned embeddings** scored 8.53 points higher than frozen GloVe, but reached 98% training accuracy and their
  validation loss was lowest at epoch 5 and then rose. Learning about 2 million embedding weights from 9,000 posts led
  to memorisation, so the later experiments keep GloVe frozen.
- **Reading more of each post** (30 to 50 tokens) added about 10 points, and **a larger hidden state** (30 to 80
  units) added about 6 more. The 50-token, 80-unit LSTM is the best Part 2 model.

### Part 3: bidirectional LSTM with attention (validation set)

A bidirectional LSTM (80 units per direction, `return_sequences=True`) produces a 160-value vector at each of the 50
positions. An attention layer scores each position, applies a softmax over the real tokens only (padding is masked),
and combines the positions into one context vector for the final softmax layer.

| Model | Validation accuracy |
|---|---:|
| Best Part 2 LSTM (50 tokens, 80 units) | 66.90% |
| Bidirectional LSTM + attention | **67.57%** |

The gain of 0.66 points comes from single training runs, so the two models are treated as performing similarly.
Validation loss was lowest around epoch 22 and then rose slightly, a sign of mild overfitting in the second half of
training.

**What attention looks at.** For a `comp.windows.x` post about an application that hangs after clicking a menu item,
the three highest attention weights went to the three occurrences of *menu*, and *click* appeared twice in the top
ten: the words that describe what the user was doing when the program stopped.

## Running the notebook

1. Install the packages (the notebook was run with Python 3.11):
   ```
   pip install tensorflow scikit-learn numpy matplotlib
   ```
2. Download the GloVe vectors from
   [Kaggle: glove6b100dtxt](https://www.kaggle.com/datasets/danielwillgeorge/glove6b100dtxt), unzip them and place
   `glove.6B.100d.txt` in the same folder as the notebook (it is not included because of its size).
3. Open `Using LSTMs to Classify the 20 Newsgroups Data Set.ipynb` and run all cells. The 20 Newsgroups data is
   downloaded automatically by scikit-learn on the first run.

Training runs on CPU in a few minutes per model; the bidirectional LSTM is the slowest (about 10 seconds per epoch).
Results can differ slightly between runs because of random initialisation.

## Repository contents

| File | Description |
|---|---|
| `Using LSTMs to Classify the 20 Newsgroups Data Set.ipynb` | Full notebook with code, outputs, plots and discussion |
| `LICENSE` | MIT License |

## References

- J. Pennington, R. Socher and C. D. Manning, "GloVe: Global Vectors for Word Representation," EMNLP, 2014.
- S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, 9(8), 1997.
- D. Bahdanau, K. Cho and Y. Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate," ICLR, 2015.
- The 20 Newsgroups data set, via [scikit-learn](https://scikit-learn.org/stable/datasets/real_world.html#newsgroups-dataset).

## License

MIT License. See [LICENSE](LICENSE).
