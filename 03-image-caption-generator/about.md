# Image caption generator — report

*English translation of the original 2021 Russian report ([about-ru.pdf](about-ru.pdf)); pipeline notebooks: 14-prepare-data, 21-build-models, 22-evaluate-models, 24-check-models, 31-use-models.*

## 1 Problem statement

Describing an image with a computer is an artificial-intelligence task that combines computer vision and natural language processing.

The task is considerably harder than, say, image classification or object detection: a description must cover not only the objects present in the image but also express how those objects relate to one another, their attributes, and possibly their actions.

This work presents a model that takes an image *I* as input and is trained to maximize the probability *p(S|I)* of obtaining the target word sequence *S = {S1, S2, ...}*, where every word *St* comes from a vocabulary that adequately describes the image.

It is natural [1] to use a CNN as the image encoder, pre-trained on image classification, and to feed its last hidden layer into a decoder RNN that generates the sentences [1]. This work combines deep convolutional networks for image classification [2] with recurrent networks for sequence modeling [3] to build a single network that generates image descriptions [1].

When training such a network, the probability of the correct description of a given image is maximized using the following formula [1]:

`S* = argmax_θ Σ_(I,S) log p(S | I; θ)`

where θ are the model parameters, *I* is the image, and *S* is a sentence of unrestricted length.

Applying the chain rule to model the joint probability of `S0, ..., SN` (N being the length of a particular example):

`log p(S | I) = Σ_{t=0..N} log p(St | I, S0, ..., S(t−1))`

`(S, I)` is a training pair; during training, the sum of log-probabilities over the whole training set is optimized with stochastic gradient descent.

The probability `p(St | I, S0, ..., S(t−1))` is modeled by the RNN, which compresses the variable number of words seen so far at step *t* into a hidden state (memory) `ht` of fixed length. The memory is updated by a nonlinear function *f* after a new input `xt` is seen: `h(t+1) = f(ht, xt)`.

Building the RNN requires choosing the nonlinear function *f* and deciding how images and sentences enter as inputs `xt`: *f* is the long short-term memory (LSTM) unit [3], and images are represented by the CNN.

The LSTM was chosen for *f* because of its ability to cope with vanishing and exploding gradients [3] — a common problem when designing and training RNNs [1].

The goal of this course project is to develop an artificial neural network that generates Russian-language captions for images.

## 2 Long short-term memory

Every RNN has the form of a chain of repeating neural-network cells (modules). In a vanilla RNN each cell is simple — for example, a single layer with a hyperbolic tangent activation function.

The LSTM structure is also chain-like, but its cells look different: instead of one neural-network layer each cell contains four, and these layers interact in a special way. Figure 1 shows the LSTM scheme.

*(figure: see about-ru.pdf, fig. 1)* — Figure 1 — LSTM scheme [4]

In the scheme, every line carries a vector from the output of one node to the input of another. Pink circles denote element-wise addition or multiplication; yellow rectangles denote learned neural-network layers. Merging lines mean concatenation, and branching arrows mean the data is copied and the copies are sent to different components of the network.

The key LSTM component is the cell state — the horizontal line running along the top of the scheme. The cell state runs through the entire chain.

The LSTM can modify the cell-state information; it does so with gates. A gate consists of a sigmoid neural-network layer and a point-wise multiplication operation. The sigmoid layer returns numbers from zero to one, which specify what share of each block of information should be let through.

**Step one** — decide what information may be thrown out of the cell state. This decision is made by the sigmoid forget-gate layer. Based on `h(t−1)` and `xt`, the layer returns a number between 0 and 1 for each number in the cell state `C(t−1)` (1 means keep entirely, 0 means forget completely):

`ft = σ(Wf · [h(t−1), xt] + bf)`

**Step two** — decide what new information will be stored in the cell state. This step has two parts: the sigmoid input-gate layer determines which values should be updated, and the tanh layer builds a vector of new candidate values `C~t` that could be added to the cell state:

`it = σ(Wi · [h(t−1), xt] + bi)`, `C~t = tanh(Wc · [h(t−1), xt] + bc)`

After these two steps the cell state `C(t−1)` is replaced with the new state `Ct`. The network forgets old information by multiplying the previous state `C(t−1)` by `ft`, then remembers new information by adding the product `it · C~t` to the modified state:

`Ct = ft · C(t−1) + it · C~t`

The output is based on the cell state, with some gates applied to it. First a sigmoid layer runs that decides which parts of the cell state will be output; then the cell-state values pass through a tanh layer (to produce values from −1 to 1) and are multiplied by the sigmoid output, so only the required information is emitted:

`ot = σ(Wo · [h(t−1), xt] + bo)`, `ht = ot · tanh(Ct)`

## 3 Training method

The LSTM model is trained to predict every word of a sentence after it has seen the image and all preceding words: `p(St | I, S0, ..., S(t−1))`.

Consider the unrolled LSTM — every recurrent connection becomes a feed-forward connection: there is an LSTM copy for each word of the sentence and the image, all copies share the same parameters, and the output `h(t−1)` at time step t−1 is fed into the network at step t [1]. Figure 2 shows this representation.

*(figure: see about-ru.pdf, fig. 2)* — Figure 2 — LSTM scheme (recursion removed)

Let *I* be the input image and `S = (S0, ..., SN)` the sentence describing it; the input/output sequence is:

`x0 = CNN(I)`; `xt = We(S(t−1))`, `t ∈ {0, ..., N−1}`; `p(t+1) = LSTM(xt)`, `t ∈ {0, ..., N−1}`

Every word is represented as a one-dimensional vector `St` whose dimension equals the vocabulary size. The words `S0` and `SN` are markers denoting the beginning and the end. By emitting the final word `SN`, the LSTM signals that a complete sentence has been produced.

Both the image and the words are mapped into the same space: the image via the CNN, the words via a word embedding layer `We`. The image *I* is fed in only once, at t = −1, to inform the LSTM of the image contents.

The training loss is the sum of the negative log-probability (cross-entropy) of the correct word at each step:

`L(I, S) = − Σ_{t=1..N} log p_t(St)`

The loss is minimized without regard to all LSTM parameters, the top image embedding layer of the CNN, and the word embeddings `We`.

## 4 BLEU evaluation method

BLEU (Bilingual Evaluation Understudy) measures the difference between a generated sentence and one or more reference sentences [5].

The BLEU algorithm counts the coinciding n-grams (chains of n words) between the generated text and the reference sentence. Matches are position-independent; intelligibility and grammar are not taken into account.

A perfect match gives a score of 1.0 and a perfect mismatch a score of 0.0. The ideal result is unlikely in practice: a generated sentence would have to match the reference exactly, which is improbable even when a human "generates" the sentence.

Example: take the two Russian sentences "Карл у Клары украл кораллы" and "Карл у мамы украл кораллы" (they differ in one word). Comparing the second with the first by 1-grams (words) with the BLEU method gives a BLEU value of 0.8, because 4 words out of 5 matched.

## 5 Neural network architecture

An artificial neural network (ANN) is a way of wiring neurons into a network so that it solves a particular task — here, generating captions.

The overall architecture was described earlier (Sections 1 and 3): in short, the network has two parts — the CNN (convolutional part) and the LSTM (recurrent part); the CNN output feeds the LSTM input, and the CNN's last layer, the classification layer, is removed.

To generate captions for an image, two networks were built with different convolutional-part architectures: one with VGG16, one with Inception. The architectures of VGG16, Inception, and the recurrent part are now examined layer by layer.

### 5.1 VGG16

VGG16 is a convolutional neural network whose distinguishing feature is convolution layers with a 3 × 3 filter and stride 1 [6]. Table 1 describes the VGG16 architecture.

**Table 1 — VGG16 architecture [6]**

| Layer | Output size | Layer features |
|---|---|---|
| Convolution | 224 × 224 | kernel 3 × 3, stride 1 |
| Convolution | 224 × 224 | |
| Pooling | 112 × 112 | max pooling, kernel 2 × 2, stride 2 |
| Convolution | 112 × 112 | kernel 3 × 3, stride 1 |
| Convolution | 112 × 112 | |
| Pooling | 56 × 56 | max pooling, kernel 2 × 2, stride 2 |
| Convolution | 56 × 56 | kernel 3 × 3, stride 1 |
| Convolution | 56 × 56 | |
| Convolution | 56 × 56 | |
| Pooling | 28 × 28 | max pooling, kernel 2 × 2, stride 2 |
| Convolution | 28 × 28 | kernel 3 × 3, stride 1 |
| Convolution | 28 × 28 | |
| Convolution | 28 × 28 | |
| Pooling | 14 × 14 | max pooling, kernel 2 × 2, stride 2 |
| Convolution | 14 × 14 | kernel 3 × 3, stride 1 |
| Convolution | 14 × 14 | |
| Convolution | 14 × 14 | |
| Pooling | 7 × 7 | max pooling, kernel 2 × 2, stride 2 |
| Output | 4096 | fully connected layer |
| Fully connected | 4096 | |

The convolution layer receives a 224 × 224-pixel RGB image; the image then passes through convolution layers that use 3 × 3 kernels. After all the convolution layers come three fully connected layers: the first two have 4096 channels each, and the third has as many channels as there are classes. A softmax layer comes last. All hidden layers use the ReLU activation function.

### 5.2 Inception

Inception is a convolutional neural network used to help with image analysis and object detection [7]. Its key feature is modules — parallel combinations of convolution layers — that reduce the number of features and therefore the amount of computation. Schemes of three block types are shown in figures 3–5.

*(figure: see about-ru.pdf, fig. 3)* — Figure 3 — Inception block, type 1

*(figure: see about-ru.pdf, fig. 4)* — Figure 4 — Inception block, type 2

*(figure: see about-ru.pdf, fig. 5)* — Figure 5 — Inception block, type 3

The following labels appear in the figures: `n x n` — a convolution layer with an n × n kernel; `Pool` — max pooling; `Base` — the preceding layer; `Filter Concat` — a layer merging the results of the parallel branch combinations. Table 2 describes the Inception architecture.

**Table 2 — Inception architecture [7]**

| Layer | Output size | Layer features |
|---|---|---|
| Convolution | 229 × 229 × 3 | kernel 3 × 3, stride 2 |
| Convolution | 149 × 149 × 32 | kernel 3 × 3, stride 1 |
| Convolution | 147 × 147 × 32 | kernel 3 × 3, stride 1 |
| Pooling | 147 × 147 × 64 | max pooling, kernel 3 × 3, stride 2 |
| Convolution | 73 × 73 × 64 | kernel 3 × 3, stride 1 |
| Convolution | 71 × 71 × 80 | kernel 3 × 3, stride 2 |
| Convolution | 35 × 35 × 192 | kernel 3 × 3, stride 1 |
| 3 × Inception | 35 × 35 × 288 | Inception block, type 1 |
| 5 × Inception | 17 × 17 × 768 | Inception block, type 2 |
| 2 × Inception | 8 × 8 × 1280 | Inception block, type 3 |
| Pooling | 8 × 8 × 2048 | max pooling, kernel 8 × 8 |
| Output | 1 × 1 × 2048 | output vector |

The convolution layer receives a 229 × 229-pixel RGB image. All hidden layers use the ReLU activation function.

### 5.3 Recurrent part

Figure 6 shows the architecture of the recurrent part of the network. Its output is a vector of word probabilities in the sentence, sized to match the vocabulary (21391 words). This part has two inputs: one input (right) receives the image representation produced by the convolutional neural network (4096 in the scheme — the representation produced by VGG16); the other input (left) is sized to the maximum number of words in a sentence (22 in the scheme).

Layer labels in the scheme:

- `input` and `output` — input and output dimensions;
- `embedding` — maps word indices in the vocabulary to dense vectors of fixed size (the sentence text is represented as a list of numbers, each number being a word's index in the vocabulary); a sentence has no fixed word count, but the maximum word count is 22;
- `dropout` — dropout applied at the layer input (it "switches off" perceptrons);
- `lstm` — the LSTM layer;
- `add` — a layer that sums the list fed to its input: it takes a list of tensors, all of the same shape, and returns one tensor (of that shape);
- `dense` — a fully connected layer.

*(figure: see about-ru.pdf, fig. 6)* — Figure 6 — Recurrent-part scheme

## 6 Training

Training the models used a dataset obtained by transformations of Flickr 8k [8]. Training-method features: gradient-descent optimizer — Adam; gradient-descent loss function — cross-entropy; number of epochs — 20.

Training ended after all 20 epochs were computed. To assess the results, the model weights were saved to a separate file at every epoch.

### 6.1 Dataset

Flickr 8k is a dataset of 8000 photographs, each paired with five different English captions describing the photo. The photos contain no famous people or places and were selected manually to depict a variety of situations [8]. The Flickr 8k dataset is distributed for non-commercial research and/or educational use; it can be obtained by filling in the form at https://forms.illinois.edu/sec/1713398.

Because this work targets Russian captions while the chosen dataset is in English, the dataset captions were machine-translated into Russian with the Yandex Translate API.

To prevent underfitting and overfitting, the translated dataset (hereafter, the dataset) was processed: all letters were lowercased; all punctuation marks were removed from every sentence; and digits 0–9, written as numerals, were replaced with number words.

Images and their captions were removed from the dataset if at least one of their sentences: contained quotes (in the dataset this indicated a proper name); contained a number greater than 9; contained an English word (a proper name); or exceeded 100 characters.

The processed dataset of 59020 sentences was split into three parts: 70% of all sentences for training, 20% for validation, and 10% for evaluation.

### 6.2 Evaluation

Figure 7 plots BLEU against epoch on the validation set. Since the model never "saw" the validation set, it can be treated as a test set. It contains 11805 sentences and 2361 images — five sentences per image.

*(figure: see about-ru.pdf, fig. 7)* — Figure 7 — BLEU measurements plot

The red line shows BLEU for the model whose CNN is VGG16; the blue line — for the model with Inception.

During training the model weights were saved to a separate file at each epoch. For each epoch (each such file) BLEU was computed over the whole corpus: the network generated one caption per image of the set, and that caption was compared against the image's five reference captions. That is, at each epoch the network generated 2361 captions for 2361 images and compared each with its references (11805 comparisons per epoch in total).

Instead of averaging the sentence-level scores — a macro-averaged accuracy — the BLEU measure uses a micro-averaged accuracy: the numerators and denominators of every generated sentence and its references are summed before the division.

Training took 1 hour 28 minutes for the VGG16 model and 1 hour 39 minutes for the Inception model.

## 7 Results

Two models with the highest BLEU values were selected. The best BLEU for the VGG16 model is 0.512229; for the Inception model — 0.50781.

The trained models were then applied in practice. Five images that took no part in training or BLEU evaluation were passed to each network. Figures 8–12 show the images with their captions: the first line is the caption generated by the VGG16 model, the second — by the Inception model.

*(figure: see about-ru.pdf, fig. 8)* — Figure 8 — Captions for image 1

*(figure: see about-ru.pdf, fig. 9)* — Figure 9 — Captions for image 2

*(figure: see about-ru.pdf, fig. 10)* — Figure 10 — Captions for image 3

*(figure: see about-ru.pdf, fig. 11)* — Figure 11 — Captions for image 4

*(figure: see about-ru.pdf, fig. 12)* — Figure 12 — Captions for image 5

## 8 Conclusion

Within this work, neural networks that generate Russian-language captions for images were created.

The created models were evaluated with the BLEU metric, which is used for machine-translation evaluation [5]. The networks were trained for 20 epochs; both reach their highest test-set BLEU at the fourth epoch — the models obtained at those epochs were taken as the best. After the fourth epoch both models show lower BLEU — note the trend of the value decreasing as the number of training epochs grows.

The best BLEU of the VGG16 model is 0.512229 and of the Inception model 0.50781; training times are 1 hour 28 minutes and 1 hour 39 minutes respectively, and the resulting model sizes are 144 MB and 138 MB respectively. The difference between the two models' values — 0.004419 — is less than one percent.

A similar network built by a group of Google researchers has BLEU 0.66 on the Flickr 8k dataset [1].

Clearly, generating captions in Russian is harder than in English: Russian, for instance, inflects words by case, and from a neural network's point of view one case-inflected word is six different words, whereas English has no cases. Training in Russian requires more data and a larger vocabulary than training in English.

Overall, both networks handle their task satisfactorily. The result might be improved by enlarging the dataset and using one annotated by people rather than one obtained by machine-translating Flickr 8k.

The course project's source code is given in Appendix A and is available in a public repository at https://github.com/algorithm-ssau/image-caption-generator/tree/main/lab3-image-caption-generator.

## References

1. Show and Tell: A Neural Image Caption Generator. URL: https://arxiv.org/pdf/1411.4555.pdf (accessed 01.05.2021).
2. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. URL: https://arxiv.org/pdf/1502.03167.pdf (accessed 01.05.2021).
3. Long Short-term Memory. URL: https://www.researchgate.net/publication/13853244_Long_Short-term_Memory (accessed 01.05.2021).
4. Understanding LSTM Networks. URL: http://colah.github.io/posts/2015-08-Understanding-LSTMs/ (accessed 01.05.2021).
5. BLEU: a Method for Automatic Evaluation of Machine Translation. URL: https://www.aclweb.org/anthology/P02-1040.pdf (accessed 01.05.2021).
6. Very Deep Convolutional Networks for Large-Scale Image Recognition. URL: https://arxiv.org/pdf/1805.03716.pdf (accessed 01.05.2021).
7. Rethinking the Inception Architecture for Computer Vision. URL: https://arxiv.org/pdf/1512.00567.pdf (accessed 01.05.2021).
8. Framing Image Description as a Ranking Task: Data, Models and Evaluation Metrics. URL: https://www.jair.org/index.php/jair/article/view/10833/25854 (accessed 01.05.2021).

## Appendix A — Source code

The original report reproduces the project notebooks in full. Below, each file and its role, with the constants exactly as they appear in the code:

- **11-clear-data.ipynb** — loads the Flickr30k metadata CSV (`flickr-30k-images-metadata.csv`, pipe-delimited); fixes punctuation (capitalize the first letter, strip leading/trailing spaces, drop periods, ellipses, `?`/`!`, and spaces before commas/apostrophes; replace `:` and `;` with commas; normalize the apostrophe); replaces standalone digits 0–9, including sentence-initial ones, with number words; deletes images whose captions contain quotes, digits, or colons; saves the prepared CSV.
- **12-translate-data.ipynb** — translates captions to Russian via the Yandex Cloud Translate API. Quotas (April 4, 2021): 20 calls of one API method per second; 1 million characters translated per hour. The corpus is processed in ~1M-character row ranges: 0–16460, 16461–33234, 33235–50124, 50125–67337, 67338–80713; the five translated CSVs are concatenated back into one file.
- **13-clear-translated-data.ipynb** — renames columns; checks for digits, quotes, apostrophes, and Latin letters; deletes images whose captions contain English letters (proper names), digits, quotes, or apostrophes; strips periods; saves the result (`temp-russian-flickr-30k-images-metadata.csv`).
- **14-prepare-data.ipynb** — removes captions longer than 100 characters (whole images, together with all their captions); lowercases, strips punctuation, keeps alphabetic tokens only; builds the vocabulary set; splits the CSV into train 70% / validation 20% / test 10%; wraps each caption with the `startseq`/`endseq` tags; converts the validation table into an `{image: [5 captions]}` dict; copies the kept images from `flickr-images-30k` into `flickr-images-12k`. (Note: the main text of the report calls the dataset Flickr 8k, while this code works with the flickr-30k files.)
- **21-build-models.ipynb** — loads pickled features (VGG16: `ru-12k-features.pkl`; Inception: features extracted with ImageNet `InceptionV3`, cut before the last layer, at `target_size=(299, 299)`), fits the Keras `Tokenizer`, creates padded `(image, sequence) → word` training pairs, and builds/trains two architectures: `build_rnn` (single LSTM) and `build_alt_rnn` (with `RepeatVector`, `TimeDistributed`, and a `Bidirectional` LSTM). Both: Dense(256, relu) for the image features (dropout 0.5 on that input branch), Embedding(vocab, 256, mask_zero) + LSTM(256) for the text, add-merge, Dense(256, relu), softmax Dense(vocab); `categorical_crossentropy`, Adam. `batch_size = 16`, `epochs_num = 20`; the model is saved as `model-<i>.h5` after each epoch. VGG16-input models use `input_size = 4096`, Inception-input models — 2048.
- **22-evaluate-models.ipynb** — not reproduced in the report appendix (it appears only in the pipeline list at the top of this translation). Since the 2026-12 Kaggle rerun it also records a per-checkpoint `stop_frac` (share of validation captions that terminate with `endseq`) into `csv/bleu-results.csv`, and its final cell copies the metric champion per backbone — the highest BLEU-1 among checkpoints with `stop_frac ≥ 0.9` — to `final-models/bleu-XXXXXXX-<backbone>.h5` (kept for reference; the released demo weights are re-selected in 31, see below).
- **31-use-models.ipynb** — besides the demo loop it now runs a *demo checkpoint selection* cell: all 40 checkpoints are decoded on the five demo images, and per backbone the checkpoint with five pairwise-distinct captions (fallback: most distinct, then highest BLEU-2) is copied to `demo-models/bleu-XXXXXXX-<backbone>.h5`. These are the weights used by the notebook below and published in the GitHub release; the raw BLEU-1 champions loop on stopwords in demos and are intentionally not shipped as the runnable pair.
- **23-plot-evaluations.ipynb** — since the 2026-12-25 Kaggle rerun the per-epoch BLEU-1 curves are read from the tracked `csv/bleu-results.csv` (one series per family, four lines) instead of the two hardcoded 2021 arrays; it prints each family's maximum. The historical 2021 series (the data behind figure 7) are kept below for reference:

  | Model | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | VGG16 | 0.361409 | 0.406490 | 0.468829 | **0.512229** | 0.501154 | 0.501107 | 0.494001 | 0.489138 | 0.487587 | 0.482318 | 0.477577 | 0.476834 | 0.473901 | 0.472866 | 0.464693 | 0.463840 | 0.472879 | 0.461818 | 0.459094 | 0.464013 |
  | Inception | 0.308462 | 0.401386 | 0.465643 | **0.507810** | 0.501669 | 0.491208 | 0.475721 | 0.478230 | 0.484276 | 0.485589 | 0.486937 | 0.484933 | 0.483060 | 0.476378 | 0.462925 | 0.478496 | 0.478996 | 0.465538 | 0.471662 | 0.475187 |

- **24-check-models.ipynb** — greedy `generate_caption` loop (`startseq` … `endseq`, `max_words = 22`); a VGG16 extractor at target size 224 and an Inception extractor at 299, both cut before the last layer; loads the four model families `vgg16`, `vgg16-2`, `inception`, `inception-2` (`model-0.h5` … `model-19.h5`) and prints per-epoch captions for the demo images `00.jpg`–`04.jpg`. The 2026-12 rerun fixes two code bugs: the VGG16 extractor previously ran with random initialization (missing `weights="imagenet"`) and the `inception-2` checkpoint list referenced `inception` for epochs 13–19, duplicating those lines.
- **31-use-models.ipynb** — standalone demo: loads `ru-12k-tokenizer-train.pkl` and the two `bleu-*` best checkpoints discovered by name pattern, generates a caption from a local file or a URL (via `curl`), and prints both models' captions under the image.

## Note on the 2026 clean-room rerun

The caption chain was rerun twice in 2026-12: first locally on Apple Silicon GPU (Metal,
24.12; best BLEU-1 0.5689 — `vgg16-2/model-14`), then **end-to-end on free Kaggle GPUs**
(25.12, T4×2) after the demo notebooks turned out to carry the two 24-code bugs above and
the "best by BLEU-1" inception pick kept landing on a second-epoch checkpoint. The Kaggle
run is the embedded one: notebooks **21 → 22 → 23 → 24 → 31**, preceded by a helper kernel
that rebuilds the 12k image subset and caption pickles (equivalent to notebook 14) — all
inputs are public (`eeshawn/flickr30k` plus this repository); nothing is uploaded, and the
kernels chain through `kernel_sources` (sources, metadata and logs in `kaggle-run1/`).

- **80 models** were produced and evaluated (four families × 20 epochs); every evaluation now also logs `stop_frac`.
- Best rerun caption BLEU-1 (grid-wide, `final-models`): **0.5601** (`vgg16-2/model-6`, stop_frac 0.999); best Inception-family metric result: **0.4790** (`inception-2/model-9`, stop_frac 1.000). Full per-epoch grids: `csv/bleu-results.csv`; figure: `images/izmereniya-bleu.png`.
- Released demo pair (`demo-models`, chosen by the distinctness rule in 31): **vgg16/model-6** (BLEU-1 0.4641, BLEU-2 0.1468, five pairwise-distinct captions) and **inception/model-14** (BLEU-1 0.3634, BLEU-2 0.1422, five distinct captions, avg 11 words).
- Caption examples from the rerun are shown with their images in the reproduction guide ([../reproduction-ru.md](../reproduction-ru.md) / [../reproduction.md](../reproduction.md)).
- **Limitations of the demo captions.** The decoders are trained with teacher forcing and
  generate greedily, word by word, with the image entering only as a single 4096/2048-d
  vector added to the text state; the image signal is weak relative to language priors, so
  high-frequency Russian tokens (`женщина`, `в`, `на`) repeat, especially in early epochs.
  Corpus BLEU-1 is inflated by exactly those frequent unigrams — which is why the inception
  BLEU-1 peak sits at an early epoch and why best-model selection now additionally requires
  captions to terminate (`stop_frac`). This behavior matches the 2021 original; a fix would
  mean changing the architecture (attention, beam search, scheduled sampling), which is
  outside the scope of a faithful rerun.
- **Caption stability.** Captions are not bit-reproducible across runs: the logit margins of
  these undertrained decoders are small, so floating-point nondeterminism across GPU sessions
  can flip an argmax early in a greedy rollout and cascade (the same checkpoint produced
  `женщина в женщины на поле` in 24 and `женщина в в в` in 31 for the same image). The embedded
  outputs are exactly what their kernels produced.
- **Feature-extractor stack sensitivity.** With the byte-identical VGG16 ImageNet checkpoint,
  `fc2` activations measured ≈20× smaller (and only cos ≈0.6 aligned) in the Kaggle stack than
  in the pinned `requirements-gpu-lock` environment (`tensorflow==2.15.1`), while the December
  local rerun matched the Kaggle numbers exactly (pre-lock interpreter); Inception `avg`-pool features
  match bit-for-bit across both. Consequence: the release caption weights must be used with the
  extractor stack that trained them (the Kaggle run), while a full local rerun of 21→31 under
  the lock file is self-consistent but defines its own feature space. Do not mix weights and
  features across stacks.
