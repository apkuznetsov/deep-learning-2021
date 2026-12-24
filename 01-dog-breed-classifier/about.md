# Dog Breed Classifier

*English translation of the original 2021 Russian report ([about-ru.pdf](about-ru.pdf)); project code: [01-creating-model.ipynb](01-creating-model.ipynb), [02-using-model.ipynb](02-using-model.ipynb).*

## 1. Problem statement

The goal of this lab is to implement a neural network for image classification — assigning an image to one of several
categories based on its content. We use the following model of a classification task [1]. Let Ω be the set of objects
to be recognized (the space of patterns) and let ω ∈ Ω be such an object (a pattern). The indicator function g(ω): Ω →
M, where M = {1, 2, …, m}, splits the pattern space Ω into m disjoint classes Ω₁, Ω₂, …, Ωₘ, and is unknown to the
observer. Let X be the space of observations available to the observer (the feature space), and let x(ω): Ω → X map
each object ω to a point x(ω) in that space; the vector x(ω) is the image of the object as the observer perceives it.
The feature space contains disjoint point sets Kᵢ ⊂ X, i = 1, 2, …, m, each corresponding to the images of a single
class. The decision rule ĝ(ω): X → M estimates g(ω) from x(ω), that is, ĝ(x) = ĝ(x(ω)). Let xⱼ = x(ωⱼ), j = 1, 2, …, N,
be the information about g(ω) and x(ω) available to the observer, the functions themselves remaining unknown; then the
pairs (gⱼ, xⱼ), j = 1, 2, …, N, form the set of examples.

The task is to build a decision rule ĝ(ω) that recognizes objects with the fewest possible errors. Usually the feature
space is taken to be Euclidean, i.e. X = ℝˡ. The quality of a decision rule is measured by the frequency of correct
decisions and is normally estimated by equipping Ω with a probability measure, which gives min P{ĝ(x(ω)) ≠ g(ω)}.

## 2. Network architecture

An artificial neural network (a neural network, a net) is a way of wiring neurons together so that the network solves
a specific task, such as classification. Neurons are grouped into layers: an input layer receives the signal, an
output layer yields the result, and hidden layers sit in between. A network with more than one hidden layer is
considered deep [1]; with a single hidden layer it is shallow. Two networks, with the DenseNet121 and VGG16
architectures, were built to classify dog images by breed; both architectures are described below.

### 2.1 DenseNet121

DenseNet is a convolutional neural network in which every layer is connected to all the layers lying deeper in the
network [2]: the first layer connects to the second, third, fourth, and so on, and the second layer to the third,
fourth, fifth, and so on. These connections maximize the flow of information between the layers. Table 1 describes the
architecture.

**Table 1 — DenseNet121 architecture [2]**

| Layer | Output size | Layer specifics |
|---|---|---|
| Convolution | 112 × 112 | Kernel size 7 × 7, stride 2 |
| Pooling | 56 × 56 | Max pooling with a 3 × 3 kernel, stride 2 |
| Dense block #1 | 56 × 56 | Two convolutions with 1 × 1 and 3 × 3 kernels, repeated 6 times |
| Transition layer #1 | 56 × 56 → 28 × 28 | Halves the number of channels: convolution with a 1 × 1 kernel, then average pooling with a 2 × 2 kernel, stride 2 |
| Dense block #2 | 28 × 28 | Convolutions with 1 × 1 and 3 × 3 kernels, repeated 12 times |
| Transition layer #1 | 28 × 28 → 14 × 14 | Convolution with a 1 × 1 kernel, then average pooling with a 2 × 2 kernel, stride 2 |
| Dense block #3 | 14 × 14 | Convolutions with 1 × 1 and 3 × 3 kernels, repeated 24 times |
| Transition layer #3 | 14 × 14 → 7 × 7 | Convolution with a 1 × 1 kernel, then average pooling with a 2 × 2 kernel, stride 2 |
| Dense block #4 | 7 × 7 | Convolutions with 1 × 1 and 3 × 3 kernels, repeated 16 times |
| Classification layer | 1 × 1 | Global average pooling with a 7 × 7 kernel, stride 2; softmax over the number of classes |

DenseNet starts with a convolution layer and a pooling layer, followed by a dense block, a transition layer, a second
dense block, a second transition layer, a third dense block, a third transition layer, a fourth dense block, and
finally the classification layer.

### 2.2 VGG16

VGG16 is a convolutional neural network whose distinguishing feature is convolution layers with a 3 × 3 filter and a
stride of 1 [3].

**Table 2 — VGG16 architecture [3]**

| Layer | Output size | Layer specifics |
|---|---|---|
| Convolution ×2 | 224 × 224 | Kernel size 3 × 3, stride 1 |
| Pooling | 112 × 112 | Max pooling with a 2 × 2 kernel, stride 2 |
| Convolution ×2 | 112 × 112 | Kernel size 3 × 3, stride 1 |
| Pooling | 56 × 56 | Max pooling with a 2 × 2 kernel, stride 2 |
| Convolution ×3 | 56 × 56 | Kernel size 3 × 3, stride 1 |
| Pooling | 28 × 28 | Max pooling with a 2 × 2 kernel, stride 2 |
| Convolution ×3 | 28 × 28 | Kernel size 3 × 3, stride 1 |
| Pooling | 14 × 14 | Max pooling with a 2 × 2 kernel, stride 2 |
| Convolution ×3 | 14 × 14 | Kernel size 3 × 3, stride 1 |
| Pooling | 7 × 7 | Max pooling with a 2 × 2 kernel, stride 2 |
| Classification layer | 4096 | Fully connected layer |
| | 4096 | Fully connected layer |
| | 1 | Softmax over the number of classes |

A 224 × 224-pixel RGB image is fed to the convolution layer and then passes through convolution layers using 3 × 3
kernels. After the convolution layers come three fully connected layers: the first two have 4096 channels each, and in
the third the number of channels equals the number of classes. The last layer is a softmax layer. All hidden layers use
the ReLU activation function.

## 3. Training method

To classify an image, a neural network first has to extract features; in image recognition these are groups of pixels
— lines, dots, and the like — that the network analyzes for a pattern. Feature extraction pulls the relevant features
out of an input image: the network tunes itself and builds its own hierarchy of abstract features (a sequence of
feature maps), filtering out unimportant details and keeping what matters. Filtering takes place in the convolution
layers, and the kernels are not fixed by the researcher in advance — they are learned by the network with the classical
backpropagation method. Annotations or metadata carried by the images can help the network find the relevant features.

Pooling reduces the dimensionality of the feature maps produced. Knowing that a feature is present matters more than
knowing its exact coordinates, so the maximum (or average) of several neighboring neurons of a feature map becomes a
single neuron of a condensed, lower-dimensional map. This speeds up the subsequent computations and makes the network
more invariant to the size of the input image.

The scalar output of each convolution is passed to an activation function, which is some nonlinear function; the
activation layer is usually treated as logically part of the convolution layer. The choice of nonlinearity is up to the
researcher; the hyperbolic tangent, sigmoid, and ReLU are traditionally used.

After several rounds of convolution and pooling, the system moves from a high-resolution grid of pixels to abstract
feature maps: as a rule, each next layer has more channels of smaller spatial size, and what remains is a large set of
channels holding little data, interpreted as the most abstract concepts extracted from the original image. These are
combined and passed to an ordinary fully connected neural network, which may itself have several layers; such layers no
longer keep the spatial structure of the pixels and have comparatively small dimensionality relative to the number of
pixels in the original image. The resulting vector is passed to the activation function, and its values describe the
probabilities that the image belongs to each class — the length of the vector equals the number of classes.

A convolutional neural network was built for this task and trained on 20580 dog images; each image corresponded to one
breed, 120 breeds in all. The network was trained to predict the breed of a dog from its image.

Training used the Stanford Dogs Dataset [2]: color images in JPEG format, plus an XML file describing each image. For
this task, what matters in the description files are the labels giving the coordinates of the dog in the image (xmin,
xmax, ymin, ymax), the image name (filename), and the breed name (name).

The training method has the following specifics:

- network architecture — DenseNet121;
- activation function — ReLU;
- gradient descent optimizer — Adam;
- gradient descent loss function — categorical cross-entropy;
- metric — accuracy;
- number of epochs — 20.

The learning rate is reduced by a factor of 5 during gradient descent if the loss has not decreased over the next
epoch; no reduction is made until the loss has fallen by at least 0.0001, and the rate is never reduced below 1e-7.
Training may also end before the 20 epochs if the categorical cross-entropy has not changed over 5 epochs.

## 4. Computational experiments

The experiments consisted of training two networks with different architectures — DenseNet121 and VGG16 — on the same
data, the processed dog images, and validating them on other data. The goal was a network that predicts the breed of a
dog from its image across 120 classes (120 breeds). The training method is described in section 3.

**Table 3 — Training history of DenseNet121 on the Stanford Dogs Dataset**

| Epoch | Train loss | Train accuracy | Val loss | Val accuracy | Learning rate |
|---|---|---|---|---|---|
| 1 | 3.26 | 0.26 | 0.73 | 0.77 | 1e-3 |
| 2 | 1.16 | 0.65 | 0.59 | 0.80 | |
| 3 | 0.94 | 0.71 | 0.53 | 0.83 | |
| 4 | 0.85 | 0.74 | 0.53 | 0.82 | |
| 5 | 0.66 | 0.79 | 0.45 | 0.85 | 2e-4 |
| 6 | 0.60 | 0.81 | 0.44 | 0.86 | |
| 7 | 0.52 | 0.83 | 0.44 | 0.86 | |
| 8 | 0.52 | 0.83 | 0.43 | 0.86 | 4e-5 |
| 9 | 0.50 | 0.84 | 0.43 | 0.86 | |
| 10 | 0.46 | 0.85 | 0.42 | 0.86 | 8e-6 |
| 11 | 0.49 | 0.84 | 0.42 | 0.86 | |
| 12 | 0.47 | 0.85 | 0.42 | 0.86 | |
| 13 | 0.47 | 0.85 | 0.42 | 0.86 | |
| 14 | 0.48 | 0.85 | 0.42 | 0.86 | 1.6e-6 |
| 15 | 0.46 | 0.85 | 0.42 | 0.86 | |
| 16 | 0.47 | 0.85 | 0.42 | 0.86 | 3.2e-7 |
| 17 | 0.47 | 0.84 | 0.42 | 0.86 | |

Total training time: 47 minutes 48 seconds. Maximum accuracy on the validation set: 0.86.
*(figure: see about-ru.pdf, fig. 1)* — accuracy versus epoch for DenseNet121 on the training and validation sets. As
the plots show, the accuracy stops increasing from the ninth epoch. *(figure: see about-ru.pdf, fig. 2)* — loss versus
epoch for DenseNet121 on the training and validation sets. The network cannot reduce the loss from the ninth epoch
onward.

**Table 4 — Training history of VGG16 on the Stanford Dogs Dataset**

| Epoch | Train loss | Train accuracy | Val loss | Val accuracy | Learning rate |
|---|---|---|---|---|---|
| 1 | 4.56 | 0.30 | 1.49 | 0.59 | 1e-3 |
| 2 | 2.17 | 0.48 | 1.29 | 0.64 | |
| 3 | 2.00 | 0.51 | 1.30 | 0.67 | |
| 4 | 1.47 | 0.61 | 0.89 | 0.76 | 2e-4 |
| 5 | 1.11 | 0.68 | 0.86 | 0.77 | |
| 6 | 0.98 | 0.71 | 0.81 | 0.78 | |
| 7 | 0.92 | 0.72 | 0.80 | 0.77 | |
| 8 | 0.85 | 0.74 | 0.77 | 0.78 | |
| 9 | 0.79 | 0.76 | 0.75 | 0.79 | |
| 10 | 0.74 | 0.77 | 0.74 | 0.78 | |
| 11 | 0.70 | 0.79 | 0.74 | 0.78 | |
| 12 | 0.61 | 0.80 | 0.71 | 0.79 | 4e-5 |
| 13 | 0.57 | 0.82 | 0.70 | 0.79 | |
| 14 | 0.55 | 0.82 | 0.70 | 0.80 | |
| 15 | 0.52 | 0.83 | 0.69 | 0.80 | 4e-5 |
| 16 | 0.49 | 0.85 | 0.68 | 0.80 | |
| 17 | 0.50 | 0.84 | 0.68 | 0.80 | |
| 18 | 0.47 | 0.84 | 0.68 | 0.80 | 8e-6 |
| 19 | 0.46 | 0.85 | 0.67 | 0.80 | |
| 20 | 0.46 | 0.85 | 0.67 | 0.80 | |

Total training time: 58 minutes 51 seconds. Maximum accuracy on the validation set: 0.80.
*(figure: see about-ru.pdf, fig. 3)* — accuracy versus epoch for VGG16 on the training and validation sets.
*(figure: see about-ru.pdf, fig. 4)* — loss versus epoch for VGG16 on the training and validation sets. Reading the two
plots together, we reach the following conclusion: the accuracy on the validation set stops increasing and, from the
fourth epoch, the model begins to overfit the training data.

## 5. Results

To put the trained networks to use, each was given four dog images of the following breeds: Pomeranian, Doberman, Pug,
and Chow. These images took part in neither training nor validation. *(figure: see about-ru.pdf, fig. 5)* — breed
predictions of the DenseNet121 network. *(figure: see about-ru.pdf, fig. 6)* — breed predictions of the VGG16 network.

Both trained networks predict the breed of a dog from its image correctly. In practice it is better to use the
DenseNet121 model: at 48 MB the trained model is five times smaller than the 285 MB VGG16 model. The source code of the
lab is given in Appendix A and is available in a public repository —
https://github.com/algorithm-ssau/generating-image-captions/tree/main/lab1-dog-breed-classifier.

## 6. Conclusion

In this lab, two neural networks with different architectures were implemented in the Keras framework to classify dog
images. The training method, the training parameters, and the network parameters were also studied.

## References

1. Schmidhuber, J. Deep Learning in Neural Networks: An Overview // Neural Networks. 61: 85–117. — 2015. — doi:10.1016/j.neunet.2014.09.003. — arXiv:1404.7828. — PMID 25462637.
2. Densely Connected Convolutional Networks [Electronic resource]. URL: https://arxiv.org/abs/1608.06993 (accessed 30.03.2021).
3. Very Deep Convolutional Networks for Large-Scale Image Recognition [Electronic resource]. URL: https://arxiv.org/abs/1409.1556 (accessed 30.03.2021).

## Appendix A. Source code

The original report prints the file `lab1.ipynb` in full; here the same code lives in
[01-creating-model.ipynb](01-creating-model.ipynb) and [02-using-model.ipynb](02-using-model.ipynb). Images are read
from `D:/datasets/stanford-dogs-dataset` (`/images/Images`, `/annotations/Annotation`), cropped by the bounding box
from the XML annotation, converted to RGB, resized to 224 × 224 and saved under `/cropped`; `train_test_split(paths,
targets, test_size=0.15, random_state=42)` forms the split, and a custom `ImageGenerator(Sequence)` yields batches of
32. To make a prediction, the demo downloads an image with `curl`, resizes it to 224 × 224, and prints the five most
probable breeds with their probabilities. The model heads and the callbacks:

```python
densenet_model = DenseNet121(input_tensor=img_input, weights="imagenet", include_top=False)
x = densenet_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation="relu")(x); x = Dropout(0.5)(x)
x = Dense(512, activation="relu")(x);  x = Dropout(0.5)(x)
classes_output = Dense(num_classes, activation="softmax")(x)
model = Model(img_input, classes_output)
for layer in model.layers[:-6]: layer.trainable = False
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["acc"])
checkpoint = ModelCheckpoint("dog-breed-classifier-densenet121.h5", monitor="val_acc",
                             verbose=1, save_best_only=True, mode="max")
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=1, verbose=1,
                              mode="min", min_delta=0.0001, cooldown=2, min_lr=1e-7)
early_stop = EarlyStopping(monitor="val_loss", mode="min", patience=5)
vgg16_model = VGG16(input_tensor=img_input, weights='imagenet', include_top=False)
for layer in vgg16_model.layers: layer.trainable = False
model = Sequential()
model.add(vgg16_model); model.add(GlobalAveragePooling2D())
model.add(Dense(4096, activation="relu")); model.add(Dense(4096, activation="relu"))
model.add(Dense(num_classes, activation='softmax'))
```

## Note on the 2026 clean-room rerun

- DenseNet121: validation accuracy 0.8597 — the final model, saved as `dog-breed-classifier.h5`.
- VGG16: validation accuracy 0.7992, stopped early at 9 epochs.
- AlexNet: validation accuracy 0.0952; the author's `patience=5` early stopping ended it. Trained on the Apple Silicon GPU via `tensorflow-metal`; the earlier stages of the rerun ran on CPU, before the GPU-only policy was in place.
