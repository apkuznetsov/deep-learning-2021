# Time-Series Forecasting (Bitcoin, 2018–2021) — report

*English translation of the original 2021 Russian report ([about-ru.pdf](about-ru.pdf)); code: [01-stock-forecasting.ipynb](01-stock-forecasting.ipynb).*

## Dataset

Table 1 — Dataset column descriptions

| Column (feature) | Description |
|---|---|
| `data_day` | Trading day, date in `yyyy-mm-dd` format |
| `open_usd` | Price of one bitcoin at the opening of trading, US dollars |
| `close_usd` | Price of one bitcoin at the close of trading, US dollars |
| `high_usd` | Highest price of one bitcoin during the trading day, US dollars |
| `low_usd` | Lowest price of one bitcoin during the trading day, US dollars |
| `volume` | Trading volume, number of shares |

The dataset was compiled by Ahmed Adam, a user of the Kaggle platform — a system for
running data-science competitions — and is available at
https://www.kaggle.com/ahmedadam415/digital-currency-time-series/.

Figure 1 shows the values of the `open_usd`, `high_usd` and `close_usd` features over time.

*(figure: see about-ru.pdf, fig. 1 — feature value plots, spanning two pages: beginning and end)*

In this work it is necessary to predict the stock price at the close of trading
(`close_usd`) given the current values of the `data_day`, `open_usd`, `high_usd`,
`low_usd` and `volume` features.

## Neural Network Architecture

An artificial neural network (neural network, network, ANN) is a way of wiring neurons
into a network so that it solves a particular task, such as classification.

Neurons are grouped into layers. There is an input layer, which receives the input
signal; an output layer, from which the network's result is read; and hidden layers in
between. If there is more than one hidden layer, the network is considered deep [1];
with a single hidden layer the network is shallow.

To forecast the stock price at the close of trading (hereafter, the stock price),
several single-step and multi-step models were built; their architectures are
considered below. To evaluate the models, the dataset was split into three parts —
training, validation and test — in a 70% / 20% / 10% ratio.

## Single-Step Models

A single-step model predicts the value of one feature one step into the future, based
only on the current values of the features. Figure 3 shows the schematic of a
single-step model.

*(figure: see about-ru.pdf, fig. 3 — single-step model schematic)*

The input layer of the model receives the features (or a single feature); the output
layer produces feature-value predictions (or the value of a single feature) only for
the next time step — one step into the future.

### Baseline

Before building a trainable model, it is good to have a baseline as a reference point
to compare more complex models against.

Create a model that returns the stock price at the current moment in time as its
forecast — in other words, a model that predicts no change. Figure 4 shows the
schematic of the baseline.

*(figure: see about-ru.pdf, fig. 4 — baseline schematic)*

Such a baseline makes sense because the stock price changes slowly from day to day,
but this model will perform poorly when forecasting several days ahead.

Create the baseline and use it to predict the normalized closing stock price over the
next 24 days. Figure 5 shows the baseline's prediction plot.

*(figure: see about-ru.pdf, fig. 5 — baseline prediction plot)*

The blue dots (joined by a blue line) mark the input values of the stock price. The
model receives all the features, but only the stock price is shown on this plot.

The green circles show the target values of the forecast. These points are displayed
during prediction rather than during input, which is why the range of circles is
shifted by one step relative to the input data.

The crosses are the model's predictions for each output time step. If the model
predicted perfectly, the predictions would land exactly on the green circles.

### Linear model

The simplest trainable model that can be applied to the stock-price prediction task is
to insert a linear transformation between the input and the output. In this case the
value at a time step depends only on that step.

The schematic of the linear model is the same as the single-step model schematic
(Figure 3). As with the baseline, the prediction at each time step does not depend on
the other predictions.

Figure 6 shows the prediction plot of the linear model. The linear model predicts
worse than the baseline.

*(figure: see about-ru.pdf, fig. 6 — linear model prediction plot)*

### Multi-step fully connected model

A model with a single time step has no context for the current values of its inputs:
it cannot see how the input functions change over time. To solve this problem, a model
needs access to several time steps when making a forecast.

The baseline and the linear model processed each time step independently. A multi-step
model takes several time steps as input to produce a single output.

Create a multi-step fully connected model and use it to predict the normalized closing
stock price for the next day, feeding it the values of three days as input. Figure 7
shows the prediction plot of the multi-step fully connected model.

*(figure: see about-ru.pdf, fig. 7 — multi-step fully connected model prediction plot)*

### Convolutional neural network

Create a convolutional neural network (CNN). This network consists of two layers:

- a convolutional layer with a filter size of 32 and a kernel size of 3;
- a layer of 32 fully connected neurons.

This model's prediction is more accurate than the linear one: the error is ~0.01.

The difference between this model and the multi-step fully connected model is that the
convolutional model can run on inputs of any length: the convolutional layer is applied
over a sliding window of the input data. The CNN schematic is shown in Figure 8 (the
source text refers to Figure 6 here).

*(figure: see about-ru.pdf, fig. 8 — convolutional neural network schematic)*

Figure 9 shows the CNN's prediction plot. Note the 3 input time steps before the first
prediction: each prediction here is based on the 3 preceding time steps.

*(figure: see about-ru.pdf, fig. 9 — CNN prediction plot)*

### Recurrent neural network

Recurrent neural networks (RNNs) are a class of neural networks that are effective for
modeling sequence data, such as time series or natural language.

An RNN uses a for loop to iterate over the time steps of a sequence while maintaining
an internal state that encodes information about the time steps it has seen.

Model training proceeds over several steps at once. Figure 10 shows the RNN schematic.

*(figure: see about-ru.pdf, fig. 10 — recurrent neural network schematic)*

Figure 11 shows the RNN's prediction plot.

*(figure: see about-ru.pdf, fig. 11 — RNN prediction plot)*

### Comparison

Figure 12 shows a histogram of the mean absolute error (MAE) for each model. The
baseline is labeled `baseline`, the linear model `linear`, the multi-step fully
connected model `multi-step`, the CNN `conv`, and the RNN `lstm`.

The multi-step fully connected model shows the best result.

*(figure: see about-ru.pdf, fig. 12 — MAE histogram for each single-step model)*

## Multi-Step Models

In multi-step forecasting the model must learn to predict a range of future values.
So, unlike a single-step model, which predicts only one future point, a multi-step
model predicts a sequence of future values.

There are two approaches to multi-step prediction:

- one-shot forecasts — the entire time series is predicted at once;
- autoregressive forecasts — the model predicts one step and its output is fed back as
  input.

### Baselines

To create a multi-step baseline it is enough to repeat the last input time step for the
required number of output time steps. The schematic of this model and its prediction
plot are shown in Figures 13 and 14.

*(figure: see about-ru.pdf, fig. 13 — baseline schematic, single step repeated)*
*(figure: see about-ru.pdf, fig. 14 — baseline prediction plot, single step repeated)*

Since the task of the multi-step model is to predict n steps given the last n steps,
there is another way to define the baseline: repeat the previous n steps, assuming the
next ones will be the same. The schematic of this baseline and its prediction plot are
shown in Figures 15 and 16.

*(figure: see about-ru.pdf, fig. 15 — baseline schematic, sequence of steps repeated)*
*(figure: see about-ru.pdf, fig. 16 — baseline prediction plot, sequence of steps repeated)*

### Linear and fully connected models

The linear model and its fully connected modification must predict n time steps from a
single input time step with a linear projection. Figure 17 shows the schematic of a
model that predicts n time steps from one input step.

*(figure: see about-ru.pdf, fig. 17 — schematic of a model predicting n steps from one input step)*

Figures 18 and 19 show the prediction plots of the linear model and of its fully
connected modification (a dense layer of 512 neurons was added). There is practically
no difference between the two predictions.

*(figure: see about-ru.pdf, fig. 18 — linear model prediction plot)*
*(figure: see about-ru.pdf, fig. 19 — fully connected model prediction plot)*

### Convolutional neural network

The convolutional model makes forecasts based on a sequence of values of a given
width, which can lead to better performance than a dense model, since the model can
see how a feature value changes over time. Figure 20 shows the CNN schematic, and
Figure 21 its prediction plot.

*(figure: see about-ru.pdf, fig. 20 — multi-step convolutional neural network schematic)*
*(figure: see about-ru.pdf, fig. 21 — multi-step CNN prediction plot)*

### Recurrent neural network

The recurrent model uses a long input sequence. The model accumulates its internal
state over n time steps before making one forecast for the following n steps.
Figure 22 shows the RNN schematic, and Figure 23 the prediction plot.

*(figure: see about-ru.pdf, fig. 22 — multi-step recurrent neural network schematic)*
*(figure: see about-ru.pdf, fig. 23 — multi-step RNN prediction plot)*

### Autoregressive recurrent neural network

In an autoregressive model the output can be fed back into the model at each step, so
forecasts can take the previous time steps into account.

Build an autoregressive RNN: a long short-term memory (LSTM) layer followed by a fully
connected layer that converts the LSTM output into predictions. Figure 24 shows the
schematic of the autoregressive RNN, and Figure 25 its prediction plot.

*(figure: see about-ru.pdf, fig. 24 — autoregressive recurrent neural network schematic)*
*(figure: see about-ru.pdf, fig. 25 — autoregressive RNN prediction plot)*

### Comparison

Figure 26 shows a histogram of the mean absolute error of the multi-step models
described above (the source text refers to Figure 10 here). The baselines are labeled
`last` and `repeat`, the linear model `linear`, the multi-step fully connected model
`dense`, the CNN `conv`, the RNN `lstm`, and the autoregressive RNN `autoregr`.

*(figure: see about-ru.pdf, fig. 26 — MAE histogram for each multi-step model)*

## Conclusion

For this dataset, every multi-step model predicts worse than any single-step model
(Figures 12 and 26):

- among the single-step models, the largest MAE does not exceed 0.06 and the smallest
  is 0.015;
- among the multi-step models, the largest MAE is 0.175 and the smallest is 0.113.

The single-step fully connected model performs best: its MAE on the test set is 0.0168
— better than the baseline result (0.0281), whose prediction was to repeat the value of
the previous step.

The Python source code of the work is given in Appendix A; the Jupyter notebook is available at https://github.com/algorithm-ssau/image-caption-generator/tree/main/lab2-stock-forecasting.

## References

1. Lysyak A. S., Ryabko B. Ya. Methods of forecasting time series with a large alphabet
   based on the universal measure and decision trees // ZhVT. 2014. No. 2. URL:
   https://cyberleninka.ru/article/n/metody-prognozirovaniya-vremennyh-ryadov-s-bolshim-alfavitom-na-osnove-universalnoy-mery-i-dereviev-prinyatiya-resheniy
   (accessed 20.05.2021).

## Appendix A — Source Code

Appendix A of the original report lists the complete Python source of the notebook:
imports and matplotlib configuration; loading of `daily-bitcoin-stock-2018-2021.csv` with
column renaming; feature plots; the 70/20/10 train/validation/test split; normalization by
the training mean and standard deviation; a `WindowGenerator` class building windowed
`tf.data` datasets (batch size 32); the `Baseline` model; linear, dense, multi-step dense,
Conv1D and LSTM models; the multi-step `MultistepLastBaseline` and `RepeatBaseline`;
multi-step linear, dense, convolutional and LSTM models; the `Feedback` autoregressive
LSTM wrapper; and the MAE comparison bar charts. The executable version of this code lives
in this repository: [01-stock-forecasting.ipynb](01-stock-forecasting.ipynb).

## Note on the 2026 clean-room rerun

- In the December 2026 clean-room rerun (commit *Refactoring + cleanroom reruns (2026-12)*,
  "04-stock (MAE)"), the notebook [01-stock-forecasting.ipynb](01-stock-forecasting.ipynb)
  was executed headless on TensorFlow 2.15 (CPU, before the repository's GPU-only training policy).
- The MAE table in the notebook's stored outputs is from the rerun; the MAE figures quoted in
  the report text above are from the original 2021 run. Rerun test MAE:

  | Model | Test MAE (2026 rerun) |
  |---|---|
  | baseline | 0.0706 |
  | linear | 0.2886 |
  | dense | 0.0693 |
  | multi_step | 0.0781 |
  | conv | 0.1134 |
  | lstm | 0.0896 |

  | Model (all-features outputs) | Test MAE (2026 rerun) |
  |---|---|
  | baseline | 0.1402 |
  | dense | 0.1367 |
  | lstm | 0.1667 |

- Dataset source (per README): Kaggle
  [`ahmedadam415/digital-currency-time-series`](https://www.kaggle.com/ahmedadam415/digital-currency-time-series),
  downloaded manually to `data/daily-bitcoin-stock-2018-2021.csv`.
