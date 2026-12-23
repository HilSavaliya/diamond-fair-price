# Diamond Fair Price | Price Estimation

> **Portfolio learning project:** developed with AI assistance. Results below describe the documented dataset experiments, not production performance.

Give it a diamond's carat, cut, color and clarity, plus the price you were quoted.
It tells you what similar stones usually cost and whether the quote looks high, low or normal.

Inspired by Surat's diamond industry, this project explores how far a simple model can get at estimating a diamond price from its certificate details.

## Results

Trained on 53,917 diamonds, tested on 10,784 stones the model never saw:

| Model | Average error | Median error |
|---|---|---|
| Straight line on log(carat) + grades | $455 | 9.3% |
| Gradient boosting (what the app uses) | **$260** | **4.6%** |

The "usual range" comes from two extra models trained on the 10th and 90th percentile.
On their own they were overconfident: the range caught the real price only 75.2% of the time
when it should be 80%. The calibration procedure holds back a quarter of the training data, measures how far the
two models miss on it, and widens the range by that amount (conformalized quantile regression).
After that the range catches **79.8%** of test prices and is about 20% wide for a typical stone.
Coverage was also checked by stone size, since big stones are rare in the data: it stays between 78.9%
and 81.1% in every size group from under 0.5 carat to over 2 carats.

## Experimental findings

- **Size is almost everything.** Carat and the stone's measurements explain most of the price.
  After that it's clarity, then color.
- **Cut barely moves the price once size is known.** Shuffling the cut column hardly changes
  the model's error. This is worth examining in the context of the dataset and its measured features.
- **Predicting log(price) matters.** Prices run from $326 to $18,823, and on the raw scale the
  big stones drown out everything else.
- 20 rows list a side length of 0 mm and 3 more list sizes like 58 mm, so they can't be real stones. All 23 are removed during cleaning.

## Run it

```bash
pip install -r requirements.txt
python -m src.train      # downloads the data, trains in about 10 seconds, prints the numbers above
python app.py            # opens the demo in your browser
python -m pytest         # 4 tests
```

## Verified local example

The demo handler was run with a freshly trained model for a 1.00 ct stone, Ideal cut,
G color, VS1 clarity and a quote of USD 7,000. Actual output:

```text
Estimated fair price: $6,847
Usual range: $6,440–$7,551
Quoted price: $7,000 (+2%), inside the usual range
```

The fresh training run measured $259.9 mean absolute error, 4.54% median percentage
error, and 79.6% calibrated range coverage on 10,784 held-out stones from the 53,917
cleaned rows. The historical README results above are retained for comparison; dependency
versions can cause small differences. The example is illustrative, not a professional appraisal.

## How it's built

- `src/features.py`: cleans the data and turns the grades into ranks (Fair < Good < ... < Ideal)
- `src/train.py`: trains the baseline, the main model and the two range models, then calibrates the range
- `src/predict.py`: one stone in, a price range and a verdict out
- `app.py`: the Gradio demo

## Limitations

- The prices are US retail listings from the classic `diamonds` dataset, not Surat trade prices,
  so use it as a sanity check, not an appraisal.
- It only knows the four Cs plus measurements. Fluorescence, shape,
  certificate lab and polish aren't in the data.
- An 80% range still means 1 stone in 5 is priced outside it. It tells you a quote is
  unusual, not that it's wrong.

Data: the `diamonds` dataset from ggplot2, via [seaborn-data](https://github.com/mwaskom/seaborn-data).
