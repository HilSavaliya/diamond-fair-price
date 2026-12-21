# Diamond fair price check

Give it a diamond's carat, cut, color and clarity, plus the price you were quoted.
It tells you what similar stones usually cost and whether the quote looks high, low or normal.

I'm from Surat, where most of the world's diamonds get cut and polished, so I wanted to see
how far a simple model could get at judging a price from the four grades on a certificate.

## Results

Trained on 53,917 diamonds, tested on 10,784 stones the model never saw:

| Model | Average error | Median error |
|---|---|---|
| Straight line on log(carat) + grades | $455 | 9.3% |
| Gradient boosting (what the app uses) | **$260** | **4.6%** |

The "usual range" comes from two extra models trained on the 10th and 90th percentile.
On their own they were overconfident: the range caught the real price only 75.2% of the time
when it should be 80%. So I hold back a quarter of the training data, measure how far the
two models miss on it, and widen the range by that amount (conformalized quantile regression).
After that the range catches **79.8%** of test prices and is about 20% wide for a typical stone.
I also checked it by stone size, since big stones are rare in the data: it stays between 78.9%
and 81.1% in every size group from under 0.5 carat to over 2 carats.

## What I learned

- **Size is almost everything.** Carat and the stone's measurements explain most of the price.
  After that it's clarity, then color.
- **Cut barely moves the price once size is known.** Shuffling the cut column hardly changes
  the model's error. I expected the opposite, since cut is the one grade Surat's workshops control.
- **Predicting log(price) matters.** Prices run from $326 to $18,823, and on the raw scale the
  big stones drown out everything else.
- 20 rows list a side length of 0 mm and 3 more list sizes like 58 mm, so they can't be real stones. I dropped all 23.

## Run it

```bash
pip install -r requirements.txt
python -m src.train      # downloads the data, trains in about 10 seconds, prints the numbers above
python app.py            # opens the demo in your browser
python -m pytest         # 4 tests
```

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
