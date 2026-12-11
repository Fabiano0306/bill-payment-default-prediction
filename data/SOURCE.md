# Dataset source

**Default of Credit Card Clients** — UCI Machine Learning Repository, dataset 350.

- Page: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- Direct download: https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip
- Original authors: I-Cheng Yeh and Che-hui Lien (2009), "The comparisons of data
  mining techniques for the predictive accuracy of probability of default of
  credit card clients", *Expert Systems with Applications* 36(2), 2473–2480.
- License: CC BY 4.0 (as listed by the UCI Machine Learning Repository).

The data describe 30,000 credit card clients in Taiwan, with repayment status,
bill amounts and payment amounts from April to September 2005, and whether each
client defaulted in October 2005 (`default payment next month`, 22.1% positive).

The raw file is **not redistributed in this repository**. Running
`python src/train.py` (or the notebook) downloads it into this folder
automatically; the downloaded files are covered by `.gitignore`.
