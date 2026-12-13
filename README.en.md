# 🧾 Predicting Late Bill Payments

**English** · [Versão em português](README.md)

Can six months of payment behaviour predict who will miss next month's bill — early enough to remind them differently?

I'm **Fabiano Costa**, creator of [LembreiPaguei](https://lembretedecontas.com.br), a bill-reminder app. This project explores the data science behind smarter reminders: instead of notifying everyone the same way, a reminder product could estimate each user's risk of paying late and adapt timing and frequency — gentle for reliable payers, earlier and more persistent for users showing warning signs.

> ⚠️ This project uses a public dataset only (UCI, see below). No LembreiPaguei user data was used.

## 🎯 Business problem

Late bills generate fees, interest and stress. Reminders help, but they have a trade-off:

- **Remind everyone equally** → notification fatigue; people learn to ignore the app.
- **Remind too late** → the bill is already overdue.
- **Predict risk and adapt** → focus attention where it matters.

So the question is: *which behavioural signals predict a missed payment, and how concentrated is the risk?*

## 📊 Dataset

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) — UCI Machine Learning Repository (Yeh & Lien, 2009). 30,000 credit card clients in Taiwan with repayment status, bill amounts and payment amounts from April to September 2005; the target is whether the client defaulted in October 2005 (**22.1%** did). The raw file is not redistributed here — the code downloads it automatically (see [`data/SOURCE.md`](data/SOURCE.md)). Cryptic columns (`PAY_0`, `BILL_AMT1`, ...) are renamed to readable names (`payment_status_sep`, `bill_amount_sep`, ...) and behavioural features are engineered from the six observed months: maximum/mean delay, months delayed, payment ratio (paid ÷ previous bill), credit utilization (bill ÷ limit) and bill trend. Nothing uses October information, so there is no leakage.

## 🔍 Key findings

![Default rate by delay status](images/default_by_delay_status.png)

- **Recent delay is the loudest signal.** Clients 1 month delayed in September default at **33.9%**, and 2 months delayed at **69.1%** — versus **12.8%** for clients in revolving credit.
- **Paying only a fraction of the bill is a warning sign.** The lowest payment-ratio quartile (paying under ~5% of the previous bill) defaults at **29.3%**, versus **14.1%** in the top quartile.
- **High utilization hurts.** When the bill consumes more than ~83% of the credit limit, default reaches **26.5%** (vs 15.8% in the second quartile).
- **Lower limits default more** (31.8% in the lowest limit quartile vs 14.0% in the highest), partly a proxy for financial slack.

![Default rate by bill behaviour](images/default_by_bill_behaviour.png)

## 🤖 Modeling

Stratified 80/20 split (6,000 test clients, 1,327 defaults), one-hot encoding for categorical variables, median imputation, scaling for Logistic Regression, and 5-fold cross-validation on the training set.

| Model | CV ROC-AUC | Test ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| Logistic Regression (balanced) | 0.761 ± 0.005 | 0.746 | 0.497 | **0.596** | 0.440 | **0.506** |
| Random Forest (balanced) | 0.772 ± 0.006 | 0.764 | 0.541 | 0.352 | 0.647 | 0.456 |
| **HistGradientBoosting** | **0.787 ± 0.007** | **0.780** | **0.557** | 0.366 | **0.666** | 0.473 |

![ROC curves](images/roc_curves.png)

HistGradientBoosting ranks risk best. But at the 0.5 threshold, Logistic Regression catches **59.6%** of defaulters — for a reminder product, a false alarm costs one extra notification, while a missed defaulter costs fees and interest, so the operating threshold should favour recall.

![Confusion matrix](images/confusion_matrix.png)

### What drives the prediction?

![Feature importance](images/feature_importance.png)

Behaviour, not demographics: most recent repayment status, maximum delay, utilization, months delayed and payment ratio dominate. Age, sex and education contribute little — good news for fairness.

## 🚦 From probabilities to reminder strategy

![Risk deciles](images/risk_deciles.png)

The model is well calibrated and risk is concentrated: the **top decile defaults at 69.8%** versus **4.5%** in the bottom decile, and the **top 30% riskiest clients hold 63% of all defaults**. That supports tiered reminders:

| Tier | Predicted risk | Reminder strategy |
|---|---|---|
| Low (deciles 1–5) | < ~13% | Single gentle reminder close to the due date |
| Medium (deciles 6–7) | ~17–18% | Reminder a few days earlier + confirmation prompt |
| High (deciles 8–9) | ~29–41% | Earlier, repeated reminders; suggest scheduling/autopay |
| Critical (decile 10) | ~70% | Immediate nudge, offer to split/reschedule, warn about fees |

Other product ideas the findings suggest:

- **Escalate on first delay:** a client who delayed last month should not wait for the next due date to hear from the app.
- **Watch partial payments:** paying a small fraction of the bill predicts trouble — suggest a payment plan before it snowballs.
- **Utilization alerts:** when a bill approaches the user's typical capacity, warn earlier in the month, not on the due date.

## ▶️ How to run

```bash
git clone https://github.com/Fabiano0306/bill-payment-default-prediction.git
cd bill-payment-default-prediction
pip install -r requirements.txt
python src/train.py          # downloads the dataset, trains, prints metrics, saves charts
jupyter notebook notebooks/01_eda_and_modeling.ipynb
```

## 📁 Structure

```
├── notebooks/01_eda_and_modeling.ipynb   # EDA + modeling, fully executed
├── src/train.py                          # Reproducible training pipeline
├── images/                               # Charts used in this README
├── data/SOURCE.md                        # Dataset credit (raw data not redistributed)
└── requirements.txt
```

## ⚖️ Limitations and ethics

This is Taiwan credit-card data from 2005, not Brazilian bills in 2026 — amounts, products and payment culture differ. The model is a proof of concept for the *approach*; a production version would train on the product's own consented, anonymized payment history. Predictions should trigger **help** (earlier reminders, scheduling, fee warnings), never punishment, exclusion or price discrimination. Behavioural features were deliberately favoured over demographics.

## 👨‍💻 Author

**Fabiano Costa** — aspiring data scientist, postgraduate student in Data Science & AI, creator of [LembreiPaguei](https://lembretedecontas.com.br).
[LinkedIn](https://www.linkedin.com/in/fabiano-costa-dev) · [GitHub](https://github.com/Fabiano0306)
