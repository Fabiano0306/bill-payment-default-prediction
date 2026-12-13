# 🧾 Previsão de Atraso de Contas (Bill Payment Default Prediction)

**[English version](README.en.md)** · Português (Brasil)

Seis meses de comportamento de pagamento conseguem prever quem vai atrasar a conta do mês que vem — cedo o bastante para lembrar essa pessoa de um jeito diferente?

Sou **Fabiano Costa**, criador do [LembreiPaguei](https://lembretedecontas.com.br), um app de lembrete de contas. Este projeto explora a ciência de dados por trás de lembretes mais inteligentes: em vez de notificar todo mundo igual, um produto de lembretes poderia estimar o risco de atraso de cada usuário e adaptar horário e frequência — suave para quem paga em dia, mais cedo e persistente para quem mostra sinais de alerta.

> ⚠️ Este projeto usa apenas dataset público (UCI, abaixo). Nenhum dado de usuário do LembreiPaguei foi usado.

## 🎯 Problema de negócio

Contas atrasadas geram multa, juros e estresse. Lembretes ajudam, mas têm um trade-off:

- **Lembrar todo mundo igual** → fadiga de notificação; as pessoas aprendem a ignorar o app.
- **Lembrar tarde demais** → a conta já venceu.
- **Prever o risco e adaptar** → focar a atenção onde importa.

A pergunta é: *quais sinais de comportamento preveem um pagamento perdido, e quão concentrado está o risco?*

## 📊 Dataset

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) — UCI Machine Learning Repository (Yeh & Lien, 2009). 30.000 clientes de cartão de crédito em Taiwan, com status de pagamento, valores de fatura e pagamentos de abril a setembro de 2005; o alvo é se o cliente atrasou em outubro de 2005 (**22,1%** atrasaram). O arquivo bruto não é redistribuído aqui — o código baixa automaticamente (veja [`data/SOURCE.md`](data/SOURCE.md)). Colunas crípticas (`PAY_0`, `BILL_AMT1`, ...) são renomeadas para nomes legíveis (`payment_status_sep`, `bill_amount_sep`, ...) e variáveis de comportamento são criadas a partir dos seis meses observados: atraso máximo/médio, meses em atraso, razão de pagamento (pago ÷ fatura anterior), utilização do limite (fatura ÷ limite) e tendência da fatura. Nada usa informação de outubro, então não há vazamento.

## 🔍 Principais achados

![Taxa de atraso por status de pagamento](images/default_by_delay_status.png)

- **Atraso recente é o sinal mais alto.** Clientes 1 mês atrasados em setembro atrasam de novo a **33,9%**, e 2 meses atrasados a **69,1%** — contra **12,8%** de quem está no rotativo.
- **Pagar só uma fração da fatura é sinal de alerta.** O quartil mais baixo de razão de pagamento (pagando menos de ~5% da fatura anterior) atrasa a **29,3%**, contra **14,1%** no quartil superior.
- **Utilização alta machuca.** Quando a fatura consome mais de ~83% do limite, o atraso chega a **26,5%** (vs. 15,8% no segundo quartil).
- **Limites menores atrasam mais** (31,8% no quartil de limite mais baixo vs. 14,0% no mais alto), em parte um proxy de folga financeira.

![Taxa de atraso por comportamento de fatura](images/default_by_bill_behaviour.png)

## 🤖 Modelagem

Divisão estratificada 80/20 (6.000 clientes de teste, 1.327 atrasos), one-hot encoding para categóricas, imputação pela mediana, padronização para a Regressão Logística e validação cruzada de 5 folds no treino.

| Modelo | ROC-AUC CV | ROC-AUC teste | PR-AUC | Recall | Precisão | F1 |
|---|---|---|---|---|---|---|
| Regressão Logística (balanceada) | 0,761 ± 0,005 | 0,746 | 0,497 | **0,596** | 0,440 | **0,506** |
| Random Forest (balanceado) | 0,772 ± 0,006 | 0,764 | 0,541 | 0,352 | 0,647 | 0,456 |
| **HistGradientBoosting** | **0,787 ± 0,007** | **0,780** | **0,557** | 0,366 | **0,666** | 0,473 |

![Curvas ROC](images/roc_curves.png)

O HistGradientBoosting ranqueia o risco melhor. Mas no limiar 0,5, a Regressão Logística captura **59,6%** dos que atrasam — para um produto de lembretes, um alarme falso custa uma notificação extra, enquanto perder um atrasador custa multa e juros, então o limiar de operação deve favorecer recall.

![Matriz de confusão](images/confusion_matrix.png)

### O que dirige a previsão?

![Importância das variáveis](images/feature_importance.png)

Comportamento, não demografia: status de pagamento mais recente, atraso máximo, utilização, meses em atraso e razão de pagamento dominam. Idade, sexo e escolaridade contribuem pouco — boa notícia para justiça do modelo.

## 🚦 Das probabilidades para a estratégia de lembretes

![Decis de risco](images/risk_deciles.png)

O modelo é bem calibrado e o risco é concentrado: o **decil superior atrasa a 69,8%** contra **4,5%** no decil inferior, e os **30% de clientes de maior risco concentram 63% de todos os atrasos**. Isso sustenta lembretes por faixa:

| Faixa | Risco previsto | Estratégia de lembrete |
|---|---|---|
| Baixo (decis 1–5) | < ~13% | Um lembrete suave perto do vencimento |
| Médio (decis 6–7) | ~17–18% | Lembrete alguns dias antes + pedido de confirmação |
| Alto (decis 8–9) | ~29–41% | Lembretes mais cedo e repetidos; sugerir agendamento/débito automático |
| Crítico (decil 10) | ~70% | Alerta imediato, oferecer parcelar/reagendar, avisar sobre multa |

Outras ideias de produto que os achados sugerem:

- **Escale no primeiro atraso:** quem atrasou no mês passado não deve esperar o próximo vencimento para ouvir do app.
- **Observe pagamentos parciais:** pagar uma fração pequena da fatura prevê problema — sugira um plano de pagamento antes de virar bola de neve.
- **Alertas de utilização:** quando a fatura se aproxima da capacidade típica do usuário, avise mais cedo no mês, não no vencimento.

## ▶️ Como executar

```bash
git clone https://github.com/Fabiano0306/bill-payment-default-prediction.git
cd bill-payment-default-prediction
pip install -r requirements.txt
python src/train.py          # baixa o dataset, treina, imprime métricas, salva gráficos
jupyter notebook notebooks/01_eda_and_modeling.ipynb
```

## 📁 Estrutura

```
├── README.md                             # esta página (português)
├── README.en.md                          # English version
├── notebooks/01_eda_and_modeling.ipynb   # EDA + modelagem, executado
├── src/train.py                          # pipeline de treino reproduzível
├── images/                               # gráficos usados neste README
├── data/SOURCE.md                        # crédito do dataset (bruto não redistribuído)
└── requirements.txt
```

## ⚖️ Limitações e ética

São dados de cartão de crédito de Taiwan em 2005, não contas brasileiras em 2026 — valores, produtos e cultura de pagamento diferem. O modelo é prova de conceito da *abordagem*; uma versão em produção treinaria no histórico de pagamentos do próprio produto, com consentimento e anonimização. Previsões devem disparar **ajuda** (lembretes mais cedo, agendamento, aviso de multa), nunca punição, exclusão ou discriminação de preço. Variáveis de comportamento foram favorecidas de propósito em vez de demografia.

## 👨‍💻 Autor

**Fabiano Costa** — cientista de dados em formação, pós-graduando em Ciência de Dados & IA, criador do [LembreiPaguei](https://lembretedecontas.com.br).
[LinkedIn](https://www.linkedin.com/in/fabiano-costa-dev) · [GitHub](https://github.com/Fabiano0306) · [Portfólio](https://fabianocostadev2026.netlify.app)
