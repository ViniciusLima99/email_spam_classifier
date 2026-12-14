# Email Spam Classifier

Classificador de e-mails em spam ou não spam, com o modelo treinado em Python e publicado como aplicação web e API REST com Flask.

![Tela do classificador](docs/screenshot.png)

**Stack:** Python · scikit-learn · Flask · pytest · Docker · GitHub Actions

## Como funciona

1. O texto do e-mail é transformado em vetor com **TF-IDF** (vocabulário de cerca de 8 mil termos, sem stop words em inglês).
2. Um **Multinomial Naive Bayes** estima a probabilidade de ser spam.
3. A aplicação mostra o resultado e a probabilidade; a API devolve o mesmo em JSON.

O modelo foi treinado com e-mails em inglês, então funciona melhor com textos nesse idioma.

## Rodando

```bash
python -m venv .venv
source .venv/bin/activate      # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Acesse http://localhost:5000.

Com Docker:

```bash
docker build -t spam-classifier .
docker run -p 8000:8000 spam-classifier
```

## API

`POST /api/predict`

```json
{ "content": "Congratulations! You won a free prize, click here" }
```

Resposta:

```json
{ "is_spam": true, "spam_probability": 0.9278 }
```

Texto vazio, ausente ou maior que 20 mil caracteres retorna `400` com a mensagem do erro. `GET /health` informa se o serviço está no ar.

## Treinando de novo

O script `train.py` treina o modelo a partir de qualquer CSV com uma coluna de texto e uma de rótulo (`spam`/`ham` ou `1`/`0`), como o SMS Spam Collection ou o Spam Email Dataset do Kaggle:

```bash
python train.py data/spam.csv --text-col text --label-col label
```

Ele separa 20% dos dados para teste, mostra precisão, recall e matriz de confusão e salva os novos arquivos em `models/`.

## Testes

```bash
pip install -r requirements-dev.txt
pytest
```

Os testes cobrem a classificação de exemplos de spam e de e-mail normal, a validação de entrada da API e do formulário e o endpoint de saúde.

## Estrutura

```
app.py              aplicação Flask e classe SpamClassifier
train.py            treino e avaliação do modelo
models/             modelo e vetorizador treinados
templates/          interface web
tests/              testes com pytest
```
