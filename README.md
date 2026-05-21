# SMS Spam Detection — NLP Classification

A Natural Language Processing project that classifies SMS messages as **spam** or **ham (not spam)** using TF-IDF vectorization with machine learning classifiers. Achieves up to **97.9% accuracy** with SVM.

## Results

| Model | Accuracy | Precision (spam) | Recall (spam) |
|---|---|---|---|
| Random Forest + TF-IDF | 96.9% | 1.00 | 0.77 |
| SVM + TF-IDF | 97.9% | 1.00 | 0.85 |

## Project Structure

```
spam-detection-nlp/
├── Ham or Spam.ipynb   # Full NLP pipeline notebook
├── spam.csv            # Dataset (5572 SMS messages)
├── cloud.png           # WordCloud mask image
└── requirements.txt
```

## What's Inside the Notebook

- **EDA:** Class distribution, text statistics with `neattext`
- **Text Preprocessing:** Lowercasing, punctuation removal, digit removal
- **Feature Extraction:** TF-IDF Vectorizer
- **Models:** Random Forest, SVM — both wrapped in sklearn Pipeline
- **Evaluation:** Accuracy, Confusion Matrix, Classification Report
- **WordCloud:** Visual comparison of ham vs spam word frequencies
- **Imbalanced Dataset Handling:** Undersampling approach
- **Sentiment Analysis:** TextBlob polarity & subjectivity scores
- **spaCy NLP:** Tokenization, POS tagging, NER, dependency parsing

## Dataset

[SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)  
- 5572 SMS messages
- 4825 ham (86.6%) / 747 spam (13.4%)

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
jupyter notebook "Ham or Spam.ipynb"
```

## Tech Stack

- Python 3.x
- scikit-learn (TF-IDF, RandomForest, SVM, Pipeline)
- NLTK
- neattext
- TextBlob
- spaCy
- WordCloud
- Seaborn / Matplotlib

---

## Türkçe Açıklama

### SMS Spam Tespiti — NLP Sınıflandırıcı

5572 SMS mesajı içeren gerçek bir veri seti kullanarak spam mesajları **%97.9 doğrulukla** tespit eden bir Doğal Dil İşleme (NLP) projesi.

### Sonuçlar

| Model | Doğruluk | Kesinlik (spam) | Geri Çağırma (spam) |
|---|---|---|---|
| Random Forest + TF-IDF | %96.9 | %100 | %77 |
| SVM + TF-IDF | %97.9 | %100 | %85 |

### Notebook İçeriği

- **Keşifsel Veri Analizi (EDA):** Sınıf dağılımı, metin istatistikleri
- **Metin Ön İşleme:** Küçük harf dönüştürme, noktalama/rakam temizleme
- **Özellik Çıkarma:** TF-IDF Vektörleştirici
- **Modeller:** Random Forest, SVM — sklearn Pipeline ile sarmalandı
- **Değerlendirme:** Doğruluk, Karmaşıklık Matrisi, Sınıflandırma Raporu
- **Kelime Bulutu:** Ham ve spam mesajlarının görsel karşılaştırması
- **Dengesiz Veri:** Örnekleme ile dengeleme yaklaşımı
- **Duygu Analizi:** TextBlob ile polarite ve öznellik skorları
- **spaCy NLP:** Tokenizasyon, POS etiketleme, NER, bağımlılık analizi

### Kurulum

```bash
pip install -r requirements.txt
jupyter notebook "Ham or Spam.ipynb"
```

## Lisans

MIT License — Ayrıntılar için [LICENSE](LICENSE) dosyasına bakın.
