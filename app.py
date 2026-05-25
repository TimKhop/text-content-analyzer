import streamlit as st
import pandas as pd
import numpy as np
import random
import time
import json
import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
import requests
from bs4 import BeautifulSoup
import datetime
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    pipeline,
    TrainerCallback
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASE_URL = "https://habr.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
MODEL_DIR = "./habr_scientific_artifacts"
MODEL_NAME = "cointegrated/rubert-tiny2"
os.makedirs(MODEL_DIR, exist_ok=True)

st.set_page_config(page_title="СГТУ", layout="wide", page_icon="🔬")
st.title("🔬 Интеллектуальный анализ контента")

class MetricsCallback(TrainerCallback):

    def __init__(self):
        self.history = {"train_loss": [], "eval_loss": [], "eval_accuracy": []}

    def on_log(self, args, state, control, logs=None, **kwargs):
        if "loss" in logs:
            self.history["train_loss"].append(logs["loss"])
        if "eval_loss" in logs:
            self.history["eval_loss"].append(logs["eval_loss"])
        if "eval_accuracy" in logs:
            self.history["eval_accuracy"].append(logs["eval_accuracy"])


def clean_text(text):
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


class HabrDataset(Dataset):
    def __init__(self, titles, texts, labels, tokenizer, max_len=512):
        self.tokenizer = tokenizer
        self.inputs = [f"{t} [SEP] {txt}" for t, txt in zip(titles, texts)]
        self.labels = labels
        self.max_len = max_len

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.inputs[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }


def parse_habr(pages=30):
    session = requests.Session()
    session.headers.update(HEADERS)
    data = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    for p in range(1, pages + 1):
        url = f"{BASE_URL}/ru/articles/page{p}/"
        status_text.text(f"Сбор данных: страница {p}/{pages}...")
        progress_bar.progress(p / pages)
        try:
            r = session.get(url, timeout=15)
            soup = BeautifulSoup(r.text, "lxml")
            articles = soup.select("article.tm-articles-list__item")
            for art in articles:
                title_tag = art.select_one("h2 a")
                if not title_tag: continue
                title = title_tag.text.strip()
                hub = art.select_one("a[href*='/hubs/']")
                category = hub.text if hub else "Other"
                lead_tag = art.select_one("div.tm-article-snippet__lead, p")
                lead = lead_tag.text if lead_tag else ""
                text_clean = clean_text(lead)
                if len(text_clean) > 50:
                    data.append({
                        "title": title,
                        "category": category,
                        "text": text_clean
                    })
        except Exception as e:
            st.warning(f"Ошибка парсинга на странице {p}: {e}")
        time.sleep(random.uniform(1, 2))
    status_text.text("Сбор данных завершен!")
    return pd.DataFrame(data)


tab1, tab2 = st.tabs(["Классификация текста", "Параметры модели"])

with tab2:
    st.header("Управление параметрами модели")
    st.write("Модуль предназначен для сбора данных и сравнительного анализа классических методов (Baseline) и глубокого обучения (BERT).")

    col1, col2 = st.columns(2)
    pages_cnt = col1.slider("Размер выборки (страниц)", 10, 50, 40)
    epochs_cnt = col2.slider("Эпохи обучения BERT", 3, 10, 5)

    if st.button("Обновить веса", type="primary"):
        st.divider()
        with st.spinner("Идет сбор данных с Хабра..."):
            raw_df = parse_habr(pages_cnt)

        if len(raw_df) < 50:
            st.error("Собрано слишком мало данных. Увеличьте количество страниц.")
            st.stop()

        counts = raw_df["category"].value_counts()
        valid_cats = counts[counts >= 25].index[:4]  # Берем ТОП-4 для четкости
        df = raw_df[raw_df["category"].isin(valid_cats)].copy()

        if len(df['category'].unique()) < 2:
            st.error("После фильтрации осталось менее 2 классов. Попробуйте спарсить больше страниц.")
            st.stop()

        le = LabelEncoder()
        df["label"] = le.fit_transform(df["category"])
        label_map = {i: n for i, n in enumerate(le.classes_)}

        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
        st.success(f"Выборка успешно сформирована: {len(df)} статей, {len(le.classes_)} класса(ов).")

        st.subheader("Этап 1: Классические методы (Baseline)")
        start_baseline = datetime.datetime.now()
        vectorizer = TfidfVectorizer(max_features=3000)
        X_train_tfidf = vectorizer.fit_transform(train_df["title"] + " " + train_df["text"])
        X_test_tfidf = vectorizer.transform(test_df["title"] + " " + test_df["text"])

        lr_model = LogisticRegression(class_weight='balanced', max_iter=1000)
        lr_model.fit(X_train_tfidf, train_df["label"])
        lr_preds = lr_model.predict(X_test_tfidf)
        end_baseline = datetime.datetime.now()  # Фиксируем конец
        baseline_duration = (end_baseline - start_baseline).total_seconds()
        lr_acc = accuracy_score(test_df["label"], lr_preds)
        st.info(f"✅ Baseline завершен за {baseline_duration:.2f} сек. Точность: **{lr_acc:.3f}**")

        st.subheader("Этап 2: Нейросетевой подход (Transformers)")
        with st.spinner("Загрузка архитектуры Transformer..."):
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(le.classes_),
                                                                       ignore_mismatched_sizes=True)

        train_ds = HabrDataset(train_df["title"].tolist(), train_df["text"].tolist(), train_df["label"].tolist(),
                               tokenizer)
        test_ds = HabrDataset(test_df["title"].tolist(), test_df["text"].tolist(), test_df["label"].tolist(), tokenizer)

        cw = compute_class_weight('balanced', classes=np.unique(train_df["label"]), y=train_df["label"])
        metrics_cb = MetricsCallback()

        args = TrainingArguments(
            output_dir=MODEL_DIR,
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=5e-5,
            num_train_epochs=epochs_cnt,
            per_device_train_batch_size=8,
            load_best_model_at_end=True,
            report_to="none",
            logging_steps=5
        )
        class WeightedTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                labels = inputs.pop("labels")
                outputs = model(**inputs)
                loss_fct = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float).to(model.device))
                loss = loss_fct(outputs.logits.view(-1, self.model.config.num_labels), labels.view(-1))
                return (loss, outputs) if return_outputs else loss
        trainer = WeightedTrainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=test_ds,
            compute_metrics=lambda p: {"accuracy": accuracy_score(p.label_ids, p.predictions.argmax(-1))},
            callbacks=[metrics_cb]
        )
        start_bert = datetime.datetime.now()
        with st.spinner(f"Обучение RuBERT ({epochs_cnt} эпох). Это займет некоторое время..."):
            trainer.train()
        end_bert = datetime.datetime.now()
        bert_duration = (end_bert - start_bert).total_seconds()

        bert_preds = trainer.predict(test_ds).predictions.argmax(-1)
        bert_acc = accuracy_score(test_df["label"], bert_preds)
        st.success(f"✅ RuBERT завершен за {bert_duration / 60:.2f} мин. Точность: **{bert_acc:.3f}**")

        st.subheader("Этап 3: Визуализация и анализ")
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.write("**Динамика функции потерь (Loss)**")
            fig_loss, ax_loss = plt.subplots()
            ax_loss.plot(metrics_cb.history["train_loss"], label="Train Loss", marker='o')
            if metrics_cb.history["eval_loss"]:
                ax_loss.plot(metrics_cb.history["eval_loss"], label="Eval Loss", marker='x')
            ax_loss.set_xlabel("Шаги логгирования")
            ax_loss.set_ylabel("Значение Loss")
            ax_loss.legend()
            st.pyplot(fig_loss)

        with res_col2:
            st.write("**Матрица ошибок (Confusion Matrix)**")
            cm = confusion_matrix(test_df["label"], bert_preds)
            fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=le.classes_, yticklabels=le.classes_)
            plt.xlabel('Предсказанные классы')
            plt.ylabel('Реальные классы')
            st.pyplot(fig_cm)

        with st.spinner("Сохранение артефактов модели..."):
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)
            with open(f"{MODEL_DIR}/label_map.json", "w", encoding="utf-8") as f:
                json.dump({str(i): n for i, n in enumerate(le.classes_)}, f, ensure_ascii=False)

        st.balloons()
        st.success("Параметры модели обновлены и сохранены в локальную директорию. Перейдите на вкладку 'Тестирование'.")

with tab1:
    st.header("Классификация публикаций")


    @st.cache_resource
    def load_inference():
        if not os.path.exists(f"{MODEL_DIR}/config.json"):
            return None, None
        try:
            m = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
            t = AutoTokenizer.from_pretrained(MODEL_DIR)
            with open(f"{MODEL_DIR}/label_map.json", "r", encoding="utf-8") as f:
                l_map = json.load(f)
            # Автоматический выбор устройства (GPU/CPU)
            device = 0 if torch.cuda.is_available() else -1
            return pipeline("text-classification", model=m, tokenizer=t, device=device), l_map
        except Exception as e:
            st.error(f"Ошибка загрузки модели: {e}")
            return None, None

    inf_pipe, inf_labels = load_inference()

    if inf_pipe:
        title_in = st.text_input("Заголовок статьи:", value="Использование Python и asyncio")
        text_in = st.text_area("Текст сообщения:",
                               value="При написании асинхронных приложений часто возникает необходимость управления состоянием.",
                               height=150)

        if st.button("Провести анализ", type="primary"):
            if not title_in.strip() and not text_in.strip():
                st.warning("Введите заголовок или текст для анализа.")
            else:
                with st.spinner("Анализ контекста..."):
                    full_input = f"{title_in} [SEP] {text_in}"
                    res = inf_pipe(full_input[:1700])[0]
                    label_name = inf_labels.get(res['label'].split('_')[-1], res['label'])

                    st.metric("Результат анализа (Категория)", label_name)
                    st.progress(res['score'])
                    st.write(f"Вероятность соответствия: **{res['score']:.2%}**")
    else:
        st.warning("Требуется загрузка весов. Выполните обновление в разделе конфигурации.")