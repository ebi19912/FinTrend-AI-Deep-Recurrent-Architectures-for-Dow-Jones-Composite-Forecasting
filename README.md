# 📈 FinTrend-AI: Deep Recurrent Architectures for Dow Jones Composite Forecasting

<div align="center">

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ebi19912/FinTrend-AI-Deep-Recurrent-Architectures-for-Dow-Jones-Composite-Forecasting/blob/main/DJPrediction.ipynb)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg?logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red.svg?logo=keras&logoColor=white)](https://keras.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*An end-to-end deep learning framework for financial time series forecasting comparing deep **LSTM** and **GRU** recurrent architectures on 10 years of Dow Jones Composite Average (DJCA) daily index data.*

---

[English Documentation](#-english-documentation) • [مستندات فارسی](#-مستندات-فارسی-persian-documentation)

</div>

---

## 📑 Table of Contents / فهرست مطالب

- [English Documentation](#-english-documentation)
  - [Overview](#-overview)
  - [Dataset & Preprocessing](#-dataset--preprocessing)
  - [Model Architectures](#-model-architectures)
  - [Experimental Results](#-experimental-results)
  - [Project Structure](#-project-structure)
  - [Installation & Quickstart](#-installation--quickstart)
  - [Tech Stack](#-tech-stack)
- [مستندات فارسی (Persian Documentation)](#-مستندات-فارسی-persian-documentation)
  - [معرفی و اهداف پروژه](#-معرفی-و-اهداف-پروژه)
  - [مجموعه داده و پیش‌پردازش](#-مجموعه-داده-و-پیشپردازش)
  - [معماری مدل‌ها](#-معماری-مدلها)
  - [نتایج و مقایسه عملکرد](#-نتایج-و-مقایسه-عملکرد)
  - [ساختار پروژه](#-ساختار-پروژه)
  - [نحوه راه‌اندازی و اجرا](#-نحوه-راهاندازی-و-اجرا)
  - [تکنولوژی‌های مورد استفاده](#-تکنولوژیهای-مورد-استفاده)

---

# 🌐 English Documentation

## 🔍 Overview

**FinTrend-AI** is a time series forecasting project designed to predict future trends of the **Dow Jones Composite Average (DJCA)**. Financial market indices exhibit complex non-linear dynamics, stochastic volatility, and long-term temporal dependencies. This project develops and benchmarks deep recurrent neural networks—specifically **Long Short-Term Memory (LSTM)** and **Gated Recurrent Unit (GRU)** architectures with multi-layer dense reduction pipelines and dropout regularization.

### Key Highlights:
- **10-Year Historical Analysis:** Evaluates daily market data from January 2015 to January 2025.
- **Robust Pipeline:** Includes missing value imputation, calendar day resampling with forward fill for non-trading intervals, Min-Max normalization, and sliding sequence generation.
- **Deep Architecture Comparison:** Benchmarks high-capacity LSTM (200 units) vs. GRU (200 units) paired with a 7-stage Dense-Dropout progressive compression pipeline.
- **Rigorous Evaluation:** Evaluated using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) on out-of-sample test splits.

---

## 📊 Dataset & Preprocessing

The dataset encompasses daily records of the **Dow Jones Composite Average (DJCA)** over a decade:

- **Time Horizon:** `2015-01-28` to `2025-01-27` (3,653 daily timestamps).
- **Missing Value Handling:** Column-wise mean imputation for numeric anomalies.
- **Frequency Normalization:** Daily resampling (`resample('D')`) with Forward-Fill (`ffill`) to preserve continuous time step continuity during weekends and market holidays.
- **Feature Scaling:** `MinMaxScaler` maps prices into $[0, 1]$ range for numerical stability during gradient backpropagation.
- **Sliding Window:** Sequence length of $T = 10$ past days used to forecast day $T+1$.
- **Split Ratio:** $70\%$ Training ($2,549$ samples), $15\%$ Validation ($546$ samples), and $15\%$ Testing ($547$ samples).

---

## 🧠 Model Architectures

Both networks follow a deep funnel architecture designed to capture sequential patterns followed by hierarchical feature compression:

```
Input Sequence [Batch, 10, 1]
       │
       ├──► Recurrent Layer (LSTM / GRU - 200 units, ReLU)
       │         │
       │         └──► Dropout (0.2)
       │
       ├──► Dense (256) ──► Dropout (0.2)
       ├──► Dense (128) ──► Dropout (0.2)
       ├──► Dense (64)  ──► Dropout (0.2)
       ├──► Dense (32)  ──► Dropout (0.2)
       ├──► Dense (16)  ──► Dropout (0.2)
       ├──► Dense (8)   ──► Dropout (0.2)
       │
       └──► Dense (1) [Continuous Output Prediction]
```

### Hyperparameter Configuration:
- **Recurrent Units:** 200 (ReLU activation)
- **Dropout Rate:** 20% applied after recurrent and intermediate dense stages to prevent overfitting
- **Loss Function:** Mean Squared Error ($\text{MSE}$)
- **Optimizer:** Adam
- **Training Epochs:** 200
- **Batch Size:** 256

---

## 🏆 Experimental Results

The models were evaluated on the unseen test partition ($15\%$ holdout set, $547$ data points):

| Architecture | Test MAE | Test RMSE | Epochs | Batch Size | Primary Strengths |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Deep LSTM** | **0.0311** | **0.0527** | 200 | 256 | Superior capture of long-term temporal dependencies |
| **Deep GRU** | **0.0353** | **0.0549** | 200 | 256 | Faster convergence, slightly lighter parameter footprint |

### Summary:
- **LSTM** achieved lower error rates across both MAE ($0.0311$) and RMSE ($0.0527$), effectively modeling the structural macroeconomic shifts and multi-year upward trajectories in the DJCA index.
- **GRU** demonstrated competitive performance ($0.0353$ MAE) while offering faster per-epoch computation time.

---

## 📂 Project Structure

```bash
FinTrend-AI-Deep-Recurrent-Architectures-for-Dow-Jones-Composite-Forecasting/
├── DJPrediction.ipynb       # Main Jupyter Notebook containing complete pipeline & training
├── requirements.txt         # Required Python packages and dependencies
├── .gitignore               # Ignored temporary and environment files
└── README.md                # Comprehensive documentation (English & Persian)
```

---

## 🚀 Installation & Quickstart

### Option 1: Run in Google Colab (Recommended)
Click the badge below to run the notebook interactively in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ebi19912/FinTrend-AI-Deep-Recurrent-Architectures-for-Dow-Jones-Composite-Forecasting/blob/main/DJPrediction.ipynb)

### Option 2: Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ebi19912/FinTrend-AI-Deep-Recurrent-Architectures-for-Dow-Jones-Composite-Forecasting.git
   cd FinTrend-AI-Deep-Recurrent-Architectures-for-Dow-Jones-Composite-Forecasting
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   # On Linux/macOS:
   source venv/bin/activate
   # On Windows:
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook DJPrediction.ipynb
   ```

---

## 🛠 Tech Stack

- **Language:** Python 3.9+
- **Deep Learning Framework:** TensorFlow 2.x / Keras
- **Data Manipulation & Preprocessing:** Pandas, NumPy, Scikit-Learn
- **Visualization:** Matplotlib
- **Environment:** Jupyter Notebook / Google Colab

---

<br/>

# 🇮🇷 مستندات فارسی (Persian Documentation)

## 🔍 معرفی و اهداف پروژه

پروژه **FinTrend-AI** یک سیستم یادگیری عمیق برای پیش‌بینی مقادیر و روندهای زمانی شاخص معروف **Dow Jones Composite Average (DJCA)** است. بازارهای مالی ماهیتی غیرخطی، پرنوسان و وابسته به تاریخچه زمانی طولانی دارند. در این پروژه، دو معماری مطرح شبکه‌های عصبی بازگشتی یعنی **LSTM** و **GRU** در قالبی عمیق همراه با لایه‌های فشرده‌سازی تدریجی (Dense) و تنظیم‌کننده دراپ‌اوت (Dropout) طراحی، پیاده‌سازی و مقایسه شده‌اند.

### ویژگی‌های کلیدی پروژه:
- **تحلیل داده‌های ۱۰ ساله:** بررسی و یادگیری از داده‌های روزانه بازار از ژانویه ۲۰۱۵ تا ژانویه ۲۰۲۵.
- **خط لوله پیش‌پردازش استاندارد:** جایگزینی داده‌های مفقود، پر کردن روزهای تعطیل بازار با روش Forward-Fill برای حفظ توالی، نرمال‌سازی با مقیاس‌بندی Min-Max و ایجاد پنجره‌های زمانی لغزان.
- **طراحی معماری‌های عمیق:** استفاده از لایه‌های بازگشتی با ۲۰۰ نورون و پایپ‌لاین ۷ مرحله‌ای کاهش ابعاد برای استخراج دقیق ویژگی‌ها.
- **ارزیابی جامع و تفکیک داده‌ها:** سنجش مدل‌ها بر روی داده‌های آزمون مجزا با معیارهای MAE و RMSE و رسم نمودارهای تطبیقی پیش‌بینی در برابر مقادیر واقعی.

---

## 📊 مجموعه داده و پیش‌پردازش

داده‌های تاریخی شاخص ترکیبی داو جونز شامل مراحل پیش‌پردازش زیر بوده‌اند:

1. **بازه زمانی:** از تاریخ `2015-01-28` تا `2025-01-27` (شامل ۳,۶۵۳ نمونه روزانه).
2. **مدیریت داده‌های مفقود:** پر کردن مقادیر گمشده با میانگین مقادیر موجود.
3. **همگام‌سازی روزانه (`resample('D')`):** پر کردن روزهای تعطیل و آخر هفته با مقدار آخرین روز کاری قبل (`ffill`) جهت حفظ پیوستگی توالی‌های زمانی.
4. **نرمال‌سازی (`MinMaxScaler`):** انتقال تمام داده‌ها به بازه $[0, 1]$ جهت بهینه‌سازی همگرایی گرادیان در شبکه‌های عصبی.
5. **ساخت پنجره لغزان ($Sequence\ Length = 10$):** استفاده از اطلاعات ۱۰ روز گذشته برای پیش‌بینی قیمت روز بعد.
6. **تفکیک داده‌ها:** ۷۰٪ آموزش ($2,549$ داده)، ۱۵٪ اعتبارسنجی ($546$ داده) و ۱۵٪ آزمون ($547$ داده).

---

## 🧠 معماری مدل‌ها

هر دو شبکه عصبی بازگشتی از ساختار عمیق زیر پیروی می‌کنند:

```
ورودی دنباله زمانی [Batch, 10, 1]
       │
       ├──► لایه بازگشتی (LSTM / GRU با ۲۰۰ نورون و تابع ReLU)
       │         │
       │         └──► لایه Dropout (ضریب ۰.۲)
       │
       ├──► لایه Dense (۲۵۶) ──► Dropout (۰.۲)
       ├──► لایه Dense (۱۲۸) ──► Dropout (۰.۲)
       ├──► لایه Dense (۶۴)  ──► Dropout (۰.۲)
       ├──► لایه Dense (۳۲)  ──► Dropout (۰.۲)
       ├──► لایه Dense (۱۶)  ──► Dropout (۰.۲)
       ├──► لایه Dense (۸)   ──► Dropout (۰.۲)
       │
       └──► لایه Dense خروجی (۱ نورون برای پیش‌بینی نهایی)
```

### مشخصات و هایپرپارامترها:
- **تابع زیان (Loss Function):** میانگین مربعات خطا ($\text{MSE}$)
- **بهینه‌ساز (Optimizer):** الگوریتم Adam
- **تعداد دوره‌ها (Epochs):** ۲۰۰ دور
- **اندازه دسته (Batch Size):** ۲۵۶

---

## 🏆 نتایج و مقایسه عملکرد

نتایج ارزیابی مدل‌ها روی داده‌های تست ($547$ نقطه داده آزمون خارج از آموزش):

| معماری مدل | خطای مطلق میانگین (MAE) | ریشه میانگین مربعات خطا (RMSE) | تعداد اپوک | اندازه Batch | نتیجه‌گیری کلیدی |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Deep LSTM** | **۰.۰۳۱۱** | **۰.۰۵۲۷** | ۲۰۰ | ۲۵۶ | **بهترین عملکرد کلی** و دقت بالاتر در به خاطر سپردن الگوهای بلندمدت |
| **Deep GRU** | **۰.۰۳۵۳** | **۰.۰۵۴۹** | ۲۰۰ | ۲۵۶ | سرعت آموزش بالاتر با حفظ دقت رقابتی و نزدیک به LSTM |

### جمع‌بندی تحلیلی:
- معماری **LSTM** به دلیل ساختار گیت‌های سه‌گانه و سلول حافظه جداگانه، توانست روندهای کلی ۱۰ ساله شاخص DJCA را با خطای کمتری ($MAE \approx 0.0311$) نسبت به GRU پیش‌بینی کند.
- معماری **GRU** عملکرد بسیار نزدیک و قابل قبولی را با پیچیدگی محاسباتی و زمان اجرای کمتر به ثبت رساند.

---

## 📂 ساختار پروژه

```bash
FinTrend-AI-Deep-Recurrent-Architectures-for-Dow-Jones-Composite-Forecasting/
├── DJPrediction.ipynb       # نوت‌بوک ژوپیتر شامل تمام کدهای بارگذاری، آموزش و ارزیابی
├── requirements.txt         # کتابخانه‌ها و پیش‌نیازهای مورد نیاز پایتون
├── .gitignore               # فایل‌های نادیده‌گرفته‌شده در گیت
└── README.md                # مستندات کامل دوزبانه (فارسی و انگلیسی)
```

---

## 🚀 نحوه راه‌اندازی و اجرا

### روش اول: اجرا روی گوگل کولب (سریع و آسان)
روی دکمه زیر کلیک کنید تا نوت‌بوک مستقیماً در گوگل کولب باز شود:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ebi19912/FinTrend-AI-Deep-Recurrent-Architectures-for-Dow-Jones-Composite-Forecasting/blob/main/DJPrediction.ipynb)

### روش دوم: اجرا در سیستم محلی (Local)

1. **کلون کردن ریپازیتوری:**
   ```bash
   git clone https://github.com/ebi19912/FinTrend-AI-Deep-Recurrent-Architectures-for-Dow-Jones-Composite-Forecasting.git
   cd FinTrend-AI-Deep-Recurrent-Architectures-for-Dow-Jones-Composite-Forecasting
   ```

2. **ایجاد محیط مجازی (اختیاری):**
   ```bash
   python -m venv venv
   # در ویندوز:
   venv\Scripts\activate
   # در لینوکس/مک:
   source venv/bin/activate
   ```

3. **نصب وابستگی‌ها:**
   ```bash
   pip install -r requirements.txt
   ```

4. **اجرای ژوپیتر نوت‌بوک:**
   ```bash
   jupyter notebook DJPrediction.ipynb
   ```

---

## 🛠 تکنولوژی‌های مورد استفاده

- **زبان برنامه‌نویسی:** Python 3.9+
- **فریم‌ورک یادگیری عمیق:** TensorFlow / Keras
- **دستکاری و پردازش داده‌ها:** Pandas, NumPy, Scikit-Learn
- **بصری‌سازی داده‌ها:** Matplotlib
- **محیط توسعه:** Jupyter Notebook / Google Colab

---

## 📜 License / مجوز

این پروژه تحت مجوز **MIT** منتشر شده است. استفاده، تغییر و توسعه آن آزاد است.
Distributed under the MIT License.
