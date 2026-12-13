# RomanSense – Roman Urdu Comment Sentiment Analyzer for Online Sellers

## 1. Project Overview

RomanSense is an AI-based sentiment analysis application designed to help small online sellers understand customer feedback written in Roman Urdu.

The application analyzes customer comments and classifies them into three sentiment categories: Positive, Negative, and Neutral. It also provides confidence scores and an overall sentiment summary to help sellers understand customer opinions more easily.

Users can paste multiple comments into the application, with each comment written on a separate line. The system analyzes each comment and displays its predicted sentiment.

## 2. Problem Statement

Online sellers receive many customer comments on platforms such as Facebook and Instagram. These comments are often written in Roman Urdu with inconsistent spellings and informal language.

Manually reviewing every comment can be time-consuming, and sellers may miss important negative feedback.

RomanSense addresses this problem by automatically analyzing Roman Urdu comments and identifying customer sentiment.

## 3. Project Information

- **Project Name:** RomanSense
- **Course:** CS-451 Artificial Intelligence
- **Program:** BS Software Engineering
- **Semester:** 7th Semester
- **Batch:** F23
- **University:** International Islamic University Islamabad
- **Instructor:** Dr. Ahmad Mustafa
- **Project Track:** Track B – Product Development

## 4. Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- TF-IDF
- Machine Learning

## 5. Sentiment Categories

RomanSense classifies comments into three categories:

- **Positive:** Comments expressing satisfaction or appreciation.
- **Negative:** Comments expressing complaints or dissatisfaction.
- **Neutral:** Comments that do not clearly express positive or negative sentiment.

Low-confidence predictions can be marked as **Unsure**.

## 6. Model Development and Evaluation

The project uses machine learning techniques to classify Roman Urdu comments.

The development process includes:

- Dataset collection and preparation.
- Data cleaning and duplicate removal.
- Exploratory Data Analysis (EDA).
- Text preprocessing.
- TF-IDF feature extraction.
- Logistic Regression baseline.
- Support Vector Machine (SVM) model training and tuning.
- Multi-Layer Perceptron (MLP) experimentation.
- Model evaluation using Accuracy, Macro-F1 Score, Precision, Recall, and Confusion Matrix.

### Final Model Results

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 67.80% |
| Test Macro-F1 Score | 66.82% |

## 7. Application Features

- Paste multiple Roman Urdu comments into the text input area.
- Analyze multiple comments at once.
- Predict Positive, Negative, and Neutral sentiments.
- Display confidence scores for predictions.
- Show an overall sentiment summary.
- Display sentiment percentages.
- Show negative comments separately.
- Mark low-confidence predictions as Unsure.
- Provide warnings that predictions may not always be correct.

## 8. Input Format

Users can enter or paste comments directly into the application's text area.

- Each comment must be written on a separate line.
- Multiple comments can be analyzed together.
- Empty input is handled by the application.
- CSV file upload is not supported.

### Example Input

    Product bohat acha hai
    Mera parcel abhi tak nahi aya
    Delivery time par hui

## 9. Installation and Setup

### Step 1: Clone the Repository

    git clone https://github.com/ifraazeem107-collab/romansense.git

### Step 2: Open Project Folder

    cd romansense

### Step 3: Create Virtual Environment

    python -m venv venv

### Step 4: Activate Virtual Environment

For Windows:

    venv\Scripts\activate

### Step 5: Install Dependencies

    pip install -r requirements.txt

## 10. How to Run the Application

Run the following command in the terminal:

    streamlit run app.py

The application will open in your web browser.

## 11. Demo and GitHub Repository

- **GitHub Repository: https://github.com/ifraazeem107-collab/romansense
- **Live Demo:https://romansense-ndtfpydvqyzztem94qpfr2.streamlit.app/
- ** Demo Video: https://drive.google.com/file/d/1DWG0R5o33gYCubX_4lawDPQJYlrmELED/view?usp=sharing

## 12. Limitations

- Roman Urdu spellings are inconsistent, which can affect predictions.
- Some comments may contain mixed sentiments.
- Sarcasm and context-dependent meanings can be difficult to identify.
- Model predictions may sometimes be incorrect.
- Low-confidence predictions are marked as Unsure.
- The model's performance depends on the quality and diversity of the training dataset.

## 13. AI Tools Usage Statement

AI tools were used for development assistance, debugging, understanding machine learning concepts, and improving application documentation. The dataset preparation, model development, evaluation, and application implementation were carried out as part of the project work.

## 14. Team Contributions

| Team Member | Responsibilities |
|---|---|
Ifra Azeem  Model Integration, Application Development and Documentation
Uzma Nisar	Data Preparation and Evaluation

