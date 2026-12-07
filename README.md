# AI Resume Screening & Job Matching System (ML)

This corrected project keeps the resume PDF upload, job-description comparison, skill matching, experience note, chart, and CSV export, and adds a real trainable machine-learning classifier for resume-category prediction.

## Project structure

```text
AI_Resume_Screening_ML/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── models/
    └── (resume_classifier.pkl is created by training)
```

## Run locally on Windows

1. Extract this ZIP.
2. Open the extracted folder in File Explorer, click the address bar, type `cmd`, and press Enter.
3. Create and activate a virtual environment:

   ```bat
   py -m venv .venv
   .venv\Scripts\activate
   ```

4. Install requirements:

   ```bat
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Train the ML classifier (internet is needed for the first dataset download):

   ```bat
   python train_model.py
   ```

   This downloads the `C0ldSmi1e/resume-dataset` dataset from Hugging Face, trains TF-IDF + Logistic Regression, prints hold-out evaluation metrics, and saves `models/resume_classifier.pkl`.

6. Start the app:

   ```bat
   python -m streamlit run app.py
   ```

7. Open the local URL shown in the terminal, normally `http://localhost:8501`.

## ML components

- **TF-IDF + Logistic Regression:** supervised text classifier predicts a resume category using labelled resume text.
- **Train/test split and classification report:** estimates category classification performance on a hold-out split. Actual results are printed when training runs.
- **TF-IDF cosine similarity:** compares resume text with the job description; this is a similarity baseline, not a trained hiring predictor.
- **Skill coverage:** explainable rule-based comparison of recognized required skills; it is not itself machine learning.

## Notes and limitations

- A trained `models/resume_classifier.pkl` file is required for ML category prediction. Run the training command above or copy a compatible model file into `models/`.
- The model predicts dataset categories, not whether a person should be hired. Dataset labels may be noisy or imbalanced.
- Skill vocabulary is dictionary-based and can miss synonyms/context. The selected vocabulary controls skill matching; it does not control the trained model's category labels.
- PDF text extraction may not work for scanned/image-only PDFs. OCR is not included.
- Experience extraction is heuristic and should be verified manually.
- Never treat classifier score, text similarity, or skill coverage as a probability of hiring success. A recruiter should make the final decision and review candidates consistently.
