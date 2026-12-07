# Detect Fake Product Reviews Using Behavioural Patterns

Machine-learning project exploring fake vs. genuine product-review classification using review text and rating signals, with exploratory analysis and a saved model/vectorizer.

## Included files
- `project_reviews.ipynb` — data cleaning, EDA, heuristic label creation, TF-IDF feature extraction, model training/evaluation, and pickle export.
- `best_model.pkl` — serialized selected classifier from the notebook.
- `tfidf_vectorizer.pkl` — fitted TF-IDF vectorizer.
- `project_report.pdf` — project report.
- `project_presentation.pptx` — presentation slides.

## Methods described in the notebook
- Text features: TF-IDF on combined Summary and Review fields (up to 3,000 features; unigram/bigram).
- Additional signal: product rating (`Rate`).
- Models: Logistic Regression, Random Forest, and LinearSVC.
- Evaluation: accuracy, classification report, confusion matrix, and F1 cross-validation for selected models.

## Important dataset and labeling note
The notebook expects a local file named `flipkart_product.csv` and reads it with Latin-1 encoding. The dataset is not included in this repository; obtain it from its permitted source and place it beside the notebook before running.

The notebook creates the target labels using heuristic rules (placeholder review text, generic short summaries, and extreme ratings). Therefore the reported metrics measure performance against those generated labels and should not be interpreted as proof of real-world fake-review detection accuracy. The report/presentation quote 97% accuracy; reproduce and validate results independently before presenting them as externally verified.

## Reproducing the notebook
Create a Python environment and install the dependencies listed in `requirements.txt`, then open `project_reviews.ipynb` and run cells in order after adding `flipkart_product.csv`.

## Dependencies
See `requirements.txt`.

## Model loading caution
Pickle files should only be loaded from trusted sources. Scikit-learn pickle compatibility can depend on the version used when the model was saved.
