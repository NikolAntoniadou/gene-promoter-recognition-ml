# Gene Promoter Recognition Using Machine Learning

## Project Overview
This project utilizes Machine Learning techniques to identify promoter regions in DNA sequences. Promoters are critical regulatory regions in DNA that act as gene activation switches. Recognizing them is vital for medical genetics, biotechnology, and understanding various diseases. This project implements both supervised and unsupervised algorithms to predict the presence of a promoter in nucleotide sequences.

## Dataset
The dataset is sourced from the **UCI Machine Learning Repository** (Molecular Biology Promoter Gene Sequences).
* **Structure:** Each record contains a 57-nucleotide sequence (characters: A, C, G, T) and a class label (+ or -) indicating the presence or absence of a promoter.

## Methodology
1.  **Data Preprocessing:** * The DNA sequences were loaded using `pandas`.
    * Sequences were converted into a numerical format using **one-hot encoding**, representing each nucleotide position with binary columns.
2.  **Classification (Supervised Learning):**
    * **Decision Tree Classifier:** Implemented and evaluated using standard methods.
    * **k-Nearest Neighbors (k-NN):** Data was standardized prior to training. The optimal `k` value was selected based on accuracy metrics.
3.  **Model Evaluation:**
    * Models were compared using **5-fold cross-validation** to ensure reliable evaluation and generalization.
4.  **Clustering (Unsupervised Learning):**
    * **k-Means clustering** was applied, utilizing the Elbow method to determine the optimal number of clusters. 
    * Cluster alignment was measured using the Adjusted Rand Index.

## Results & Conclusions
* The k-NN algorithm demonstrated superior performance when the optimal `k` parameter was selected.
* The successful classification of transformed DNA sequences proves the efficacy of Machine Learning in this domain.
* The application of AI in Bioinformatics significantly enhances the ability to predict crucial gene characteristics.
