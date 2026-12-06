# Research and Model Selection

## 1. Objective

The objective of this project is to automatically classify customer food-delivery reviews into:

- **Themes:** `late_delivery`, `cold_food`, `wrong_item`, `rude_staff`, `price`, `app_issue`, and `other`.
- **Sentiments:** `positive`, `negative`, and `neutral`.

The project also generates weekly reports showing the three most frequent customer complaint themes.

## 2. Approaches Evaluated

I evaluated two machine-learning approaches for theme and sentiment classification.

### Approach 1: Word TF-IDF with Logistic Regression

The first approach uses word-level TF-IDF features with unigrams and bigrams, followed by a Logistic Regression classifier.

This approach identifies individual words and two-word combinations that help distinguish review categories.

### Approach 2: Combined Word and Character TF-IDF with Logistic Regression

The second approach combines:

- Word-level TF-IDF features using unigrams and bigrams.
- Character-level TF-IDF features using character n-grams of length 2 to 5.
- Logistic Regression for classification.

Character-level features can help identify spelling variations, informal language, and differently written words that word-level features may not recognize as effectively.

## 3. Evaluation Method

Both approaches were evaluated using the same dataset and evaluation procedure.

- Training/test split: 80% training and 20% testing.
- Random state: 21.
- Stratified splitting was used to preserve class proportions.
- Accuracy was used to compare the approaches.
- Theme and sentiment classification were evaluated separately.

The test set contained 120 reviews.

## 4. Results

| Classification task | Word TF-IDF | Word + Character TF-IDF |
|---|---:|---:|
| Theme classification | 83.33% | **85.83%** |
| Sentiment classification | 91.67% | **92.50%** |
## 4.1 Processing Time and Monetary Cost

Both approaches were benchmarked locally using the same set of 1,000 review texts. Training was performed on the 600 labelled reviews.

| Metric | Word TF-IDF | Word + Character TF-IDF |
|---|---:|---:|
| Training time | 0.1049 seconds | 0.2504 seconds |
| Prediction time for 1,000 reviews | 0.0120 seconds | 0.0836 seconds |
| Monetary cost for 1,000 reviews | $0 | $0 |

Both approaches use local open-source Python libraries and do not require paid API calls. Therefore, their direct software/API processing cost is $0.

The combined model takes longer to train and predict because it processes both word-level and character-level features. However, it achieves better theme and sentiment accuracy, making the additional processing time a reasonable trade-off for this project.

*Note: Processing times are from one local benchmark run and may vary depending on hardware and system load. They measure prediction time separately from initial model training.*

### Analysis

The combined Word + Character TF-IDF approach achieved higher accuracy in both classification tasks.

For theme classification, accuracy improved by 2.50 percentage points.

For sentiment classification, accuracy improved by 0.83 percentage points.

These results suggest that character-level features provide additional information when processing informal customer reviews.

## 5. Final Model Selection

I selected the combined Word + Character TF-IDF approach with Logistic Regression.

It achieved the best accuracy in both evaluated tasks and can better capture variations in customer-written text.

The selected model is implemented in `reviews/classifier.py`.

## 6. Limitations and Future Improvements

The evaluation uses a relatively small dataset of approximately 600 labelled reviews. The results may vary with different train/test splits or new customer writing styles.

Future improvements could include:

- Increasing the size and diversity of the labelled dataset.
- Testing additional classification algorithms.
- Tuning model parameters using cross-validation.
- Evaluating performance on real customer reviews.
- Improving classification of less frequent categories.

## 7. Conclusion

The experiments showed that combining word-level and character-level TF-IDF features performed better than using word-level TF-IDF alone on the evaluated dataset. Therefore, the combined approach was selected for the final theme and sentiment classification system.