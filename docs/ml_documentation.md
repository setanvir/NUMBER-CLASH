# Machine learning notes

## Regression
The regression target is the selected secret number. Input features describe only the current game state: valid bounds, prior guess, prior feedback encoding, attempt count, interval width, relative midpoint position, and prior guess delta. Five estimators are fitted: KNN, Decision Tree, Random Forest, Linear Regression, and Ridge.

## Classification
The classification target is the player's next guess direction relative to the current interval midpoint: `LOWER_HALF` or `UPPER_HALF`. Three classifiers are fitted: Logistic Regression, SVM, and Gaussian Naive Bayes. A personalized prediction is only shown after enough labeled decisions from the same player name have been collected across multiple sessions.

## Evaluation
Synthetic sessions use a fixed random seed. `GroupShuffleSplit` holds out complete sessions. Regression reports MAE, RMSE, R², and exact-number rate. Classification reports accuracy, precision, recall, F1, and confusion matrices.

## Limitations
KNN and other regression models generate candidate guesses; logical range constraints and a midpoint fallback preserve game validity. Binary search is a mathematically strong baseline and can outperform the learned models. Synthetic holdout metrics are not a guarantee of performance against a particular human.
