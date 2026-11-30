"""From-scratch Naive Bayes Classifier supporting mixed nominal & numeric features.

Zero external dependencies: relies solely on Python's standard library (`math`,
`statistics`). Supports both Gaussian density estimation and equal-width
histogram discretization with Laplace smoothing for continuous features.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Sequence


class naive_bayes:
    """Mixed-feature Naive Bayes classifier (Gaussian PDF or equal-width binning)."""

    def __init__(self) -> None:
        self.training_data: List[List[Any]] = []
        self.testing_data: List[List[Any]] = []
        self.classes: List[str] = []
        self.numAttributes: int = -1
        self.attrValues: Dict[str, List[str]] = {}
        self.attributes: List[str] = []
        self.target_name: str = "class"
        self.prediction: List[float] = []
        # Method for continuous features: 'gaussian' or 'discretize'
        self.continuousProcessing: str = "gaussian"
        self.numBins: int = 1000

    def load_dataset(
        self,
        names_path: str,
        train_path: str,
        test_path: str | None = None,
        delimiter: str = " ",
    ) -> None:
        """Load feature schema, training rows, and optional testing rows."""
        self.training_data = []
        self.testing_data = []
        self.attrValues = {}
        with open(names_path, "r") as f:
            classes = f.readline()
            self.classes = [x.strip() for x in classes.split(",") if x.strip()]
            for line in f:
                if ":" not in line:
                    continue
                attribute, values = [x.strip() for x in line.split(":", 1)]
                self.attrValues[attribute] = [x.strip() for x in values.split(",") if x.strip()]
        self.attributes = list(self.attrValues.keys())
        self.numAttributes = len(self.attributes)

        with open(train_path, "r") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                row = [x.strip() for x in s.split(delimiter) if x.strip()]
                if len(row) == self.numAttributes + 1:
                    self.training_data.append(row)

        if test_path is not None:
            with open(test_path, "r") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    row = [x.strip() for x in s.split(delimiter) if x.strip()]
                    if len(row) == self.numAttributes + 1:
                        self.testing_data.append(row)

        self.preprocessData()

    def preprocessData(self) -> None:
        """Convert continuous feature values to float in-place."""
        for index in range(len(self.training_data)):
            for attr_index in range(self.numAttributes):
                if not self.isAttrDiscrete(self.attributes[attr_index]):
                    self.training_data[index][attr_index] = float(self.training_data[index][attr_index])
        for index in range(len(self.testing_data)):
            for attr_index in range(self.numAttributes):
                if not self.isAttrDiscrete(self.attributes[attr_index]):
                    self.testing_data[index][attr_index] = float(self.testing_data[index][attr_index])

    def isAttrDiscrete(self, attribute: str) -> bool:
        """Return True if feature is nominal/discrete, False if continuous."""
        if attribute not in self.attributes:
            raise ValueError("Attribute not listed")
        return not (len(self.attrValues[attribute]) == 1 and self.attrValues[attribute][0] == "continuous")

    def predictProbility(self) -> List[float]:
        """Compute posterior probability P(Y = positive_class | x) for all testing rows."""
        self.prediction = [self.posteriorProb(testing_row) for testing_row in self.testing_data]
        return self.prediction

    def predict_proba(self, rows: Sequence[Sequence[Any]] | None = None) -> List[float]:
        """Pythonic alias for `predictProbility`."""
        target = self.testing_data if rows is None else rows
        return [self.posteriorProb(row) for row in target]

    def posteriorProb(self, testing_row: Sequence[Any]) -> float:
        """Compute posterior probability P(Y = classes[-1] | x) for one sample."""
        S = len(self.training_data)
        p_of_y = [0.0 for _ in self.classes]
        for row in self.training_data:
            classIndex = self.classes.index(row[-1])
            p_of_y[classIndex] += 1.0
        p_of_y = [x / S for x in p_of_y]
        likelihood = list(p_of_y)
        for i in range(len(self.classes)):
            for j in range(self.numAttributes):
                likelihood[i] *= self.condiProb(testing_row[j], self.attributes[j], self.classes[i])
        denom = math.fsum(likelihood)
        if denom == 0.0:
            return p_of_y[-1]
        return likelihood[-1] / denom

    def condiProb(self, curAttributevalue: Any, curAttributes: str, curClasses: str) -> float:
        """Compute class-conditional likelihood P(X_j = x_j | Y = c)."""
        indexOfAttribute = self.attributes.index(curAttributes)
        curData = [row for row in self.training_data if row[-1] == curClasses]

        if self.isAttrDiscrete(curAttributes):
            count_x = sum(1 for row in curData if row[indexOfAttribute] == curAttributevalue)
            return (count_x + 1) / (len(curData) + len(self.attrValues[curAttributes]))

        if self.continuousProcessing == "gaussian":
            val = float(curAttributevalue)
            samples = [float(row[indexOfAttribute]) for row in curData]
            mu = statistics.mean(samples)
            sig = statistics.stdev(samples) if len(samples) > 1 else 1e-6
            sig = max(sig, 1e-9)
            return (1.0 / math.sqrt(2.0 * math.pi * sig ** 2)) * math.exp(-((val - mu) ** 2) / (2.0 * sig ** 2))

        # Equal-width discretization with Laplace smoothing
        val = float(curAttributevalue)
        all_vals = [float(row[indexOfAttribute]) for row in self.training_data]
        lower_bound = math.floor(min(all_vals))
        upper_bound = math.ceil(max(all_vals))
        span = max(upper_bound - lower_bound, 1e-9)
        h = span / self.numBins
        bin_idx = max(1, min(self.numBins, math.ceil((val - lower_bound) / h)))
        lo = lower_bound + (bin_idx - 1) * h
        hi = lower_bound + bin_idx * h
        count_x = sum(1 for row in curData if lo <= float(row[indexOfAttribute]) < hi)
        return (count_x + 1) / (len(curData) + self.numBins)

    def evaluate(self, threshold: float = 0.5) -> Dict[str, Any]:
        """Evaluate predictions on `self.testing_data` and return classification metrics."""
        if len(self.prediction) != len(self.testing_data):
            self.predictProbility()
        pos_label = self.classes[-1]
        y_true = [1 if row[-1] == pos_label else 0 for row in self.testing_data]
        y_prob = list(self.prediction)
        y_pred = [1 if p > threshold else 0 for p in y_prob]

        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
        tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

        acc = (tp + tn) / max(len(y_true), 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)

        # Compute exact ROC-AUC via pairwise concordance (Mann-Whitney U)
        pos_scores = [p for yt, p in zip(y_true, y_prob) if yt == 1]
        neg_scores = [p for yt, p in zip(y_true, y_prob) if yt == 0]
        if pos_scores and neg_scores:
            wins = 0.0
            for ps in pos_scores:
                for ns in neg_scores:
                    if ps > ns:
                        wins += 1.0
                    elif ps == ns:
                        wins += 0.5
            auc = wins / (len(pos_scores) * len(neg_scores))
        else:
            auc = float("nan")

        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": auc,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "y_true": y_true,
            "y_prob": y_prob,
            "y_pred": y_pred,
        }

    def printPrediction(self) -> None:
        for index, prob in enumerate(self.prediction, start=1):
            label = "Heart disease" if prob > 0.5 else "No heart disease"
            print(f"No.{index} testing case: P(Y=heart disease)={prob:.6f}     Prediction: {label}")
