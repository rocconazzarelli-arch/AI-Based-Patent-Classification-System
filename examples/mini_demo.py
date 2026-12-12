"""The classifier of the notebook, in miniature, on patents that do not exist.

It keeps the recipe that worked best there: word and character TF-IDF, three linear models (logistic
regression, a calibrated linear SVM and a linear model trained by stochastic gradient descent), their
probabilities averaged, and one decision threshold for each label. Every abstract below is invented,
so the script shows how the method behaves and says nothing about its accuracy on real patents.

    pip install numpy scipy scikit-learn
    python examples/mini_demo.py
"""

import argparse
import json
import random
import re

import numpy as np
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

FIELDS = {
    "Batteries": ["a lithium cell with a solid electrolyte", "an anode coated with silicon particles", "a pack that balances the charge of each cell", "a separator that shuts down when it overheats", "a circuit that estimates the state of charge", "a cathode with a high energy density", "a charger that slows down near full charge"],
    "Solar": ["a photovoltaic panel with a textured surface", "a tracker that follows the sun", "a thin film that absorbs more sunlight", "an inverter connected to a string of panels", "a roof tile that generates electricity from light", "a coating that keeps dust off the panel", "a perovskite layer deposited on glass"],
    "Robotics": ["a robotic arm with six joints", "a gripper that senses the force on an object", "a mobile robot that maps a warehouse", "a controller that plans a path around obstacles", "an actuator with a compact gearbox", "a legged robot that keeps its balance", "a camera guiding the arm towards a part"],
    "Medical": ["a catheter with a flexible tip", "a wearable patch that measures the heart rate", "an implant that releases a drug slowly", "a scanner that images soft tissue", "a pump that delivers insulin to a patient", "a surgical tool with a sterile sleeve", "a sensor that detects glucose through the skin"],
    "Optics": ["a lens with a variable focal length", "a waveguide that couples light into a display", "a laser source with a narrow beam", "a mirror that corrects the wavefront", "an optical filter that passes one wavelength", "a fibre that carries several light modes", "a prism that splits the beam in two"],
    "Water": ["a membrane that removes salt from seawater", "a filter cartridge for drinking water", "a valve that detects a leak in the pipe", "a tank that collects and stores rainwater", "a reactor that treats waste water with bubbles", "a pump that lifts water from a well", "a meter that records the flow of water"],
}
OPENINGS = ["The invention relates to", "Disclosed is", "The present disclosure describes", "An apparatus is provided, comprising"]
LINKS = ["It further comprises", "In one embodiment it is combined with", "The device also includes", "It may be used together with"]
CLOSINGS = ["The arrangement reduces cost and is easy to assemble.", "The result is a longer service life.", "Fewer parts are needed than in known devices.", "The method can be applied without special training."]

#: Two abstracts written by hand, never seen in training.
UNSEEN = [
    ("Self-cleaning panel array", "A small robot moves along a row of photovoltaic panels and brushes the dust off each surface. It plans its path around obstacles and charges its lithium cell from the panel it has just cleaned."),
    ("Glucose reader for the wrist", "A laser source sends a narrow beam of light through the skin. A filter passes one wavelength to a sensor, and the glucose of the patient is measured without a needle."),
]


def clean(text):
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9\s/.\-]", " ", text.upper())).strip()


def invent(count, rng):
    """Writes abstracts by combining phrases from one or two fields."""
    texts, labels = [], []
    for _ in range(count):
        fields = rng.sample(list(FIELDS), rng.choice([1, 1, 2]))
        parts = [phrase for field in fields for phrase in rng.sample(FIELDS[field], 2)]
        rng.shuffle(parts)
        texts.append(f"{rng.choice(OPENINGS)} {parts[0]}. " + " ".join(f"{rng.choice(LINKS)} {part}." for part in parts[1:]) + f" {rng.choice(CLOSINGS)}")
        labels.append(fields)
    return texts, labels


class Ensemble:
    def __init__(self, seed=0):
        self.words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.95, stop_words="english")
        self.letters = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3)
        self.models = [
            OneVsRestClassifier(LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000)),
            OneVsRestClassifier(CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3)),
            OneVsRestClassifier(SGDClassifier(loss="log_loss", alpha=1e-4, class_weight="balanced", random_state=seed)),
        ]

    def features(self, texts):
        texts = [clean(text) for text in texts]
        return hstack([self.words.transform(texts), self.letters.transform(texts)]).tocsr()

    def fit(self, texts, labels, held_texts, held_labels):
        cleaned = [clean(text) for text in texts]
        self.words.fit(cleaned)
        self.letters.fit(cleaned)
        x = self.features(texts)
        for model in self.models:
            model.fit(x, labels)
        # One threshold per label: the one with the best F1 on the validation set.
        scores, grid = self.predict(held_texts), np.arange(0.10, 0.91, 0.05)
        f1 = np.array([[f1_score(held_labels[:, j], scores[:, j] >= t) for t in grid] for j in range(labels.shape[1])])
        self.thresholds = np.array([grid[row == row.max()].mean() for row in f1])
        return self

    def predict(self, texts):
        x = self.features(texts)
        return np.mean([model.predict_proba(x) for model in self.models], axis=0)

    def reading(self, text):
        """Probability of every label after each word: how the decision builds up."""
        pieces = text.split()
        return self.predict([" ".join(pieces[: i + 1]) for i in range(len(pieces))])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save", help="write the readings to a JSON file")
    options = parser.parse_args()
    texts, names = invent(900, random.Random(options.seed))
    binarizer = MultiLabelBinarizer(classes=list(FIELDS))
    labels = binarizer.fit_transform(names)
    train_x, held_x, train_y, held_y = train_test_split(texts, labels, test_size=0.25, random_state=options.seed)
    ensemble = Ensemble(options.seed).fit(train_x, train_y, held_x, held_y)
    print(f"{len(train_x)} invented abstracts to learn from, {len(held_x)} to set the thresholds\n")
    readings = []
    for title, text in UNSEEN:
        steps = ensemble.reading(text)
        print(f"{title}\n  {text}")
        for field, score, threshold in sorted(zip(FIELDS, steps[-1], ensemble.thresholds), key=lambda row: -row[1]):
            print(f"  {field:<10} {score:4.0%}  {'#' * round(score * 30):<30} {'yes' if score >= threshold else ''}")
        print()
        readings.append({"title": title, "words": text.split(), "labels": list(FIELDS), "steps": steps.round(4).tolist(), "thresholds": ensemble.thresholds.round(3).tolist()})
    if options.save:
        with open(options.save, "w") as file:
            json.dump(readings, file)


if __name__ == "__main__":
    main()
