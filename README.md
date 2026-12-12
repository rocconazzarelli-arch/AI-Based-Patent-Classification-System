<picture><source media="(prefers-color-scheme: dark)" srcset="docs/cover-dark.svg"><img src="docs/cover-light.svg" alt="An invented patent abstract is read, its important words light up, and each technical field gets a probability; those above the threshold are assigned" width="100%"></picture>

# AI-Based Patent Classification

Reads the text of a patent and assigns the technical fields it belongs to. A patent can belong to several fields at
once, so this is a **multi-label** problem, with few examples for some labels and many for others.

The animation shows the miniature version below, on an abstract written for this page.

## Try it

`examples/mini_demo.py` keeps the recipe that worked best and runs it in a few seconds on **invented abstracts**. It
shows how the method behaves; it says nothing about its accuracy on real patents.

```bash
pip install numpy scipy scikit-learn
python examples/mini_demo.py
```

```text
Self-cleaning panel array
  A small robot moves along a row of photovoltaic panels and brushes the dust off each surface. It plans its
  path around obstacles and charges its lithium cell from the panel it has just cleaned.
  Solar       82%  #########################      yes
  Robotics    67%  ####################           yes
  Batteries   32%  ##########
  Water        3%  #
  Medical      2%  #
  Optics       1%
```

## How it works

```mermaid
flowchart LR
    A[Title, abstract,<br>claims] --> B[Word TF-IDF]
    A --> C[Character TF-IDF]
    B --> D[Logistic regression]
    B --> E[Calibrated linear SVM]
    B --> F[Linear model with SGD]
    C --> D
    C --> E
    C --> F
    D --> G[Average of the<br>probabilities]
    E --> G
    F --> G
    G --> H[One threshold<br>per label]
    H --> I[Labels]
```

1. **Words and characters.** Word TF-IDF captures the vocabulary. Character TF-IDF recognises word forms, compounds and
   spelling variants, common in patent language.
2. **Three linear models.** Each looks at the same text with a different loss. Averaging their probabilities is steadier
   than any one of them.
3. **One threshold per label.** Rare labels need a lower bar than common ones. Each threshold is chosen on a validation
   set, to favour finding the relevant patents.

The notebook also trains neural networks and sentence embeddings on the same task, compares them, and tries many
combinations of text fields.

| Path | Contents |
|---|---|
| `AI-based Patent Classification System.ipynb` | The full study: data preparation, neural networks, linear ensembles, comparison |
| `examples/mini_demo.py` | The best recipe in miniature, on invented data |

## Author

Rocco Nazzarelli, MSc student in Computer Science and Engineering (Artificial Intelligence) at Politecnico di Milano.
