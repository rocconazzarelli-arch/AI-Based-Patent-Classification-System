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

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/how-dark.svg"><img src="docs/how-light.svg" alt="A patent abstract is split into words and into short runs of letters; three models give each field a probability, the three are averaged, and Solar and Robotics end past the middle" width="100%"></picture>

These are the real scores of the miniature version, whose line is at 50% for every field. In the full study each field
has its own line, chosen on a validation set, because rare fields need a lower bar than common ones. Averaging three models
trained with different losses is steadier than trusting any one of them.

The notebook also trains neural networks and sentence embeddings on the same task, compares them, and tries many
combinations of text fields.

| Path | Contents |
|---|---|
| `AI-based Patent Classification System.ipynb` | The full study: data preparation, neural networks, linear ensembles, comparison |
| `examples/mini_demo.py` | The best recipe in miniature, on invented data |

## Author

Rocco Nazzarelli, MSc student in Computer Science and Engineering (Artificial Intelligence) at Politecnico di Milano.
