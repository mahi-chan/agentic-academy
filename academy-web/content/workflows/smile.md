---
name: haifengl/smile
kind: repo
url: 'https://github.com/haifengl/smile'
area: Data science
addedOn: '2027-01-01'
description: Statistical Machine Intelligence & Learning Engine
tags:
  - classification
  - clustering
  - computer-algebra-system
  - computer-vision
  - data-science
whyUseful: |
  **6.4k stars** on GitHub, written mostly in Java, last updated 2026-12-31.

  Topics: `classification`, `clustering`, `computer-algebra-system`, `computer-vision`, `data-science`, `dataframe`, `deep-learning`, `genetic-algorithm`.

  Picked from the most-starred, recently active repositories in **Data science** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Maven**
  ```xml

    com.github.haifengl
    smile-core
    7.5.0

    com.github.haifengl
    smile-deep
    7.5.0

    com.github.haifengl
    smile-nlp
    7.5.0

    com.github.haifengl
    smile-plot
    7.5.0

    com.github.haifengl
    smile-yolo
    7.5.0

  ```

  > **Note:** The `com.github.haifengl:smile:7.5.0` artifact on Maven Central is a

  Full and current steps are in the [README](https://github.com/haifengl/smile#readme).
usage: |
  ```java
  import smile.classification.RandomForest;
  import smile.data.formula.Formula;
  import smile.io.Read;

  // Load data
  var data = Read.csv("src/test/resources/iris.csv");

  // Train a random forest
  var forest = RandomForest.fit(Formula.lhs("species"), data);

  // Predict
  int label = forest.predict(data.get(0));
  System.out.println("Predicted class: " + label);
  ```

  For deep learning examples, see [deep/README.md](https://github.com/haifengl/smile/blob/master/deep/README.md); for LLM and
  computer-vision examples, see [deep/LLM.md](https://github.com/haifengl/smile/blob/master/deep/LLM.md) and
  [deep/VISION.md](https://github.com/haifengl/smile/blob/master/deep/VISION.md).
  For visualization examples, see [plot/README.md](https://github.com/haifengl/smile/blob/master/plot/README.md).

  ---
---
