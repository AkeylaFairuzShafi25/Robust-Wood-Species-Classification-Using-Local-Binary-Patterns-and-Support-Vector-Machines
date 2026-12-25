# Wood Classification Dashboard & LBP-SVM Robustness Analysis



An integrated project combining an interactive wood classification dashboard and a research pipeline for evaluating the robustness of wood image classification using Local Binary Pattern (LBP) and Support Vector Machine (SVM).



## Project Overview



This repository contains two main components:



1\. **Wood Classification Dashboard** — an interactive web application built with Streamlit for wood image classification.

2\. **LBP-SVM Robustness Analysis** — a research project investigating the robustness of wood image classification under different image quality conditions.



## Project Structure



```text

dashboard-kayu/

â”‚

â”œâ”€â”€ app.py

â”œâ”€â”€ lbp\_utils.py

â”œâ”€â”€ model\_final.joblib

â”œâ”€â”€ model\_augment.joblib

â”œâ”€â”€ requirements.txt

â”œâ”€â”€ .streamlit/

â”‚

â””â”€â”€ research/

&#x20;   â”œâ”€â”€ data/

&#x20;   â”œâ”€â”€ notebooks/

&#x20;   â”œâ”€â”€ results/

&#x20;   â”œâ”€â”€ src/

&#x20;   â”œâ”€â”€ tests/

&#x20;   â”œâ”€â”€ config.py

&#x20;   â”œâ”€â”€ run\_experiment.py

&#x20;   â”œâ”€â”€ run\_severity.py

&#x20;   â”œâ”€â”€ requirements.txt

&#x20;   â””â”€â”€ README.md

```



## 1. Wood Classification Dashboard



The dashboard provides an interactive interface for wood image classification.



**Main technologies:**

\- Python

\- Streamlit

\- OpenCV

\- scikit-image

\- scikit-learn

\- Joblib



### Run the Dashboard



Clone this repository:



```bash

git clone https://github.com/AkeylaFairuzShafi25/dashboard-kayu.git

cd dashboard-kayu

```



Install dependencies:



```bash

pip install -r requirements.txt

```



Run the application:



```bash

streamlit run app.py

```



## 2. LBP-SVM Robustness Analysis



This research evaluates the performance of wood image classification using Local Binary Pattern (LBP) feature extraction and Support Vector Machine (SVM).



The experiment investigates classification performance under different image quality conditions, including:



\- Brightness changes

\- Contrast changes

\- Gaussian blur

\- Gaussian noise

\- Resolution reduction



### Methodology



The general workflow consists of:



1\. Image preprocessing

2\. Image quality degradation

3\. LBP feature extraction

4\. Feature standardization

5\. SVM classification

6\. Model evaluation and robustness analysis



### Run the Research Pipeline



Navigate to the research directory:



```bash

cd research

```



Install research dependencies:



```bash

pip install -r requirements.txt

```



Run the main experiment:



```bash

python run\_experiment.py

```



For severity-level experiments:



```bash

python run\_severity.py

```



For additional experiment details, results, and instructions, see \[`research/README.md`](research/README.md).



## Dataset



The research uses the **Wood Species Dataset** by Panagiotis Barmpoutis.



\- Source: \[Zenodo â€“ Wood Species Dataset](https://doi.org/10.5281/zenodo.2545611)

\- Author: Panagiotis Barmpoutis

\- License: CC BY 4.0



The dataset is not included in this repository. Please refer to the research documentation for dataset setup instructions.



## Repository Organization



This repository brings together the dashboard application and the robustness research pipeline while keeping their dependencies and documentation organized separately.



## Acknowledgements



\- Original robustness research repository: \[lbp-svm-wood-robustness](https://github.com/AdityaTq/lbp-svm-wood-robustness)

\- Dataset: Panagiotis Barmpoutis â€“ Wood Species Dataset



Please refer to the research documentation for further details and contributor information.


