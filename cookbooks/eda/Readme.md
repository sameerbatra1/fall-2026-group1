# Exploratory data analysis

`run_eda.py` profiles the full test splits of **XSum** and **CNN/DailyMail**: the properties that
decide how hard factual consistency is on each dataset. The paper's Data Analysis section reports
these results (its data-integrity, length and abstractiveness tables).

```bash
python cookbooks/eda/run_eda.py --dataset xsum    # or cnndm, or all
```

It downloads the dataset from Hugging Face, needs no GPU, and writes 17 figures per dataset to
`fig/<dataset>/`, each as SVG, PDF and PNG:

| Figures | What they show |
| --- | --- |
| `01` | Data integrity: empty texts, duplicates, summaries longer than their document, test documents also in the training split |
| `02`–`06` | Document and summary lengths, and the summary's length as a share of the document's |
| `07`–`11` | Abstractiveness: novel n-grams, extractive coverage and density |
| `12`–`16` | Outliers: the most extreme examples on each measure |
| `17` | Lead bias: the share of summary words found in the opening of the document |

The figures in `fig/` are already generated, so nothing needs to be rerun.
