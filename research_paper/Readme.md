# Research paper

*Orchestrate or Train? Factual Consistency of Small Open-Weight Language Models under Multi-Agent
Topologies and Reinforcement Learning.* Sameer Batra, Kartik Pruthi, Siddhanth Saxena and Amir
Jafari, The George Washington University.

| Folder | Contents |
| --- | --- |
| `Latex/` | Capstone report on the course template, with every table, the appendices (run IDs, T6 details, prompts) and the built PDF, `FactAgent_Bench_Paper.pdf`. The master copy. |
| `Latex_CL/` | Journal version on the official *Computational Linguistics* template (`clv2025.cls`), under review. Built PDF: `main.pdf`. |
| `Word/` | The capstone report exported to Word (`FactAgent_Bench_Paper.docx`), and how to export it again. |

## Building the PDFs

Needs a TeX Live installation with `latexmk`.

```bash
cd research_paper/Latex && latexmk -pdf FactAgent_Bench_Paper.tex
```

```bash
cd research_paper/Latex_CL && latexmk -pdf main.tex
```

## Where the numbers come from

Every number in the paper comes from a run folder, `results/<run_id>/`, in this repository.
Appendix A of each version lists the run IDs behind every table, and the top-level `README.md`
shows how to rebuild each table from those runs.
