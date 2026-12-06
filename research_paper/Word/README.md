# Word version

`FactAgent_Bench_Paper.docx` is the capstone report exported from the LaTeX master copy in
`../Latex/`. Edit the LaTeX, not this file, and export again.

It is built with pandoc 3.9. The figures are first converted from PDF to PNG, because Word cannot
embed PDF figures, and `latex_to_docx.lua` keeps the LaTeX layout: `\paragraph` labels stay run-in
bold text, and the appendices are lettered A to C.

```bash
cd research_paper/Latex
mkdir -p /tmp/docx_fig
for f in Fig/*.pdf; do pdftoppm -png -r 200 -singlefile "$f" "/tmp/docx_fig/$(basename "$f" .pdf)"; done
pandoc FactAgent_Bench_Paper.tex -f latex -t docx --citeproc --bibliography=references.bib \
    --resource-path=/tmp/docx_fig --default-image-extension=png --number-sections \
    --lua-filter=../Word/latex_to_docx.lua -o ../Word/FactAgent_Bench_Paper.docx
```
