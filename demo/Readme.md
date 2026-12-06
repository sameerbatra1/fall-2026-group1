# Demo

| File | What it is |
| --- | --- |
| `index.html` | Interactive walkthrough: follow one XSum article through T0, T1 Self-Refine and T2 Critique-Revise, call by call |
| `fig/demo_data.js` | The data the walkthrough shows, built from the run records |
| `fig/video.mp4` | One-minute showcase video of the project |
| `fig/demo.gif` | The same video as a GIF, shown at the top of the main `README.md` |
| `build_demo_data.py` | Rebuilds `fig/demo_data.js` from `results/` |

## Run the walkthrough

Open `demo/index.html` in a browser. It works offline and needs no server or install. Pick an
article, a backbone and a seed, then step through with **Next** or the arrow keys: the article,
T0's single call, every T1 call (the exact prompt the model read and its reply), T2's final
summary, and the MiniCheck scores side by side.

Nothing is generated live. Every prompt, reply and score is read word for word from the
`results/<run_id>/` folders of the paper's XSum runs.

## Rebuild the data

Needs the project environment from the main `README.md`. The full command, with the articles and
run IDs used, is in the docstring of `build_demo_data.py`:

```bash
python -I demo/build_demo_data.py --out demo/fig/demo_data.js --articles <xsum ids> \
    --sample-config src/configs/data/tier1_xsum_sample.yaml results/<run_id> [results/<run_id> ...]
```
