"""T6 weight editing: Claude edits a backbone's weights directly, with no gradient step (D-200).

The harness (``harness.py``) imports the Bedrock client, vLLM serving and the scorer metrics, so
the package does not import it on start-up; ``src/run_weightedit.py`` and the tests import it
directly. The submodules hold one piece each: the sandboxed kernel (``sandbox.py``,
``kernel_worker.py``), forward passes (``forward.py``), the run's weight files (``edits.py``), the
editor client (``editor.py``), its prompts (``prompts.py``) and the leak check (``leaks.py``).
"""
