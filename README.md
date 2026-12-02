# Lesson 02: Multiple systems

A slow, step-by-step study course in five sittings, following Lesson 2 "Multiple systems" of John Watrous, *Basics of Quantum Information* (IBM Quantum Learning).

**Open the course:** https://setopy.github.io/qiskit-lesson02-course/

Previous lesson: [Lesson 01 course](https://setopy.github.io/qiskit-lesson01-course/). Next lesson: [Lesson 03 course](https://setopy.github.io/qiskit-lesson03-course/).

## How it works

Each sitting is one web page. It opens on step 1 only. Every step teaches one idea (intuition, diagram, definition, derivation, verification, meaning, digest) and ends with a checkpoint question. Answer it, and the next step unlocks. Answers stay folded until you open them.

Each step also has a **Code for step k** box with the Python/Qiskit code for that step and its printed output. Open it after you have answered the checkpoint.

| Sitting | Topic |
|---|---|
| 1 | Classical states of several systems: Cartesian products, ordering, independence, tensor products of vectors |
| 2 | Classical measurements and operations: marginals, conditionals, tensor products of matrices |
| 3 | Quantum states: product states, entanglement, Bell, GHZ and W states |
| 4 | Measuring quantum states: full and partial measurements, the state left behind |
| 5 | Unitary operations: U ⊗ V, SWAP, controlled-unitaries, building entanglement, and a recap |

## Running the code

`qiskit_lesson02_colab.py` holds the code for all five sittings. Paste it into one Google Colab or Jupyter cell and run it; the first line installs Qiskit.

- Each sitting's check questions are variables such as `my_3a = None`. Replace `None` with your answer (write i as `1j`) and run again.
- Each answer key is behind a switch such as `SHOW_ANSWERS_3 = False`. Set it to `True` after you have tried.

`code_sections/` holds the separate pieces the script was assembled from (`setup.py` plus one file per sitting; each sitting runs on its own after `setup.py`).

## Conventions

For two systems X (left) and Y (right), |x y⟩ = |x⟩ ⊗ |y⟩. In Qiskit the right-hand system Y is qubit 0 and X is qubit 1; for bits the basis index of |x y⟩ is 2x + y.

## Source

Personal study notes written in our own words, based on J. Watrous, *Basics of Quantum Information*, Lesson 2 "Multiple systems", IBM Quantum Learning. See the original course for the authoritative text.
