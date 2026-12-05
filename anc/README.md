# Reproducing the auxiliary verification suite (`verify_preprint_suite.py`)

**Funding.** I personally funded this research for Null Limit Co.

**Contributions.** I directed the testing and review of the results reported in this paper.

**AI assistance.** I used ChatGPT (OpenAI), Claude (Anthropic), and Gemini (Google) to help develop and check the mathematical arguments and code, and to prepare the manuscript.

## Scope of the software supplement

The mathematical proofs in `paper.tex` are self-contained analytical arguments. The ancillary script `anc/verify_preprint_suite.py` is an independent exact-fraction, complex-step differentiation, and Gauss-Legendre numerical check of the algebraic exponent identities, sharp versus sufficient rearrangement constants, Campanato recursions, and counterexample scalings across Propositions 1, 3, 4, and 6, Theorems 2, 5, 7, 8, and 9, and the scaling heuristics in Remark 12 (it is not a formalization of the PDE compactness or limit passages).

The exponent checks for Remark 12(3) verify the formal cutoff balances. The corresponding dissipation estimates remain unproved under the hypotheses of open problem (O3).

## Run the suite

Extract `paper-source.zip` and run from `anc/` using Python 3 with `numpy` installed and assertions enabled:

```sh
python -I -B verify_preprint_suite.py
```

A successful run executes all six check groups (five from earlier passes plus the Pass 5 refinements) and prints:

```text
PREPRINT NUMERIC CHECK SUITE PASSED: 6 groups of finite exact-rational, algebraic, and floating-point checks (does not parse .tex/.pdf or verify PDE theorems).
```

The script refuses `-O` and `-OO` optimized invocations because optimization strips `assert` statements.
