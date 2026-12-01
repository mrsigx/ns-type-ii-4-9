# Pressure-free and second-derivative-free non-axisymmetric Type-II Navier-Stokes exclusion at the 4/9 frontier

[![Preprint Verification Suite](https://github.com/mrsigx/ns-type-ii-4-9/actions/workflows/verify.yml/badge.svg)](https://github.com/mrsigx/ns-type-ii-4-9/actions/workflows/verify.yml)

[![Preprint Verification Suite](https://github.com/mrsigx/ns-type-ii-4-9/actions/workflows/verify.yml/badge.svg)](https://github.com/mrsigx/ns-type-ii-4-9/actions/workflows/verify.yml)

**Brandon Hacker, Null Limit Co**  
Public preprint, November 29, 2026. Version 1.0.0.

[Read the paper (PDF)](paper.pdf) · [Download the source and checker (ZIP)](paper-source.zip) · [Null Limit publication](https://nulllimit.co/publications/ns-type-ii-4-9/)

## Result

Which bounds prevent cubic velocity concentration near an isolated candidate singularity? The paper treats suitable weak solutions of the unforced three-dimensional Navier–Stokes equations without assuming axisymmetry.

For 1/2 ≤ m < 1, Proposition 3(a) shows that rescaled cubic concentration on Euler cylinders vanishes for any vector field with the stated parabolic energy, enstrophy, and weighted time-derivative bounds. Applied to suitable weak Navier–Stokes flows, it requires neither a Hessian bound nor a prescribed terminal value, including at m = 1/2.

A separate theorem dispenses with the time-derivative bound under an Euler-cylinder velocity Morrey bound and a strong critical spatial norm. It requires local L² terminal continuity at m = 1/2. At the 4/9 scaling, the weak-L<sup>12/5</sup> theorem retains the Euler-cylinder Morrey bound and requires a vanishing distributional terminal tangent. Whether a general nonzero terminal tangent can arise remains open.

## Reproduce the checks

Extract the source archive. From its root, run the command below with Python 3 and NumPy installed. The six groups check exponent identities, constants, recursions, and example scalings. The compactness and limit arguments are given in the manuscript.

```sh
python -I -B anc/verify_preprint_suite.py
```

Use assertions-enabled Python. The checker refuses -O and -OO. [File checksums](SHA256SUMS).

## Citation

Brandon Hacker. *Pressure-free and second-derivative-free non-axisymmetric Type-II Navier-Stokes exclusion at the 4/9 frontier*. Null Limit Co, 2026. Version 1.0.0. [Release record](https://github.com/mrsigx/ns-type-ii-4-9/releases/tag/v1.0.0).

## Credits

Brandon Hacker personally funded this research for Null Limit Co and directed the testing and review. He used ChatGPT (OpenAI), Claude (Anthropic), and Gemini (Google) to help develop and check the mathematical arguments and code, and to prepare the manuscript.

[Three-paper reading guide](https://nulllimit.co/publications/#fluid-preprints) · [Funded follow-up work](https://nulllimit.co/#consulting)

## License

- **Verification code (`anc/`, `.github/`):** Licensed under either [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your option.
- **Manuscript (`paper.tex`, `paper.pdf`):** Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-CC-BY-4.0).

## License

- **Verification code (`anc/`, `.github/`):** Licensed under either [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your option.
- **Manuscript (`paper.tex`, `paper.pdf`):** Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-CC-BY-4.0).
