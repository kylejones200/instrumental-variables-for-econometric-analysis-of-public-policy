# Instrumental Variables for Econometric Analysis of Public Policy

Published: draft
Medium: [https://medium.com/@kyle-t-jones/instrumental-variables-for-econometric-analysis-of-public-policy-729956225201](https://medium.com/@kyle-t-jones/instrumental-variables-for-econometric-analysis-of-public-policy-729956225201)

## Business context

Instrumental variables (IV) solve one of the most challenging problems in econometric analysis: endogeneity. Endogeneity occurs when an explanatory variable correlates with the error term, leading to biased and inconsistent estimates. In public policy analysis, endogeneity often arises from reverse causality, omitted variables, or measurement errors. For example, public sentiment may influence policy decisions, but policy decisions also shape public sentiment. Instrumental variables break this cycle, isolating the exogenous variation needed for accurate causal inference.

Endogeneity undermines the reliability of ordinary least squares (OLS) estimates. It violates the assumption of exogeneity, which requires the error term to be uncorrelated with the explanatory variables. When this assumption fails, OLS produces biased and inconsistent estimates, leading to misleading policy conclusions.

Consider the relationship between education and earnings. Education influences earnings, but higher-earning families can afford better education. This creates reverse causality, where the dependent variable (earnings) influences the independent variable (education). OLS cannot separate these effects, leading to biased estimates.

## About

Place the code for this article in this repository.
The original article export is saved as `article.md`.

## Files

Add your `.ipynb`, `.py`, `.yaml`, `.js`, `.ts`, or other project files here.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).