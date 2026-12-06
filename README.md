# labplan

[![PyPI](https://img.shields.io/pypi/v/labplan.svg)](https://pypi.org/project/labplan/) [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22826765-blue)](https://doi.org/10.5281/zenodo.22826765) [![tests](https://github.com/TaN-MM-Org/labplan/actions/workflows/ci.yml/badge.svg)](https://github.com/TaN-MM-Org/labplan/actions)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`labplan` is a small Python package for planning a measurement,
fitting a model to the results, and keeping a record of what was
done. It works with any instrument or experiment whose readings you
can predict with a Python function of some unknown numbers (the
parameters) and the settings you measure at. It helps with five
questions:

- **Before measuring:** can the measurements I plan pin down the
  numbers I care about, and how large will the error bars be? Which
  settings are worth the instrument time, and how many repeats do I
  need for a target error bar? How should the measurements be shared
  among the settings, judged by the joint uncertainty or by the one
  number you care about, and how close does a plan come to the best
  one possible? If two models compete, how likely is the planned
  measurement to reject the wrong one?
- **Several samples or runs that follow one law:** which numbers do
  they share, which belong to each, and does one of them drive the
  result?
- **After measuring:** what are the fitted numbers, and their error
  bars? Are the readings consistent with the model and their stated
  errors? Do the residuals wander in a pattern the model misses? What
  is the error bar of anything computed from them, such as a predicted
  reading, also when it is far from a straight line in them? How
  wide is the honest interval of a parameter when the model bends
  within its error bar (profile likelihood)? What if the reading
  errors move together, some readings are glitches, or a parameter
  has physical bounds? And,
  reading the calibration backwards, which setting produced a new
  reading, and how sure is that? What if the settings themselves have
  error bars, as when a sensor is calibrated against a reference
  instrument, perhaps with errors that move together with those of
  the readings? The readings can come straight from an instrument's
  exported text table.
- **If the model may be wrong:** how wide a band around the
  prediction still covers new measurements at a chosen rate?
- **Later:** can anyone trace what was fitted, to exactly which data,
  with which software, and when?

When a planned measurement cannot separate the parameters, the
package says so instead of returning numbers: the planner reports it,
and the fit and the design tool stop with an error message that
explains why.

## Install

```
pip install labplan
```

It needs Python 3.9 or newer and NumPy 1.22 or newer, and nothing
else. The package has no built-in units: settings, readings, error
bars and parameters are in whatever units your model uses, and
results come back in those units. Settings `x` are an `(n, d)` array,
one row per measurement; a 1-D array is read as one setting per
measurement. Parameters are in the order of `param_names`.

Units and conventions are listed in [the guide](https://github.com/TaN-MM-Org/labplan/blob/main/docs/guide.md).

## A first look

**1. Before measuring: will this design work, and how well?**

```python
import numpy as np
from labplan import Model, information

# A sensor whose reading is a straight line in the setting x:
# reading = gain * x + offset. All numbers here are illustrative.
line = Model("sensor line",
             lambda th, x: th[0] * x[:, 0] + th[1],
             param_names=("gain", "offset"),
             reference="illustrative straight-line sensor model")

x_planned = np.linspace(0.5, 5.0, 12)     # 12 planned settings
plan = information(line, theta=[2.0, 0.0], x=x_planned, sigmas=0.05)
print("identifiable:", plan["identifiable"])
for name, s in plan["sigma"].items():
    print(f"expected error bar on {name}: {s:.5f}")
```

```
identifiable: True
expected error bar on gain: 0.01022
expected error bar on offset: 0.03160
```

`theta` is your best guess of the parameters (from a datasheet or a
previous calibration); the answer is computed there. `sigmas=0.05`
says each reading will have an error bar of 0.05. Every `Model`
needs a `reference` string saying where the model comes from.

More in [the examples](https://github.com/TaN-MM-Org/labplan/blob/main/docs/examples.md).

## Where to read on

- [Examples](https://github.com/TaN-MM-Org/labplan/blob/main/docs/examples.md): 18 short examples, each with the output it prints.
- [Tutorials](https://github.com/TaN-MM-Org/labplan/blob/main/docs/tutorials.md): complete analyses, from data to a result with error bars.
- [Words, units and conventions](https://github.com/TaN-MM-Org/labplan/blob/main/docs/guide.md): the terms used here, explained in plain words, and every unit and sign convention.
- [What is in the package](https://github.com/TaN-MM-Org/labplan/blob/main/docs/reference.md): every function, grouped by task.
- [How the results are checked](https://github.com/TaN-MM-Org/labplan/blob/main/docs/checks.md): what each test compares with and how closely, and the mistakes fixed in earlier versions.
- [Limits](https://github.com/TaN-MM-Org/labplan/blob/main/docs/limits.md): when the package refuses an input and why, and what it deliberately does not do.
- [CHANGELOG](https://github.com/TaN-MM-Org/labplan/blob/main/CHANGELOG.md): what changed in each version.

## Where it comes from

Nine research packages in this organization (covering color-center
spins, squeezed light, spin-squeezed clocks, Raman maps, single-photon
emitters, superconducting detectors, band structure, semiconductor
heterostructures and photonic fabrication) each grew the same
planning-and-calibration loop for its own physics. `labplan` is that
loop extracted and generalized into one package that depends only on
NumPy.

The statistics are standard. Weighted least squares and the
information matrix are textbook material (e.g. Cox & Hinkley,
Theoretical Statistics (1974); any statistics text under
"Cramer-Rao bound"). D-optimal design follows F. Pukelsheim, Optimal
Design of Experiments, SIAM (2006), and the swap refinement the
exchange idea of V. V. Fedorov, Theory of Optimal Experiments,
Academic Press (1972). The check that best weights have a largest
variance function equal to the number of parameters is the
equivalence theorem of J. Kiefer and J. Wolfowitz, "The equivalence
of two extremum problems", Canadian Journal of Mathematics 12,
363-366 (1960). The chi-squared test computes the regularized
incomplete gamma functions (NIST Digital Library of Mathematical
Functions, chapter 8) by the series and continued fraction of W. H.
Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery,
Numerical Recipes, 3rd ed., Cambridge University Press (2007),
section 6.2; the Birge ratio is from R. T. Birge, Phys. Rev. 40, 207
(1932). `rejection_chance` uses the noncentral chi-squared
distribution as a Poisson mixture of central ones (N. L. Johnson,
S. Kotz and N. Balakrishnan, Continuous Univariate Distributions,
vol. 2, 2nd ed., Wiley (1995), chapter 29). The runs test is A. Wald and J. Wolfowitz, "On a test whether
two samples are from the same population", Ann. Math. Statist. 11,
147-162 (1940), doi:10.1214/aoms/1177731909. The straight-line case of
`inverse_predict` is the propagation-of-error formula of the
NIST/SEMATECH e-Handbook of Statistical Methods, section 2.3.6.7.3
(https://itl.nist.gov/div898/handbook/mpc/section3/mpc3673.htm). The
straight-line case of `fit_xy` is D. York et al., "Unified
equations for the slope,
intercept, and standard errors of the best straight line", Am. J.
Phys. 72, 367-375 (2004), doi:10.1119/1.1632486; its test data and
reference values are from C. A. Cantrell, "Technical Note: Review of
methods for linear least-squares fitting of data and application to
atmospheric chemistry problems", Atmos. Chem. Phys. 8, 5477-5487
(2008) (https://acp.copernicus.org/articles/8/5477/2008/), Tables 1
and 2. York's equations with a correlation between the errors of `x`
and `y`, used in the tests of `xy_correlation`, are taken from the
algorithm listed in C. M. Wehr and S. R. Saleska, "The long-solved
problem of the best-fit straight line: application to isotopic
mixing lines", Biogeosciences 14, 17-29 (2017), Appendix A
(https://bg.copernicus.org/articles/14/17/2017/), which cites York et
al. (2004), eqs. (13).
First-order propagation of uncertainty with
covariances is the "law of propagation of uncertainty" of JCGM
100:2008, Evaluation of measurement data: Guide to the expression
of uncertainty in measurement (sections 5.1.2 and 5.2). The Monte
Carlo method of `propagate_mc` is that of JCGM 101:2008, "Evaluation
of measurement data, Supplement 1 to the Guide to the expression of
uncertainty in measurement: Propagation of distributions using
a Monte Carlo method": a multivariate Gaussian input (clause 6.4.8)
and the probabilistically symmetric coverage interval between the
(1 - p)/2 and (1 + p)/2 quantiles (clauses 3.15 and 5.3.3). Split
conformal prediction follows Vovk, Gammerman and Shafer, Algorithmic
Learning in a Random World, Springer (2005); Lei et al., J. Am. Stat.
Assoc. 113, 1094 (2018); and Angelopoulos and Bates,
arXiv:2107.07511.

## Citing, support and license

If `labplan` helps your work, please cite it with the concept DOI
[10.5281/zenodo.22826765](https://doi.org/10.5281/zenodo.22826765),
which always resolves to the latest release.
[CITATION.cff](CITATION.cff) has the details.

Written and maintained by Tanvir Mahmud Mahim (Department of
Electrical and Electronic Engineering, BRAC University), who reviews
every change and takes the final decision on scope and releases.
Design questions are discussed in the open in issues and pull
requests. Usage questions and bug reports are welcome in the
[issue tracker](https://github.com/TaN-MM-Org/labplan/issues). A
docstring that leaves a unit or a convention unclear counts as a
documentation bug, not user error. The standing rule of
[CONTRIBUTING.md](CONTRIBUTING.md) binds the maintainer exactly as it
binds contributors: a change that touches the statistics arrives with
a test, and a claim arrives with its source. While the version is
below 1.0 the programming interface may still change between minor
versions; such changes are called out in the release notes.

Licensed under Apache-2.0.
