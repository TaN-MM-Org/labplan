# Tutorials

Three complete scripts in [`examples/`](../examples/) go from raw data
(simulated with a fixed seed, so the output is repeatable) to a final
result with error bars. Each runs in well under a second, and a test
checks that it still prints exactly what is shown here.

[`tutorial_calibration_curve.py`](../examples/tutorial_calibration_curve.py)
calibrates an illustrative pressure sensor with a curved response
(`V = c0 + c1 P + c2 P^2`, 11 reference pressures from 0 to 100 kPa),
plans how well an unknown will be read before calibrating, checks the
calibration with chi-squared and the runs test, and then reads an
unknown (5 readings, true pressure 50 kPa) off the curve:

```
planned error bar at 50 kPa from one reading: 0.0161 kPa
fitted c0 = 0.09988 +/- 0.00046 V
fitted c1 = 0.039960 +/- 2.1e-05 V/kPa
fitted c2 = 9.9567e-06 +/- 2e-07 V/kPa^2
chi2 = 6.93 for 8 degrees of freedom, p = 0.544
runs of residual signs: 8 (expected 6.5), p = 0.911
unknown: mean reading 2.12274 V +/- 0.00027 V (5 readings)
pressure = 49.9988 +/- 0.0094 kPa
  from the reading noise:       0.0066 kPa
  from the calibration curve:   0.0067 kPa
```

[`tutorial_decay_on_background.py`](../examples/tutorial_decay_on_background.py)
measures a 10 mV decay with a time constant near 1 ns on a steady 1 V
level, in seconds and volts. It plans how many traces to average for
an error bar of 10 ps on the time constant, fits the averaged trace,
checks the fit and reports the decay rate `1/tau` with its error bar.
labplan 0.3.0 refused this model at the natural first guess
`tau = 1e-9` s (see Corrections):

```
planned error bar on tau from one trace: 3.57e-11 s
traces to average for tau +/- 1e-11 s: 13
A   = 0.0101 +/- 5.9e-05 V
tau = 9.9383e-10 +/- 9.8e-12 s
B   = 0.999993 +/- 1.3e-05 V
chi2 = 150.0 for 197 degrees of freedom, p = 0.995
runs of residual signs: 105 (expected 101.0), p = 0.740
decay rate 1/tau = 1.006e+09 +/- 9.9e+06 1/s
```

[`tutorial_errors_in_both.py`](../examples/tutorial_errors_in_both.py)
(new in 0.5.0) calibrates an illustrative temperature sensor
(`V = c0 + c1 T`, about 4 mV/K) against a reference thermometer whose
15 readings have error bars of 0.05 K, as large in effect as the
sensor's own 0.2 mV. Fitted as if the reference were exact, the error
bars are too small by a factor of about 1.4 and chi2 is too large
(on average twice its degrees of freedom); `fit_xy` counts both
errors. The script then reads an unknown (5 readings, true
temperature 50 degC) off the calibration:

```
reference points: 15, from 10.0 to 80.0 degC
x exact:   c1 = 4.0003 +/- 0.0024 mV/K, chi2 = 20.8 for 13 dof, p = 0.076
x and y:   c1 = 4.0004 +/- 0.0034 mV/K, chi2 = 10.4 for 13 dof, p = 0.66
reference temperatures moved by 0.59 error bars (rms), at most 1.25
unknown: mean reading 212.051 mV +/- 0.089 mV (5 readings)
temperature = 50.013 +/- 0.029 degC
  from the reading noise:   0.022 degC
  from the calibration:     0.019 degC
```

In this run the first chi2 (p = 0.076) would not by itself have raised
an alarm; the error bars would still have been too small. Knowing the
reference's error bar, and fitting with it, is what fixes them.
