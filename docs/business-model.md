# Mathematical Business Model

## 1. Candidate Representation

Each candidate i corresponds to a recording in the verified
analytical dataset.

Let:

- p_i denote the predicted abnormal-condition probability.
- S_i denote the statistical acoustic severity.
- s_i denote normalized severity in [0,1].
- t_i denote assumed maintenance duration.
- x_i denote the binary maintenance selection decision.

Severity is derived from standardized acoustic features.
It is not a validated physical degradation measurement.

## 2. Financial Scenario

For the applicable global or pump-specific base costs:

$$
C_{f,i}=F_i(1+s_i)
$$

$$
C_{m,i}=M_i(1+\alpha s_i)
$$

Here F_i is the assumed base failure consequence,
M_i is the assumed base maintenance cost, and alpha is
the maintenance severity multiplier.

The default multiplier is 0.5.

The modeled net benefit is:

$$
B_i=p_i C_{f,i}-C_{m,i}
$$

The probability-weighted consequence is a loss proxy,
not a validated actuarial failure-loss estimate.

Pump-specific overrides apply to the corresponding
recording groups. Other groups retain global assumptions.

## 3. Maintenance Duration

Default severity bands:

| Statistical severity | Assumed duration |
|---|---:|
| S <= 3 | 2 hours |
| 3 < S <= 4.5 | 4 hours |
| 4.5 < S <= 6 | 6 hours |
| S > 6 | 8 hours |

## 4. Binary Optimization

Let K be the maximum number of selections, T the available
maintenance hours, tau the high-risk probability threshold,
and rho the required high-risk coverage fraction.

Define the high-risk set:

$$
H=\{i:p_i\geq\tau\}
$$

Minimum required high-risk selections:

$$
R=\lceil\rho |H|\rceil
$$

The centralized implementation uses decimal-string
conversion and upward rounding to avoid common binary
floating-point boundary errors.

For example, 14% of 100 candidates requires 14 selections,
not 15.

The optimization problem is:

$$
\max_x \sum_i B_i x_i
$$

Subject to:

$$
\sum_i x_i\leq K
$$

$$
\sum_i t_i x_i\leq T
$$

$$
\sum_{i\in H}x_i\geq R
$$

$$
x_i\in\{0,1\}
$$

The economic MILP omits the final risk-coverage constraint.
The risk-constrained MILP includes it.

The solver is SciPy MILP using HiGHS.

## 5. Feasibility

Necessary feasibility conditions include:

- Required high-risk selections cannot exceed K.
- Available maintenance hours must accommodate at least
  the required number of high-risk interventions.

Infeasible risk-constrained scenarios do not produce a
recommended portfolio.

Mandatory risk coverage may require selecting candidates
with negative modeled individual benefits.

## 6. Strategy Benchmarking

Five strategies are compared under the same submitted
scenario.

Percentage improvement over ML ranking is:

$$
100\frac{V_{\mathrm{strategy}}-V_{\mathrm{ML}}}
{V_{\mathrm{ML}}}
$$

The implementation treats percentage improvement as
undefined when the reference objective is nonpositive.

## 7. Risk Policy Opportunity Cost

For a feasible risk-constrained problem:

$$
OC=V_{\mathrm{economic}}-V_{\mathrm{risk}}
$$

This represents the reduction in the modeled optimum
associated with the additional risk requirement.

It is not a directly incurred financial expense.

## 8. Capacity Sensitivity

Let V(T) denote the optimal modeled benefit at capacity T,
with other scenario assumptions fixed.

For adjacent feasible tested capacities:

$$
\Delta V=V(T_2)-V(T_1)
$$

$$
\text{Incremental value per added hour}
=\frac{\Delta V}{T_2-T_1}
$$

Increasing capacity expands the feasible set. Therefore,
the optimal objective is nondecreasing across feasible
capacity levels, subject to numerical tolerance.

Because decisions are binary, the objective may contain
plateaus and discrete jumps. Diminishing marginal returns
are not guaranteed.

The incremental values are finite differences rather than
continuous LP shadow prices.

## 9. Assumptions and Limitations

- Abnormality probabilities are not validated failure
  probabilities over a specified time horizon.
- Maintenance efficacy is not independently estimated.
- Costs and durations are scenario assumptions.
- Recording-level candidates are not independent assets.
- Statistical severity is not physical degradation.
- The objective does not include detailed work-order
  sequencing, spare-parts constraints or technician skills.
- Economic conclusions require industrial validation.
