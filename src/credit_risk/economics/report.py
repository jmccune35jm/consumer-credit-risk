"""Render ``reports/economic_decisions.md`` from the executed Phase 6 artifacts.

The text is data driven. Derivations and definitions are fixed prose. Every empirical number,
count and qualitative direction is read from the result dictionary, so the report cannot
disagree with ``economic_decisions.json``. Sentences that state a direction are produced from
the signs and intervals actually observed.
"""

from __future__ import annotations

from collections.abc import Sequence

from credit_risk.economics.report_format import (
    est,
    excludes_zero,
    num,
    pct,
    table,
)

Result = dict[str, object]

PRIMARY_POLICY = "rf_economic"
RF_ALTERNATIVES = (
    "alt::random_forest/mixed/logistic",
    "alt::random_forest/mixed/beta",
    "alt::random_forest/rfoof/logistic",
    "alt::random_forest/rfoof/beta",
)
SHIFTS = ("shift::-0.25", "shift::-0.10", "shift::+0.10", "shift::+0.25")


def _label(row: dict[str, object]) -> str:
    return str(row["label"])


def _rows(result: Result, key: str) -> list[dict[str, object]]:
    block = result[key]
    rows = block["rows"] if isinstance(block, dict) else block  # type: ignore[index]
    return list(rows)  # type: ignore[arg-type]


def _scenarios(result: Result) -> list[dict[str, object]]:
    return list(result["scenarios"])  # type: ignore[arg-type]


def _policy(scenario: dict[str, object], name: str) -> dict[str, object]:
    return scenario["policies"][name]  # type: ignore[index,return-value]


def _bench(scenario: dict[str, object], name: str, kind: str = "realized") -> dict[str, object]:
    return scenario["primary_vs_benchmarks"][name][kind]  # type: ignore[index,return-value]


MODEL_NAMES = {"random_forest": "Random forest", "logistic_benchmark": "Logit (isotonic)"}


def _model_name(key: object) -> str:
    return MODEL_NAMES.get(str(key), str(key))


def _join(items: Sequence[str]) -> str:
    items = list(items)
    if not items:
        return "none"
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------------------------------------
# Fixed derivations
# ---------------------------------------------------------------------------------------------

FRAMEWORK = r"""
### 3.1 Cost matrix and the conditional expected cost

Each account receives one of two hypothetical policy actions, **accept** (leave the account
open on current terms) or **reject** (close or decline to extend it). Costs are scenario inputs,
not estimates. They are not a loss given default, an exposure at default, an income, or a profit,
because the data contain none of those quantities.

| | Does not default (\(Y=0\)) | Defaults (\(Y=1\)) |
| --- | --- | --- |
| Accept | \(0\) | \(L\) |
| Reject | \(C\) | \(0\) |

\(L>0\) is the cost of accepting an account that defaults and \(C>0\) the cost of rejecting an
account that would not have defaulted. Only the ratio \(L:C\) matters for the decision. Costs in
this report use \(C=1\), so a policy's cost per account is in units of \(C\).

For an account with default probability \(p=P(Y=1\mid x)\):

\[
E[\text{cost}\mid \text{accept},x]=pL,\qquad E[\text{cost}\mid \text{reject},x]=(1-p)C .
\]

### 3.2 The Bayes rule

Accepting has the smaller expected cost exactly when \(pL\le(1-p)C\), that is, when

\[
p \le t=\frac{C}{L+C}.
\]

The incremental expected cost of accepting instead of rejecting is \(\delta(p)=pL-(1-p)C=p(L+C)-C\).
It is strictly increasing in \(p\) and equals zero at \(p=t\). The rule therefore minimizes
expected cost account by account, and hence in total, for any set of accounts. Ties
(\(p=t\) exactly) are accepted in this study, a convention that was fixed in advance and affects
no result unless an account sits exactly on the threshold. At \(L=C\) the threshold is exactly
\(1/2\), the conventional classification cutoff. For \(L>C\) the threshold falls below one half
(the rule is more cautious) and for \(L<C\) it rises above one half.

**Assumptions.** The rule is optimal under: (i) risk neutrality, so only expected cost matters;
(ii) correct probabilities, \(p\) is the true conditional default probability; (iii) constant
costs, \(L\) and \(C\) do not vary by account; (iv) no portfolio dependence, accounts do not
interact through capacity, concentration, correlation or funding; (v) the action does not change
the account's outcome, which is why the realized cost of an action on an existing cardholder can
be evaluated from the observed outcome. None of these holds exactly. In particular the
probabilities are estimates (Phase 5 showed they are approximately but not exactly calibrated),
and the 2005 Taiwanese data contain no information on balances, recoveries or revenue. No causal
claim is made: the actions are hypothetical and the study evaluates how a decision rule would
have scored against observed outcomes, not what would have happened had the action been taken.

### 3.3 Estimated probabilities and the cost of error

If the rule is applied to an estimate \(\hat p\) instead of \(p\), a decision is wrong only when
\(\hat p\) and \(p\) lie on opposite sides of \(t\), and the excess expected cost of such a
decision is \(|\delta(p)|=(L+C)\,|p-t|\). The total excess cost is therefore

\[
\text{regret}=(L+C)\;E\!\left[\,|p-t|\;\mathbf 1\{\hat p\le t<p\ \text{or}\ p\le t<\hat p\}\right].
\]

Two effects pull in opposite directions, and neither one alone locates the cost of error.

- **Susceptibility.** An account is misclassified only if the error is large enough to carry
  \(\hat p\) across \(t\). Accounts near \(t\) are therefore the most susceptible to small probability
  perturbations: a small error flips them, while an account far from \(t\) is unaffected unless the error
  is large.
- **Severity.** Each wrong decision costs \((L+C)\,|p-t|\), so an incorrect decision far from \(t\) has a
  larger excess expected cost than one near \(t\). A flip of an account that sits exactly at \(t\) costs
  nothing.

Which accounts dominate the total depends on the distribution of the errors \(\hat p-p\) and on the density of
\(p\) around \(t\). If the errors are small, only near-threshold accounts can flip and each flip is cheap. If
the errors are large or biased in some region (a tail, a subgroup), accounts farther from \(t\) flip and cost
more each. A calibration error that does not move any account across \(t\) costs nothing. This is why global
calibration is not enough, and why the report examines calibration in the accepted set, near the threshold and in
the tails.

A shift of the log odds by \(\Delta\) is exactly equivalent to rescaling the cost ratio. Accept
if \(\operatorname{odds}(p)\,e^{\Delta}\le C/L\), which is the same as
\(\operatorname{odds}(p)\le C/(Le^{\Delta})\), the Bayes rule for a loss \(Le^{\Delta}\). The
shift sensitivity in section 10 can therefore be read as sensitivity to the unobservable cost ratio.
"""

H4_DERIVATION = r"""
**Mathematical statement.** The conventional rule accepts \(A_{1/2}=\{p\le 1/2\}\) and the
economic rule accepts \(A_t=\{p\le t\}\). Their symmetric difference is

\[
A_{1/2}\,\triangle\,A_t=\{\min(t,\tfrac12)<p\le\max(t,\tfrac12)\},
\]

so one set contains the other and the number of changed decisions is the number of accounts whose
probability lies between \(t\) and \(1/2\). The difference is empty if and only if \(t=1/2\), that
is \(L=C\). For \(L>C\) every changed account is accepted by the conventional rule and rejected by
the economic rule. For \(L<C\) the direction reverses.

The direction of the realized saving depends on the direction of the move, and it reverses when
\(L<C\). Let the changed set contain \(m\) accounts of which \(d\) default, so the observed default rate
is \(d/m\).

- **\(L>C\) (\(t<\tfrac12\)): accept to reject.** One account changes cost by \(C\,(1-y)-L\,y\), which is a
  saving exactly when the account defaults. Over the set the change is \(C(m-d)-Ld\), a saving if and only if
  \(d/m>t\).
- **\(L<C\) (\(t>\tfrac12\)): reject to accept.** One account changes cost by \(L\,y-C\,(1-y)\), which is a
  saving exactly when the account does not default. Over the set the change is \(Ld-C(m-d)\), a saving if and
  only if \(d/m<t\).
- **\(L=C\):** the set is empty.

The break-even rate is \(t=C/(L+C)\) in both cases. Comparing the observed default rate among the changed
accounts with \(t\) is a direct empirical check of whether the realized saving is plausible given the
outcomes of the accounts that change, and the comparison points the other way at \(L<C\).
"""

VALUE_DERIVATION = r"""
Let \(\pi\) denote the default rate used by the uninformed policy. With no account-level
information the best policy accepts everyone or rejects everyone, so the expected cost of the
best constant policy is

\[
R_0=\min(\pi L,\,(1-\pi)C).
\]

With the probabilities, the expected cost of the Bayes policy is

\[
R_1=E\big[\min(pL,\,(1-p)C)\big],
\]

and the value of the predictive information is \(V=R_0-R_1\).

**Nonnegativity.** The function \(q\mapsto\min(qL,(1-q)C)\) is concave. If the probabilities are
coherent, \(E[p]=\pi\), Jensen's inequality gives \(R_1\le R_0\), so \(V\ge0\). The model-implied
value computed here uses the model's own mean probability as \(\pi\), so it is nonnegative by
construction and is not evidence that the model helps. Information cannot be worth more than
removing the whole constant-policy cost, \(V\le R_0\), because a perfect predictor would cost
zero. \(V\) is zero at extreme cost ratios, where the best action is the same for every account,
and largest near the ratio at which the constant policy is indifferent, \(L/C=(1-\pi)/\pi\).

The **realized** value is different. It is the observed cost of the development-selected constant
policy minus the observed cost of the model policy on the validation accounts. It uses real
outcomes, it is not forced to be nonnegative, and it can be negative when the model's decisions
are worse than the constant policy on this sample. The two quantities answer different questions
and are reported separately.
"""

CAPACITY_DERIVATION = r"""
Suppose at most \(K\) accounts can be accepted (a **maximum capacity**). Because accepting account
\(i\) adds the separable cost \(\delta_i=p_i(L+C)-C\) relative to rejecting it, the problem

\[
\min_{a\in\{0,1\}^n}\sum_i a_i\,\delta_i\quad\text{subject to}\quad \sum_i a_i\le K
\]

is solved by accepting the \(\min(K,m)\) accounts with the smallest probability, where
\(m=\#\{p_i\le t\}\) is the number with \(\delta_i\le0\). Accounts with \(\delta_i>0\) are never
accepted to fill capacity, so a maximum is never filled with accounts that increase expected cost.
Ascending-probability order is optimal under four conditions: an additive objective, constant
costs, one unit of capacity per account, and probabilities taken as given. If any fails (for
example, balances differ so accounts use different capacity, or defaults are correlated), the
optimal ranking would be different, for instance by \(\delta_i\) per unit of capacity used.

**Shadow price of the continuous relaxation.** Relax \(a_i\in\{0,1\}\) to \(0\le a_i\le1\) and let
\(\delta_{(1)}\le\delta_{(2)}\le\cdots\) be the sorted incremental costs. The optimal value is
\(V(K)=\sum_{j\le\min(K,m)}\delta_{(j)}\), a convex piecewise-linear function of \(K\) whose slope changes at
each integer. The dual price of the capacity constraint is nonnegative. It is zero when the constraint is slack
(\(K>m\)), and at an integer \(K\le m\) it is an interval,

\[
\mu\in\big[\max(0,\,-\delta_{(K+1)}),\;-\delta_{(K)}\big],\qquad -\delta_{(K)}=C-p_{(K)}(L+C),
\]

where every \(\mu\) in the interval gives the same accepted set, through the stricter cutoff
\(p\le t-\mu/(L+C)\). The table reports the upper endpoint \(-\delta_{(K)}\) as the "shadow price". That is the
cost saved by the marginal *accepted* account, and equivalently what is lost if the capacity shrinks by one. It
is **not** the discrete value of *expanding* capacity.

**Discrete marginal value of capacity.** Adding one unit of capacity admits the next eligible account, with
probability \(p_{(K+1)}\), and changes the expected cost by \(\delta_{(K+1)}\). The value of the expansion is
\(\max(0,-\delta_{(K+1)})=\max(0,\,C-p_{(K+1)}(L+C))\), which depends on the next account, is at most the
shadow price above, and is zero once no further account has \(p\le t\). The two quantities coincide only when
\(p_{(K+1)}=p_{(K)}\). The marginal accepted account has probability \(p_{(K)}\), and the cost ratio at which it
would be indifferent is \((1-p_{(K)})/p_{(K)}\).

A **mandatory quota** (exactly \(K\) accounts accepted) is a different problem. If \(K>m\), the
quota forces accounts with \(\delta_i>0\) into the accepted set and expected cost rises. Both are
reported, and are labeled, in section 9.

**Ties and determinism.** Equal probabilities, which are common for the isotonic benchmark
(a step function), are ordered by a stable ascending sort on the probability with ties broken by
row position, a rule that depends only on the data order and not on outcomes. If the capacity
boundary splits a tied group, which members are accepted is arbitrary. The report therefore
gives both the cost under the deterministic rule and the cost under random filling of the split
group (the tie-neutral expected cost).
"""


# ---------------------------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------------------------


def _status(result: Result) -> str:
    protocol = result["protocol"]
    integrity = result["integrity"]
    inputs = result["inputs"]
    alignment = result["inputs"]["alignment"]  # type: ignore[index]
    git = integrity["git"]  # type: ignore[index]
    rows = [
        (
            "Approved checkpoint",
            f"`{git['approved_checkpoint']}` (ancestor of HEAD: {git['checkpoint_is_ancestor_of_head']})",
        ),  # type: ignore[index]
        ("Workbook SHA-256", f"`{integrity['workbook_sha256']}`"),  # type: ignore[index]
        ("Partition SHA-256", f"`{integrity['partition_sha256']}`"),  # type: ignore[index]
        ("Development out-of-fold predictions SHA-256", f"`{integrity['development_oof_sha256']}`"),  # type: ignore[index]
        ("Validation predictions SHA-256", f"`{integrity['validation_predictions_sha256']}`"),  # type: ignore[index]
        ("Isotonic knots SHA-256", f"`{integrity['isotonic_knots_sha256']}`"),  # type: ignore[index]
        ("Phase 5 results SHA-256", f"`{integrity['calibration_results_sha256']}`"),  # type: ignore[index]
        (
            "Final evaluation protocol digest (SHA-256 of the canonical protocol block)",
            f"`{protocol['sha256']}`",
        ),  # type: ignore[index]
        ("Protocol frozen (UTC)", str(protocol["frozen_at_utc"])),  # type: ignore[index]
        (
            "Economic results computed before the freeze",
            str(protocol["economic_results_computed_before_freeze"]),
        ),  # type: ignore[index]
        (
            "Validation accounts",
            f"{inputs['n_validation']:,} ({inputs['n_default']:,} defaults, {pct(inputs['validation_prevalence'], 2)})",
        ),  # type: ignore[index]
        (
            "Development accounts",
            f"{inputs['n_development']:,} (default rate {pct(inputs['development_prevalence'], 2)})",
        ),  # type: ignore[index]
        (
            "Outcome vector matches the authorized frames",
            str(alignment["outcome_vector_identical"]),
        ),  # type: ignore[index]
        (
            "Spearman, PAY_0 versus primary probability",
            num(alignment["spearman_pay0_vs_primary_probability"], 3),
        ),  # type: ignore[index]
        (
            "Phase 5 scenario costs reproduced",
            f"{result['phase5_consistency']['scenarios_checked']} scenarios, maximum absolute difference {result['phase5_consistency']['max_absolute_difference']}",
        ),  # type: ignore[index]
    ]
    return table(["Item", "Value"], rows)


def _headline(result: Result) -> str:
    scenarios = _scenarios(result)
    labels = [_label(s) for s in scenarios]
    lines: list[str] = []

    def strictly_lower(name: str) -> list[str]:
        out = []
        for s in scenarios:
            rec = _bench(s, name)["absolute_reduction"]  # type: ignore[index]
            if excludes_zero(rec) and rec["estimate"] > 0:  # type: ignore[index]
                out.append(_label(s))
        return out

    cutoff_ok = strictly_lower("rf_conventional")
    const_ok = strictly_lower("dev_constant")
    logit_ok = strictly_lower("logit_economic")
    logit_worse = [
        _label(s)
        for s in scenarios
        if excludes_zero(_bench(s, "logit_economic")["absolute_reduction"])  # type: ignore[index]
        and _bench(s, "logit_economic")["absolute_reduction"]["estimate"] < 0  # type: ignore[index]
    ]
    rf_all = [
        s
        for s in scenarios
        if _bench(s, "accept_all")["absolute_reduction"]["estimate"] > 0  # type: ignore[index]
        and _bench(s, "reject_all")["absolute_reduction"]["estimate"] > 0  # type: ignore[index]
    ]

    lines.append(
        f"1. **Decision rule.** The Bayes threshold \\(t=C/(L+C)\\) falls from {num(scenarios[0]['threshold'], 3)} at "  # type: ignore[index]
        f"{labels[0]} to {num(scenarios[-1]['threshold'], 3)} at {labels[-1]}, and the primary random forest "  # type: ignore[index]
        f"accepts {pct(_policy(scenarios[0], PRIMARY_POLICY)['acceptance_rate'])} and "  # type: ignore[index]
        f"{pct(_policy(scenarios[-1], PRIMARY_POLICY)['acceptance_rate'])} of validation accounts at those ratios. "  # type: ignore[index]
        "Realized cost per account is reported with the expected cost kept separate."
    )
    lines.append(
        f"2. **Benchmarks.** The economic rule has a lower realized cost than both accept-all and reject-all "
        f"at {len(rf_all)} of {len(scenarios)} ratios (the point estimate). Against the 0.5 cutoff, the paired interval for the realized "
        f"reduction lies above zero at {_join(cutoff_ok)}; against the development-selected constant policy, at "
        f"{_join(const_ok)}. These intervals are descriptive and unadjusted for multiplicity."
    )
    h4 = _rows(result, "h4")
    changed = [(r["label"], r["n_changed"], r["share_changed"]) for r in h4]
    max_changed = max(changed, key=lambda item: item[1])
    lines.append(
        f"3. **H4.** The two rules coincide at 1:1 (mathematically and empirically, "
        f"{result['h4']['equal_cost_check']['accounts_whose_decision_changes']} changed decisions). "  # type: ignore[index]
        f"At the other ratios they differ for between {min(c[1] for c in changed if c[1] > 0):,} and {max_changed[1]:,} "
        f"of {result['inputs']['n_validation']:,} accounts (up to {pct(max_changed[2])} at {max_changed[0]}). "  # type: ignore[index]
        "Whether that difference lowers cost is a separate question, answered in section 7."
    )
    values = _rows(result, "value_of_information")
    best = max(values, key=lambda r: r["model_implied"]["random_forest"]["value"])  # type: ignore[index]
    lines.append(
        f"4. **Value of information.** The model-implied value \\(V=R_0-R_1\\) of the random forest is largest, among "
        f"the ten ratios, at {best['label']} ({num(best['model_implied']['random_forest']['value'], 4)} per account, "  # type: ignore[index]
        f"{pct(best['model_implied']['random_forest']['share_of_perfect_information_value'])} of the cost of the best constant policy). "  # type: ignore[index]
        "It is nonnegative by construction (Jensen) and is not a test of the model."
    )
    if logit_ok or logit_worse:
        parts = []
        if logit_ok:
            parts.append(
                f"the random forest is cheaper than the isotonic logit benchmark at {_join(logit_ok)}"
            )
        if logit_worse:
            parts.append(f"the logit is cheaper at {_join(logit_worse)}")
        lines.append(
            "5. **Random forest versus logit.** On realized cost (paired interval excluding zero): "
            + "; ".join(parts)
            + ". At the other ratios the difference is not distinguishable from zero in this sample."
        )
    else:
        lines.append(
            "5. **Random forest versus logit.** The paired intervals for the realized-cost difference include zero at all ten ratios."
        )
    lines.append(
        "6. **Capacity, calibration and fairness.** Capacity constraints bind only when the "
        "capacity is below the number of accounts the unconstrained rule accepts (section 9). "
        + _calibration_headline(result)
        + " The fairness audit is in `fairness_assessment.md`."
    )
    lines.append(
        "7. **Status.** Every number is validation-sample, exploratory and descriptive, computed "
        "with predictions and calibrators that were fixed before this phase. The only pre-specified "
        "inferential comparisons are the holdout family in the frozen manifest, which was not evaluated."
    )
    return "\n".join(lines)


def _scenario_table(result: Result) -> str:
    rows = []
    for s in _scenarios(result):
        p = _policy(s, PRIMARY_POLICY)
        rows.append(
            [
                _label(s),
                num(s["threshold"], 4),
                f"{p['n_accepted']:,}",
                f"{p['n_rejected']:,}",
                pct(p["acceptance_rate"]),
                pct(p["default_rate_among_accepted"]),
                pct(p["default_rate_among_rejected"]),
                f"{p['false_accept']:,}",
                f"{p['false_reject']:,}",
                est(p["realized_cost_interval"], 4),
                num(p["expected_cost_per_account"], 4),
                num(p["expected_minus_realized"], 4, signed=True),
            ]
        )
    return table(
        [
            "L:C",
            "Threshold",
            "Accepted",
            "Rejected",
            "Acceptance rate",
            "Default rate, accepted",
            "Default rate, rejected",
            "False accepts",
            "False rejects",
            "Realized cost per account [95% CI]",
            "Expected cost per account",
            "Expected - realized",
        ],
        rows,
    )


def _policy_cost_table(result: Result) -> str:
    names = [
        ("rf_economic", "RF economic"),
        ("logit_economic", "Logit (isotonic), economic"),
        ("logit_raw_economic", "Logit (uncalibrated), economic"),
        ("rf_conventional", "RF, 0.5 cutoff"),
        ("dev_constant", "Development constant"),
        ("accept_all", "Accept all"),
        ("reject_all", "Reject all"),
    ]
    rows = []
    for s in _scenarios(result):
        rows.append(
            [_label(s)]
            + [num(_policy(s, key)["realized_cost_per_account"], 4) for key, _ in names]
            + [str(_policy(s, "dev_constant").get("action", s["development_constant_action"]))]
        )
    return table(["L:C", *[title for _, title in names], "Constant action"], rows)


def _reduction_table(result: Result, benchmark: str) -> str:
    rows = []
    for s in _scenarios(result):
        realized = _bench(s, benchmark)
        expected = _bench(s, benchmark, "expected_under_primary_probabilities")
        relative = realized["relative_reduction"]
        rel_text = (
            "undefined (zero benchmark cost)"
            if realized.get("benchmark_cost") in (0, 0.0)
            else est(relative, 4)  # type: ignore[arg-type]
        )
        if realized.get("relative_replicates_excluded"):
            rel_text += f" ({realized['relative_replicates_excluded']} replicates excluded)"
        rows.append(
            [
                _label(s),
                num(realized["benchmark_cost"], 4),
                num(realized["policy_cost"], 4),
                est(realized["absolute_reduction"], 4, signed=True),  # type: ignore[arg-type]
                rel_text,
                est(expected["absolute_reduction"], 4, signed=True),  # type: ignore[arg-type]
            ]
        )
    return table(
        [
            "L:C",
            "Benchmark realized cost",
            "RF economic realized cost",
            "Absolute realized reduction [95% CI]",
            "Relative realized reduction [95% CI]",
            "Expected-cost reduction under RF probabilities [95% CI]",
        ],
        rows,
    )


def _benchmarks(result: Result) -> str:
    parts = [
        "All reductions are benchmark cost minus the cost of the primary random forest economic "
        "rule, so a positive value favors the primary policy. Relative reductions are "
        "reduction divided by the benchmark cost. They are computed on each bootstrap replicate and "
        "are reported as undefined, not as zero, when the benchmark cost is zero. The development-selected "
        "constant policy is the accept-all or reject-all action with the smaller expected cost at the "
        "development default rate, chosen before any validation outcome enters the choice.\n",
        "**Realized cost per account of every policy.**\n",
        _policy_cost_table(result),
        "\n**Against the development-selected constant policy.**\n",
        _reduction_table(result, "dev_constant"),
        "\n**Against accept-all.**\n",
        _reduction_table(result, "accept_all"),
        "\n**Against reject-all.**\n",
        _reduction_table(result, "reject_all"),
        "\n**Against the conventional 0.5 cutoff applied to the same probabilities.**\n",
        _reduction_table(result, "rf_conventional"),
        "\nThe last column evaluates every policy under the random forest's own probabilities. It "
        "is not comparable with the realized column: it is an expected cost under the model, "
        "so the Bayes rule cannot lose to any other rule on it (a non-positive expected difference "
        "to any rival is a mathematical property, not a finding).",
    ]
    return "\n".join(parts)


def _h4(result: Result) -> str:
    rows = []
    for r in _rows(result, "h4"):
        direction = (
            f"{r['conventional_accept_economic_reject']:,} accept→reject, "
            f"{r['conventional_reject_economic_accept']:,} reject→accept"
        )
        rows.append(
            [
                _label(r),
                num(r["threshold"], 4),
                f"{r['n_changed']:,}",
                pct(r["share_changed"], 2),
                direction,
                pct(r["changed_accounts_default_rate"], 1),
                pct(r["threshold"], 1),
                est(r["realized_cost_difference"], 4, signed=True),
                est(r["expected_cost_difference"], 4, signed=True),
            ]
        )
    check = result["h4"]["equal_cost_check"]  # type: ignore[index]
    return "\n".join(
        [
            H4_DERIVATION,
            "\n**Empirical symmetric difference and cost differences** (economic minus conventional, "
            "negative means the economic rule is cheaper per account).\n",
            table(
                [
                    "L:C",
                    "Threshold",
                    "Changed accounts",
                    "Share",
                    "Direction",
                    "Observed default rate, changed accounts",
                    "Break-even rate",
                    "Realized cost difference [95% CI]",
                    "Expected cost difference [95% CI]",
                ],
                rows,
            ),
            "\nAn observed default rate among the changed accounts above the break-even rate means "
            "the move lowered realized cost. At L > C the changed accounts are moved from accept to reject, so a default rate above t is a saving; at L < C they are moved the other way and a rate below t is a saving. "
            "Cost differences are per account over all validation accounts, so the cost impact is the number of changed accounts "
            "times the per-account gap, divided by the number of accounts.",
            "\n**Equal-cost verification.** At L = C the threshold is "
            f"{num(check['threshold_at_1_to_1'], 1)}"  # type: ignore[index]
            f", it equals the conventional cutoff: {check['threshold_equals_conventional_cutoff']}; the number of accounts whose decision "  # type: ignore[index]
            f"changes is {check['accounts_whose_decision_changes']}, and the realized and expected cost "  # type: ignore[index]
            f"differences are {check['realized_cost_difference']} and {check['expected_cost_difference']}.",  # type: ignore[index]
            "\n**Interpretation.** H4 is a statement about disagreement and is satisfied by "
            "construction wherever \\(L\\ne C\\): the rules cannot pick the same accounts when "
            "the thresholds differ and some account lies between them. The size of the disagreement "
            "depends on how many predicted probabilities fall in the interval between \\(t\\) and \\(1/2\\). "
            "The sign of the expected-cost difference is nonpositive by construction. The realized-cost "
            "difference is the empirical question and is judged by its interval.",
        ]
    )


def _value(result: Result) -> str:
    rows_model = []
    rows_real = []
    rows_rf_logit = []
    values = _rows(result, "value_of_information")
    for r in values:
        m = r["model_implied"]
        rf = m["random_forest"]
        lg = m["logistic_benchmark"]
        rows_model.append(
            [
                _label(r),
                num(rf["r0"], 4),
                num(rf["r1"], 4),
                est(rf["value_interval"], 4),
                pct(rf["share_of_perfect_information_value"], 1),
                num(lg["r0"], 4),
                num(lg["r1"], 4),
                est(lg["value_interval"], 4),
                pct(lg["share_of_perfect_information_value"], 1),
            ]
        )
        re = r["realized"]
        rows_real.append(
            [
                _label(r),
                str(r["development_constant_action"]),
                num(r["constant_policy_realized_cost"], 4),
                est(re["random_forest_value"], 4, signed=True),
                pct(re["share_of_perfect_information_value_random_forest"], 1),
                est(re["logistic_benchmark_value"], 4, signed=True),
            ]
        )
        rows_rf_logit.append(
            [
                _label(r),
                est(re["random_forest_minus_logistic"], 4, signed=True, scale=1000.0),
                est(m["difference_random_forest_minus_logistic"], 4, signed=True, scale=1000.0),
                pct(re["difference_as_share_of_constant_policy_cost"], 2, signed=True),
            ]
        )
    sig_real = [
        _label(r)
        for r in values
        if excludes_zero(r["realized"]["random_forest_minus_logistic"])  # type: ignore[index]
    ]
    negative_real = [
        _label(r)
        for r in values
        if excludes_zero(r["realized"]["random_forest_minus_logistic"])  # type: ignore[index]
        and r["realized"]["random_forest_minus_logistic"]["estimate"] < 0  # type: ignore[index]
    ]
    biggest = max(values, key=lambda r: r["realized"]["random_forest_minus_logistic"]["estimate"])  # type: ignore[index]
    return "\n".join(
        [
            VALUE_DERIVATION,
            "\n#### Model-implied value\n\n\\(R_0\\) uses each model's own mean predicted probability as \\(\\pi\\), "
            "so \\(E[p]=\\pi\\) and \\(V\\ge0\\) holds. Model-implied quantities are conditional on the model's "
            "probabilities being right.\n",
            table(
                [
                    "L:C",
                    "RF R0",
                    "RF R1",
                    "RF V [95% CI]",
                    "RF V / R0",
                    "Logit R0",
                    "Logit R1",
                    "Logit V [95% CI]",
                    "Logit V / R0",
                ],
                rows_model,
            ),
            "\n#### Realized value against the development-selected constant policy\n\n"
            "Realized value is the observed cost of the constant policy minus the observed cost of the model policy. "
            "It can be negative and is not forced to be nonnegative.\n",
            table(
                [
                    "L:C",
                    "Constant action",
                    "Constant policy realized cost",
                    "RF realized value [95% CI]",
                    "RF value / constant cost",
                    "Logit (isotonic) realized value [95% CI]",
                ],
                rows_real,
            ),
            "\n#### Is the difference between the random forest and the logit economically meaningful?\n\n"
            "Phase 5 found small differences in discrimination and proper scoring rules between the two models. "
            "The table converts the gap to cost units per 1,000 accounts, with C = 1 per account. "
            "Positive favors the random forest.\n",
            table(
                [
                    "L:C",
                    "Realized RF - logit value, per 1,000 accounts [95% CI]",
                    "Model-implied RF - logit value, per 1,000 accounts [95% CI]",
                    "Realized difference as share of constant-policy cost",
                ],
                rows_rf_logit,
            ),
            f"\nThe realized difference is distinguishable from zero (interval excludes zero) at {_join(sig_real)}"
            f"{'' if not negative_real else ', and favors the logit at ' + _join(negative_real)}. "
            f"The largest point estimate is {num(biggest['realized']['random_forest_minus_logistic']['estimate'] * 1000, 1)} cost units per 1,000 accounts at {biggest['label']}. "  # type: ignore[index]
            "A cost unit is \\(C\\), the cost of rejecting a good account, so a difference of "
            "\\(d\\) units per 1,000 accounts equals the cost of wrongly rejecting \\(d\\) good accounts per 1,000. "
            "Whether such a difference matters depends on the actual costs, which this study does not "
            "have. "
            + _value_agreement_text(values)
            + _raw_logit_text(result)
            + " The isotonic calibrator is a step function that accepts few or no accounts at the "
            "highest ratios, so the realized comparison there partly reflects the calibrator and not only the "
            "underlying logit. All of this is exploratory.",
        ]
    )


def _frontier(result: Result) -> str:
    hindsight = list(result["frontier"]["hindsight_exploratory"])  # type: ignore[index]
    rows = [
        [
            _label(h),
            num(h["analytic_threshold"], 4),
            pct(h["analytic_acceptance_rate"]),
            num(h["analytic_realized_cost"], 4),
            num(h["hindsight_probability_at_cutoff"], 4),
            pct(h["hindsight_acceptance_rate"]),
            num(h["hindsight_realized_cost"], 4),
            num(h["in_sample_gap_analytic_minus_hindsight"], 4, signed=True),
        ]
        for h in hindsight
    ]
    return "\n".join(
        [
            "The policy curves evaluate the primary random forest and the benchmark at a predetermined grid of "
            f"{len(result['frontier']['threshold_grid'])} thresholds (0.01 to 0.80),"  # type: ignore[index]
            " for each of the ten cost ratios. They show the acceptance rate against the observed and expected "
            "default rate among accepted accounts, against realized and expected cost, and the "
            'cost ratio against the optimal threshold. The curves are descriptive. No single "optimal" '
            "threshold or ratio is selected.\n",
            "![Validation cost curves](figures/validation_cost_curves.png)\n",
            "![Validation policy frontier](figures/validation_policy_frontier.png)\n",
            "**Hindsight check (exploratory).** The table lists, for each ratio, the realized cost at the "
            "analytic threshold and the lowest realized cost over the predetermined grid chosen using validation outcomes. The "
            "hindsight minimum is optimistic because the validation outcomes select it, and it is not used "
            "to set any threshold for the holdout. The gap is the in-sample cost that the "
            "analytic threshold gives up relative to the best grid threshold.\n",
            table(
                [
                    "L:C",
                    "Analytic threshold",
                    "Analytic acceptance rate",
                    "Analytic realized cost",
                    "Hindsight threshold",
                    "Hindsight acceptance rate",
                    "Hindsight realized cost",
                    "Analytic - hindsight (in-sample)",
                ],
                rows,
            ),
        ]
    )


def _capacity(result: Result) -> str:
    rows_all = list(result["capacity"]["rows"])  # type: ignore[index]
    maximum = [r for r in rows_all if r["model"] == "random_forest" and not r["mandatory_quota"]]
    mandatory = [r for r in rows_all if r["model"] == "random_forest" and r["mandatory_quota"]]
    logit = [r for r in rows_all if r["model"] != "random_forest" and not r["mandatory_quota"]]
    table_max = table(
        [
            "L:C",
            "Capacity",
            "Limit",
            "Economic set",
            "Accepted",
            "Binds",
            "Marginal probability",
            "Shadow price (upper dual endpoint)",
            "Value of one more unit of capacity",
            "Marginal implied L:C",
            "Realized cost [95% CI]",
            "Realized - unconstrained",
            "Expected cost",
        ],
        [
            [
                _label(r),
                pct(r["capacity_fraction"], 0),
                f"{r['capacity_limit']:,}",
                f"{r['economic_set_size']:,}",
                f"{r['n_accepted']:,}",
                "yes" if r["binding"] else "no",
                num(r["marginal_probability"], 4),
                num(r["shadow_price"], 4),
                num(r["expansion_value"], 4),
                num(r["implied_cost_ratio_of_marginal_account"], 2),
                est(r["realized_cost_interval"], 4),
                num(r["realized_cost_minus_unconstrained"], 4, signed=True),
                num(r["expected_cost_per_account"], 4),
            ]
            for r in maximum
        ],
    )
    forced = [r for r in mandatory if r["n_forced_above_threshold"] > 0]
    table_quota = (
        table(
            [
                "L:C",
                "Quota",
                "Accounts forced above the threshold",
                "Realized cost [95% CI]",
                "Realized - unconstrained",
                "Expected - unconstrained",
            ],
            [
                [
                    _label(r),
                    pct(r["capacity_fraction"], 0),
                    f"{r['n_forced_above_threshold']:,}",
                    est(r["realized_cost_interval"], 4),
                    num(r["realized_cost_minus_unconstrained"], 4, signed=True),
                    num(r["expected_cost_minus_unconstrained"], 4, signed=True),
                ]
                for r in forced
            ],
        )
        if forced
        else "No mandatory quota in the grid forces an account above the threshold."
    )
    tied = [r for r in logit if r["boundary_tie_split"]]
    tie_text = (
        table(
            [
                "Model",
                "L:C",
                "Capacity",
                "Tied group size",
                "Selected",
                "Deterministic realized cost",
                "Tie-neutral realized cost",
            ],
            [
                [
                    _model_name(r["model"]),
                    _label(r),
                    pct(r["capacity_fraction"], 0),
                    f"{r['boundary_tie_size']:,}",
                    f"{r['boundary_tie_selected']:,}",
                    num(r["realized_cost_per_account"], 4),
                    num(r["tie_neutral_realized_cost_per_account"], 4),
                ]
                for r in tied
            ],
        )
        if tied
        else "No benchmark capacity boundary in the grid splits a tied group."
    )
    rf_tied = [r for r in maximum if r["boundary_tie_split"]]
    binding = [r for r in maximum if r["binding"]]
    return "\n".join(
        [
            CAPACITY_DERIVATION,
            "\n#### Maximum capacity, primary random forest\n\n"
            f"The capacity binds in {len(binding)} of {len(maximum)} ratio-capacity pairs. When it does not bind, "
            "the constrained and unconstrained policies are identical and the cost difference is zero. The cost "
            "increase from a binding maximum is the price of the capacity limit. "
            + _capacity_note(binding)
            + " "
            "Capacity is a fraction of the validation accounts, \\(K=\\lfloor f\\,n\\rfloor\\).\n",
            table_max,
            "\n#### Mandatory quota (a different problem)\n\n"
            "A quota that fills exactly K accepted accounts forces accounts with positive incremental cost into the "
            "accepted set when K exceeds the economic set. It is shown separately and never used as the maximum-capacity policy.\n",
            table_quota,
            "\n#### Ties\n\n"
            f"The random forest has {len(rf_tied)} split boundary tie groups in the maximum-capacity grid. "
            "For the isotonic benchmark, the table lists every split tie, with the deterministic and tie-neutral cost.\n",
            tie_text,
            "\nThe hindsight analysis and the capacity results are exploratory. A capacity threshold that is estimated on the "
            "validation sample is exploratory and is not carried to the holdout; the holdout would apply the rank rule to its own accounts.",
        ]
    )


def _calibration(result: Result) -> str:
    rows = _rows(result, "calibration_sensitivity")
    rf_rows = []
    shift_rows = []
    near_rows = []
    for r in rows:
        alts = r["alternatives"]
        selected = [alts[key] for key in RF_ALTERNATIVES if key in alts]
        changed = [a["n_decisions_changed"] for a in selected]
        accept = [a["acceptance_rate_minus_primary"] for a in selected]
        diffs = [a["realized_cost_minus_primary"] for a in selected]
        rf_rows.append(
            [
                _label(r),
                pct(r["primary_acceptance_rate"]),
                f"{min(changed):,} to {max(changed):,}",
                f"{100 * min(accept):+.2f} to {100 * max(accept):+.2f}",
                f"{min(d['estimate'] for d in diffs):+.4f} to {max(d['estimate'] for d in diffs):+.4f}",
                f"{sum(excludes_zero(d) for d in diffs)} of {len(diffs)}",
            ]
        )
        cells = [_label(r)]
        for key in SHIFTS:
            a = alts[key]
            cells.append(
                f"{a['n_decisions_changed']:,} changed ({100 * a['acceptance_rate_minus_primary']:+.2f} pp); "
                f"{est(a['realized_cost_minus_primary'], 4, signed=True)}"
            )
        shift_rows.append(cells)
        near = r["near_threshold"]
        near_rows.append(
            [
                _label(r),
                num(r["threshold"], 4),
                f"{near['within_0.1_log_odds']['n']:,} ({pct(near['within_0.1_log_odds']['share'])})",
                f"{near['within_0.25_log_odds']['n']:,} ({pct(near['within_0.25_log_odds']['share'])})",
            ]
        )
    tail_rows = []
    for t in result["tail_calibration"]["rows"]:  # type: ignore[index]
        tail_rows.append(
            [
                _model_name(t["model"]),
                _label(t),
                f"{t['n_accepted']:,}",
                num(t["mean_predicted"], 4),
                f"{100 * t['observed_default_rate']:.2f}% [{100 * t['observed_default_rate_interval']['low']:.2f}, {100 * t['observed_default_rate_interval']['high']:.2f}]"
                if t["n_accepted"]
                else "n/a (no accepted accounts)",
                f"{t['expected_defaults']:.1f}",
                f"{t['observed_defaults']:,}",
                num(t["observed_to_expected"], 3),
                num(t["z_observed_minus_expected"], 2, signed=True),
            ]
            if t["n_accepted"]
            else [
                _model_name(t["model"]),
                _label(t),
                "0",
                "n/a",
                "n/a (no accepted accounts)",
                "n/a",
                "n/a",
                "n/a",
                "n/a",
            ]
        )
    ties = result["isotonic_ties"]

    def _count(value: object) -> str:
        return "none accepted" if value is None else f"{value:,}"

    tie_rows = [
        [
            _label(t),
            num(t["threshold"], 4),
            num(t["largest_accepted_value"], 4),
            _count(t["accounts_at_largest_accepted_value"]),
            num(t["smallest_rejected_value"], 4),
            _count(t["accounts_at_smallest_rejected_value"]),
        ]
        for t in ties["around_threshold"]  # type: ignore[index]
    ]
    on_threshold = [
        t
        for t in ties["around_threshold"]  # type: ignore[index]
        if t["largest_accepted_value"] is not None and t["largest_accepted_value"] == t["threshold"]
    ]
    on_threshold_text = (
        "At "
        + _join(
            [
                f"{_label(t)} ({t['accounts_at_largest_accepted_value']:,} account{'s' if t['accounts_at_largest_accepted_value'] != 1 else ''})"
                for t in on_threshold
            ]
        )
        + " the largest accepted value equals the analytic threshold exactly, so the whole group is accepted "
        "by the accept-at-the-threshold convention. Those decisions depend on the convention, "
        "and on exact floating-point equality of the calibrator value and the threshold."
        if on_threshold
        else "No tied group sits exactly on an analytic threshold."
    )
    return "\n".join(
        [
            "The primary model is not reselected. The existing logistic and beta recalibrators (Phase 5) "
            "and a set of log-odds shifts are applied descriptively. Each alternative changes the probabilities and "
            "therefore the accept set at the same analytic threshold. The comparison is paired: decisions are "
            "evaluated on the same accounts and the same outcomes.\n",
            "![Validation acceptance sensitivity](figures/validation_acceptance_sensitivity.png)\n",
            "#### Fitted logistic and beta alternatives (random forest)\n\n"
            "Four existing recalibrators of the random forest: logistic and beta, each fitted either on the Phase 4 nested "
            'nonlinear out-of-fold probabilities ("mixed", the prospectively designed source) or on the random forest\'s own '
            'out-of-fold probabilities ("rfoof"). Cells give the range across the four. The figure plots three of the four '
            "for legibility (mixed logistic, mixed beta and rfoof logistic).\n",
            table(
                [
                    "L:C",
                    "Primary acceptance rate",
                    "Decisions changed",
                    "Acceptance rate change (pp)",
                    "Realized cost change, point estimates",
                    "Intervals excluding zero",
                ],
                rf_rows,
            ),
            "\n#### Log-odds shifts of the primary probabilities\n\n"
            "A shift of \\(\\Delta\\) in the log odds equals scaling the cost ratio by \\(e^{\\Delta}\\) at fixed probabilities "
            "(section 3.3), so the columns can be read as the cost of misjudging the cost ratio by roughly ±10% or ±28%. Cells: decisions changed "
            "(acceptance rate change), realized cost change with a 95% paired interval (negative is cheaper than the primary).\n",
            table(["L:C", "-0.25", "-0.10", "+0.10", "+0.25"], shift_rows),
            "\n#### Accounts near the threshold\n\n"
            "Accounts near the threshold are the most susceptible to small probability perturbations (section 3.3). The "
            "excess expected cost of a flipped decision grows with the distance from the threshold, so the count below "
            "measures susceptibility and not cost. The table counts primary-probability accounts within the stated "
            "distance of the threshold on the log-odds scale.\n",
            table(["L:C", "Threshold", "Within 0.10 log odds", "Within 0.25 log odds"], near_rows),
            "\n#### Calibration inside the accepted set\n\n"
            "Global calibration (Phase 5) does not imply calibration in every region. The table compares predicted and "
            "observed defaults in the set that each rule accepts, which is where the cost at high ratios is incurred. "
            "The z value is observed minus expected defaults divided by the Poisson-binomial standard deviation of the "
            "predicted probabilities.\n",
            table(
                [
                    "Model",
                    "L:C",
                    "Accepted",
                    "Mean predicted",
                    "Observed default rate [95% CI]",
                    "Expected defaults",
                    "Observed defaults",
                    "Observed / expected",
                    "z",
                ],
                tail_rows,
            ),
            "\n" + _tail_text(result) + "\n",
            "\n#### Isotonic ties\n\n"
            f"The isotonic benchmark takes {ties['n_distinct']} distinct values over {ties['n_accounts']:,} validation accounts, "
            f"and {pct(ties['share_in_groups_larger_than_one'], 2)} of accounts share a value with at least one other. "
            "Decisions are therefore made on groups, and the accept set at a threshold is a union of whole groups. The "
            "following table shows the tied groups on either side of each analytic threshold. "
            f"{on_threshold_text}\n",
            table(
                [
                    "L:C",
                    "Threshold",
                    "Largest accepted value",
                    "Accounts at that value",
                    "Smallest rejected value",
                    "Accounts at that value",
                ],
                tie_rows,
            ),
        ]
    )


def _uncertainty(result: Result) -> str:
    b = result["bootstrap"]
    return (
        f"- **Unit and replicates.** The unit is the {b['unit']} (rows resampled with replacement, paired across "  # type: ignore[index]
        f"policies, benchmarks and scenarios); {b['replicates']:,} replicates, seed {b['seed']}.\n"  # type: ignore[index]
        f"- **Interval.** {b['interval']}. Relative reductions are computed on each replicate and replicates with a zero benchmark are excluded and counted.\n"  # type: ignore[index]
        f"- **Conditional on.** {b['conditional_on']}. The intervals therefore reflect sampling variation in the validation accounts, "  # type: ignore[index]
        "and do not include the uncertainty from refitting the models or recalibrators.\n"
        "- **Dependence.** The data have one row per cardholder. Dependence between cardholders (for example shared "
        "households or issuer practices) is unknown and is not modeled, so intervals may be too narrow.\n"
        "- **Post-selection.** The probabilities, the primary model and the benchmark were selected using the validation "
        "sample in Phase 5. Intervals here do not account for that selection, and comparisons on the same validation sample are "
        "optimistic for the selected pipeline relative to a fresh sample.\n"
        "- **Multiplicity.** Grids, dense curves and fairness comparisons are descriptive and unadjusted. "
        "Only the six holdout comparisons are pre-specified, with Bonferroni-adjusted intervals.\n"
    )


def _limitations() -> str:
    return "\n".join(
        [
            "- The costs \\(L\\) and \\(C\\) are hypothetical scenario inputs. There is no loss given default, exposure, income or profit "
            "in the data, so no result is a profit, a loss rate, or a recommended policy.",
            "- The actions are hypothetical account-level actions on existing cardholders. The results are not causal effects of "
            "accepting or rejecting any account, and do not describe origination.",
            "- The Bayes rule is optimal only for correct probabilities. The estimated probabilities are approximately "
            "calibrated. Accounts near the threshold are the most susceptible to small probability errors, while an incorrect "
            "decision farther from the threshold has a larger excess expected cost (section 3.3).",
            "- Constant costs and additive objectives are assumed. Portfolio effects (capacity use proportional to balance, correlated "
            "defaults, concentration) are not modeled.",
            "- Everything is one snapshot of Taiwanese cardholders in 2005. The default definition and the "
            "population may not transfer.",
            "- The validation sample was already examined in Phases 4 and 5, including four of the ten scenarios, and "
            "its results here are exploratory. Newly specified analyses are not independent confirmatory evidence.",
            "- The isotonic benchmark is a step function that accepts nobody at the highest ratios, so comparisons with the "
            "logit at those ratios are largely comparisons with a calibrator.",
            "- The fairness audit uses attributes excluded from the models, assesses a hypothetical decision rule, "
            "and makes no claim about intent, legality or compliance (see `fairness_assessment.md`).",
        ]
    )


def _manifest(result: Result) -> str:
    protocol = result["protocol"]
    return "\n".join(
        [
            f"The final evaluation protocol is `reports/final_evaluation_protocol.json` (SHA-256 `{protocol['sha256']}`), "  # type: ignore[index]
            f"frozen at {protocol['frozen_at_utc']} before any economic result was computed. "  # type: ignore[index]
            "It records the model configuration, preprocessing, the identity calibration of the primary model, the logit "
            "benchmark and its calibrator, the integrity digests, the scenario grid, the analytic thresholds, the benchmark "
            "policies, metrics, fairness definitions, bootstrap settings, software environment, seeds and integrity "
            "requirements. This run recomputes the digest and stops if the stored manifest differs.\n",
            "The holdout was not scored, read or evaluated in Phase 6. The confirmatory family is six comparisons: the realized cost "
            "of the primary economic policy minus each of the two comparators (the conventional 0.5 cutoff and the "
            "development-selected constant policy) at 2:1, 5:1 and 10:1, with Bonferroni-adjusted 95% bootstrap intervals "
            "(2,000 replicates). A comparison is supported if its adjusted interval lies entirely below zero and contradicted if entirely above. "
            "No single best ratio is chosen.",
        ]
    )


def _phase7() -> str:
    return "\n".join(
        [
            "1. Verify the checkpoint, workbook, partition, out-of-fold and manifest digests.",
            "2. Refit the frozen random forest and expanded logit on the development rows and check the Phase 5 apparent log loss to 1e-9.",
            "3. Rescore the validation rows and check agreement with the saved validation predictions to 1e-9, before touching the holdout.",
            "4. Refit the isotonic benchmark calibrator on the development out-of-fold predictions and check the stored knots to 1e-9.",
            "5. Score the holdout once, with the primary random forest (identity calibration) and the benchmark, using analytic thresholds only.",
            "6. Evaluate once, with no revision of any model, threshold, calibrator, group definition or reporting criterion.",
            "7. Report the six confirmatory comparisons with the adjusted intervals, then everything else as descriptive.",
            "8. Do not evaluate the holdout a second time, choose a single best ratio, or use demographic-specific thresholds.",
        ]
    )


def _expected_realized_text(result: Result) -> str:
    inside = []
    outside = []
    for s in _scenarios(result):
        p = _policy(s, PRIMARY_POLICY)
        interval = p["realized_cost_interval"]
        (
            inside
            if interval["low"] <= p["expected_cost_per_account"] <= interval["high"]
            else outside
        ).append(_label(s))
    n = len(inside) + len(outside)
    text = f"The model's expected cost lies inside the realized-cost interval at {len(inside)} of {n} ratios"
    if outside:
        text += f" (outside at {_join(outside)})"
    return (
        text
        + ". Expected-versus-realized agreement is a check on calibration in the accepted set, not a test of the policy."
    )


def _value_agreement_text(values: list[dict[str, object]]) -> str:
    own_logit = []
    both_rf = []
    for r in values:
        implied = r["model_implied"]["difference_random_forest_minus_logistic"]  # type: ignore[index]
        realized = r["realized"]["random_forest_minus_logistic"]  # type: ignore[index]
        if excludes_zero(implied) and implied["estimate"] < 0 and not excludes_zero(realized):
            own_logit.append(_label(r))
        if (
            excludes_zero(implied)
            and implied["estimate"] > 0
            and excludes_zero(realized)
            and realized["estimate"] > 0
        ):
            both_rf.append(_label(r))
    parts = []
    if own_logit:
        parts.append(
            f"Under their own probabilities the logit looks better at {_join(own_logit)} (interval excludes zero), "
            "but the realized difference there is not distinguishable from zero"
        )
    if both_rf:
        parts.append(
            f"at {_join(both_rf)} both the model-implied and the realized differences favor the random forest"
        )
    return ("; ".join(parts) + ". ") if parts else ""


def _raw_logit_text(result: Result) -> str:
    favored = [
        _label(s)
        for s in _scenarios(result)
        if excludes_zero(_bench(s, "logit_raw_economic")["absolute_reduction"])  # type: ignore[index]
        and _bench(s, "logit_raw_economic")["absolute_reduction"]["estimate"] > 0  # type: ignore[index]
    ]
    return (
        "Against the uncalibrated logit under the same rule, the realized interval favors the random forest at "
        f"{_join(favored)}."
    )


def _calibration_headline(result: Result) -> str:
    rows = _rows(result, "calibration_sensitivity")
    n = result["inputs"]["n_validation"]  # type: ignore[index]
    fitted = [
        row["alternatives"][key]
        for row in rows
        for key in RF_ALTERNATIVES
        if key in row["alternatives"]
    ]
    shifted = [row["alternatives"][key] for row in rows for key in SHIFTS]
    excl = sum(excludes_zero(a["realized_cost_minus_primary"]) for a in fitted)
    return (
        f"Applying the four fitted recalibrators changes at most {max(a['n_decisions_changed'] for a in fitted):,} of "
        f"{n:,} decisions at any ratio (realized-cost intervals exclude zero in {excl} of {len(fitted)} comparisons); "
        f"log-odds shifts of up to 0.25 change up to {max(a['n_decisions_changed'] for a in shifted):,} (section 10)."
    )


def _tail_text(result: Result) -> str:
    rows = [r for r in result["tail_calibration"]["rows"] if r["n_accepted"]]  # type: ignore[index]
    rf = [r for r in rows if r["model"] == "random_forest"]
    below = [r for r in rf if r["observed_to_expected"] < 1]
    flagged = [r for r in rows if abs(r["z_observed_minus_expected"]) >= 2]
    flagged_text = _join(
        [
            f"{_model_name(r['model'])} at {_label(r)} (z = {r['z_observed_minus_expected']:+.2f}, {r['n_accepted']:,} accepted)"
            for r in flagged
        ]
    )
    return (
        f"For the random forest the observed-to-expected ratio is below one at {len(below)} of {len(rf)} ratios, "
        "so the model predicts more defaults than are observed in the sets it accepts. "
        f"{len(flagged)} of {len(rows)} model-ratio rows have |z| of at least 2: {flagged_text}. "
        "The accepted sets are nested, so the rows are not independent, and the tests are unadjusted; about one in twenty "
        "would reach |z| of 2 by chance if the probabilities were exact. At the highest ratios the accepted sets and "
        "expected default counts are small, so the ratios are noisy. None of this is evidence of a systematic error without more data."
    )


def _capacity_note(binding: list[dict[str, object]]) -> str:
    lower = [r for r in binding if r["realized_cost_minus_unconstrained"] < 0]
    if not lower:
        return (
            "Realized cost under every binding maximum is at least the unconstrained realized cost."
        )
    items = _join([f"{_label(r)} at {pct(r['capacity_fraction'], 0)}" for r in lower])
    return (
        "Expected cost can only rise under a binding maximum, but realized cost can fall in this sample: it does so at "
        f"{items}, where the accounts the constraint removes had a higher observed default rate than their break-even rate."
    )


def build_report(result: Result) -> str:
    """The full ``economic_decisions.md`` text."""
    execution = result["execution"]
    sections = [
        "# Economic decision optimization, policy sensitivity and value of predictive information",
        "Phase 6 of the consumer credit risk study. All results use the **validation sample only** "
        "(the final holdout is untouched) and the predictions, calibrators and model configuration fixed in "
        "Phases 4 and 5. The text and tables are generated from `reports/economic_decisions.json` "
        "by `python -m credit_risk.economics.runner`.",
        "## 1. Provenance and status of the evidence",
        _status(result),
        "\nThe validation outcomes and the four Phase 5 scenarios (1:1, 2:1, 5:1 and 10:1) had been examined before "
        "this phase. The evaluation protocol was frozen before any new economic result was computed. "
        f"{result['protocol']['classification']}",  # type: ignore[index]
        "## 2. Summary of findings",
        _headline(result),
        "## 3. Decision-theoretic framework",
        FRAMEWORK,
        "## 4. Frozen protocol",
        "The protocol (the full record is in `reports/final_evaluation_protocol.json`) fixed, before any "
        "economic result, the following. **Models:** the primary is the frozen uncalibrated random forest "
        "(identity calibration) and the benchmark is the expanded logit with its isotonic calibrator; the uncalibrated "
        "logit and the Phase 5 logistic and beta recalibrators are sensitivity checks. **Costs:** \\(C=1\\) and "
        "\\(L/C\\in\\{0.5,1,1.5,2,3,5,7.5,10,15,20\\}\\), plus a geometric dense grid of 81 ratios from 0.5 to 20. **Thresholds:** analytic, "
        "accept if \\(p\\le C/(L+C)\\). **Benchmarks:** accept all, reject all, the 0.5 cutoff, the best constant policy "
        "chosen from development prevalence, and the logit under the same rule. **Capacity:** 25%, 50% and 75% of accounts. "
        "**Bootstrap:** 1,000 paired account replicates, percentile 95% intervals, seed `DEFAULT_SEED + 700`. "
        "**Fairness:** SEX, AGE, EDUCATION and MARRIAGE at 1:1, 2:1, 5:1 and 10:1, with the age bands and handling of "
        "undocumented codes defined in advance. **Original H4** is preserved verbatim in the manifest. "
        "**Prospective versus exploratory:** the holdout comparison family is prospective. Everything computed here is exploratory.",
        "## 5. Results across the ten cost scenarios",
        "Primary model: random forest, identity calibration, accept if \\(p\\le C/(L+C)\\). "
        "Realized cost is the observed mean cost per account (\\(C=1\\)) with a paired bootstrap interval. Expected cost "
        "is the mean of \\(\\min(pL,(1-p)C)\\) when each account takes the action the rule selected, evaluated with "
        "the model's probabilities, and is reported separately. Rates with an empty group are reported as undefined, never as zero.\n",
        _scenario_table(result),
        "\n![Validation cost curves](figures/validation_cost_curves.png)\n",
        "The expected cost is the model's own prediction of the realized cost, and the last column is expected minus realized. "
        + _expected_realized_text(result),
        "## 6. Benchmark comparisons",
        _benchmarks(result),
        "## 7. H4: policy disagreement with the conventional cutoff",
        "Original H4: economic decision thresholds produce different credit decisions than a conventional classification threshold, "
        "judged by the size of the symmetric difference of the two accept sets at more than one cost ratio.\n",
        _h4(result),
        "## 8. Value of predictive information",
        _value(result),
        "\n![Validation value of information](figures/validation_value_of_information.png)\n",
        "## 9. Frontiers and constrained optimization",
        _frontier(result),
        _capacity(result),
        "## 10. Calibration sensitivity",
        _calibration(result),
        "## 11. Fairness",
        "The fairness audit is in `reports/fairness_assessment.md` and `reports/figures/validation_fairness.png`. It uses SEX, AGE, "
        "EDUCATION and MARRIAGE, which are excluded from the models, and makes no claim about intent or compliance. "
        "No demographic-specific threshold is implemented.",
        "## 12. Statistical uncertainty",
        _uncertainty(result),
        "## 13. Limitations",
        _limitations(),
        "## 14. Final holdout manifest",
        _manifest(result),
        "## 15. Recommended Phase 7 procedure",
        _phase7(),
        "## 16. Reproduction",
        "```text\npython -m credit_risk.economics.runner\n```\n\n"
        f"The command verifies the pinned digests, verifies (or, the first time, freezes) the protocol, reruns every block "
        f"and regenerates the JSON, the reports, the figures and the notebook. Execution time {num(execution['total_seconds'], 1)} s "  # type: ignore[index]
        f"with at most {execution['max_workers']} workers.",  # type: ignore[index]
    ]
    return "\n\n".join(sections) + "\n"
