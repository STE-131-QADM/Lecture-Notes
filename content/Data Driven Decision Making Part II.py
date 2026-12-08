# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.25.1",
#     "numpy>=1.26",
#     "pandas>=2.2",
#     "matplotlib>=3.8",
#     "scikit-learn>=1.5",
#     "scipy>=1.11",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from pathlib import Path
    from sklearn.linear_model import QuantileRegressor
    from io import BytesIO
    from tempfile import NamedTemporaryFile
    from urllib.request import urlopen

    return (
        BytesIO,
        NamedTemporaryFile,
        Path,
        QuantileRegressor,
        mo,
        np,
        pd,
        plt,
        urlopen,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Data-driven Decision Making Part II: Uncertainty and the Value of Information

    <style>
    .md-typeset a[href^="http://"],
    .md-typeset a[href^="https://"] { color: #1976D2 !important; }
    .md-typeset a[href^="http://"]:hover,
    .md-typeset a[href^="https://"]:hover { color: #0D47A1 !important; }
    </style>

    In the previous chapter, we used statistical predictions to determine the coefficients of a maintenance scheduling problem. Since the objective was linear in uncertain traffic volumes, their conditional expectations were sufficient similarly as in the probabilisti version of the food network example. However, in many management problems the cost of making a decision that is too large differs from the cost of making a decision that is too small. How should we account for uncertainty in these cases? And how much should we be willing to pay for information that helps us make better decisions?

    We will consider these questions through the example of a wind power producer who has to commit to delivering electricity before knowing how much the wind turbines will produce. We will also continue with the electricity markets in the next part. It provides a great source of examples due to rich market structure and vast amounts of readily available data. The mathematical structure is closely related to the newsvendor problem discussed earlier in the course. This time we will use observations to estimate the quantities required for the decision.

    In this chapter we will study:

    1. Conditional distributions and quantiles as descriptions of uncertainty.
    2. Optimal decisions under asymmetric costs.
    3. The expected value of imperfect and perfect information.

    We will then use quantile regression to apply these ideas to actual wind production and forecasts from western Denmark.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Electricity markets and uncertainty

    Electricity must be supplied at the same rate as it is consumed. In the Nordic power market, producers and consumers can trade electricity in the day-ahead market, adjust their positions through intraday trading, and settle the remaining differences between their traded positions and measured production or consumption. The transmission system operators maintain the physical balance of the system, for example by activating balancing resources. Imbalance settlement is the financial accounting of deviations but it is not the same thing as physically balancing the system.

    Consider a producer of wind power. Unlike a conventional dispatchable power plant, the producer cannot freely choose how much wind energy will be available tomorrow. They can, however, decide how much electricity to offer or commit to deliver. Selling too much electricity may require purchasing the missing energy at an unfavorable price. Selling too little may mean that surplus generation earns less than the original sale would have earned. Intraday trading can reduce both types of deviations.

    The value of wind forecasts is therefore not merely an academic question. [Pinson, Chevallier and Kariniotakis (2007)](https://doi.org/10.1109/TPWRS.2007.901117) studied how predictive distributions can improve wind trading strategies using a Dutch wind farm, although the article is from 2007 after which the electricity market has evolved and the mix now contains much more renewable sources. The IEA Wind Task 36 report [*Value of Forecast for a Wind Power Plant Owner*](https://www.ea-energianalyse.dk/en/new-report-on-the-value-of-wind-power-forecasting/) considers the economic value of forecasts under different bidding strategies, including a German offshore wind case. In a more recent example, the [2024 Hybrid Renewable Energy Forecasting and Trading Competition](https://doi.org/10.1016/j.ijforecast.2025.10.005) required participants to submit forecasts and bids ahead of actual delivery for a British wind and solar portfolio. We will develop a simplified version of the decision problem using research data from Denmark.

    | Stage | What happens? |
    |---|---|
    | Day ahead | Market participants submit orders for delivery on the following day. Market prices are determined after the auction. |
    | Intraday | Participants can adjust their positions as new information becomes available. |
    | Delivery | Actual generation and consumption become known; system operators maintain balance. |
    | Settlement | Remaining deviations are financially settled according to the applicable rules. |

    See [Nord Pool: Day-ahead market](https://www.nordpoolgroup.com/en/the-power-market/Day-ahead-market/) and [eSett: Nordic Imbalance Settlement Handbook](https://www.esett.com/handbook/) for the actual market arrangements.

    !!! note "Historical markets versus the model in this chapter"
        Our empirical observations are from the hourly market era, before the Nordic transition to a single-price, single-position imbalance settlement model in November 2021. European day-ahead trading subsequently moved to 15-minute products for delivery from 1 October 2025. This data does not therefore reflect the current state of the market, and the deviation costs that are used for this notebook are not the actual observed costs. We return to observed market prices at the end of the chapter. See [Fingrid's description of the balance model](https://www.fingrid.fi/en/electricity-market/balance-service/description-of-balance-model/) and [Nord Pool's transition timeline](https://www.nordpoolgroup.com/en/trading/transition-to-15-minute-market-time-unit-mtu/).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Characterizing uncertainty

    Recall from Part I that, if we observe information $Z=z$ before making a decision, the relevant statistical quantities are usually properties of the conditional distribution of the uncertain outcome. Let $Y$ denote an uncertain quantity, such as electricity generation in a particular hour. A point forecast describes one aspect of this distribution, whereas the distribution itself describes the different possible outcomes and their probabilities.

    !!! definition "Conditional distribution and conditional quantile"
        The conditional cumulative distribution function (CDF) of $Y$, given $Z=z$, is

        \[
        F_{Y\mid Z=z}(y)=\mathbb P(Y\leq y\mid Z=z).
        \]

        For $0<\tau<1$, the conditional quantile of order $\tau$ is

        \[
        Q_Y(\tau\mid z)=\inf\{y:F_{Y\mid Z=z}(y)\geq\tau\}.
        \]

        In other words, the quantile is the smallest threshold at which the cumulative probability reaches or exceeds $\tau$. It is fine for most parts to think of the \(\inf\) as a \(\min\) in our applications. For a continuous distribution with a strictly increasing CDF at the quantile, $F_{Y\mid Z=z}(Q_Y(\tau\mid z))=\tau$. With discrete outcomes, the cumulative probability may jump over $\tau$.

    ### Example: Forecasting wind power generation

    Suppose that we operate a wind power plant and want to estimate how much electricity it will produce during a particular hour tomorrow. To keep the example simple, assume that there are only two possible generation outcomes: 20 MWh during an hour with little wind and 80 MWh during an hour with strong wind.

    Suppose that, based on historical observations, both outcomes are equally likely. Without any additional information about tomorrow's weather conditions, our probability distribution for electricity generation is therefore

    \[
        \mathbb P(W=20)=0.5,
        \qquad
        \mathbb P(W=80)=0.5.
    \]

    Suppose now that we have access to a weather forecasting system. For simplicity, the system provides us with only two possible forecasts: a low-generation forecast and a high-generation forecast. Assume that both forecasts are equally likely and that the forecast correctly identifies the generation outcome 80% of the time, conditional on either forecast.

    To understand what this means, imagine observing 100 hours. Under our assumptions, we would expect to observe approximately the following frequencies:

    | | Low forecast | High forecast | Total |
    |---|---:|---:|---:|
    | Actual generation: 20 MWh | 40 | 10 | 50 |
    | Actual generation: 80 MWh | 10 | 40 | 50 |
    | Total | 50 | 50 | 100 |

    These are hypothetical frequencies used to illustrate the assumed probabilities, rather than actual observations.

    If we receive a low forecast, we restrict our attention to the first column of the table. The conditional probabilities of the two generation outcomes are then

    \[
        \begin{aligned}
            \mathbb P(W=20\mid Z=\text{low})&=\frac{40}{50}=0.8,\\
            \mathbb P(W=80\mid Z=\text{low})&=\frac{10}{50}=0.2.
        \end{aligned}
    \]

    Similarly, after receiving a high forecast, the conditional probabilities are

    \[
        \begin{aligned}
            \mathbb P(W=20\mid Z=\text{high})&=\frac{10}{50}=0.2,\\
            \mathbb P(W=80\mid Z=\text{high})&=\frac{40}{50}=0.8.
        \end{aligned}
    \]

    Notice that the forecast does not introduce any new possible generation outcomes. Instead, it changes the probabilities that we assign to the different outcomes.

    The following figure illustrates the cumulative distribution functions of electricity generation in these three information situations.
    """)
    return


@app.cell(hide_code=True)
def _(plt):
    _fig, _ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    for _p, _label, _color in [(0.8, "Low forecast", "#2563eb"),
                               (0.5, "No forecast", "#64748b"),
                               (0.2, "High forecast", "#d97706")]:
        _ax.step([0, 20, 80, 100], [0, _p, 1, 1], where="post",
                 color=_color, label=_label, linewidth=2)
    _ax.axhline(0.4, linestyle="--", color="0.35", label="Quantile level 0.4")
    _ax.set(xlabel="Generation (MWh)", ylabel="Cumulative probability",
            ylim=(-0.03, 1.05), title="How a forecast changes the conditional distribution")
    _ax.legend(loc="lower right", fontsize=9)
    _ax.grid(alpha=0.15)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Recall that the cumulative distribution function describes the probability that a random variable takes a value less than or equal to a given threshold. For example, after receiving a low forecast, the probability of producing at most 20 MWh is 0.8. Since there are no possible generation outcomes between 20 and 80 MWh, the cumulative probability remains constant at 0.8 throughout this interval. At 80 MWh, the cumulative probability increases to 1.

    The other two cumulative distribution functions can be constructed in the same manner.

    Let us now use these distributions to determine a particular quantile of electricity generation. The dashed horizontal line in the figure corresponds to the quantile level \(\tau=0.4\). Recall that the quantile is the smallest value of generation at which the cumulative probability reaches or exceeds this level.

    - Without a forecast, the cumulative probability reaches 0.5 at 20 MWh. Thus, the 40th percentile is 20 MWh.
    - Given a low forecast, the cumulative probability reaches 0.8 at 20 MWh. Thus, the conditional 40th percentile is
      also 20 MWh.
    - Given a high forecast, the cumulative probability at 20 MWh is only 0.2. We have to move to 80 MWh before the cumulative probability reaches or exceeds 0.4. Thus, the conditional 40th percentile is 80 MWh.

    For now, we have chosen the quantile level of 0.4 simply to illustrate how quantiles are determined from a distribution. In the following section, we will see how a particular quantile level arises naturally from the economic consequences of our decisions.

    The important observation here is that receiving additional information changes our description of the uncertainty.
    Consequently, statistical quantities such as the expected value and the quantiles of electricity generation may also change depending on the information available to us.

    ???- question "Conditional distributions ☠️"

        Calculate the expected generation and the 75th percentile in each of the three information situations in the figure. Why is the 75th percentile not necessarily an outcome below which exactly 75% of the probability lies?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Optimal decisions under asymmetric costs

    Let $q$ denote the quantity of electricity we commit to delivering during one hour and $W$ the uncertain actual generation during that hour. Both are measured in MWh. Suppose that a shortfall (choosing $q>W$) costs $a$ euros per MWh and a surplus (choosing $q<W$) costs $b$ euros per MWh, relative to a hypothetical reference sale. Assume that $a,b>0$ are known when the decision is made and that the commitment itself does not change generation or prices.

    Writing $(u)_+=\max\{u,0\}$, our loss is

    \[
    L(q,W)=a(q-W)_++b(W-q)_+.
    \]

    The following illustration uses the two generation outcomes from the previous section. Try changing the two unit costs and compare the cost-minimizing commitments across the three forecasts.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    shortfall_cost = mo.ui.slider(10, 100, step=15, value=55, label=r"Shortfall cost $a$ (€/MWh)", show_value=True)
    surplus_cost = mo.ui.slider(10, 100, step=15, value=55, label=r"Surplus cost $b$ (€/MWh)", show_value=True)
    mo.vstack([shortfall_cost, surplus_cost])
    return shortfall_cost, surplus_cost


@app.cell(hide_code=True)
def _(mo, np, plt, shortfall_cost, surplus_cost):
    _a, _b = shortfall_cost.value, surplus_cost.value
    _q = np.linspace(0, 100, 201)
    _tau = _b / (_a + _b)

    def _loss(q, w):
        return _a * np.maximum(q - w, 0) + _b * np.maximum(w - q, 0)

    _fig, _axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True, layout="constrained")
    _forecasts = [("No forecast", 0.5), ("Low forecast", 0.8), ("High forecast", 0.2)]
    _results = [
        "| Forecast | Minimum expected cost |",
        "| --- | ---: |",
    ]

    for _ax, (_title, _p) in zip(_axes, _forecasts):
        _expected = _p * _loss(_q, 20) + (1 - _p) * _loss(_q, 80)
        _opt = 20 if _tau <= _p else 80
        _minimum = np.min(_expected)

        _ax.plot(_q, _loss(_q, 20), color="#94a3b8", linestyle="--", label="Loss if W = 20")
        _ax.plot(_q, _loss(_q, 80), color="#d97706", linestyle="--", label="Loss if W = 80")
        _ax.plot(_q, _expected, color="#2563eb", linewidth=2.5, label="Expected loss")
        _tied = np.isclose(_tau, _p)
        if _tied:
            _ax.plot([20, 80], [_minimum, _minimum], color="#15803d", linewidth=4, zorder=5)
        else:
            _ax.scatter([_opt], [_minimum], color="#15803d", zorder=5)
        _ax.set(title=_title, xlabel="Commitment (MWh)", ylim=(0, None))
        _ax.grid(alpha=0.15)

        _note = " (all commitments from 20 to 80 MWh are optimal)" if _tied else ""
        _results.append(f"| {_title} | €{_minimum:,.0f}{_note} |")

    _axes[0].set_ylabel("Cost (€)")
    _handles, _labels = _axes[0].get_legend_handles_labels()
    _handles.append(plt.Line2D([], [], color="#15803d", marker="o", linewidth=3))
    _labels.append("Optimal commitment")
    _fig.legend(_handles, _labels, loc="outside lower center", fontsize=8, ncol=4)
    mo.vstack([_fig, mo.md(f"Critical fractile: {_tau:.3f}.\n\n" + "\n".join(_results))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Deriving the optimal decision

    The optimal commitment minimizes the expected loss given the available information. To derive the optimal commitment, let us first consider how the loss changes with $q$ for a fixed realization of generation $W=w$.

    - When $w<q$, increasing the commitment increases the shortfall and hence increases the loss at rate $a$.
    - When $w>q$, increasing the commitment reduces the surplus and hence decreases the loss at rate $b$.

    Thus,

    \[
        \frac{\partial L(q,w)}{\partial q}
        =
        \begin{cases}
            a, & w<q,\\
            -b, & w>q.
        \end{cases}
    \]

    The loss function is not differentiable at $w=q$. However, if the conditional CDF is continuous, then $\mathbb P(W=q\mid Z=z)=0$. Since the slopes of the loss function are also bounded, we can interchange differentiation and expectation. Assuming the expected loss is finite, we obtain

    \[
        \begin{aligned}
            \frac{\partial}{\partial q}\mathbb E[L(q,W)\mid Z=z]
            &=\mathbb E\left[\frac{\partial L(q,W)}{\partial q}\mid Z=z\right]\\
            &=a\mathbb P(W<q\mid Z=z)-b\mathbb P(W>q\mid Z=z)\\
            &=aF_{W\mid Z=z}(q)-b(1-F_{W\mid Z=z}(q))\\
            &=(a+b)F_{W\mid Z=z}(q)-b.
        \end{aligned}
    \]

    In other words, the derivative of the expected loss is a probability-weighted average of the two slopes of the loss function. At the optimal commitment, the expected marginal cost of increasing a shortfall should balance the expected marginal benefit of reducing a surplus.

    Setting the derivative equal to zero gives

    \[
        F_{W\mid Z=z}(q)=\frac{b}{a+b}.
    \]

    We can state this result more generally without assuming that the conditional distribution is continuous.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    !!! proposition "Optimal decision under asymmetric linear loss"

        Suppose that \(\mathbb E[|Y|\mid Z=z]<\infty\) and \(a,b>0\). An optimal decision for

        \[
            \min_{q\in\mathbb R}
            \mathbb E[a(q-Y)_++b(Y-q)_+\mid Z=z]
        \]

        is given by

        \[
            q^*(z)=Q_Y(\tau^*\mid z),
            \qquad
            \tau^*=\frac{b}{a+b}.
        \]

        The quantity \(\tau^*\) is called the *critical fractile*.

        If decisions are restricted to a closed interval \([\ell,u]\), an optimal decision is obtained by

        \[
            q^*_{[\ell,u]}(z)
            =\min\{u,\max\{\ell,Q_Y(\tau^*\mid z)\}\}.
        \]

        This follows from the convexity of the expected loss. If the uncertain outcome is nonnegative, as is the case
        with electricity generation, its quantiles are already nonnegative.

    Notice that the newsvendor problem presented in the [Probability Theory and Mathematical Preliminaries](https://ste-131-qadm.github.io/Lecture-Notes/Probability%20Theory%20and%20Mathematical%20Preliminaries/) chapter is a special case of this problem. Although we originally formulated the newsvendor problem as a profit-maximization problem, we can equivalently formulate it as a minimization problem by considering the profit lost due to ordering too many or too few newspapers.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- question "Revisiting the newsvendor problem ☠️☠️"

        Recall that in the newsvendor example we assumed that \(D\sim\mathcal U(0,100)\), the purchasing cost was \(c=2\) €, and the selling price was \(p=5\) €.

        1. What is the cost of ordering one newspaper more than the realized demand?
        2. How much profit do we lose by ordering one newspaper less than the realized demand?
        3. Express the opportunity loss in the form

            \[
                L(q,D)=a(q-D)_++b(D-q)_+.
            \]

        4. Use the proposition above to find the optimal order quantity. Compare your result with the one obtained in the earlier chapter.

        /// details | Hint 💡
        Consider the difference between the profit we would obtain if we knew the demand in advance and the profit we obtain by ordering \(q\) newspapers, i.e.

        \[
            L(q,D)=\pi(D,D)-\pi(q,D).
        \]

        ///
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The proposition also applies to discrete distributions, such as the distribution presented in the previous example of wind power generation. More generally, an unconstrained decision \(q\) is optimal if

    \[
        \mathbb P(Y<q\mid Z=z)
        \leq\tau^*
        \leq\mathbb P(Y\leq q\mid Z=z).
    \]

    Several quantities may minimize the expected loss. Our definition of a quantile selects the smallest of these optimal quantities.

    Notice that increasing the shortfall cost \(a\), while keeping \(b\) fixed, decreases the critical fractile. As failing to deliver becomes more expensive, the smallest optimal commitment can decrease or stay the same. In the two-outcome example with no forecast and \(b=40\), increasing \(a\) from 60 to 70 leaves the optimal commitment at 20 MWh. With symmetric costs, the optimal decision is a conditional median, not necessarily a conditional mean.

    These are still risk-neutral decisions in the sense that we are minimizing expected monetary cost. We have not introduced a separate preference against risk.

    ???- question "An agricultural delivery contract ☠️☠️"

        A farmer must decide how many tonnes of grain to commit to delivering before the harvest is known. Under-delivery costs 80€ per tonne of shortfall, while uncommitted surplus costs 20€ per tonne.

        1. Which quantile of the harvest distribution should the farmer estimate?
        2. What happens to the critical fractile and the optimal quantity if the shortfall cost doubles?
        3. Would the proposition still apply directly if the committed quantity influenced the farmer's production decisions and, consequently, the distribution of the harvest?

        For the last question, recall our discussion of optimization with feedback in Part I of Data-driven Decision Making.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The value of information

    Suppose a company could purchase a forecast from a weather service. How much should it be willing to pay? For the purposes of the following definitions, we assume that information does not itself change the outcome or the feasible decisions. The cost of obtaining information is initially excluded.

    Let $x\in\mathcal F$ be a decision, $Y$ the uncertain outcome and $L(x,Y)$ the resulting cost. Without additional information, the minimum expected cost is

    \[
    V_0=\min_{x\in\mathcal F}\mathbb E[L(x,Y)].
    \]

    If we can observe $Z$ before choosing a decision, we can choose a different decision $x^*(z)$ for each possible value of $Z$. The expected cost before receiving the information is

    \[
    V_Z=\mathbb E_Z\left[\min_{x\in\mathcal F}\mathbb E[L(x,Y)\mid Z]\right].
    \]

    The outer expectation averages over the different forecasts we might receive. The minimization is inside this expectation because we may respond to each forecast.

    !!! definition "Expected value of information"
        The expected value of the information $Z$ is

        \[
        \operatorname{VOI}(Z)=V_0-V_Z.
        \]

        This is the expected reduction in cost from using the information optimally. It is the most a risk-neutral decision-maker should pay for it under the stated assumptions.

    What if we knew $Y$ itself before choosing $x$? The minimum cost in each possible state could be attained. Averaging over states gives

    \[
    V_{\mathrm{PI}}=\mathbb E\left[\min_{x\in\mathcal F}L(x,Y)\right].
    \]

    !!! definition "Expected value of perfect information (EVPI)"
        \[
        \operatorname{EVPI}=V_0-V_{\mathrm{PI}}.
        \]

        Perfect information is a theoretical benchmark; it corresponds to the hindsight benchmark used in Part I, averaged over outcomes and compared with the optimal decision without information.

    !!! proposition "Bounds on the value of information"
        If the costs have well-defined finite expectations, the relevant optimal decision rules exist and are measurable, and the feasible set is the same in all three problems, then

        \[
        V_{\mathrm{PI}}\leq V_Z\leq V_0,
        \qquad 0\leq\operatorname{VOI}(Z)\leq\operatorname{EVPI}.
        \]

    Why? An optimal decision-maker who observes $Z$ could always ignore it and choose the decision attaining $V_0$. An optimal decision-maker who knows $Y$ can do at least as well as any decision made with imperfect information. Neither statement means that an *estimated* decision rule will necessarily perform better in new observations.

    ???- question "Order of optimization and expectation ☠️"

        Explain in your own words the difference in interpretation between the two expressions

        \[
            \mathbb E\left[\min_{x\in\mathcal F}L(x,Y)\right]
            \quad\text{and}\quad
            \min_{x\in\mathcal F}\mathbb E[L(x,Y)].
        \]

        In particular, when is the decision made relative to observing the realization of $Y$ in each case? Which of the two expressions is necessarily smaller than or equal to the other, and why?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Example: should we purchase a wind forecast?

    Return to our two possible generation outcomes, 20 and 80 MWh, each occurring with probability 0.5. We assume $a=60$ and $b=40$ €/MWh. A weather service provides a low or high wind forecast, each with probability 0.5. The corresponding conditional probabilities are the same as in the previous example and given again below.

    | Forecast | $\mathbb P(W=20\mid Z)$ | $\mathbb P(W=80\mid Z)$ | Optimal $q$ (MWh) | Conditional expected cost (€) |
    |---|---:|---:|---:|---:|
    | No forecast | 0.5 | 0.5 | 20 | 1 200 |
    | Low | 0.8 | 0.2 | 20 | 480 |
    | High | 0.2 | 0.8 | 80 | 720 |

    The optimal quantile level is $40/(60+40)=0.4$. Without a forecast, committing 20 MWh costs nothing if production is 20 MWh and 2 400€ if it is 80 MWh. Thus $V_0=1200$€. With a forecast, we use the conditional quantile for the observed forecast and obtain

    \[
    V_Z=0.5\cdot480+0.5\cdot720=600.
    \]

    With perfect information, $q=W$ and the cost is zero. Hence the forecast is worth €600 per decision period and the EVPI is 1 200€. The forecast reduces the cost but does not eliminate uncertainty.

    ???- question "How accurate must the forecast be? ☠️☠️☠️"
        Suppose the low and high forecasts are equally likely and each correctly identifies the generation state with probability $p\geq0.5$. With the same cost parameters, determine for which values of $p$ it is optimal to commit 80 MWh after a high forecast. At the threshold, identify all optimal commitments after a high forecast and indicate which one the smallest-quantile convention selects. For which values of $p$ does the information have strictly positive economic value?

        /// details | Hint 💡

        Consider the critical fractile.

        ///
    """)
    return


@app.cell(hide_code=True)
def _(plt):
    _fig, _ax = plt.subplots(figsize=(7.6, 2.8), layout="constrained")
    _labels = ["No forecast", "Imperfect forecast", "Perfect information"]
    _costs = [1200, 600, 0]
    _bars = _ax.barh(_labels, _costs, color=["#64748b", "#2563eb", "#15803d"])
    _ax.bar_label(_bars, labels=[f"€{v:,}" for v in _costs], padding=5)
    _ax.invert_yaxis()
    _ax.set(xlim=(0, 1400), xlabel="Expected deviation cost (€ per decision)")
    _ax.spines[["right", "top"]].set_visible(False)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Estimating the information required for a decision

    In a real application, we do not know the conditional distribution of generation. Fortunately, the previous proposition says that we do not have to estimate the entire distribution for this particular decision. We only need one conditional quantile.

    In Part I we saw that squared-error minimization targets the conditional mean. A corresponding loss for quantiles is the pinball loss. For a residual $u=y-q$, define

    \[
    \rho_\tau(u)=\tau(u)_++(1-\tau)(-u)_+.
    \]

    For $\tau=0.5$, this is one half of the absolute error. In general it penalizes positive and negative residuals differently. Notice that our economic loss can be written as

    \[
    L(q,W)=(a+b)\rho_{\tau^*}(W-q),\qquad \tau^*=\frac{b}{a+b}.
    \]

    Thus, unlike the maintenance scheduling problem, the statistical estimation loss can be chosen to be exactly proportional to the economic loss. We will use this fact to estimate a decision rule directly.

    ### Quantile regression

    Assume that we have observations $(z_i,y_i)$ for $i=1,\ldots,n$ and approximate a conditional quantile by a linear function $\beta_0+z_i^\top\beta$. We choose the coefficients by minimizing the sum of pinball losses:

    \[
    \min_{\beta_0,\beta}\sum_{i=1}^n\rho_\tau(y_i-\beta_0-z_i^\top\beta).
    \]

    This is called linear quantile regression. The linear specification is an approximation, not an assumption required for the earlier optimal-quantile result. For our case study $z_i$ will simply be a published wind generation forecast, and $y_i$ actual generation. At the economically relevant quantile level, fitting this model amounts to finding a linear commitment rule with a small historical deviation cost.

    ??? note "Connection to linear optimization"
        Introduce nonnegative residual variables $u_i,v_i$ such that $y_i-\beta_0-z_i^\top\beta=u_i-v_i$. Quantile regression can be formulated as the linear programme

        \[
        \begin{aligned}
        \min_{\beta_0,\beta,u,v}\quad &\sum_i[\tau u_i+(1-\tau)v_i]\\
        \text{subject to}\quad &y_i-\beta_0-z_i^\top\beta=u_i-v_i && i=1,\ldots,n,\\
        &u_i,v_i\geq0 && i=1,\ldots,n,\\
        &\beta_0,\beta\text{ unrestricted in sign.}
        \end{aligned}
        \]

        Since both residual costs are positive, at an optimum at least one of $u_i,v_i$ is zero for each observation. The problem is therefore equivalent to minimizing pinball loss. We will use `QuantileRegressor` from scikit-learn with the HiGHS solver rather than write another LP from scratch. Setting `alpha=0` gives the unregularized formulation above. As an exercise, you can implement the same formulation in Pyomo.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Case study: the value of wind forecasts in western Denmark

    We use the companion dataset for [Muñoz, Morales and Pineda (2020), *Feature-driven Improvement of Renewable Energy Forecasting and Trading*](https://doi.org/10.1109/TPWRS.2020.2975246), an IEEE Transactions on Power Systems article. The [research repository](https://github.com/groupoasys/2019_wind_producer) provides observations from 2015–2019 compiled from ENTSO-E, Energinet and Nord Pool. Their research studies data-driven decisions in electricity markets with dual-price imbalance settlement. Our exercise is a simpler application of the same decision-theoretic ideas, not a replication of their trading strategies.

    The DK1 bidding area covers western Denmark. We use its onshore wind generation and matching published forecasts, together with the area's observed spot and balancing prices. Onshore generation is aggregated over the bidding zone; for illustration, we model a small hypothetical portfolio with 1% of both the reported production and forecast. This rescaling changes the monetary amounts but not the percentage comparisons. It does not represent an identified wind farm or its forecast errors.

    !!! warning "What information would actually have been available?"

        The repository explicitly warns that its ENTSO-E day-ahead forecast series may be published after 18:00 on the preceding day and can be revised later. Nord Pool's day-ahead auction closes around noon Central European time. Consequently, these archived forecasts cannot be assumed to have been available at the auction's gate closure. Even availability by an evening decision deadline cannot be established from the delivery timestamps alone.

        We study a hypothetical next-day commitment made using the archived forecast, assuming that the forecast is available before delivery. This is a retrospective information-value experiment, not an implementable day-ahead bidding backtest. A real operational study requires an issue-time or vintage archive and a decision deadline. Observed spot and balancing prices should be used only for the final retrospective diagnostic, never to choose the commitments.

    We estimate the decision rules on 2017 and evaluate them on 2018. As in Part I, the evaluation uses later observations not used in fitting. We exclude the final two UTC days of 2017 from training as a simple buffer for the start of the test period; this does not solve the forecast-vintage limitation. No hyperparameters are tuned using the evaluation data.

    The following cell reads the original research CSV. If the file `dataset_wind_europe_2015_2019.csv` is available alongside the notebook (or in the working directory), it is used directly. Otherwise it is downloaded from the authors' public repository and saved alongside the notebook for future runs. No API credentials are required. The file is not bundled with these notes; see the repository for its data sources and licensing conditions.
    """)
    return


@app.cell(hide_code=True)
def _(BytesIO, NamedTemporaryFile, Path, pd, urlopen):
    def load_wind_data():
        filename = "dataset_wind_europe_2015_2019.csv"
        notebook_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
        cache_path = notebook_dir / filename
        candidates = (cache_path, Path.cwd() / filename)
        local_dataset = next((path for path in candidates if path.is_file()), None)
        csv_options = dict(sep=None, engine="python", encoding="utf-8-sig")

        if local_dataset is not None:
            return pd.read_csv(local_dataset, **csv_options)

        url = (
            "https://raw.githubusercontent.com/groupoasys/2019_wind_producer/"
            "master/dataset_wind_europe_2015_2019.csv"
        )
        try:
            with urlopen(url, timeout=60) as response:
                csv_bytes = response.read()
            frame = pd.read_csv(BytesIO(csv_bytes), **csv_options)
        except Exception as exc:
            raise RuntimeError(
                "Could not read the research data. Download the original CSV from "
                "https://github.com/groupoasys/2019_wind_producer and place it beside "
                "the notebook or in the working directory."
            ) from exc

        # Publish the cache only after the CSV has been parsed and fully written.
        with NamedTemporaryFile(dir=notebook_dir, delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)
            try:
                temporary_file.write(csv_bytes)
                temporary_file.close()
                temporary_path.replace(cache_path)
            finally:
                temporary_path.unlink(missing_ok=True)
        return frame


    raw_wind = load_wind_data()
    return (raw_wind,)


@app.cell
def _(raw_wind):
    raw_wind.head()
    return


@app.cell
def _(np, pd, raw_wind):
    _names = {
        "TimeUTC": "time", "DK1_won_real": "actual", "DK1_won_da": "forecast",
        "SpotPriceEUR": "spot", "BalancingPowerPriceUpEUR": "up_price",
        "BalancingPowerPriceDownEUR": "down_price",
    }
    _raw = raw_wind.copy()
    _raw.columns = _raw.columns.str.strip()
    _missing = set(_names) - set(_raw.columns)
    # Make sure all of the necessary columns are included
    if _missing:
        raise ValueError(f"Missing documented source columns: {sorted(_missing)}")
    wind = _raw[list(_names)].rename(columns=_names)
    # Change types and drop rows with missing values
    wind["time"] = pd.to_datetime(wind["time"], utc=True, errors="raise", dayfirst=True)
    wind = wind.dropna(subset=["time"])
    for _col in ["actual", "forecast", "spot", "up_price", "down_price"]:
        wind[_col] = pd.to_numeric(wind[_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    wind = wind.drop_duplicates().sort_values("time").reset_index(drop=True)
    if not wind["time"].is_unique:
        raise ValueError("Conflicting duplicate delivery timestamps; inspect source data.")
    if not (wind["time"] == wind["time"].dt.floor("h")).all():
        raise ValueError("Expected hourly delivery timestamps.")
    portfolio_share = 0.01
    wind[["actual", "forecast"]] *= portfolio_share
    usable = wind["actual"].ge(0) & wind["forecast"].ge(0)
    # Prepare train and test data
    _train_mask = (wind["time"] >= "2017-01-01") & (wind["time"] < "2017-12-30")
    _test_mask = (wind["time"] >= "2018-01-01") & (wind["time"] < "2019-01-01")
    wind_train = wind.loc[_train_mask & usable].copy()
    wind_test = wind.loc[_test_mask & usable].copy()
    for _frame in (wind_train, wind_test):
        if len(_frame) < 1000:
            raise ValueError("Insufficient paired forecast and production data in the chosen period.")
        _frame["error"] = _frame["actual"] - _frame["forecast"]
    assert wind_train["time"].max() < wind_test["time"].min()
    coverage = pd.DataFrame([
        {"Period": _label, "Expected hours (UTC)": _expected,
         "Source rows": int(_mask.sum()), "Paired usable hours": len(_frame),
         "Missing or unusable hours": _expected-len(_frame),
         "First usable hour": _frame["time"].min(), "Last usable hour": _frame["time"].max()}
        for _label, _expected, _mask, _frame in [
            ("2017 fitting", 363*24, _train_mask, wind_train),
            ("2018 evaluation", 365*24, _test_mask, wind_test)]
    ])
    return coverage, wind_test, wind_train


@app.cell(hide_code=True)
def _(coverage, mo, pd, plt, wind_train):
    _first = wind_train["time"].min().floor("D")
    _period = wind_train.loc[wind_train["time"] < _first + pd.Timedelta(days=7)]
    _fig, _axes = plt.subplots(2, 1, figsize=(9, 5.8), layout="constrained")
    _axes[0].plot(_period["time"], _period["actual"], label="Actual", color="#334155")
    _axes[0].plot(_period["time"], _period["forecast"], label="Published forecast", color="#2563eb", alpha=.85)
    _axes[0].set(ylabel="Generation (MWh per hour)", title="Example week from the fitting period (scaled portfolio)")
    _axes[0].legend()
    _axes[0].tick_params(axis="x", rotation=15)
    _axes[1].hist(wind_train["error"], bins=45, color="#64748b", alpha=.8)
    _axes[1].axvline(0, color="0.25", linestyle="--")
    _axes[1].set(xlabel="Actual minus forecast (MWh)", ylabel="Observed hours", title="Distribution of historical forecast errors")
    mo.vstack([coverage, _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Four decision rules and a benchmark

    Suppose the cost of failing to deliver electricity is 30€/MWh, while the opportunity cost of surplus production is 10€/MWh. These are hypothetical fixed costs, not price estimates. The corresponding optimal quantile level is 0.25. We compare four simple decision rules, all evaluated on the same recorded hours:

    | Rule | Commitment |
    |---|---|
    | Historical quantile | The 25th percentile of generation in the fitting period. No delivery-specific information is used. |
    | Published forecast | The published point forecast for the delivery hour, without adjusting for the costs. |
    | Error correction | The published forecast plus the historical 25th percentile of forecast errors. |
    | Conditional quantile | A linear quantile regression of actual generation on the published forecast. |
    | Perfect information | Actual generation in the delivery hour. This is a hindsight benchmark, not a feasible strategy. |

    The historical quantile is deliberately simple. A stronger historical strategy could use calendar information or previous generation observations.

    ### Adjusting forecasts using historical forecast errors

    Instead of directly using the published forecast as our commitment, we could investigate how accurate the forecasts have been in the past and use this information to adjust our future commitments.

    Let $\widehat W_t$ denote the published forecast for hour $t$ and define the forecast error as

    \[
        \varepsilon_t=W_t-\widehat W_t.
    \]

    We can estimate the distribution of the forecast errors using historical observations of forecasts and realized generation. In fact, we saw this empirical distribution in the histogram above.

    Recall that we are interested in the conditional quantile of generation given the published forecast. Since

    \[
        W=\widehat W+\varepsilon,
    \]

    we can express the conditional quantile of generation as

    \[
        Q_W(\tau\mid\widehat W=z)
        =z+Q_{\varepsilon}(\tau\mid\widehat W=z).
    \]

    Suppose now that the relevant quantile of the forecast error does not depend on the forecasted production level. In this case,

    \[
        Q_W(\tau\mid\widehat W=z)
        =z+Q_{\varepsilon}(\tau).
    \]

    Our decision rule is therefore to add the estimated historical $\tau$-quantile of the forecast errors to the published forecast.

    Notice that we only use forecast errors from the fitting period (2017) to estimate the adjustment. We do not need to observe the actual generation of the hour for which we are making the commitment.

    This type of approach is known as statistical forecast post-processing. For example, Holttinen et al. (2013) study a similar approach using Finnish wind power production data, although they allow the distribution of forecast errors to depend on the forecasted production level and forecast horizon. You should try modifying the method also in this case so that it can use the production level information. How does this change the ranking of methods?

    ### Relationship to quantile regression

    Our error-correction method can also be interpreted as a restricted form of linear quantile regression. Before imposing the nonnegativity constraint, the decision rules are

    \[
        \begin{aligned}
            q_{\mathrm{forecast}}(z)&=z,\\
            q_{\mathrm{correction}}(z)&=z+\widehat c_\tau,\\
            q_{\mathrm{regression}}(z)&=\widehat\beta_0+\widehat\beta_1z,
        \end{aligned}
    \]

    where $\widehat c_\tau$ is the empirical $\tau$-quantile of the historical forecast errors.

    Thus, the error-correction method allows us to shift the published forecast by a constant amount, whereas quantile regression allows us to change both the intercept and the slope. We use no other predictors, to isolate what can be learned from the published forecast.
    """)
    return


@app.cell
def _(QuantileRegressor, np, wind_test, wind_train):
    a, b = 30.0, 10.0
    tau = b / (a + b)

    def empirical_quantile(values, level):
        # Inverse of the empirical CDF
        return float(np.quantile(values, level, method="inverted_cdf"))

    def deviation_cost(q, w, a, b):
        return a * np.maximum(q-w, 0) + b * np.maximum(w-q, 0)

    def fit_decision_rules(train, test, level):
        # Compute quantile from the data
        historical = empirical_quantile(train["actual"], level)
        # Compute quantile of the forecast error
        error_shift = empirical_quantile(train["error"], level)
        # Fit the quantile regression model
        model = QuantileRegressor(quantile=level, alpha=0, solver="highs")
        model.fit(train[["forecast"]], train["actual"])
        decisions = test[["time", "actual", "forecast", "spot", "up_price", "down_price"]].copy()
        decisions["Historical quantile"] = historical
        decisions["Published forecast"] = test["forecast"]
        # Error correction: W = \hat W + ε
        decisions["Error correction"] = np.maximum(0, test["forecast"] + error_shift)
        # Conditional quantile: Q_W(τ|Z)
        decisions["Conditional quantile"] = np.maximum(0, model.predict(test[["forecast"]]))
        decisions["Perfect information"] = test["actual"]

        return decisions, model, historical, error_shift

    rules = ["Historical quantile", "Published forecast", "Error correction",
             "Conditional quantile", "Perfect information"]
    decisions, quantile_model, historical_quantity, error_adjustment = fit_decision_rules(wind_train, wind_test, tau)
    return (
        a,
        b,
        decisions,
        deviation_cost,
        error_adjustment,
        fit_decision_rules,
        historical_quantity,
        quantile_model,
        rules,
        tau,
    )


@app.cell(hide_code=True)
def _(
    error_adjustment,
    historical_quantity,
    mo,
    np,
    pd,
    plt,
    quantile_model,
    tau,
    wind_train,
):
    _fig, _ax = plt.subplots(figsize=(8, 5), layout="constrained")

    _x = np.linspace(0, wind_train["forecast"].max(), 200)

    # Estimate the OLS coefficients
    _ols_slope, _ols_intercept = np.polyfit(
        wind_train["forecast"], wind_train["actual"], deg=1
    )

    _ax.scatter(
        wind_train["forecast"], wind_train["actual"],
        s=5, alpha=.12, color="#64748b", label="Historical observations"
    )

    _ax.plot(
        _x, _x, linestyle="--", color="#64748b",
        label="Published forecast"
    )

    _ax.plot(
        _x, np.maximum(0, _x + error_adjustment),
        color="#d97706", label="Error correction"
    )

    _ax.plot(
        _x, np.maximum(0, quantile_model.predict(pd.DataFrame({"forecast": _x}))),
        color="#2563eb", linewidth=2,
        label=f"Conditional quantile ({tau:.2f})"
    )

    # OLS regression line
    _ax.plot(
        _x, _ols_intercept + _ols_slope * _x,
        color="#0d8209", linewidth=2,
        label="Conditional mean (OLS)"
    )

    _ax.axhline(
        historical_quantity, color="#15803d",
        linestyle=":", label="Historical quantile"
    )

    _ax.set(
        xlabel="Published generation forecast (MWh)",
        ylabel="Actual generation / commitment (MWh)",
        title="Learning a decision rule from the 2017 observations",
        xlim=(0, None), ylim=(0, None)
    )

    _ax.legend(fontsize=8)

    mo.vstack([
        _fig,
        mo.md(
            f"The fitted commitment rule before clipping is "
            rf"$q(z)={quantile_model.intercept_:.2f}"
            f"{quantile_model.coef_[0]:+.3f}z$ MWh. "
            f"The unconditional forecast-error correction is "
            f"{error_adjustment:+.2f} MWh. "
            f"The fitted OLS regression is "
            rf"$m(z)={_ols_intercept:.2f}{_ols_slope:+.3f}z$ MWh."
        )
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What is the economic value of the forecast?

    Let $\widehat q_t$ be a commitment constructed using the information for delivery hour $t$, and $w_t$ the subsequent observed production. For the later observations we calculate the average realized cost

    \[
    \widehat V=\frac{1}{n}\sum_{t=1}^n L(\widehat q_t,w_t).
    \]

    The difference between the average cost of the historical strategy and a forecast-based strategy estimates the economic improvement of that particular rule relative to the historical strategy. It is not necessarily the theoretical value of information: neither estimated rule is guaranteed to be optimal. In the same way, the historical rule's cost relative to hindsight is an empirical benchmark for the possible improvement, not necessarily the true EVPI.

    We also report the fraction of observations at or below the commitment. For an accurately estimated conditional quantile of a continuous distribution, this should be approximately $\tau^*$. Overall coverage alone does not establish that the conditional quantile is correct. For example, errors at different forecast levels might cancel out. Note also that for our fixed costs the pinball loss and the economic cost would give identical rankings; reporting both is unnecessary.
    """)
    return


@app.cell(hide_code=True)
def _(a, b, decisions, deviation_cost, mo, np, pd, plt, rules):
    _w = decisions["actual"].to_numpy()
    _base = deviation_cost(decisions["Historical quantile"].to_numpy(), _w, a, b).mean()
    results = pd.DataFrame([
        {"Rule": _rule,
         "Mean cost (€/hour)": (_cost := deviation_cost(decisions[_rule].to_numpy(), _w, a, b).mean()),
         "Saving vs historical (€/hour)": _base-_cost,
         "Shortfall (MWh/hour)": np.maximum(decisions[_rule]-_w,0).mean(),
         "Surplus (MWh/hour)": np.maximum(_w-decisions[_rule],0).mean(),
         "Observed coverage": (float(np.mean(_w <= decisions[_rule])) if _rule != "Perfect information" else np.nan)}
        for _rule in rules
    ])
    _fig, _ax = plt.subplots(figsize=(8.5, 3.5), layout="constrained")
    _bars = _ax.barh(results["Rule"], results["Mean cost (€/hour)"],
                     color=["#64748b", "#94a3b8", "#d97706", "#2563eb", "#15803d"])
    _ax.bar_label(_bars, fmt="%.2f", padding=4)
    _ax.invert_yaxis()
    _ax.set(xlabel="Mean realized deviation cost (€/observed hour)", title="Evaluation on the 2018 observations",
            xlim=(0, max(1, results["Mean cost (€/hour)"].max()*1.25)))
    _ax.grid(axis="x", alpha=.15)
    _ax.spines[["top", "right"]].set_visible(False)
    _raw = results.set_index("Rule")["Mean cost (€/hour)"]
    _saving = _raw["Historical quantile"]-_raw["Conditional quantile"]
    _additional = _raw["Published forecast"]-_raw["Conditional quantile"]
    mo.vstack([results.round(3), _fig,
               mo.md(f"The conditional-quantile rule changes the mean cost relative to the historical rule by a saving of {_saving:,.2f}€ per observed hour. Relative to committing the published forecast directly, its saving is {_additional:,.2f}€ per observed hour.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- question "Would you pay for the forecast? ☠️☠️"
        Use the results table to compare the cost of the historical strategy to the cost of the conditional-quantile strategy. If a forecasting service charged a fixed amount per hour, what is the largest price justified by these retrospective results? Is it necessarily the true expected value of information? What additional evidence would you want before signing a multi-year contract?

    ???- question "The forecast is already available ☠️☠️"
        Compare the published forecast and the conditional-quantile rule. Both use the same delivery-specific forecast. Why is the difference in their costs not the value of receiving an additional forecast? What does it measure instead?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What changes when the economic consequences change?

    We repeat the same calculation with three pre-specified cost ratios while keeping their sum at €40/MWh. At each ratio we estimate the historical quantile, error correction, and conditional quantile using the 2017 observations. We evaluate those three rules and the unchanged published forecast on the same 2018 observations. The change in the statistical target is entirely due to the change in the economic objective. The results are a sensitivity analysis, not a procedure for selecting the cost parameters on the evaluation data.
    """)
    return


@app.cell(hide_code=True)
def _(
    decisions,
    deviation_cost,
    fit_decision_rules,
    mo,
    pd,
    plt,
    rules,
    wind_test,
    wind_train,
):
    _rows = []
    for _a, _b in [(30.,10.), (20.,20.), (10.,30.)]:
        _tau = _b/(_a+_b)
        if _tau == .25:
            _d = decisions
        else:
            _d, _, _, _ = fit_decision_rules(wind_train, wind_test, _tau)
        for _rule in rules[:-1]:
            _rows.append({"Quantile level": _tau, "Rule": _rule,
                          "Mean commitment (MWh)": _d[_rule].mean(),
                          "Mean cost (€/hour)": deviation_cost(_d[_rule],_d["actual"],_a,_b).mean()})
    sensitivity = pd.DataFrame(_rows)
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for _rule, _color in zip(rules[:-1], ["#64748b", "#94a3b8", "#d97706", "#2563eb"]):
        _s = sensitivity.loc[sensitivity["Rule"] == _rule]
        _axes[0].plot(_s["Quantile level"], _s["Mean commitment (MWh)"], marker="o", color=_color, label=_rule)
        _axes[1].plot(_s["Quantile level"], _s["Mean cost (€/hour)"], marker="o", color=_color, label=_rule)
    _axes[0].set(xlabel="Economically relevant quantile", ylabel="Mean commitment (MWh)")
    _axes[1].set(xlabel="Economically relevant quantile", ylabel="Mean deviation cost (€/hour)")
    for _ax in _axes:
        _ax.set_xticks([.25,.5,.75])
        _ax.grid(alpha=.15)
    _axes[0].legend(fontsize=7)
    mo.vstack([_fig, mo.md("The published forecast does not change when the cost ratio changes. The fitted quantile rules can change. Separately estimated linear quantiles are not constrained to be ordered at every forecast value; crossings are possible." )])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The left figure shows how the average electricity commitment changes when we change the relative costs of shortfalls and
    surpluses. As expected, the quantile-based decision rules tend to increase their commitments as the critical fractile increases. The published forecast remains unchanged because it does not account for the economic consequences of forecasting errors.

    In these data, the historical commitment changes considerably more across cost ratios than the average forecast-based commitments. The historical rule uses quantiles of generation across all fitting hours. The conditional quantile rule uses fitted quantiles at each forecast level, where the spread depends on that level and can be wider or narrower than the spread across all hours.

    The right figure illustrates the economic value of the forecast information. All three forecast-based decision rules considerably outperform the historical quantile strategy under the assumed cost structures. However, the conditional quantile regression does not necessarily outperform the published forecast in every case. Recall that we are estimating the conditional quantile rather than observing its true value.

    The realized costs of the published forecasts change because we change the economic consequences of the forecasting errors rather than the forecasts themselves.
    """)
    return


@app.cell(hide_code=True)
def _(plt):
    # Illustrative electricity prices (€/MWh)
    _spot = 40
    _up = 60
    _down = 30

    _a = _up - _spot
    _b = _spot - _down

    _blue = "#2563eb"
    _orange = "#d97706"
    _gray = "#475569"

    regulation_price_fig, _ax = plt.subplots(figsize=(9, 5), dpi=140)

    # Areas representing deviation costs
    _ax.fill_between(
        [0, 1], _spot, _up,
        color=_blue, alpha=0.12
    )

    _ax.fill_between(
        [0, 1], _down, _spot,
        color=_orange, alpha=0.12
    )

    # Price levels
    _ax.hlines(_up, 0, 1, color=_blue, linewidth=2.5)
    _ax.hlines(_spot, 0, 1, color=_gray, linewidth=2.5)
    _ax.hlines(_down, 0, 1, color=_orange, linewidth=2.5)

    # Labels for the prices
    _ax.text(
        1.07, _up,
        rf"Up-regulation price $P^{{\mathrm{{up}}}}={_up}$",
        va="center", color=_blue, fontsize=11
    )

    _ax.text(
        1.07, _spot,
        rf"Spot price $P={_spot}$",
        va="center", color=_gray, fontsize=11
    )

    _ax.text(
        1.07, _down,
        rf"Down-regulation price $P^{{\mathrm{{down}}}}={_down}$",
        va="center", color=_orange, fontsize=11
    )

    # Arrows illustrating the price differences
    _ax.annotate(
        "",
        xy=(0.15, _up),
        xytext=(0.15, _spot),
        arrowprops=dict(
            arrowstyle="<->", color=_blue, linewidth=1.5
        )
    )

    _ax.annotate(
        "",
        xy=(0.15, _spot),
        xytext=(0.15, _down),
        arrowprops=dict(
            arrowstyle="<->", color=_orange, linewidth=1.5
        )
    )

    # Labels for the deviation costs
    _ax.text(
        0.57, (_up + _spot) / 2,
        rf"$a=P^{{\mathrm{{up}}}}-P={_a}$"
        "\nShortfall cost",
        ha="center", va="center",
        color=_blue, fontsize=12
    )

    _ax.text(
        0.57, (_spot + _down) / 2,
        rf"$b=P-P^{{\mathrm{{down}}}}={_b}$"
        "\nSurplus cost",
        ha="center", va="center",
        color=_orange, fontsize=12
    )

    # Figure formatting
    _ax.set_xlim(0, 2.45)
    _ax.set_ylim(0, 70)
    _ax.set_xticks([])
    _ax.set_ylabel("Electricity price (€/MWh)", fontsize=12)
    _ax.set_title(
        "Electricity prices and the costs of deviations",
        fontsize=14, pad=15
    )

    _ax.spines[["top", "right", "bottom"]].set_visible(False)
    _ax.spines["left"].set_color(_gray)

    _ax.set_axisbelow(True)
    _ax.grid(axis="y", alpha=0.12)

    regulation_price_fig.tight_layout()
    return (regulation_price_fig,)


@app.cell(hide_code=True)
def _(mo, regulation_price_fig):
    import io as _io

    with _io.BytesIO() as _buffer:
        regulation_price_fig.savefig(_buffer, format="png")
        _price_image = mo.image(_buffer, alt="Illustration of spot, up-regulation, and down-regulation prices")

    mo.md(rf"""
    ## Beyond fixed deviation costs: actual electricity prices

    The previous analysis has used real generation and forecast observations but fixed hypothetical costs. Are fixed costs a realistic description of the electricity market? Consider a simplified dual-price-style settlement: a producer sells $q$ MWh at a reference spot price $P$, purchases a shortfall at $P^{{\mathrm{{up}}}}$, or sells surplus at $P^{{\mathrm{{down}}}}$. Under these buying and selling rules, its revenue is

    \[
    R(q,W)=Pq-P^{{\mathrm{{up}}}}(q-W)_++P^{{\mathrm{{down}}}}(W-q)_+.
    \]

    Relative to the reference revenue $PW$, the loss is

    \[
    PW-R(q,W)=(P^{{\mathrm{{up}}}}-P)(q-W)_++(P-P^{{\mathrm{{down}}}})(W-q)_+.
    \]

    When $P^{{\mathrm{{up}}}}\geq P\geq P^{{\mathrm{{down}}}}$, both deviation-cost coefficients are nonnegative.

    !!! note "Up- and down-regulation prices"

        Electricity production and consumption must be kept in balance continuously. Since actual production and consumption may differ from the quantities traded in the day-ahead and intraday markets, transmission system operators (TSOs), such as Fingrid in Finland and Energinet in Denmark, procure balancing energy to maintain this balance.

        - Up-regulation refers to increasing electricity production or reducing consumption when additional power is needed. The up-regulation price reflects the price of balancing energy activated in this direction.
        - Down-regulation refers to reducing electricity production or increasing consumption when there is excess power. The down-regulation price reflects the price of balancing energy activated in this direction.

        {_price_image}

        These prices are determined in balancing energy markets, including the markets for manual and automatic frequency restoration reserves (mFRR and aFRR).

        The Nordic electricity market has undergone several changes since the period covered by our dataset. On 1 November 2021, the Nordic countries transitioned from a dual-price imbalance settlement model to a single-price model. Under the current model, positive and negative imbalances within the same market balance area and settlement period are settled at the same imbalance price.

        Up- and down-regulation prices are still used in the balancing energy markets and remain important inputs in determining the imbalance price. However, the settlement price now depends on the prevailing regulation direction of the electricity system and the applicable national pricing rules, rather than solely on whether an individual market participant has a surplus or a shortfall.

        Consequently, a deviation that helps restore the system's balance may be financially beneficial to the market participant, rather than necessarily resulting in a loss.

        Another significant change is the transition to finer temporal resolution. The Nordic mFRR energy market moved to 15-minute market periods in March 2025, and the European day-ahead market followed for electricity delivered from 1 October 2025.

        Our simplified dual-price model and hourly historical data depicts the historical context, rather than the contemporary state of Nordic electricity trading.

        Further information can be found in [Fingrid's description of the balancing energy market](https://www.fingrid.fi/en/electricity-market/reserves/reserve-products/balancing-energy-and-balancing-capacity-markets-mfrr/), the [Nordic Imbalance Settlement Handbook](https://www.esett.com/handbook/) and [Nord Pool's description of the transition to 15-minute market periods](https://www.nordpoolgroup.com/en/trading/transition-to-15-minute-market-time-unit-mtu/).

    This explains the two unit costs in our model. In an actual market, the price differences fluctuate and may depend on the system imbalance. They are not generally known before delivery. Actual settlement also depends on the applicable market rules and the balance responsible party's net position. In particular, in a single-price model a deviation that helps the system may be financially beneficial. The positive-cost model is not a general representation of such a market.

    Let us inspect the price differences in the actual 2018 DK1 data. The following diagnostic is not used to fit any of our rules. We do not assume that balancing-power price fields alone establish a producer's actual settlement prices.
    """)
    return


@app.cell(hide_code=True)
def _(a, b, decisions, deviation_cost, mo, np, pd, plt, rules):
    _price = decisions.dropna(subset=["spot", "up_price", "down_price"]).copy()
    if _price.empty:
        _output = mo.md("No complete spot and balancing price observations in the selected evaluation sample.")
    else:
        _price["Up minus spot"] = _price["up_price"]-_price["spot"]
        _price["Spot minus down"] = _price["spot"]-_price["down_price"]
        _spreads = ["Up minus spot", "Spot minus down"]
        _summary = pd.DataFrame([
            {"Price difference (€/MWh)": _col, "Mean": _price[_col].mean(),
             "Median": _price[_col].median(), "90th percentile": _price[_col].quantile(.9),
             "99th percentile": _price[_col].quantile(.99),
             "Share equal to zero": np.isclose(_price[_col],0).mean(),
             "Share negative": (_price[_col]<-1e-8).mean()}
            for _col in _spreads])
        _fig, _ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
        for _col, _color in zip(_spreads, ["#2563eb", "#d97706"]):
            _sorted = np.sort(_price[_col].to_numpy())
            _ax.step(_sorted, np.arange(1,len(_sorted)+1)/len(_sorted), where="post", color=_color, label=_col)
        # Symmetric log retains extreme and negative values while making small spreads visible.
        _ax.set_xscale("symlog", linthresh=5)
        _ax.set(xlabel="Observed price difference (€/MWh, symmetric log scale)", ylabel="Cumulative fraction",
                title="Historical DK1 spot and balancing price differences")
        _ax.legend()
        _ax.grid(alpha=.15)
        # Optional counterfactual: use actual price spreads ONLY to score the
        # already fixed commitments, never as information at decision time.
        _ordered = _price.loc[(_price["Up minus spot"] >= 0) & (_price["Spot minus down"] >= 0)]
        if _ordered.empty:
            _replay = mo.md("No rows satisfy the price ordering assumed in the simplified settlement formula.")
        else:
            _replay_table = pd.DataFrame([
                {"Rule": _rule,
                 "Fixed cost (€/hour)": deviation_cost(_ordered[_rule], _ordered["actual"], a, b).mean(),
                 "Observed-spread cost (€/hour)": deviation_cost(
                     _ordered[_rule], _ordered["actual"], _ordered["Up minus spot"], _ordered["Spot minus down"]).mean()}
                for _rule in rules
            ])
            _replay = mo.vstack([
                mo.md(f"""We can score the same commitments in the hypothetical dual-price-style model using the observed hourly spreads instead of the fixed costs. Both columns below use the same {len(_ordered):,} hours with complete prices satisfying the assumed price ordering. This is {len(_ordered)/len(_price):.1%} of the complete-price sample. We omit the other {len(_price)-len(_ordered):,} hours. No rule is refitted.

                This does not reconstruct historical settlement invoices or an actual market trading strategy. The comparison applies only to hours that satisfy the assumed price ordering. The comparison also does not establish that the conditional-quantile rule is optimal under uncertain costs."""),
                _replay_table.round(3),
            ])
        _output = mo.vstack(
            [
                mo.md(f"Complete price observations: {len(_price):,} of {len(decisions):,} paired hours."),
                _summary.round(3),
                _fig,
                _replay
            ]
        )
    _output
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A negative spread means that the corresponding price difference reverses the ordering assumed by the nonnegative-cost model. The distribution plot includes these hours. The cost comparison uses only hours with both spreads nonnegative.

    Notice that the median price differences are practically zero, whereas the means and especially the higher quantiles are
    considerably larger. The distributions are strongly right-skewed: during many hours the economic consequences of deviations may be negligible, while during some hours even a moderate forecasting error may become expensive.

    For example, the 99th percentile of the difference between the up-regulation price and the spot price is approximately 52€/MWh. Under our simplified settlement model, a shortfall of 10 MWh during such an hour would incur a deviation cost of approximately 520€. The same shortfall during an hour when the two prices are nearly equal would have practically no economic consequence.

    Notice also that the observed mean price differences are considerably smaller than the fixed unit costs used in our
    previous analysis. The earlier cost parameters were chosen to illustrate the effects of asymmetric costs rather than to
    represent the average historical settlement costs.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Decisions with uncertain unit costs

    A more general decision problem would treat the unit costs as uncertain quantities,

    \[
        A=P^{\mathrm{up}}-P,
        \qquad
        B=P-P^{\mathrm{down}}.
    \]

    Even if both are nonnegative, the relevant optimization problem becomes

    \[
        \min_q\mathbb E[A(q-W)_++B(W-q)_+\mid Z=z].
    \]

    Recall that in Part I we were able to replace uncertain objective coefficients with their conditional expectations. Could we do something similar here and simply replace \(A\) and \(B\) with their conditional expectations?

    Recall that for two random variables \(X\) and \(Y\), under suitable moment conditions,

    \[
        \mathbb E[XY]
        =
        \mathbb E[X]\mathbb E[Y]+\operatorname{Cov}(X,Y).
    \]

    Consequently, we can write the expected shortfall cost as

    \[
        \begin{aligned}
            \mathbb E[A(q-W)_+\mid Z=z]
            &=\mathbb E[A\mid Z=z]\,
              \mathbb E[(q-W)_+\mid Z=z]\\
            &\quad+\operatorname{Cov}(A,(q-W)_+\mid Z=z).
        \end{aligned}
    \]

    An analogous result holds for the expected surplus cost. Replacing the uncertain unit costs with their conditional expectations would ignore these covariance terms.

    This dependence may be particularly important in electricity markets. Suppose that wind power production is unexpectedly low across a large geographical area. Not only might an individual producer face a shortfall, but the electricity system as a whole might also require additional generation. Consequently, the producer could face a large shortfall precisely when purchasing additional electricity is particularly expensive.

    A single ordinary conditional quantile of generation is therefore not generally sufficient for determining the optimal commitment. Instead, we need information about the joint behaviour of electricity generation and prices.

    Moreover, the distributions of the observed price differences suggest that a considerable proportion of the financial losses could arise during relatively few hours, particularly if large price differences coincide with large forecasting errors. A producer may therefore care not only about expected revenue but also about the risk of large financial losses.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- question "Replacing uncertain costs with their expectations ☠️☠️"

        Suppose that the random vector \((A,B)\) and electricity generation \(W\) are conditionally independent given the available information \(Z=z\).

        1. Using the conditional independence assumption, show that the expected loss satisfies

            \[
                \begin{aligned}
                    \mathbb E[L(q,W)\mid Z=z]
                    &=\mathbb E[A\mid Z=z]\mathbb E[(q-W)_+\mid Z=z]\\
                    &\quad+\mathbb E[B\mid Z=z]\mathbb E[(W-q)_+\mid Z=z].
                \end{aligned}
            \]

            Explain why this allows us to replace the uncertain unit costs $A$ and $B$ with their conditional expectations when solving the optimization problem.
        2. Assuming these conditional expectations are positive, derive the economically relevant conditional quantile
           of electricity generation.
        3. Why might the conditional independence assumption be unrealistic in an electricity market?

    In Part III we will consider several uncertain quantities jointly and study how to account for the distribution of financial outcomes, rather than only their expectation.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Further exercises

    ???- question "Quantiles and asymmetric costs ☠️☠️"
        An uncertain harvest is 10, 30, 60 or 90 tonnes with probabilities 0.2, 0.3, 0.4 and 0.1. Calculate the expected harvest and the 80th percentile. If a surplus costs €80 per tonne and a shortfall €20 per tonne, where surplus means producing more than the committed quantity, what is the optimal commitment? Write down the loss function first.

    ???- question "Perfect information ☠️☠️"
        An operator's optimal expected cost is €12,000 without a forecasting service and €9,000 with it. With perfect information it would be €7,000. Calculate the VOI and EVPI. Is a €3,500 forecast fee justified? Explain why the theoretical VOI cannot exceed EVPI.

    ???- question "Estimation with linear optimization ☠️☠️☠️"
        Formulate the linear programme for estimating the 25th percentile of generation as a linear function of the published forecast. Implement the formulation in Pyomo using a subset of the fitting data, and compare its predictions and objective with `QuantileRegressor` fitted on the same subset. Allow for multiple optimal coefficient vectors.

    ???- question "An operational trading strategy ☠️☠️☠️"
        What further data and model assumptions would be necessary to claim that the conditional-quantile strategy would have improved the actual profits of a wind producer in DK1? Discuss the timing of forecasts, changes in settlement rules, the possibility of intraday trading and the distinction between an aggregate portfolio and an individual wind farm.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References

    - [Pinson, P., Chevallier, C. and Kariniotakis, G. (2007). Trading Wind Generation From Short-Term Probabilistic Forecasts of Wind Power. IEEE Transactions on Power Systems, 22(3), 1148–1156.](https://doi.org/10.1109/TPWRS.2007.901117) Probabilistic forecasts and trading decisions in a real wind-farm case.
    - [Muñoz, M. A., Morales, J. M. and Pineda, S. (2020). Feature-Driven Improvement of Renewable Energy Forecasting and Trading. IEEE Transactions on Power Systems, 35(5), 3753–3763.](https://doi.org/10.1109/TPWRS.2020.2975246) [Data repository and documentation.](https://github.com/groupoasys/2019_wind_producer) Source of the empirical observations and inspiration for the feature-based decision rule.
    - [Muñoz, M. A., Pinson, P. and Kazempour, J. (2023). Online Decision Making for Trading Wind Energy. Computational Management Science.](https://doi.org/10.1007/s10287-023-00462-2) Extensions to changing economic conditions and online decisions, with a Danish case study.
    - [Ea Energy Analyses / IEA Wind Task 36. Value of Forecast for a Wind Power Plant Owner.](https://www.ea-energianalyse.dk/en/new-report-on-the-value-of-wind-power-forecasting/) Industry-oriented analysis of different trading strategies and German offshore wind.
    - [The Hybrid Renewable Energy Forecasting and Trading Competition 2024. International Journal of Forecasting.](https://doi.org/10.1016/j.ijforecast.2025.10.005) A practical example of forecast and bid submissions made before delivery. [Competition data.](https://zenodo.org/records/13950764)
    - [Nord Pool: Day-ahead market](https://www.nordpoolgroup.com/en/the-power-market/Day-ahead-market/), [Fingrid: Description of balance model](https://www.fingrid.fi/en/electricity-market/balance-service/description-of-balance-model/), [eSett: Nordic Imbalance Settlement Handbook](https://www.esett.com/handbook/). Market context and settlement rules.
    - Holttinen, H., Miettinen, J. J., & Sillanpää, S. (2013). Wind power forecasting accuracy and uncertainty in Finland. VTT Technical Research Centre of Finland. VTT Technology No. 95 [https://publications.vtt.fi/pdf/technology/2013/T95.pdf](https://publications.vtt.fi/pdf/technology/2013/T95.pdf)
    """)
    return


if __name__ == "__main__":
    app.run()
