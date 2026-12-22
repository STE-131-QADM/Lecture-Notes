# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.25.2,<0.26",
#     "numpy>=1.26",
#     "pandas>=2.2",
#     "matplotlib>=3.8",
#     "scipy>=1.11",
#     "scikit-learn>=1.5",
#     "pyomo>=6.8",
#     "highspy>=1.8",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pyomo.environ as pyo
    import sklearn
    from scipy.special import ndtr as normal_cdf, ndtri as normal_quantile
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return (
        GridSearchCV,
        LogisticRegression,
        RandomForestRegressor,
        StandardScaler,
        TimeSeriesSplit,
        make_pipeline,
        mo,
        normal_cdf,
        np,
        pd,
        plt,
        pyo,
        sklearn,
    )


@app.cell(hide_code=True)
def _():
    import ast
    import inspect
    import json
    import sys
    import textwrap
    from functools import lru_cache
    from hashlib import sha256
    from pathlib import Path
    from tempfile import NamedTemporaryFile
    from urllib.parse import urlencode
    from urllib.request import urlopen
    import joblib
    from joblib import Memory, Parallel, cpu_count, delayed, parallel_config

    return (
        Memory,
        NamedTemporaryFile,
        Parallel,
        Path,
        ast,
        cpu_count,
        delayed,
        inspect,
        joblib,
        json,
        lru_cache,
        parallel_config,
        sha256,
        sys,
        textwrap,
        urlencode,
        urlopen,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Data-driven Decision Making Part III: Joint Uncertainty and Scenario-based Optimization

    <style>
    .md-typeset a[href^="http://"], .md-typeset a[href^="https://"] { color: #1976D2 !important; }
    .md-typeset a[href^="http://"]:hover, .md-typeset a[href^="https://"]:hover { color: #0D47A1 !important; }
    </style>

    In Part I we used statistical predictions to determine the coefficients of an optimization problem. In Part II we saw that the costs of making a decision determine which features of a probability distribution we need to estimate. For a single-period problem with asymmetric costs this led us to conditional quantiles.

    Now we will introduce stochastic programming, the value of the stochastic solution and risk-sensitive optimization before applying them to water reservations. In this lecture we consider decisions that have consequences over several periods. We will use the inventory models studied earlier in the course as a starting point, but allow future water requirements to be uncertain. The principal application is irrigation water management on a hypothetical Finnish potato farm.

    We will study:

    1. Constructing predictive scenarios using statistical models and historical prediction errors.
    2. Formulating a stochastic optimization problem with a common decision and scenario-dependent outcomes.
    3. Accounting for particularly unfavorable outcomes using Value at Risk (VaR) and Conditional Value at Risk (CVaR).
    4. Using mixed-integer linear optimization to choose booking days and volumes, then evaluating those decisions over consecutive weeks.

    What information about future demand do we need to choose a reservation schedule? We will hold the daily forecasts fixed and change which days occur together. Does that change the schedule, and how much is the change worth?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Water management on a Finnish farm

    Finland generally has abundant water resources, but that does not mean water is available at the time and place where crops need it. Dry periods during the relatively short growing season can be particularly important for potatoes and specialty crops. In its 2023 farmland management and irrigation survey, the Natural Resources Institute Finland (Luke) reports that nearly all irrigation water used in Finland is surface water. Irrigation is not universal. See also Luke’s KAUKO project.

    Our example is situated near Tyrnävä, Northern Ostrobothnia. The WATERAGRI pilot in Tyrnävä studied a potato field of approximately 7 hectares, including water retention, irrigation and drainage. A more recent reservoir-operation study by Gohari et al. (2026) investigates storage capacities per hectare and drought resilience in boreal agriculture.

    Suppose a farm near Tyrnävä has a five-hectare potato block and a small irrigation pond. The pond can be replenished from an existing, authorized surface-water supply using a shared pumping service. The farm books pumping capacity for the next seven days in advance, since the equipment is also used by other farms. Irrigation water is taken from the pond as needed. A booked pump can be stopped when the pond is full but the reservation is still paid for.

    The service arrangement, farm size, pond, operating costs and water availability used below are hypothetical. They are not measurements from the WATERAGRI field. We use historical weather near Tyrnävä to construct a weather-dependent irrigation request. The study is a teaching model with a thematic connection to the WATERAGRI projects.
    """)
    return


@app.cell(hide_code=True)
def _(np, plt):
    from matplotlib.patches import Polygon as _Polygon, Ellipse as _Ellipse, FancyBboxPatch as _Box

    _fig, _ax = plt.subplots(figsize=(11, 4.25), layout="constrained")
    _ax.set(xlim=(0, 110), ylim=(0, 42), aspect="equal")
    _ax.axis("off")
    _ink, _blue, _green, _earth = "#183447", "#126799", "#286345", "#885734"

    def _label(x, y, text, color=_ink, size=10, bold=False):
        _ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color,
                 weight="bold" if bold else "normal", linespacing=1.25)

    def _arrow(start, end, color=_blue, dashed=False):
        _ax.annotate("", xy=end, xytext=start, arrowprops=dict(
            arrowstyle="-|>", color=color, lw=1.9, mutation_scale=13,
            linestyle=(0,(4,3)) if dashed else "-", shrinkA=0, shrinkB=0))

    # Both stores keep water from one day to the next.
    for _x, _bg, _edge in [(27,"#eef8fe","#8dbdd4"), (74,"#f2f8ee","#a1c7a6")]:
        _ax.add_patch(_Box((_x,10), 26, 19, boxstyle="round,pad=0.1,rounding_size=1.3",
                           facecolor=_bg, edgecolor=_edge, linewidth=1.1))
    _label(40,25.9,"Pond inventory",_blue,12,True)
    _label(40,23.2,"Water in storage (m³)")
    _label(87,25.9,"Soil inventory",_green,12,True)
    _label(87,23.2,"Readily available water (mm)",size=9)

    # Surface supply and pond cross-section.
    _label(7.5,23,"Surface water",_ink,10,True)
    for _y in [16.4,18,19.6]:
        _t = np.linspace(2,13,120)
        _ax.plot(_t,_y+.32*np.sin((_t-2)*1.7),lw=2,color="#3793bb")
    _arrow((14.5,18),(26.5,18))
    _label(20.5,21.2,"Booked\npump",_blue,9)
    _ax.add_patch(_Polygon([(29,20),(33,11.8),(47,11.8),(51,20)],closed=False,
                           fill=False,edgecolor="#987959",lw=2.8,zorder=3))
    _t = np.linspace(30.35,49.65,120)
    _ax.fill_between(_t, np.maximum(11.9,11.9+(np.abs(_t-40)-7)*2.02),
                     17.45+.22*np.sin((_t-30.35)*1.95),color="#65bddc")
    _arrow((53.5,18),(73.5,18))
    _label(63.5,20.2,"Irrigation",_blue,10,True)
    _arrow((63.5,17.8),(63.5,14),_earth)
    _label(63.5,12.5,"Application losses",_earth,9)

    # Roots, plants and the boundary of the soil store.
    _ax.fill_between([76,98],11.7,17.4,color="#e7c196")
    _ax.plot([76,98],[17.4,17.4],color=_earth,lw=1.7)
    for _x in [79,87,95]:
        _ax.plot([_x,_x],[17.5,20.5],color=_green,lw=1.5)
        for _d in [-1,1]:
            _ax.add_patch(_Ellipse((_x+_d,19.5+.4*_d),2.6,1.05,angle=28*_d,color="#478455"))
            _ax.plot([_x,_x+.5*_d,_x+1.6*_d],[17.2,15.2,13.8],color=_earth,lw=1)
        _ax.plot([_x,_x],[17.3,12.5],color=_earth,lw=1.2)
    for _x in [83,91]:
        _ax.scatter([_x-1,_x+1,_x],[14,14.4,16],s=12,color=_blue)
    _arrow((79,36),(79,29.5))
    _label(79,38.2,"Effective rain",_blue,10,True)
    _arrow((95,29.5),(95,36),_green)
    _label(95,38.2,"Crop water use",_green,10,True)
    _arrow((95,9.7),(95,4.7),_earth)
    _label(95,2.7,"Drainage",_earth,9)
    _ax.plot([81,81,46],[9.9,7.2,7.2],color=_green,lw=1.9,ls=(0,(4,3)))
    _arrow((65,7.2),(62,7.2),_green)
    _arrow((46,7.2),(46,9.9),_green)
    _label(63.5,5,"Irrigation requested",_green,10,True)
    _label(63.5,2.4,"when rain and soil water fall short",_green,9)
    _label(26,37.5,"Two stores, one booking decision",_ink,15,True)
    _label(26,33.9,"Solid arrows show water flow. The dashed arrow shows demand.",_ink,9)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Connection to inventory models

    Recall the general stock balance equation:

    \[
        I_{t+1}=I_t+Q_t-D_t.
    \]

    This identity assumes all demand is served. In the pond model below, replenishment is the water actually added and the outflow is the request minus the shortage.

    Here $I_t$ is the inventory at the beginning of a period, $Q_t$ is replenishment and $D_t$ is demand. In classical economic order or manufacturing quantity models, inventory makes it possible to avoid frequent orders or production setups. In this example, the stored resource is water, and holding inventory lets the farm prepare for dry periods and use pumping equipment less frequently.

    The farm tracks two stocks that can be modeled as inventories. Soil water determines when the crop needs irrigation. Pond water determines how much of that request the farm can supply. Rain replenishes the soil, while the booked pump replenishes the pond. A dry spell can deplete both.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Joint distributions and statistical dependence

    ### Marginals and aggregation

    When considering uncertain quantities over several periods, we are often interested not only in the distribution of each quantity separately but also in how these quantities are related to one another.

    For example, let $D_1$ and $D_2$ denote the uncertain water requirements of a farm during two consecutive days. The marginal distribution of $D_1$ describes the possible water requirements during the first day and their respective probabilities. Similarly, the marginal distribution of $D_2$ describes the water requirements during the second day.

    However, neither marginal distribution tells us whether a large water requirement on the first day tends to coincide with a large water requirement on the second day. To describe this relationship, we need the joint distribution of $(D_1,D_2)$.

    Suppose that $D_1$ and $D_2$ are discrete random variables taking values $d_i^{(1)}$ and $d_j^{(2)}$, respectively. We can describe their joint distribution using the probabilities

    \[
        p_{ij}
        =
        \mathbb P(D_1=d_i^{(1)},D_2=d_j^{(2)}).
    \]

    Given the joint distribution, we can recover the marginal distributions by summing over all possible values of the other random variable:

    \[
        \begin{aligned}
            \mathbb P(D_1=d_i^{(1)}) &= \sum_j p_{ij},\\
            \mathbb P(D_2=d_j^{(2)}) &= \sum_i p_{ij}.
        \end{aligned}
    \]

    However, the reverse is not generally possible. Several different joint distributions can have exactly the same marginal distributions.

    Recall from the probability theory chapter that if $D_1$ and $D_2$ are independent, their joint probabilities satisfy

    \[
        p_{ij}
        =
        \mathbb P(D_1=d_i^{(1)})
        \mathbb P(D_2=d_j^{(2)}).
    \]

    Independence is therefore one particular assumption about how the marginal distributions are combined into a joint distribution.

    ### Aggregating uncertain quantities

    In our inventory management problem, we are interested not only in the daily water requirements but also in how much water is required over several consecutive days. Consider the total water requirement over $T$ days,

    \[
        S=\sum_{t=1}^T D_t.
    \]

    By the linearity of expectation,

    \[
        \mathbb E[S]
        =
        \sum_{t=1}^T\mathbb E[D_t].
    \]

    This result holds regardless of whether the daily water requirements are statistically dependent. Consequently, knowing the marginal expectations is sufficient for calculating the expected total water requirement.

    However, the same is not true for the variance. Assuming that the random variables have finite second moments, we have

    \[
        \operatorname{Var}(S)
        =
        \sum_{t=1}^T\operatorname{Var}(D_t)
        +
        2\sum_{t<u}\operatorname{Cov}(D_t,D_u).
    \]

    The first sum measures daily variation. The second captures how days move together. If high requests tend to follow high requests, the covariance terms can make the weekly total more variable. If high and low requests tend to alternate, they can make it less variable.

    For the farmer, the key question is whether several large requests can empty the pond before the next refill.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### A two-day inventory problem

    Consider a two-day example. Before the two days, a farmer must order $q$ cubic metres of water into an initially empty reservoir with capacity 20. No further orders are possible. Demand on each day is either 0 or 10, both with probability 0.5. Consider the following two joint distributions:

    | $(D_1,D_2)$ | Alternating demand | Persistent demand |
    |---|---:|---:|
    | $(0,0)$ | 0 | 0.5 |
    | $(0,10)$ | 0.5 | 0 |
    | $(10,0)$ | 0.5 | 0 |
    | $(10,10)$ | 0 | 0.5 |

    Both distributions have identical marginals, means and quantiles for individual days. In the first case total demand is always 10. In the second it is either 0 or 20.

    Suppose ordering costs 6 euros per unit and an unserved water request costs 10 euros per unit. The loss is

    \[
        L(q,D)=6q+10(D_1+D_2-q)_+,\qquad 0\leq q\leq20.
    \]

    This is a newsvendor-like problem with total demand as the uncertain quantity. For alternating demand, the expected cost is minimized by ordering 10. For persistent demand, the expected cost is $100+q$ on $[0,20]$, so the risk-neutral optimum is to order nothing. The joint distribution matters even for the expected cost, because stored water can be carried between days and shortages depend on total demand.

    ???- question "Prove the optimal order ☠️"

        Prove that \(q^*=10\) for the alternating demand and \(q^*=0\) for the persistent demand.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### When are marginal distributions sufficient?

    Part I gives $\mathbb E[Y^\top x\mid Z=z]=\mathbb E[Y\mid Z=z]^\top x$ for fixed $x$, so conditional means suffice. Consider an additively separable loss $L(x,Y)=\sum_{t=1}^T\ell_t(x_t,Y_t)$. By linearity of expectation,

    \[
    \mathbb E[L(x,Y)]=\sum_{t=1}^T\mathbb E[\ell_t(x_t,Y_t)].
    \]

    The same identity holds conditional on the available information:

    \[
    \mathbb E[L(x,Y)\mid Z=z]=\sum_t\mathbb E[\ell_t(x_t,Y_t)\mid Z=z].
    \]

    The conditional marginals suffice even if a deterministic constraint couples decisions across days. Inventory shortages can depend on previous demand through the stock carried forward. A nonlinear aggregate such as $(\sum_tY_t-x)_+$, CVaR of a sum, or a recourse cost that couples outcomes over time generally requires joint information.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- question "Identical marginal distributions ☠️☠️"
        Verify the expected costs at $q=0,10,20$ for the two distributions. What happens to the optimal order if the farmer minimizes the worst realized cost across all demand outcomes in the two distributions? Which information about demand is missing if we know only the two marginal distributions?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Example: Electricity prices and generation

    Suppose we operate a wind power plant as in Part II with two possible generation outcomes: 20 and 80 MWh. Suppose also that the electricity price can take the values 20 and 80 €/MWh. Each outcome is equally likely for each variable separately. For now, assume that all generated electricity is sold at the spot price, so that revenue is $R=PW$.

    Consider three different joint distributions of these quantities. In the first, high generation always coincides with a low price. In the second, generation and price are independent. In the third, high generation always coincides with a high price.
    """)
    return


@app.cell(hide_code=True, expand_output=True)
def _(mo, np, pd, plt):
    _values = np.array([20., 80.])
    _cases = [("Negative dependence", np.array([[0., .5], [.5, 0.]])),
              ("Independence", np.full((2, 2), .25)),
              ("Positive dependence", np.array([[.5, 0.], [0., .5]]))]
    _fig, _axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    _rows = []
    for _ax, (_name, _probs) in zip(_axes, _cases):
        _rev = float(np.sum(_probs * np.outer(_values, _values)))
        _im = _ax.imshow(_probs, origin="lower", cmap="Blues", vmin=0, vmax=.6)
        for _i in range(2):
            for _j in range(2):
                _p = _probs[_i, _j]
                _ax.text(_j, _i, f"{_p:.2f}", ha="center", va="center",
                         color="white" if _p > .35 else "#334155", fontsize=12)
        _ax.set(xticks=[0, 1], xticklabels=[20, 80], yticks=[0, 1], yticklabels=[20, 80],
                xlabel="Generation (MWh)", title=f"{_name}\nExpected revenue: €{_rev:,.0f}")
        _rows.append({"Joint distribution": _name, "Expected revenue (€)": _rev,
                      "Covariance": _rev - 50*50, "Capture price (€/MWh)": _rev/50})
    _axes[0].set_ylabel("Price (€/MWh)")
    mo.vstack([_fig, pd.DataFrame(_rows)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In all three cases, the expected generation is 50 MWh and the expected electricity price is 50 €/MWh. However, the expected revenues are different. Recall from Part II that

    \[
        \mathbb E[PW]=\mathbb E[P]\mathbb E[W]+\operatorname{Cov}(P,W).
    \]

    For example, when high generation always coincides with a low price, the expected revenue is

    \[
        \mathbb E[PW]=\tfrac12\cdot80\cdot20+\tfrac12\cdot20\cdot80=1600\text{€},
    \]

    rather than the 2500€ that we would obtain by multiplying the expected price and expected generation.

    This relationship is particularly interesting in electricity markets. When wind turbines across a large geographical area produce a considerable amount of electricity simultaneously, the additional supply may reduce the market price. A producer can consequently receive a lower price during the hours when it generates the most electricity. This is sometimes discussed in terms of the cannibalization of renewable electricity revenues (Hirth, 2013). Demand, transmission constraints and other generation also affect prices. Recall from Part I that observed association alone does not identify a causal effect.

    ???- definition "Capture price"
        Assuming that a producer receives the spot price for its production, its capture price is the generation-weighted average price. In terms of the probability distribution, it is

        \[
            P^{\mathrm{capture}}=\frac{\mathbb E[PW]}{\mathbb E[W]},
        \]

        provided that the expected generation is positive. For a finite sample, the corresponding quantity is $\frac{\sum_t P_tW_t}{\sum_tW_t}$.

        This is not generally equal to the arithmetic average electricity price. In particular, negative covariance between price and generation implies a lower capture price than the average price.

    ???- question "Identical marginal distributions ☠️"

        Use the cell probabilities to reproduce the expected revenues and capture prices in the table for independence and positive dependence. Would knowing only the marginal distributions of $P$ and $W$ be enough to calculate the probability that the revenue is less than 2000€? Explain.

    ???- question "Capture price in the absence of dependence ☠️"

        What is \(P^{\mathrm{capture}}\) when \(P \perp W\)? You can find the definition of independence from the probability theory chapter.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Stochastic programming and recourse

    ### Decisions before and after uncertainty is resolved

    Suppose a business orders $x$ units before demand $Y$ is known. After observing demand $y$, it can buy emergency units $v$ at a higher price. If demand must be met and emergency supply is unlimited, the cheapest second purchase is $v=(y-x)_+$. This corrective action is called recourse. Reserving extra supply in advance costs money but reduces the need for emergency purchases.

    For a general two-stage problem, $\mathcal F$ describes the feasible first-stage decisions and $c(x)$ their cost. Once $y$ is observed, $\mathcal G(x,y)$ describes feasible recourse decisions and $g(x,v,y)$ their cost. Define

    \[
        Q(x,y)=\min_{v\in\mathcal G(x,y)}g(x,v,y),\qquad
        \min_{x\in\mathcal F}\{c(x)+\mathbb E[Q(x,Y)]\}.
    \]


    As in Part I, we can take the expectation conditional on information already available when $x$ is chosen. We assume feasible recourse and well-defined costs in the examples below.

    ### Deterministic equivalent

    For outcomes $y_s$ with probabilities $p_s$ summing to one, replace the expectation by $\sum_s p_sQ(x,y_s)$. At fixed $x$, each recourse minimization can be performed separately, so we can write

    \[
        \begin{aligned}
            \min_{x,v_1,\ldots,v_S}\quad &c(x)+\sum_{s=1}^S p_sg(x,v_s,y_s)\\
            \text{s.t.}\quad &x\in\mathcal F,\qquad v_s\in\mathcal G(x,y_s)\quad(s=1,\ldots,S).
        \end{aligned}
    \]

    The reformulation is called a deterministic equivalent because the solver receives one problem with known coefficients. It is exact for the specified finite distribution and approximates another distribution when scenarios are sampled to represent it. For linear costs and constraints, it is an LP if all variables are continuous, or a MILP if some are integer.

    ### Nonanticipativity

    Decisions made with the same available history must be identical. A two-stage model shares $x$ across all scenarios and allows $v_s$ to respond after the entire scenario is known. A multistage model allows decisions at intermediate points, sharing decisions along branches with the same history. In the tree below, all four weather trajectories share the initial order $x$. After day 1 the top-up can depend on whether that day was wet or dry. The two possible day 2 outcomes share the same top-up within each day 1 branch. A perfect-information model reveals the entire outcome before $x$ is chosen.
    """)
    return


@app.cell(hide_code=True)
def _(plt):
    _fig, _ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
    _nodes = [(0, 0, "Initial order " + r"$x$"),
              (1, 1, "Wet day 1\nTop-up " + r"$v_{\mathrm{wet}}$"),
              (1, -1, "Dry day 1\nTop-up " + r"$v_{\mathrm{dry}}$"),
              (2, 1.5, "Wet day 2"), (2, .5, "Dry day 2"),
              (2, -.5, "Wet day 2"), (2, -1.5, "Dry day 2")]
    for _parent, _child in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
        _x0, _y0, _ = _nodes[_parent]
        _x1, _y1, _ = _nodes[_child]
        _ax.plot([_x0, _x1], [_y0, _y1], color="#64748b")
    for _x, _y, _label in _nodes:
        _ax.text(_x, _y, _label, ha="center", va="center",
                 bbox=dict(boxstyle="round", facecolor="white", edgecolor="#2563eb"))
    _ax.set(xlim=(-.35, 2.35), ylim=(-1.8, 1.8))
    _ax.axis("off")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- question "Which decisions are shared? ☠️☠️"

        Order before day 1, then choose a top-up after seeing whether day 1 was wet or dry. Day 2 may be wet or dry after either day 1 outcome. Which decisions are shared? Why is a separate complete schedule for every path optimistic?

    Birge and Louveaux (2011) develop recourse, deterministic equivalents and the value benchmarks below.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The value of modeling uncertainty

    Let $L(x,Y)=c(x)+Q(x,Y)$ when the loss includes recourse. Hold the distribution, feasible sets, recourse timing and expected-cost objective fixed when comparing the following benchmarks.

    | Abbreviation | Meaning | Decision or value |
    |---|---|---|
    | EV | **Expected-value problem.** Replace uncertain demand by its mean and choose a decision for that demand. | $x_{\mathrm{EV}}\in\arg\min_{x\in\mathcal F} L(x,\mathbb E[Y])$ |
    | EEV | **Expected result of using the expected-value solution.** Evaluate the fixed EV decision across the demand distribution and average its costs. | $\mathrm{EEV}=\mathbb E[L(x_{\mathrm{EV}},Y)]$ |
    | RP | **Recourse problem.** The minimum expected cost when the first-stage decision is chosen before demand is known and recourse follows the model's information timing. | $\mathrm{RP}=\min_{x\in\mathcal F}\mathbb E[L(x,Y)]$ |
    | WS | **Wait-and-see.** The expected cost when the outcome is known before choosing the first-stage decision. Minimize separately for each outcome, then average the optimal costs. | $\mathrm{WS}=\mathbb E[\min_{x\in\mathcal F}L(x,Y)]$ |

    The minimized objective at mean demand generally differs from EEV. For every fixed $x$, the statewise minimum is at most $L(x,Y)$. Taking expectations and minimizing gives $\mathrm{WS}\leq\mathrm{RP}$. Since $x_{\mathrm{EV}}$ is feasible for the stochastic problem, $\mathrm{RP}\leq\mathrm{EEV}$.

    - **EVPI (expected value of perfect information)** is the expected cost saving from knowing the outcome before choosing the first-stage decision, as in Part II. $\mathrm{EVPI}=\mathrm{RP}-\mathrm{WS}$.
    - $\mathrm{VSS}=\mathrm{EEV}-\mathrm{RP}$ is the value of the stochastic solution. We use a better decision model with the same information at decision time.

    These are risk-neutral comparisons. A comparison under mean–CVaR needs its own consistently defined objective and information structure.

    ???- question "Value of the stochastic solution ☠️☠️"

        In the two-day persistent-demand example, calculate $q_{\mathrm{EV}}$, EEV, RP, WS, VSS and EVPI. Which benchmark assumes that demand is known before ordering?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## From predictions to scenarios

    ### What is a scenario?

    At booking time we know the date and the history of the field. Call this information $Z=z$. What we need to supply to the optimization model is a set of possible weeks. Each row of the following matrix is one such week.

    \[
    \begin{pmatrix}
    D_1^{(1)} & \cdots & D_7^{(1)}\\
    \vdots & & \vdots\\
    D_1^{(S)} & \cdots & D_7^{(S)}
    \end{pmatrix}
    \]

    Reading down a column gives the possible requests for one day. Reading along a row tells us which requests occur together. A historical week is a particularly simple way to obtain a row. Following the idea of using predictive information to guide decisions (Bertsimas and Kallus, 2020), we will ask which historical weeks resemble the conditions we observe today and how to represent days with no request.

    ### Sample-average approximation

    Write $\mathbb P$ for the unknown true conditional distribution, $\widehat{\mathbb P}_n$ for the predictive distribution estimated from $n$ historical observations, and $\widehat{\mathbb P}_{n,S}$ for the empirical distribution of $S$ predictive scenarios. Their objectives are

    \[
    \begin{aligned}
    f(x)&=\mathbb E_{\mathbb P}[L(x,Y)],\\
    \widehat f_n(x)&=\mathbb E_{\widehat{\mathbb P}_n}[L(x,Y)],\\
    \widehat f_{n,S}(x)&=\frac1S\sum_{s=1}^S L(x,Y^{(s)}).
    \end{aligned}
    \]

    For fixed $x$, a fixed fitted distribution, independent scenario draws and an integrable loss, the law of large numbers gives $\widehat f_{n,S}(x)\xrightarrow[S\to\infty]{\mathrm{a.s.}}\widehat f_n(x)$. Here a.s. means almost surely. For a fixed decision, averaging more independent scenarios improves the approximation in the long run. Increasing the sample size need not reduce the error at every step, and the fitted expectation can still differ from the true expectation.

    | Source of error | Where it enters |
    |---|---|
    | Model misspecification | The predictive model can systematically miss features of $\mathbb P$. |
    | Statistical estimation | The historical sample gives imperfect estimates even within the model. |
    | Monte Carlo approximation | The sampled scenarios only approximate $\widehat{\mathbb P}_n$. |
    | Numerical optimization | The solver can stop short of the optimum of the scenario problem. |

    Shapiro et al. (2021) provide a more mathematical treatment of sample-average approximation and risk measures.

    ???- question "How many predictive scenarios? ☠️"

        A model resamples 10,000 vectors from 100 historical weeks with replacement. How many different scenarios can this produce? What changes if we draw even more?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Evaluating probabilistic forecasts

    Following Gneiting et al. (2007), calibration asks whether predicted probabilities agree with observed frequencies. Sharpness asks how concentrated the predictions are. Compare coverage with its nominal level and compare widths at comparable coverage. Wide intervals may cover more outcomes at the expense of precision. Good daily calibration does not establish good joint calibration, so we also check the distribution of weekly totals.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Accounting for risk

    Minimizing expected cost is a risk-neutral decision criterion. A farm with limited financial resources may also care about the magnitude of particularly unfavorable outcomes.

    A farmer might prefer a crop that generates relatively stable income each year to a more valuable but sensitive crop that generates substantial income only in some years, even if both have the same expected income. Financial markets or insurance can smooth that variation, although these arrangements may be costly.

    Value at Risk (VaR) gives a loss threshold at a chosen probability level. Conditional Value at Risk (CVaR) averages losses in the unfavorable tail. Both measures can be incorporated into an optimization problem. Variance penalizes deviations in either direction and ignores the level of loss. Exceedance probability measures how often a fixed threshold is crossed and leaves out the severity of exceedances. Worst-case loss is the smallest upper bound that the loss does not exceed, except possibly with probability zero. It can be infinite.

    !!! definition "Value at Risk (VaR)"
        For a loss $L$ (larger values are worse), its Value at Risk at level $\alpha\in(0,1)$ is its $\alpha$-quantile,

        \[
            \operatorname{VaR}_\alpha(L)=\inf\{\ell:\mathbb P(L\leq\ell)\geq\alpha\}.
        \]

    !!! definition "Conditional Value at Risk (CVaR)"
        The Conditional Value at Risk is the mean of the upper $1-\alpha$ fraction of the loss distribution, including an appropriate fraction of any probability mass at VaR:

        \[
            \operatorname{CVaR}_\alpha(L)=\frac{1}{1-\alpha}\int_\alpha^1 Q_L(u)\,du.
        \]

        With a continuous distribution it can be written as $\mathbb E[L\mid L\geq\operatorname{VaR}_\alpha(L)]$ (when the conditioning event has probability $1-\alpha$). With a discrete distribution, this expression need not give the correct value.

    For example, consider 10 equally likely costs, eight equal to 0, one equal to 50 and one equal to 200. At level 0.8, VaR is 0 and CVaR is $(50+200)/2=125$. The expected cost is 25.

    !!! note "Coherent risk measures"

        For losses with well-defined risk, the four coherence properties introduced by Artzner et al. (1999) are:

        | Property | Formula | Interpretation |
        |---|---|---|
        | Monotonicity | $L_1\leq L_2\implies\rho(L_1)\leq\rho(L_2)$ | A loss that is never larger carries no more risk. |
        | Translation equivariance | $\rho(L+c)=\rho(L)+c$ | Adding a certain cost increases risk by that amount. |
        | Positive homogeneity | $\rho(aL)=a\rho(L)$ for $a\geq0$ | Scaling exposure scales the risk. |
        | Subadditivity | $\rho(L_1+L_2)\leq\rho(L_1)+\rho(L_2)$ | Combined exposure requires no more than the sum of separate risk amounts. |

        CVaR is coherent for integrable losses. Positive homogeneity and subadditivity imply convexity by applying them to $\theta L_1+(1-\theta)L_2$. VaR can fail subadditivity. If two independent operations each lose €100 with probability 0.04 and otherwise lose zero, each has $\operatorname{VaR}_{0.95}=0$. The probability of zero combined loss is $0.96^2=0.9216$, so the combined VaR is €100. Combining independent risks can expose losses that each individual quantile misses.

        Spare a moment to think about the previous table and what each property means in practice for the risk measures.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Deriving the CVaR minimization formula

    If we already know the losses, we can sort them and average the worst 10%. But when we choose a booking schedule, the losses themselves depend on the decision. How can we give the optimizer a way to find the tail average?

    Pick a threshold $\eta$ (eta). The excess loss $(L-\eta)_+=\max\{L-\eta,0\}$ counts only the part of a bill above that threshold. Try €100.

    | Loss $L$ | Probability | Excess above €100 |
    |---:|---:|---:|
    | €0 | 70% | €0 |
    | €100 | 25% | €0 |
    | €1,000 | 5% | €900 |

    At $\alpha=0.90$ includes outcomes costing €1,000 and just five percentage points from the outcomes costing €100. Each group fills half the tail, so its average cost is $(1{,}000+100)/2=550$ euros.

    We can get the same answer without sorting. Every outcome in this tail costs at least €100. Only the €1,000 outcomes add anything above that base. Their expected excess across all outcomes is $0.05\times900=45$ euros. Since the entire excess falls in the worst 10%, dividing by $0.10$ gives the average excess within the tail.

    \[
    \underbrace{100}_{\text{base}}+
    \underbrace{\frac{45}{0.10}}_{\text{average excess in the tail}}
    =550.
    \]

    For any trial threshold, calculate

    \[
    G_\alpha(\eta)=\eta+\frac{\mathbb E[(L-\eta)_+]}{1-\alpha}.
    \]

    A higher threshold raises the first term but leaves less excess in the second. Try €50, €100 and €200. Which threshold gives the lowest total?
    """)
    return


@app.cell
def _(np):
    def empirical_risk(losses, alpha):
        losses = np.asarray(losses, dtype=float)
        if losses.ndim != 1 or not len(losses) or not np.isfinite(losses).all() or not 0 < alpha < 1:
            raise ValueError("Expected finite one-dimensional losses and 0 < alpha < 1.")
        var = float(np.quantile(losses, alpha, method="inverted_cdf"))
        cvar = var + float(np.maximum(losses-var, 0).mean())/(1-alpha)
        return var, cvar
    assert np.allclose(empirical_risk([0]*8+[50,200], .8), (0,125))
    return (empirical_risk,)


@app.cell(hide_code=True)
def _(mo):
    cvar_threshold = mo.ui.slider(
        start=0, stop=1000, step=25, value=100, show_value=True,
        label="Trial threshold η (€)",
    )
    cvar_threshold
    return (cvar_threshold,)


@app.cell(hide_code=True)
def _(cvar_threshold, mo, np, plt):
    _losses = np.array([0, 100, 1000])
    _probabilities = np.array([.70, .25, .05])
    _alpha = .9
    _trial = cvar_threshold.value
    _excess = np.maximum(_losses - _trial, 0) @ _probabilities
    _scaled = _excess / (1 - _alpha)
    _total = _trial + _scaled
    _eta = np.arange(0, 1001, 25)
    _values = _eta + np.maximum(_losses - _eta[:, None], 0) @ _probabilities / (1 - _alpha)
    _q = _eta[_values.argmin()]
    _minimum = _values.min()
    assert np.isclose(_values[_eta == _trial].item(), _total)
    _fig, _ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
    _ax.plot(_eta, _values, lw=2.4, color="#205689")
    _ax.axvline(_q, color="#64748b", ls=":", lw=1.5)
    _ax.axhline(_minimum, color="#64748b", ls=":", lw=1.5)
    _ax.scatter(_q, _minimum, s=120, facecolor="white", edgecolor="#205689", lw=2, zorder=3)
    _ax.scatter(_trial, _total, color="#b45309", s=38, zorder=4)
    _ax.set(xlabel="Trial threshold η (€)", ylabel=r"$G_{0.9}(\eta)$ (€)", xticks=np.arange(0,1001,100),
            yticks=[550,650,750,850,950,1050], ylim=(500,1120))
    _ax.spines[["top","right"]].set_visible(False)
    mo.vstack([
        mo.md(f"Expected excess €{_excess:,.2f} ÷ 0.10 = €{_scaled:,.2f}. Add the threshold of €{_trial:,} to get €{_total:,.2f}."),
        _fig,
        mo.md(f"The orange point shows your choice. The blue ring marks the minimum. Read across to find CVaR (€{_minimum:,.0f}) and down to find VaR (€{_q:.0f})."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    !!! theorem "Rockafellar–Uryasev representation of CVaR"

        For a loss $L$ with $\mathbb E[|L|]<\infty$ and $0<\alpha<1$,

        \[
        \operatorname{CVaR}_\alpha(L)=
        \min_{\eta\in\mathbb R}
        \left\{\eta+\frac{\mathbb E[(L-\eta)_+]}{1-\alpha}\right\}.
        \]

        The minimum value is CVaR. The smallest minimizing threshold is VaR. Several thresholds can tie for the minimum (Rockafellar and Uryasev, 2000, 2002).

    ???- info "Why does this work? A connection to quantile regression in Part II"

        Recall the quantile loss from Part II. Since $(-r)_+=r_+-r$,

        \[
        \begin{aligned}
        \rho_\alpha(r)&=\alpha r_++(1-\alpha)(-r)_+\\
        &=\alpha r_++(1-\alpha)(r_+-r)\\
        &=r_+-(1-\alpha)r.
        \end{aligned}
        \]

        Substitute $r=L-\eta$ and take expectations.

        \[
        \mathbb E[\rho_\alpha(L-\eta)]
        =\mathbb E[(L-\eta)_+]-(1-\alpha)(\mathbb E[L]-\eta).
        \]

        Divide by $1-\alpha$ and rearrange.

        \[
        G_\alpha(\eta)=\mathbb E[L]+
        \frac{\mathbb E[\rho_\alpha(L-\eta)]}{1-\alpha}.
        \]

        The first term is constant in $\eta$ and the scale factor is positive. Both objectives therefore have the same minimizers. From Part II, the smallest is the $\alpha$-quantile $q=\operatorname{VaR}_\alpha(L)$.

        Why is the height at $q$ the tail average?Write $F_L(q)=\mathbb P(L\le q)$. The probability strictly above $q$ is $1-F_L(q)$. To fill a tail of size $1-\alpha$, we need another $F_L(q)-\alpha$ from outcomes tied at $q$. Using $(L-q)_+=(L-q)\mathbf 1_{\{L>q\}}$ gives

        \[
        G_\alpha(q)=
        \frac{\mathbb E[L\mathbf 1_{\{L>q\}}]+q\big(F_L(q)-\alpha\big)}{1-\alpha}.
        \]

        The indicator selects losses strictly above $q$. The second term supplies exactly the missing share at $q$. In the example, that share is $0.95-0.90=0.05$.
    """)
    return


@app.cell(hide_code=True)
def plot_var_and_cvar(mo, np, plt):
    _alpha = 0.8
    _mean, _sd = 100, 30

    # Integrate the standard Gaussian density to approximate its CDF.
    _z = np.linspace(-8, 8, 16_001)
    _pdf = np.exp(-0.5 * _z**2) / np.sqrt(2 * np.pi)
    _cdf = np.r_[0, np.cumsum((_pdf[:-1] + _pdf[1:]) * np.diff(_z) / 2)]
    _z_var = np.interp(_alpha, _cdf, _z)
    _var = _mean + _sd * _z_var
    _cvar = _mean + _sd * np.exp(-0.5 * _z_var**2) / (np.sqrt(2 * np.pi) * (1 - _alpha))

    _visible = np.abs(_z) <= 4
    _x = _mean + _sd * _z[_visible]
    _density = _pdf[_visible] / _sd
    _tail_x = np.r_[_var, _x[_x > _var]]
    _tail_density = np.interp(_tail_x, _x, _density)

    _fig, _ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    _ax.plot(_x, _density, color="#2563eb", linewidth=2.5, label="Gaussian loss density")
    _ax.fill_between(_tail_x, _tail_density, color="#f59e0b", alpha=0.28,
                     label="Worst 20% of losses")
    _ax.axvline(_var, color="#2563eb", linestyle=":", linewidth=2,
                label=f"VaR = {_var:.1f}")
    _ax.axvline(_cvar, color="#b45309", linestyle="--", linewidth=2,
                label=f"CVaR = {_cvar:.1f}")

    _ax.set(ylim=(0, None), xlabel="Loss", ylabel="Probability density")
    _ax.spines[["top", "right"]].set_visible(False)
    _ax.legend(loc="upper left", frameon=False)
    mo.vstack([
        _fig,
        mo.md(f"For a Gaussian loss with mean 100 and standard deviation 30, "
              f"the 80th percentile is {_var:.1f} (VaR). The shaded tail has "
              f"20% of the probability, and its average loss is {_cvar:.1f} (CVaR)."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mean–CVaR optimization

    Changing the booking schedule $x$ changes the losses and their tail. We can let the solver choose $x$ and the threshold $\eta$ together. For a farmer who cares only about tail cost, this gives

    \[
    \min_{x\in\mathcal F,\;\eta\in\mathbb R}
    \left\{\eta+\frac{\mathbb E[(L(x,Y)-\eta)_+]}{1-\alpha}\right\}.
    \]

    The solver finds a suitable threshold as it chooses the schedule. We are not interested in the risks alone however. Most of the times we also want to consider the expected loss. This is achieved by optimizing the weighted mean of the expected loss nad CVaR.

    \[
    \min_{x\in\mathcal F}
    \left\{(1-\lambda)\mathbb E[L(x,Y)]
    +\lambda\operatorname{CVaR}_\alpha(L(x,Y))\right\}.
    \]

    Substituting the Rockafellar–Uryasev representation gives a joint minimization over the decision $x$ and threshold $\eta$. For finite scenarios with probabilities $p_s$ and losses $L_s(x)$, introduce variables $u_s\geq0$ with $u_s\geq L_s(x)-\eta$:

    \[
        \begin{aligned}
            \min_{x,\eta,u}\quad &(1-\lambda)\sum_s p_s L_s(x)+\lambda\left(\eta+\frac{\sum_s p_su_s}{1-\alpha}\right)\\
            \text{s.t.}\quad &u_s\geq L_s(x)-\eta,\quad u_s\geq0,\quad x\in\mathcal F.
        \end{aligned}
    \]

    The parameter $\lambda\in[0,1]$ expresses the importance of unfavorable outcomes relative to the expected cost. It is a preference parameter, not a statistical hyperparameter. $\alpha$ fixes the upper-tail fraction $1-\alpha$. Both parameters express preferences and should be specified based on the willingness to stomach risk.$ At positive CVaR weight, minimization forces $u_s=(L_s(x)-\eta)_+$ for scenarios with $p_s>0$. At $\lambda=0$ we minimize expected cost and omit the auxiliary variables. For $\lambda=1$ we minimize CVaR alone. When the loss and feasible set admit a linear representation, the resulting problem is an LP or MILP. A related result for general loss distributions is given by Rockafellar and Uryasev (2002).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Risk preference in the two-day inventory example

    Let us return to the two-day inventory problem introduced previously in this lecture. Recall that we need to decide on an order quantity $q\in[0,20]$ before observing the demand during either of the two days. Ordering one unit costs 6€, while each unit of demand that cannot be satisfied incurs a cost of 10€. The initial inventory is empty, and any remaining inventory at the end of the second day has no value.

    The total cost associated with an order quantity $q$ and realized demands $(D_1,D_2)$ is therefore

    \[
        L(q,D_1,D_2)
        =
        6q+10[D_1+D_2-q]_+.
    \]

    Recall that under the persistent demand scenario, the demand is either low during both days or high during both days, with equal probability.

    | Demand scenario | Probability | $D_1$ | $D_2$ | Total cost |
    |---|---:|---:|---:|---:|
    | Low demand | 0.5 | 0 | 0 | $6q$ |
    | High demand | 0.5 | 10 | 10 | $6q+10(20-q)=200-4q$ |

    In the low-demand scenario, we pay for the ordered inventory but do not incur any shortage costs. In the high-demand scenario, increasing the order quantity by one unit increases the ordering cost by 6€ but decreases the shortage cost by 10€.

    The expected total cost is

    \[
        \begin{aligned}
            \mathbb E[L(q,D_1,D_2)]
            &=0.5(6q)+0.5(200-4q)\\
            &=100+q.
        \end{aligned}
    \]

    Consequently, a risk-neutral decision-maker would not order any inventory, since the expected total cost increases with the order quantity.

    However, this decision exposes us to a considerable cost if the high-demand scenario occurs. We might therefore be willing to accept a higher expected cost in exchange for reducing the cost associated with particularly unfavorable outcomes.

    Let us consider $\operatorname{CVaR}_{0.5}$, which describes the average loss in the worst half of outcomes. Since the two scenarios have equal probabilities and

    \[
        200-4q\geq 6q
        \qquad\text{for all }q\in[0,20],
    \]

    the high-demand scenario always has a cost at least as large as that of the low-demand scenario. Hence,

    \[
        \operatorname{CVaR}_{0.5}(L(q,D_1,D_2))
        =200-4q.
    \]

    Unlike the expected cost, CVaR decreases as we increase the order quantity.

    We can account for both considerations by minimizing a weighted average of expected cost and CVaR:

    \[
        \min_{q\in[0,20]}
        \left\{
            (1-\lambda)\mathbb E[L(q,D_1,D_2)]
            +
            \lambda\operatorname{CVaR}_{0.5}(L(q,D_1,D_2))
        \right\},
    \]

    where $\lambda\in[0,1]$ determines how much weight we assign to unfavorable outcomes relative to the expected cost.

    Substituting the expressions derived above, we obtain the objective function

    \[
        \begin{aligned}
            J_\lambda(q)
            &=(1-\lambda)(100+q)
            +\lambda(200-4q)\\
            &=100+100\lambda+(1-5\lambda)q.
        \end{aligned}
    \]

    ???- question "Risk preference and the optimal order ☠️"

        1. Find the optimal order quantity when $\lambda=0$ and when $\lambda=1$.
        2. Determine the values of $\lambda$ for which ordering the maximum quantity of 20 units is optimal.
        3. Is there a value of $\lambda$ for which the decision-maker is indifferent between all feasible order quantities?
        4. Explain intuitively why increasing $\lambda$ changes the optimal order quantity.

    ???- question "Reservation costs and CVaR ☠️☠️"

        In the agricultural water management problem, we will need to reserve water before knowing the actual water requirements.

        Let $x$ denote the reservation decision, $c(x)$ the cost of reserving water and $B(x,Y)$ the shortage cost incurred when the uncertain water requirements $Y$ are realized. The total cost is

        \[
            L(x,Y)=c(x)+B(x,Y).
        \]

        Notice that once we have chosen $x$, the reservation cost is known, whereas the shortage cost remains uncertain.

        1. Use the translation equivariance of CVaR to express $\operatorname{CVaR}_\alpha(L(x,Y))$ in terms of the reservation cost and the CVaR of the shortage cost.
        2. Simplify the mean–CVaR objective

            \[
                (1-\lambda)\mathbb E[L(x,Y)]
                +\lambda\operatorname{CVaR}_\alpha(L(x,Y)).
            \]

        3. Does increasing $\lambda$ directly change the weight assigned to the reservation cost? Which part of the total cost does the risk weight affect?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    two_day_risk_weight = mo.ui.slider(
        start=0.0,
        stop=1.0,
        step=0.05,
        value=0.2,
        show_value=True,
        label="Two-day risk weight (λ)",
    )
    two_day_risk_weight
    return (two_day_risk_weight,)


@app.cell(hide_code=True)
def _(np, plt, two_day_risk_weight):
    _weight = two_day_risk_weight.value
    _q = np.linspace(0, 20, 101)
    _mean = 100 + _q
    _tail = 200 - 4 * _q
    _objective = (1 - _weight) * _mean + _weight * _tail
    _fig, _ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    _ax.plot(_q, _mean, label="Expected cost", color="#64748b")
    _ax.plot(_q, _tail, label="CVaR at α = 0.5", color="#d97706")
    _ax.plot(_q, _objective, label="Mean–CVaR", color="#2563eb")
    if np.isclose(_weight, 0.2, rtol=0.0, atol=1e-12):
        _ax.plot(_q, _objective, color="#15803d", lw=4, alpha=.65, label="Every order is optimal")
    else:
        _index = 0 if _weight < .2 else -1
        _ax.scatter(_q[_index], _objective[_index], color="#15803d", zorder=4, label="Optimal order")
    _ax.set(xlabel="Initial order (m³)", ylabel="Cost (€)", title=f"Two-day persistent demand (λ = {_weight:g})")
    _ax.set_xticks(np.arange(0,21,5))
    _ax.legend(frameon=False, fontsize=9, loc="upper right")
    _ax.spines[["top","right"]].set_visible(False)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- question "A discrete loss distribution ☠️☠️"
        Losses of €0, €80 and €500 have probabilities 0.75, 0.21 and 0.04. Calculate the expected loss, 90% VaR and 90% CVaR. What fraction of the probability mass at VaR belongs in the upper tail?

    ## The farm's optimization problem

    ### What do we gain by adding detail?

    Imagine booking one delivery for the whole week. Even if we knew the weekly total, would the water arrive in time? We model each day because the pond can run dry on Tuesday even if it overflows on Friday. A fixed booking fee makes fewer, larger deliveries attractive, while the pump and pond limit how much we can bring in at once.

    We assume the farmer books all seven days' quantities in advance. Each morning the pond takes as much of the reservation as fits, then supplies as much of the day's request as it can. We charge a fixed penalty per missing cubic metre as a simple proxy for crop damage. A shortage does not change future requests in this experiment.

    ### Booking decisions and daily operation

    Let $q_t$ be the reserved volume on day $t$, and let $z_t\in\{0,1\}$ indicate whether a pumping service is booked that day. Let $Q_{\max}$ denote the maximum daily capacity and $Q_{\mathrm{week}}$ a weekly limit on reserved water.

    \[
        0\leq q_t\leq Q_{\max} z_t,\qquad \sum_t q_t\leq Q_{\mathrm{week}}.
    \]

    The service has a variable reservation cost $c$ per cubic metre and a fixed cost $K$ per booked day. This is analogous to a replenishment/setup cost in the inventory models. Booking quantities are fixed at the beginning of the week.

    Within each day, water is added to the pond up to the available space and the day's irrigation request is served as far as possible. Let $I_{s,t}$ be pond inventory at the start of the day in scenario $s$, $a_{st}$ be water actually added, and $b_{st}$ be the unserved irrigation request. The pond capacity is $C$.

    \[
        \begin{aligned}
            0\leq a_{st}&\leq q_t,\\
            I_{s,t}+a_{st}&\leq C,\\
            I_{s,t+1}&=I_{s,t}+a_{st}-(D_{st}-b_{st}),\\
            0\leq b_{st}&\leq D_{st},\\
            0\leq I_{s,t+1}&\leq C,\\
            I_{s,1}&=I_0.
        \end{aligned}
        \]

    The daily timing is simplified: refill first, then serve the day's request. The farm pays for reservations regardless of the volume actually used.

    We assign a penalty $v$ per cubic metre of unserved request. It represents the importance placed on meeting the modeled irrigation target, not a measured yield loss or a market price. The effectiveness of the model would in practice be highly dependent on whether we can define this parameter meaningfully. This is a common problem with *ad hoc* costs of this kind. The scenario cost is

    \[
        L_s(q,z)=c\sum_t q_t+K\sum_t z_t+v\sum_t b_{st}.
    \]

    We use a mixed-integer linear program (MILP) throughout. The seven binary variables $z_t$ indicate which days are booked. The volumes $q,a,b,I$ are continuous. Every scenario shares the same schedule $(q,z)$, so adding scenarios increases the number of continuous recourse variables while the number of binary booking decisions stays at seven. The mean–CVaR formulation also uses only linear constraints and a linear objective.
    """)
    return


@app.cell(hide_code=True)
def _(mo, pd):
    farm = dict(area_ha=5., crop_coefficient=1.15, irrigation_efficiency=.80,
                rain_fraction=.80, capacity=750., initial=250., daily_max=400.,
                weekly_max=1950., unit_cost=.08, setup_cost=25., shortage_cost=.75)
    _parameter_table = pd.DataFrame([
        ("Irrigated potato block",farm["area_ha"],"ha"),
        ("Mid-season crop coefficient",farm["crop_coefficient"],"dimensionless"),
        ("Application efficiency",farm["irrigation_efficiency"],"fraction"),
        ("Rain effectiveness factor",farm["rain_fraction"],"fraction"),
        ("Pond capacity",farm["capacity"],"m³"),
        ("Starting inventory",farm["initial"],"m³"),
        ("Daily pump capacity",farm["daily_max"],"m³/day"),
        ("Weekly reservation limit",farm["weekly_max"],"m³"),
        ("Volume reservation cost",farm["unit_cost"],"EUR/m³"),
        ("Daily booking charge",farm["setup_cost"],"EUR/day"),
        ("Unserved request penalty",farm["shortage_cost"],"EUR/m³"),
    ], columns=["Assumption","Value","Unit"])
    mo.Html(_parameter_table.to_html(index=False, max_rows=None))
    return (farm,)


@app.cell(hide_code=True)
def _():
    # Shared settings. Sliders change the worked week only.
    scenario_count = 100
    comparison_alpha = 0.8
    comparison_lambda = 0.5
    return comparison_alpha, comparison_lambda, scenario_count


@app.cell(hide_code=True)
def _(farm, mo):
    _capacity_per_hectare = farm["capacity"] / farm["area_ha"]
    _water_depth = _capacity_per_hectare / 10
    _pumping_hours = 10
    _hourly_pump_capacity = farm["daily_max"] / _pumping_hours
    mo.md(f"""
    The pond capacity of {farm["capacity"]:g} m³ corresponds to {_capacity_per_hectare:g} m³ per hectare, or {_water_depth:g} mm of water over the block before irrigation losses. The daily pump capacity of {farm["daily_max"]:g} m³ is equivalent to approximately {_hourly_pump_capacity:g} m³/hour over an assumed {_pumping_hours:g}-hour pumping day. The weekly limit, costs, efficiency and starting stock are illustrative assumptions. For a Finnish boreal reservoir study, see Gohari et al. (2026).

    The model uses a mid-season crop coefficient of {farm["crop_coefficient"]:g}. The FAO reference value for potatoes is approximately 1.15 (Allen et al., 1998, FAO-56, Table 12).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- question "What makes booking a discrete decision? ☠️"
        Why are the variables $z_t$ binary? What changes in the formulation if there is no fixed reservation charge? Give one example of a restriction on pump bookings that could be expressed using linear constraints on binary variables.

    ???- note "Special case without a booking fee"

        If $K=0$ and there are no other restrictions on booking days, set every $z_t=1$ and replace the booking links by daily volume bounds. Keep the weekly limit and pond constraints. This gives a continuous LP. With a positive fee, a fractional booking would let the farm pay only part of the charge. The binary variable enforces the full fee for any positive reservation.
    """)
    return


@app.cell
def _(comparison_alpha, empirical_risk, np, pyo):
    def operate(schedule, demand, params):
        """Simulate the causal fill-then-serve rule for every scenario."""
        q = np.asarray(schedule, dtype=float)
        if q.ndim != 1 or not q.size or not np.isfinite(q).all() or np.any(q < 0):
            raise ValueError("Reservations must be a nonempty finite, nonnegative vector.")
        if not np.isfinite(params["capacity"]) or not 0 <= params["initial"] <= params["capacity"]:
            raise ValueError("Initial inventory must lie between zero and finite pond capacity.")
        d = np.atleast_2d(np.asarray(demand, dtype=float))
        if d.ndim != 2 or not d.size or d.shape[1] != len(q) or not np.isfinite(d).all() or np.any(d < 0):
            raise ValueError("Invalid demand trajectories.")
        stock = np.zeros((len(d), len(q)+1)); stock[:,0] = params["initial"]
        added = np.zeros_like(d); shortage = np.zeros_like(d)
        for t in range(len(q)):
            added[:,t] = np.minimum(q[t], np.maximum(0, params["capacity"]-stock[:,t]))
            available = stock[:,t]+added[:,t]
            served = np.minimum(d[:,t], available)
            shortage[:,t] = d[:,t]-served
            stock[:,t+1] = available-served
        return stock, added, shortage

    def evaluate_schedule(q, demand, params, bookings=None):
        q = np.asarray(q, dtype=float)
        stock, added, shortage = operate(q, demand, params)
        booked = int(np.sum(q>1e-6)) if bookings is None else int(np.sum(bookings))
        cost = params["unit_cost"]*q.sum() + (params["setup_cost"]*booked)
        loss = cost + params["shortage_cost"]*shortage.sum(axis=1)
        return dict(loss=loss, shortage=shortage, stock=stock, added=added,
                    reservation_cost=cost, booked_days=booked)

    def build_water_model(d, params, alpha, risk_weight):
        """Build the MILP for one schedule shared across demand scenarios."""
        # Repeated draws have identical recourse. Keep their full probability mass.
        paths, first, counts = np.unique(d, axis=0, return_index=True, return_counts=True)
        order = np.argsort(first)
        weights = counts[order].tolist()
        total = len(d)
        d = paths[order]
        S, T = d.shape
        m = pyo.ConcreteModel()

        m.S = pyo.RangeSet(0, S - 1)
        m.T = pyo.RangeSet(0, T - 1)
        m.TI = pyo.RangeSet(0, T)
        m.q = pyo.Var(m.T, bounds=(0,params["daily_max"]))

        m.week = pyo.Constraint(expr=sum(m.q[t] for t in m.T)<=params["weekly_max"])
        m.z = pyo.Var(m.T, domain=pyo.Binary)
        m.link = pyo.Constraint(m.T, rule=lambda m,t: m.q[t]<=params["daily_max"]*m.z[t])

        # Each scenario has its own inventory, refill and shortage decisions.
        m.I = pyo.Var(m.S,m.TI,bounds=(0,params["capacity"]))
        m.a = pyo.Var(m.S,m.T,domain=pyo.NonNegativeReals)
        m.b = pyo.Var(m.S,m.T,bounds=lambda m,s,t:(0,float(d[s,t])))

        m.start = pyo.Constraint(m.S,rule=lambda m,s:m.I[s,0]==params["initial"])
        m.booked = pyo.Constraint(m.S,m.T,rule=lambda m,s,t:m.a[s,t]<=m.q[t])
        m.space = pyo.Constraint(m.S,m.T,rule=lambda m,s,t:m.I[s,t]+m.a[s,t]<=params["capacity"])
        m.balance = pyo.Constraint(m.S,m.T,rule=lambda m,s,t:m.I[s,t+1]==m.I[s,t]+m.a[s,t]-float(d[s,t])+m.b[s,t])

        # Reservation costs are shared across scenarios. Shortages vary by scenario.
        m.reservation = pyo.Expression(expr=params["unit_cost"]*sum(m.q[t] for t in m.T)
            +(params["setup_cost"]*sum(m.z[t] for t in m.T)))
        m.loss = pyo.Expression(m.S,rule=lambda m,s:m.reservation+params["shortage_cost"]*sum(m.b[s,t] for t in m.T))
        m.mean = pyo.Expression(expr=sum(weights[s]*m.loss[s] for s in m.S)/total)

        if risk_weight>0:
            m.eta = pyo.Var(domain=pyo.Reals)
            m.u = pyo.Var(m.S,domain=pyo.NonNegativeReals)
            m.tail = pyo.Constraint(m.S,rule=lambda m,s:m.u[s]>=m.loss[s]-m.eta)
            m.cvar = pyo.Expression(expr=m.eta+sum(weights[s]*m.u[s] for s in m.S)/(total*(1-alpha)))
            objective = (1-risk_weight)*m.mean+risk_weight*m.cvar
        else:
            objective = m.mean

        m.obj = pyo.Objective(expr=objective,sense=pyo.minimize)
        return m


    def optimize_water_schedule(m, params):
        """Solve with HiGHS and return the validated reservation and booking decisions."""
        solver = pyo.SolverFactory("appsi_highs")
        if not solver.available(exception_flag=False):
            raise RuntimeError("HiGHS is unavailable; install highspy in the notebook environment.")
        solver.options["mip_rel_gap"] = 1e-8
        solver.options["parallel"] = "off"
        result = solver.solve(m)
        if not pyo.check_optimal_termination(result):
            raise RuntimeError(f"Water scheduling failed: {result.solver.termination_condition}")
        q = np.maximum(0,np.array([pyo.value(m.q[t]) for t in m.T]))
        z = np.array([round(pyo.value(m.z[t])) for t in m.T],dtype=int)
        if q.sum()>params["weekly_max"]+1e-5 or q.max()>params["daily_max"]+1e-5:
            raise AssertionError("Booking limit violated.")
        if np.any(q>params["daily_max"]*z+1e-5):
            raise AssertionError("Unbooked pump capacity used.")
        return q, z


    def solve_water(scenarios, params, alpha=comparison_alpha, risk_weight=0.):
        """Optimize a schedule and evaluate it with causal pond operation."""
        d = np.asarray(scenarios, dtype=float)
        if d.ndim != 2 or not d.size or not np.isfinite(d).all() or np.any(d<0):
            raise ValueError("Scenarios must be a nonnegative S by T array.")
        if not 0 < alpha < 1 or not 0 <= risk_weight <= 1:
            raise ValueError("Invalid risk parameters.")
        if not np.isfinite(params["capacity"]) or not 0 <= params["initial"] <= params["capacity"]:
            raise ValueError("Initial inventory must lie between zero and finite pond capacity.")
        for key in ("daily_max", "weekly_max", "unit_cost", "setup_cost", "shortage_cost"):
            if not np.isfinite(params[key]) or params[key] < 0:
                raise ValueError(f"{key} must be finite and nonnegative.")
        model = build_water_model(d, params, alpha, risk_weight)
        q, z = optimize_water_schedule(model, params)
        sim = evaluate_schedule(q,d,params,bookings=z)
        _, cv = empirical_risk(sim["loss"],alpha)
        value = (1-risk_weight)*sim["loss"].mean()+risk_weight*cv
        # The causal fill-and-serve rule is optimal for the recourse cost of a fixed schedule.
        if not np.isclose(value,pyo.value(model.obj),rtol=1e-5,atol=1e-4):
            raise AssertionError("Scenario MILP and causal operation disagree.")
        return dict(q=q,z=z,objective=float(value),simulation=sim)

    return (
        build_water_model,
        evaluate_schedule,
        operate,
        optimize_water_schedule,
        solve_water,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Constructing a weather-based dataset

    We construct a simplified model of the daily irrigation requirements of a hypothetical potato farm using historical weather. The model is based on the water balance of the soil.

    The root zone acts as a water inventory. The amount of water available to the crop increases with rainfall and irrigation and decreases through evapotranspiration. Consequently, rainfall received on one day can also satisfy some of the crop's water requirements on subsequent days.

    We estimate potential crop evapotranspiration under non-stressed conditions using

    \[
        ET_{c,t}=k_cET_{0,t}.
    \]

    Reference evapotranspiration $ET_{0,t}$ describes evapotranspiration from a standardized reference grass surface under the prevailing weather conditions. Multiplying it by the crop coefficient gives a simplified estimate of the water requirements of a particular crop.

    During the midsummer planning period, we use a constant crop coefficient of $k_c=1.15$, corresponding to the reference mid-season coefficient for potatoes given in FAO Irrigation and Drainage Paper 56 (Allen et al., 1998).

    ???- info "A simplified soil-water balance"

        Within this balance, $N_t$ and $R_t$ refer to irrigation and drainage depths. The pond model uses separate volume quantities.

        Let $B_t$ denote the amount of readily available water remaining in the soil at the end of day $t$, measured in millimetres. We assume that the soil can store at most $B_{\max}$ millimetres of readily available water.

        Before accounting for irrigation, the water balance of the soil is

        \[
            \widetilde B_t
            =
            B_{t-1}+fP_t-ET_{c,t},
        \]

        where $P_t$ denotes daily precipitation and $f$ denotes the fraction of precipitation that becomes available to the crop.

        If the available soil water and effective precipitation are insufficient to satisfy the crop's water requirements without exceeding the allowable soil-water depletion, the farm requests additional irrigation. The net irrigation requirement is therefore

        \[
            N_t=[-\widetilde B_t]_+.
        \]

        Water exceeding the storage capacity of the soil is assumed to drain away:

        \[
            R_t=[\widetilde B_t-B_{\max}]_+.
        \]

        Assuming that the requested irrigation is supplied, the amount of readily available water remaining in the soil becomes

        \[
            B_t
            =
            B_{t-1}+fP_t+N_t-ET_{c,t}-R_t.
        \]

        Using the expressions for irrigation and drainage, we can equivalently write

        \[
            B_t=
            \min\{B_{\max},[\widetilde B_t]_+\}.
        \]

        The corresponding gross irrigation request in cubic metres is

        \[
            D_t=
            \frac{10A}{\eta_{\mathrm{irr}}}N_t,
        \]

        where $A$ denotes the area of the field in hectares and $\eta_{\mathrm{irr}}$ denotes irrigation application efficiency.

    For our hypothetical farm, we assume that the potato field covers 5 hectares, that 80% of rainfall is available to the crop and that irrigation efficiency is 80%. The soil can store 20 mm of readily available water, meaning water the crop can use before it begins to experience water stress. These assumptions are illustrative. We have no field measurements for this farm.

    Let $B_t$ denote the amount of readily available water remaining in the soil at the end of day $t$.

    - At $B_t=20$ mm, the soil is at field capacity.
    - At $B_t=0$ mm, the crop has reached the assumed water stress threshold. Water remains in the soil, but further depletion would begin to stress the crop.

    Each day, effective rainfall replenishes the soil-water reserve and evapotranspiration depletes it. If the water in storage at the start of the day and the day's effective rainfall together fall short of the crop's daily water requirement, the farm requests irrigation.

    One millimetre of water over one hectare corresponds to 10 m³. To supply 1 mm of water to the roots across the 5-hectare field at 80% irrigation efficiency, the farm must therefore request

    \[
    \frac{10\cdot 5}{0.8}=62.5\text{ m}^3
    \]

    of water from the pond.

    ???- info "Why use 20 mm of readily available water?"

        Let $\theta_{\mathrm{FC}}$ and $\theta_{\mathrm{WP}}$ denote the volumetric water contents at field capacity and permanent wilting point. For an effective root depth $Z_r$ in metres, total available water is approximately

        \[
        \mathrm{TAW}=1000(\theta_{\mathrm{FC}}-\theta_{\mathrm{WP}})Z_r
        =1000(0.22-0.10)\cdot0.5=60\text{ mm}.
        \]

        If the crop can deplete a fraction $p=0.35$ before stress begins, readily available water is $\mathrm{RAW}=p\cdot\mathrm{TAW}=21$ mm. We round this to 20 mm. The depth and depletion fraction are consistent with FAO-56 potato ranges. Both water contents are hypothetical. This simplified balance draws on FAO-56 without implementing its full crop model.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### How long does one rainy day help?

    Suppose the root zone starts at the threshold, $B_0=0$, with capacity 20 mm and crop ET of 4 mm per day. Of the 20 mm falling on day 1, 80% reaches the crop.

    | Day | Precipitation (mm) | Initial soil water (mm) | Crop ET (mm) | Irrigation (mm) | Final soil water (mm) |
    |---|---:|---:|---:|---:|---:|
    | 1 | 20 | 0 | 4 | 0 | 12 |
    | 2 | 0 | 12 | 4 | 0 | 8 |
    | 3 | 0 | 8 | 4 | 0 | 4 |
    | 4 | 0 | 4 | 4 | 0 | 0 |
    | 5 | 0 | 0 | 4 | 4 | 0 |
    | 6 | 0 | 0 | 4 | 4 | 0 |
    | 7 | 0 | 0 | 4 | 4 | 0 |

    The 16 mm of effective rain covers four days. From day 5 onward the farm requests $(10\cdot5/0.8)\cdot4=250$ m³ each day.

    Even if tomorrow's rain were independent of today's, today's rain would still affect tomorrow's request through stored water. Weather itself can also persist. The balance is deterministic once we know the weather, but at booking time the coming week's weather is uncertain.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Historical data

    We use daily precipitation, mean temperature and reference evapotranspiration near Tyrnävä (64.76°N, 25.65°E), obtained through the Open-Meteo Historical Weather API (Open-Meteo), using ERA5 reanalysis (Hersbach et al., 2020) for consistency over time. Weather data are gridded reconstructions, not measurements from the example farm.

    ### Which summers can the farmer learn from?

    | Summers | Role |
    |---|---|
    | 2000–2013 | Fit the daily occurrence and volume models. |
    | 2014–2018 | Choose the number of neighbours and estimate volume errors and dependence. |
    | 2019–2023 | Evaluate forecasts and bookings on the same 40 weeks. |

    The historical forecasts can draw on all of 2000–2018 for evaluation. We keep the fitted regressions fixed. Past weather comes from reanalysis, which may have been revised since the booking date. We use lagged values as a proxy for what the farmer knew.

    **Why 56 windows but only eight decisions per summer?** A seven-day window can start on any date from June 15 to August 9. Moving one day at a time gives 56 overlapping examples for fitting and calibration. Moving seven days at a time gives eight separate booking weeks for validation and evaluation, ending August 9. The six remaining days cannot fill another week.

    Each June 1 the soil starts at field capacity. Two weeks of weather establish the opening conditions. The pond starts each evaluation summer with 250 m³. Both stocks carry over between consecutive weeks.

    ???- info "Weather data file"
        If the dataset is missing locally, the first execution retrieves it and caches it next to the notebook. You can also place the CSV `tyrnava_era5_daily_2000_2023.csv` (columns `date`, `precipitation_sum`, `et0_fao_evapotranspiration`, `temperature_2m_mean`) next to the notebook or in the current directory.
    """)
    return


@app.cell(hide_code=True)
def _(Path, json, pd, urlencode, urlopen):
    def load_weather():
        columns = ["precipitation_sum","et0_fao_evapotranspiration","temperature_2m_mean"]
        start,end = "2000-01-01","2023-12-31"
        dates = pd.date_range(start,end,freq="D")
        filename = "tyrnava_era5_daily_2000_2023.csv"
        notebook_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
        cache_path = notebook_dir / filename
        candidates = (cache_path, Path.cwd() / filename)
        cached = next((path for path in candidates if path.is_file()), None)
        if cached is not None:
            frame = pd.read_csv(cached)
            source = f"Local ERA5 cache: {cached.name} (provenance assumed as documented)"
        else:
            blocks=[]
            # Six-year requests avoid large single API requests.
            for year in range(2000,2024,6):
                query = dict(latitude=64.76,longitude=25.65,start_date=f"{year}-01-01",
                             end_date=f"{min(year+5,2023)}-12-31",daily=",".join(columns),
                             timezone="Europe/Helsinki",models="era5")
                url = "https://archive-api.open-meteo.com/v1/archive?"+urlencode(query)
                with urlopen(url,timeout=60) as response:
                    payload = json.load(response)
                if "daily" not in payload:
                    raise RuntimeError(f"Unexpected weather API response: {payload.get('reason','missing daily data')}")
                units = payload.get("daily_units",{})
                if any(units.get(k)!="mm" for k in columns[:2]) or units.get(columns[2])!="°C":
                    raise ValueError(f"Unexpected weather units: {units}")
                blocks.append(pd.DataFrame(payload["daily"]).rename(columns={"time":"date"}))
            frame=pd.concat(blocks,ignore_index=True)
            source="ERA5 via Open-Meteo, Tyrnävä, Finland; CC BY 4.0"
        frame=frame[["date"]+columns].copy()
        frame["date"]=pd.to_datetime(frame["date"],errors="raise").dt.normalize()
        if frame["date"].duplicated().any():
            raise ValueError("Duplicate dates in weather data.")
        for col in columns:
            frame[col]=pd.to_numeric(frame[col],errors="coerce")
        frame=frame.set_index("date").sort_index().reindex(dates).rename_axis("date")
        if not frame.apply(lambda column: column.between(float("-inf"), float("inf"), inclusive="neither")).all().all():
            origin = str(cached) if cached is not None else "Weather API"
            raise ValueError(f"{origin} contains missing or non-finite weather values.")
        if (frame[columns[:2]] < 0).any().any():
            raise ValueError("Negative precipitation or ET0.")
        if cached is None:
            try:
                frame.to_csv(cache_path)
            except OSError:
                pass # A read-only notebook environment can still use the retrieved data.
        return frame,source

    raw_weather, weather_source = load_weather()
    return (raw_weather,)


@app.cell
def _(raw_weather):
    raw_weather.head()
    return


@app.cell(hide_code=True)
def _(np):
    def simulate_irrigation_requests(
        precipitation,
        reference_et,
        area=5.0,
        efficiency=0.8,
        crop_coefficient=1.15,
        effective_rain_fraction=0.8,
        soil_capacity=20.0,
        initial_soil_water=20.0,
    ):
        precipitation = np.asarray(
            precipitation,
            dtype=float,
        )

        reference_et = np.asarray(
            reference_et,
            dtype=float,
        )

        if (
            precipitation.ndim != 1
            or reference_et.ndim != 1
            or precipitation.shape != reference_et.shape
            or not np.isfinite(precipitation).all()
            or not np.isfinite(reference_et).all()
            or np.any(precipitation < 0)
            or np.any(reference_et < 0)
        ):
            raise ValueError("Invalid weather inputs.")

        if (
            not np.isfinite([area, efficiency, crop_coefficient, effective_rain_fraction,
                             soil_capacity, initial_soil_water]).all()
            or area <= 0
            or not 0 < efficiency <= 1
            or crop_coefficient < 0
            or not 0 <= effective_rain_fraction <= 1
            or soil_capacity <= 0
            or not 0 <= initial_soil_water <= soil_capacity
        ):
            raise ValueError("Invalid model parameters.")

        n = len(precipitation)

        crop_et = crop_coefficient * reference_et

        effective_rain = (
            effective_rain_fraction * precipitation
        )

        soil_water = np.zeros(n + 1)
        irrigation_depth = np.zeros(n)
        drainage = np.zeros(n)

        soil_water[0] = initial_soil_water

        for t in range(n):
            balance = (
                soil_water[t]
                + effective_rain[t]
                - crop_et[t]
            )

            irrigation_depth[t] = max(0.0, -balance)

            drainage[t] = max(
                0.0,
                balance - soil_capacity,
            )

            soil_water[t + 1] = np.clip(
                balance,
                0.0,
                soil_capacity,
            )

        requests = (
            10 * area / efficiency * irrigation_depth
        )

        np.testing.assert_allclose(
            np.diff(soil_water),
            effective_rain
            + irrigation_depth
            - crop_et
            - drainage,
            atol=1e-10,
        )

        assert np.all((0 <= soil_water) & (soil_water <= soil_capacity))
        assert np.all(irrigation_depth >= 0) and np.all(drainage >= 0)
        return {
            "request": requests,
            "crop_et": crop_et,
            "effective_rain": effective_rain,
            "soil_water_start": soil_water[:-1],
            "soil_water": soil_water[1:],
            "irrigation_depth": irrigation_depth,
            "drainage": drainage,
        }


    return (simulate_irrigation_requests,)


@app.cell(hide_code=True)
def _(farm, pd, raw_weather, simulate_irrigation_requests):
    soil_capacity_mm = 20.
    _seasons = []
    for _year in raw_weather.index.year.unique():
        _dates = pd.date_range(f"{_year}-06-01", f"{_year}-08-15")
        _season = raw_weather.loc[_dates]
        _balance = simulate_irrigation_requests(
            _season["precipitation_sum"], _season["et0_fao_evapotranspiration"],
            area=farm["area_ha"], efficiency=farm["irrigation_efficiency"],
            crop_coefficient=farm["crop_coefficient"], effective_rain_fraction=farm["rain_fraction"],
            soil_capacity=soil_capacity_mm, initial_soil_water=soil_capacity_mm,
        )
        _seasons.append(pd.DataFrame(_balance, index=_dates))

    # Keep the full weather record. Off-season requests remain undefined.
    weather = raw_weather.join(pd.concat(_seasons), validate="one_to_one")
    assert weather["request"].count() == 76 * len(_seasons)
    return soil_capacity_mm, weather


@app.cell(hide_code=True, expand_output=True)
def _(farm, mo, np, pd, weather):
    # Use complete planning seasons. Never join August to the following June.
    _daily = np.stack([weather.loc[f"{_y}-06-15":f"{_y}-08-15", "request"].to_numpy()
                       for _y in range(2000, 2014)])
    assert _daily.shape == (14, 62) and np.isfinite(_daily).all()
    _weekly = np.lib.stride_tricks.sliding_window_view(_daily, 7, axis=1).sum(axis=2)
    _runs = []
    for _row in _daily:
        _edges = np.diff(np.r_[0, _row > 0, 0])
        _runs.extend(np.flatnonzero(_edges == -1) - np.flatnonzero(_edges == 1))
    _lags = range(1, 8)
    _acf = [np.corrcoef(_daily[:, :-_k].ravel(), _daily[:, _k:].ravel())[0, 1] for _k in _lags]
    _totals = pd.DataFrame({"Year": range(2000, 2014), "Season total (m³)": _daily.sum(1).round(1)})
    _lengths = pd.Series(_runs).value_counts().sort_index().rename_axis("Consecutive days").reset_index(name="Runs")
    mo.vstack([
        mo.md(f"""
    ### Irrigation requests in the fitting period

    Across June 15–August 15 in 2000–2013, daily requests average {_daily.mean():.1f} m³. The median is {np.median(_daily):.1f} m³ and {_daily.size - np.count_nonzero(_daily)} of {_daily.size} days ({(_daily == 0).mean():.1%}) have no request. The 90th and 95th percentiles are {np.quantile(_daily,.9):.1f} and {np.quantile(_daily,.95):.1f} m³. The maximum is {_daily.max():.1f} m³.

    Overlapping seven-day totals average {_weekly.mean():.1f} m³ with a sample standard deviation of {_weekly.std(ddof=1):.1f} m³. Their 95th percentile is {np.quantile(_weekly,.95):.1f} m³. The weekly reservation limit of {farm['weekly_max']:,.0f} m³ is near that upper tail. Starting stock can help cover a dry week, but daily pumping and pond space still constrain delivery.

    For lags 1 through 7 days, the within-season correlations are {", ".join(f"{_r:.2f}" for _r in _acf)}. We count runs of positive requests only within each planning window.
    """),
        mo.Html("<details><summary>Season totals and lengths of positive request runs</summary>"
                + _totals.to_html(index=False) + _lengths.to_html(index=False) + "</details>"),
    ])
    return


@app.cell(hide_code=True, expand_output=True)
def _(mo, plt, soil_capacity_mm, weather):
    _demo = weather.loc["2018-06-01":"2018-08-15"]
    _fig, _axs = plt.subplots(3, 1, figsize=(9, 6), sharex=True, layout="constrained")
    _ax, _soil, _req = _axs
    _ax.bar(_demo.index, _demo.precipitation_sum, color="#2563eb", label="Precipitation")
    _ax.plot(_demo.index, _demo.crop_et, color="#d97706", label="Crop ET")
    _ax.set(ylabel="mm/day", title="Rainfall, root-zone storage and irrigation requests • 2018")
    _ax.legend(ncol=2, fontsize=8)
    _soil.plot(_demo.index, _demo.soil_water, color="#2563eb", drawstyle="steps-post")
    _soil.axhline(soil_capacity_mm, color="#475569", ls="--", label="Field capacity")
    _soil.set(ylabel="Readily available\nwater (mm)", ylim=(0, 1.25 * soil_capacity_mm))
    _soil.legend(loc="upper right", fontsize=8)
    _req.bar(_demo.index, _demo.request, color="#15803d")
    _req.set(ylabel="Request (m³/day)", ylim=(0, None))
    _req.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d %b"))
    mo.vstack([_fig, mo.md("Read down the panels. Rain replenishes the root zone. Crop evapotranspiration draws it down. A request appears only when the day’s effective rainfall and opening store together fall short.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Forecasting next week's irrigation requests

    ### Why build five forecasts?

    Start with past requests. Shuffled mixes days across historical weeks. Joint keeps each week intact because a rainstorm can leave the soil wet for several days. Both assume the seasonal record is a useful guide to next week. These are used to see the effect the time series structure has on the schedule construction.

    Conditional gives us a way to use what we know today by choosing similar past weeks. Hurdle (RF) goes further. Logistic regression predicts whether water is needed, and a random forest (RF) estimates how much water is requested in those days. We use historical ranks to put the days together. Gaussian copula (RF) changes only that last step, pairing the same daily requests using simulated ranks.

    ### 1. Shuffled days and joint weeks

    Should we book the pump on Monday? For this example, the pond already contains 300 m³. We can either book another 300 m³ for Monday morning or go the entire week without a refill.

    Suppose we have records from two past weeks. In one week the soil stayed moist enough that no irrigation was needed. In the other, the farm requested 150 m³ on each of four consecutive days. We give each week a probability of 50%.

    **Joint forecast.** Keep each historical week intact. All volumes are in m³.

    | Week | Mon | Tue | Wed | Thu | Fri | Sat | Sun | Total |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | A | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** |
    | B | 150 | 150 | 150 | 150 | 0 | 0 | 0 | **600** |

    Without a refill, the pond lasts through Tuesday in week B. The farm then falls short by 300 m³ over Wednesday and Thursday. The joint forecast therefore gives a 50% chance of running out of water before all requests are served.

    **Shuffled forecast.** Suppose we swap Tuesday's requests between the two weeks and do the same for Thursday. Leave every other column alone. This is one possible outcome of shuffling each day separately.

    | Week | Mon | Tue | Wed | Thu | Fri | Sat | Sun | Total |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|
    | A′ | 0 | 150 | 0 | 150 | 0 | 0 | 0 | **300** |
    | B′ | 150 | 0 | 150 | 0 | 0 | 0 | 0 | **300** |

    Now the opening stock covers every request in either week. This particular shuffle gives a 0% chance of a shortage without a refill.

    Read down any day in the two tables. Its possible requests and their probabilities are unchanged. Both forecasts also give the same expected weekly total of 300 m³. What changed is whether all four requests can draw on the same pond in the same week.

    ???- question "Would you pay for the Monday refill? ☠️"
        The booking costs €25 plus €0.08 per reserved cubic metre. Each unserved cubic metre costs €0.75. Water left on Sunday has no value. Under each forecast, compare the cost of booking 300 m³ with the expected shortage cost of skipping the booking. Would you make the same decision?

    In the experiment below, we shuffle many historical weeks. Some shuffled weeks can still contain consecutive requests. We will measure how often shortages occur and what they cost.
    """)
    return


@app.cell(hide_code=True)
def _(np, pd, weather):
    def request_windows(frame, years, weekly=False):
        # A row pairs information available before booking with the subsequent requests.
        starts = pd.DatetimeIndex([
            day for year in years
            for day in pd.date_range(f"{year}-06-15", f"{year}-08-09",
                                     freq="7D" if weekly else "D")
        ])
        history = frame["request"].to_numpy()
        idx = frame.index.get_indexer(starts)
        assert (idx >= 7).all()
        features = pd.DataFrame({
            "Opening water (mm)": frame.soil_water.shift(1),
            "Rain in last 7 days (mm)": frame.precipitation_sum.shift(1).rolling(7).sum(),
            "Mean crop ET in last 3 days (mm/day)": frame.crop_et.shift(1).rolling(3).mean(),
        }).loc[starts]
        targets = history[idx[:, None] + np.arange(7)]
        assert np.isfinite(features.to_numpy()).all() and np.isfinite(targets).all()
        return features, targets

    X_history, Y_history = request_windows(weather, range(2000, 2019))
    X_eval, Y_eval = request_windows(weather, range(2019, 2024), weekly=True)
    dates_eval = X_eval.index
    assert len(Y_history) == 19 * 56 and len(Y_eval) == 5 * 8
    assert X_history.index.max() + pd.Timedelta(days=6) < dates_eval.min()
    return X_eval, X_history, Y_eval, Y_history, dates_eval, request_windows


@app.cell(hide_code=True, expand_output=True)
def _(X_history, Y_history, dates_eval, mo, np, scenario_count):
    def seasonal_pool(starts, targets):
        # Compare month and day in the same year, including across leap years.
        def summer_days(index):
            return np.array([d.replace(year=2000).day_of_year for d in index])
        gap = abs(summer_days(targets)[:, None] - summer_days(starts))
        return [np.flatnonzero(row <= 21) for row in gap]

    def shuffle_days(paths, seed):
        rng = np.random.default_rng(seed)
        return np.column_stack([rng.permutation(day) for day in paths.T])

    seasonal_ids = seasonal_pool(X_history.index, dates_eval)
    joint_bank = np.stack([
        Y_history[np.random.default_rng(131+i).choice(ids, scenario_count, replace=True)]
        for i, ids in enumerate(seasonal_ids)
    ])
    shuffled_bank = np.stack([shuffle_days(paths, 2027+i) for i, paths in enumerate(joint_bank)])
    np.testing.assert_array_equal(np.sort(joint_bank, axis=1), np.sort(shuffled_bank, axis=1))
    mo.md(f"""For each forecast date, choose {scenario_count} historical weeks with replacement. Eligible weeks began within 21 calendar days of the target date in an earlier summer (2000–2018). For example, a July 10 forecast can use weeks beginning June 19 through July 31.

    Use the sampled rows as the joint forecast. For the shuffled forecast, permute each day separately across those same rows. This preserves every daily distribution exactly and disrupts the ordering across days. One random shuffle can leave some dependence.""")
    return joint_bank, seasonal_pool, shuffled_bank


@app.cell(hide_code=True)
def _(dates_eval, joint_bank, mo, plt, scenario_count, shuffled_bank):
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained", sharey=True)
    for _ax, _title, _bank in zip(_axes, ["Shuffled", "Joint"], [shuffled_bank, joint_bank]):
        _image = _ax.imshow(_bank[0, :15], aspect="auto", cmap="Blues", vmin=0, vmax=joint_bank[0].max())
        _ax.set(title=_title, xlabel="Day", xticks=range(7), xticklabels=range(1,8),
                yticks=[0,4,9,14], yticklabels=[1,5,10,15])
    _axes[0].set_ylabel("Scenario")
    _fig.colorbar(_image, ax=_axes, label="Request (m³)")
    mo.vstack([_fig, mo.md(f"First 15 of {scenario_count} scenarios for the week starting {dates_eval[0]:%d %B %Y}. Read across a row to follow one possible week. In which panel do long stretches of irrigation appear more often?")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2. Conditional scenarios from similar weeks

    Imagine two farms on July 10. One starts with 18 mm of readily available soil water, the other with 1 mm. At 4 mm of crop water use per day and no rain, when would each first request irrigation?

    Our first two forecasts see only the time of year. To distinguish these farms, we record three quantities before booking.

    - **Opening soil water** tells us how much of the reserve remains.
    - **Rain over the preceding seven days** describes recent wet conditions.
    - **Average crop water use over the preceding three days** describes how quickly the reserve has been depleted.

    Within the same seasonal pool, rank the historical weeks by how closely they match today on those three quantities. We divide each difference by its historical standard deviation so that a feature with a large numerical range does not dominate. Add the squared standardized differences to obtain a distance score. Keep the $k$ closest weeks and sample whole paths from them. This is the nearest-neighbor method.

    A small $k$ gives close matches but few possible futures. A large $k$ gives more variety but includes less similar conditions. We choose $k$ using earlier summers, before inspecting the evaluation weeks.
    """)
    return


@app.cell(hide_code=True)
def _(
    X_eval,
    X_history,
    Y_history,
    mo,
    np,
    pd,
    request_windows,
    scenario_count,
    seasonal_pool,
    weather,
):
    def rank_weeks(history, targets):
        scale = history.std(ddof=0).replace(0, 1).to_numpy()
        pools = seasonal_pool(history.index, targets.index)
        ranks = []
        for x, ids in zip(targets.to_numpy(), pools):
            gap = (history.to_numpy()[ids] - x) / scale
            ranks.append(ids[np.argsort((gap**2).sum(axis=1), kind="stable")])
        return ranks

    _X0, _Y0 = request_windows(weather, range(2000, 2014))
    _Xv, _Yv = request_windows(weather, range(2014, 2019), weekly=True)
    _ranked = rank_weeks(_X0, _Xv)
    _scores = {}
    for _k in [25, 50, 100]:
        _predicted = np.array([_Y0[ids[:_k]].sum(axis=1).mean() for ids in _ranked])
        _scores[_k] = np.abs(_predicted - _Yv.sum(axis=1)).mean()
    neighbor_count = min(_scores, key=_scores.get)
    neighbor_ids = rank_weeks(X_history, X_eval)
    conditional_bank = np.stack([
        Y_history[np.random.default_rng(4300+i).choice(ids[:neighbor_count], scenario_count, replace=True)]
        for i, ids in enumerate(neighbor_ids)
    ])
    mo.vstack([mo.Html(pd.DataFrame({"Similar weeks": list(_scores), "Validation MAE (m³/week)": list(_scores.values())}).round(1).to_html(index=False)),
        mo.md(f"""For each validation week in 2014–2018, we forecast its total by averaging the totals of the closest weeks from 2000–2013. {neighbor_count} neighbors gave the lowest mean absolute error among these alternatives. We keep this choice and expand the historical pool through 2018.

    This criterion emphasizes weekly volume. The pump also has a daily limit, so a good weekly prediction can still lead to an expensive schedule.""")])
    return conditional_bank, neighbor_ids


@app.cell(hide_code=True)
def _(X_eval, X_history, Y_history, mo, neighbor_ids, pd):
    _ids = neighbor_ids[0][:3]
    _examples = pd.concat([X_eval.iloc[:1], X_history.iloc[_ids]]).round(2)
    _examples.insert(0, "Start", _examples.index.strftime("%Y-%m-%d"))
    _examples["Weekly request (m³)"] = ["Unknown at booking", *[f"{v:.1f}" for v in Y_history[_ids].sum(axis=1)]]
    mo.vstack([mo.md("**A forecast and its three closest historical weeks.** Compare their starting conditions and then their outcomes."), mo.Html(_examples.to_html(index=False))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- question "Similar pasts, different futures ☠️☠️"
        Why can two very similar weeks have very different irrigation totals? Suppose we added the coming week's realized rainfall to the distance calculation. How would that affect the interpretation of the backtest?

    Each historical week contributes seven consecutive days. The historical weeks overlap. Two starts a day apart share six outcomes. Even a large set of neighbors may represent only a few distinct wet or dry spells. In practice the opening reserve would need to be measured or reconstructed. Here it comes from the reference soil balance, assuming earlier requests were met.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3. A hurdle model with random forest (RF) volume forecasts

    A request of zero has a practical meaning. The soil reserve and rainfall together met the crop's needs. Before estimating how many cubic metres the pump must supply, we can ask whether the farm needs irrigation at all.

    | Day | Chance of irrigation | Mean volume if needed | Expected request |
    |---|---:|---:|---:|
    | A | 25% | 400 m³ | 100 m³ |
    | B | 80% | 125 m³ | 100 m³ |

    ???- question "One booking left ☠️"
        Suppose each positive request equals the amount in the table. The pond is empty and you can reserve 125 m³ on one day. Unused water cannot be carried forward in this example. Which booking gives the greater expected volume served?

    For each forecast day $h$, split the forecast into two parts.

    1. **Occurrence.** Estimate $p_h(z)=\Pr(D_h>0\mid Z=z)$ by logistic regression. The response is one if the day required irrigation and zero otherwise.
    2. **Volume.** Fit a random forest regression using only weeks with a positive request on day $h$. Its prediction $a_h(z)$ estimates the mean request when irrigation is needed.

    Both models use opening soil water, recent rain, recent crop water use and the time of year. We fit a separate pair for each of the seven horizons using 2000–2013. A forest averages positive training volumes, so its predictions for this part are positive.

    The law of total expectation gives

    \[
    \mathbb E[D_h\mid Z=z]=p_h(z)a_h(z)+(1-p_h(z))\,0=p_h(z)a_h(z).
    \]

    #### Fitting the random forests

    The selected RF for each forecast day supplies the positive-volume forecast for both Hurdle (RF) and Gaussian copula (RF).

    How much detail should a tree learn from the historical weeks? A small leaf can capture local differences, but its prediction may depend on very few observations. We choose the settings by forecasting later summers from earlier summers.

    For each horizon, compare the forests on positive requests only. We use root mean squared error (RMSE) because the volume forecast targets a conditional mean. Lower values are better. The simplest alternative predicts the average positive request in the training summers.

    ???- info "What does the grid search compare?"

        Each forest contains 100 trees. We try minimum leaf sizes of 2, 5 and 15 observations, maximum depths of 6 or unrestricted, and either 3 or all 5 predictors as candidates at each split. This gives 12 combinations.

        We first train on 2000–2005 and validate on 2006–2007. We then expand the training history by two summers at a time and validate on 2008–2009, 2010–2011 and 2012–2013. Keeping whole summers together prevents overlapping weeks from crossing a fold boundary.

        We give each validation period equal weight, average the four mean squared errors and take the square root. We refit the winning forest on all positive examples from 2000–2013. The 2014–2018 calibration data and the 2019–2023 evaluation data play no part in this choice.
    """)
    return


@app.cell(hide_code=True)
def _(
    GridSearchCV,
    Memory,
    Path,
    RandomForestRegressor,
    TimeSeriesSplit,
    X_history,
    Y_history,
    joblib,
    mo,
    np,
    pd,
    sklearn,
    sys,
):
    def hurdle_features(frame):
        angle = 2*np.pi*frame.index.day_of_year.to_numpy()/365.25
        return np.column_stack([frame.to_numpy(), np.sin(angle), np.cos(angle)])

    def fit_volume_forests(features, requests):
        # Cache the complete fitted searches, including each refitted winner.
        versions = f"py{sys.version_info.major}.{sys.version_info.minor}-sk{sklearn.__version__}-np{np.__version__}-joblib{joblib.__version__}"
        try:
            folder = Path.home() / ".cache" / "lecture-notes" / "volume-rf" / versions
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            cache = Memory(folder, verbose=0)
        except (OSError, RuntimeError):
            cache = Memory(None, verbose=0)

        fit_search = cache.cache(GridSearchCV.fit)
        grid = {"min_samples_leaf": [2, 5, 15], "max_depth": [6, None], "max_features": [3, 1.0]}
        years = np.unique(features.index.year)
        folds = list(TimeSeriesSplit(n_splits=4, test_size=2).split(years))
        X = hurdle_features(features)
        searches, rows = [], []
        for h in range(requests.shape[1]):
            positive = requests[:, h] > 0
            x, y = X[positive], requests[positive, h]
            starts = features.index[positive]
            splits, mean_errors = [], []
            for earlier, later in folds:
                train = np.flatnonzero(starts.year.isin(years[earlier]))
                valid = np.flatnonzero(starts.year.isin(years[later]))
                assert len(train) and len(valid)
                assert starts[train].max() + pd.Timedelta(days=6) < starts[valid].min()
                splits.append((train, valid))
                mean_errors.append(np.mean((y[valid] - y[train].mean())**2))

            search = GridSearchCV(
                RandomForestRegressor(n_estimators=100, random_state=131+h, n_jobs=1),
                grid, scoring="neg_mean_squared_error", cv=splits, refit=True,
                return_train_score=True, n_jobs=2, error_score="raise",
            )
            search = fit_search(search, x, y)
            searches.append(search)
            results = search.cv_results_
            best = search.best_index_
            params = search.best_params_
            rows.append({
                "Day": h+1, "Positive rows": len(y),
                "Min. leaf": params["min_samples_leaf"],
                "Max. depth": str(params["max_depth"] or "Unlimited"),
                "Features per split": x.shape[1] if params["max_features"] == 1.0 else params["max_features"],
                "Historical mean (validation)": np.sqrt(np.mean(mean_errors)),
                "RF (validation)": np.sqrt(-search.best_score_),
                "RF (training)": np.sqrt(-results["mean_train_score"][best]),
            })
        return searches, pd.DataFrame(rows)

    _training = X_history.index.year <= 2013
    volume_searches, volume_validation = fit_volume_forests(
        X_history.loc[_training], Y_history[_training]
    )
    mo.vstack([
        mo.md("**Positive-volume RMSE (m³/day).** Compare the historical mean and the selected RF on the validation summers. A large gap between RF training and validation errors can indicate overfitting."),
        mo.Html(volume_validation.round(2).to_html(index=False)),
    ])
    return hurdle_features, volume_searches


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### How uncertain is the positive volume?

    Suppose the forest predicted 200 m³ on a day when the request was 250 m³. The actual request was $250/200=1.25$ times the prediction. Applying that same factor to a new forecast of 160 m³ would give 200 m³.

    For each horizon, collect these error ratios on positive requests in 2014–2018. Days with no request inform the occurrence model during training and the dependence estimate during calibration. They never enter the positive error sample.

    \[
    r_{ih}=\frac{d_{ih}}{\widehat a_h(z_i)},\qquad
    \widetilde r_{ih}=\frac{r_{ih}}{\overline r_h},\qquad
    D_h^+=\widehat a_h(z)\,\widetilde r_{ih}.
    \]

    Dividing by the average ratio makes the factors average one. This keeps the forest prediction as the mean of the positive distribution and keeps every simulated positive volume above zero. We assume that relative errors at a given horizon are comparable across weeks. Overlapping calibration weeks share observations.
    """)
    return


@app.cell(hide_code=True)
def _(
    LogisticRegression,
    StandardScaler,
    X_eval,
    X_history,
    Y_history,
    hurdle_features,
    make_pipeline,
    mo,
    np,
    pd,
    volume_searches,
):
    _fit = X_history.index.year <= 2013
    _cal = ~_fit
    _train = hurdle_features(X_history.loc[_fit])
    _calibration = hurdle_features(X_history.loc[_cal])
    _test = hurdle_features(X_eval)
    assert X_history.index[_fit].max() + pd.Timedelta(days=6) < X_history.index[_cal].min()
    assert X_history.index[_cal].max() + pd.Timedelta(days=6) < X_eval.index.min()

    calibration_requests = Y_history[_cal]
    calibration_probability = np.empty_like(calibration_requests)
    calibration_amount = np.empty_like(calibration_requests)
    irrigation_probability = np.empty((len(X_eval), 7))
    positive_amount = np.empty_like(irrigation_probability)
    positive_factors = []
    hurdle_models = []
    _rows = []
    for _h in range(7):
        _target = Y_history[_fit, _h]
        _positive = _target > 0
        _classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        _forest = volume_searches[_h].best_estimator_
        _classifier.fit(_train, _positive)
        hurdle_models.append((_classifier, _forest))
        calibration_probability[:, _h] = _classifier.predict_proba(_calibration)[:, 1]
        calibration_amount[:, _h] = _forest.predict(_calibration)
        irrigation_probability[:, _h] = _classifier.predict_proba(_test)[:, 1]
        positive_amount[:, _h] = _forest.predict(_test)

        _mask = calibration_requests[:, _h] > 0
        _ratios = calibration_requests[_mask, _h] / calibration_amount[_mask, _h]
        if not len(_ratios) or not np.isfinite(_ratios).all() or (_ratios <= 0).any():
            raise ValueError("Positive error ratios require positive, finite forecasts and observations.")
        _factors = np.sort(_ratios / _ratios.mean())
        positive_factors.append(_factors)
        _rows.append((_h+1, len(_ratios), _ratios.mean(), *np.quantile(_factors, [.1,.5,.9])))
    np.testing.assert_allclose([r.mean() for r in positive_factors], 1)
    assert (positive_amount > 0).all()
    hurdle_mean = irrigation_probability * positive_amount
    mo.vstack([mo.md("**How much do positive requests vary around the forecast?** The last three columns show percentiles of the normalized factors. Multiply a positive forecast by a factor to obtain a possible volume."),
        mo.Html(pd.DataFrame(_rows, columns=["Day","Positive observations","Mean raw ratio",
            "10th percentile","Median","90th percentile"]).round(2).to_html(index=False))])
    return (
        calibration_amount,
        calibration_probability,
        calibration_requests,
        hurdle_mean,
        irrigation_probability,
        positive_amount,
        positive_factors,
    )


@app.cell(hide_code=True, expand_output=True)
def _(mo):
    mo.md(r"""
    #### Turning seven daily forecasts into a week

    Suppose the chance of irrigation tomorrow is 30%. In 100 scenarios we need about 30 positive requests and 70 zeros. Which 30 rows should receive water requests?

    We adapt the Schaake shuffle (Clark et al., 2004) by borrowing the ordering of the conditional weeks. If one historical week had high requests on several consecutive days, give that row high ranks on those days. This helps keep runs of demand together.

    | Conditional row | Day 1 | Day 2 |
    |---|---:|---:|
    | A | 0 | 0 |
    | B | 80 | 0 |
    | C | 140 | 110 |
    | D | 220 | 190 |

    If day 1 needs two positive requests, rows C and D get them. If day 2 needs one, row D gets it. The amounts come from the positive-volume model. When historical requests tie, we break ties randomly using a fixed seed.

    This is an approximation. Changing how many days receive zeros can change the length of a dry spell. The resulting paths can also combine volumes from different historical weeks.
    """)
    return


@app.cell(hide_code=True, expand_output=True)
def _(
    conditional_bank,
    irrigation_probability,
    mo,
    np,
    positive_amount,
    positive_factors,
    scenario_count,
):
    def hurdle_paths(template, probabilities, means, factors, seed):
        rng = np.random.default_rng(seed)
        paths = np.zeros_like(template)
        for h, probability in enumerate(probabilities):
            n = round(len(template) * probability)
            if n == 0:
                continue
            # Order rows by historical request. Random numbers break ties only.
            order = np.lexsort((rng.random(len(template)), template[:, h]))
            # Evenly spaced ranks represent the distribution of positive amounts.
            levels = (np.arange(n) + 0.5) / n
            paths[order[-n:], h] = means[h] * np.quantile(factors[h], levels, method="inverted_cdf")
        return paths

    hurdle_bank = np.stack([
        hurdle_paths(week, irrigation_probability[i], positive_amount[i], positive_factors, 8100+i)
        for i, week in enumerate(conditional_bank)
    ])
    np.testing.assert_array_equal((hurdle_bank > 0).sum(axis=1), np.rint(scenario_count * irrigation_probability))
    mo.md("""For each day we round the predicted number of positive requests to the nearest whole scenario. We take evenly spaced percentiles of the normalized error ratios, multiply them by the random forest prediction and assign them in increasing order to the highest-ranked rows. The resulting scenario mean can differ slightly from the fitted probability times the mean positive amount.""")
    return (hurdle_bank,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Pairing the same requests with a Gaussian copula

    The hurdle model gives us seven lists of possible daily requests. We used historical ranks to decide which entries belong in the same week. Can we generate fresh orderings while keeping those lists fixed?

    A Gaussian copula uses correlated random numbers to choose the ordering. For an application to weather forecasts, see Möller et al. (2013). Imagine two days with a strong positive association. When a scenario receives a high random number on day 1, it tends to receive a high number on day 2. Assigning large requests to high numbers makes large requests tend to occur together.

    Hurdle (RF) orders the requests using historical weeks. Gaussian copula (RF) orders the same requests using simulated percentiles. Both use the same RF volume predictions and error ratios. Their weekly totals can differ.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- info "Summary of the hurdle model and the Gaussian copula"

        The hurdle model separates the prediction of water requests into two statistical problems:

        - What is the probability that irrigation is needed on a particular day?
        - If irrigation is needed, how much water is likely to be requested?

        We estimate the first using logistic regression and the second using a random forest. Historical multiplicative forecast errors describe the uncertainty around the predicted positive volume. Together, these provide a conditional marginal distribution for each of the seven days.

        However, these distributions do not yet tell us which requests are likely to occur together. We consider two approaches to constructing the joint distribution:

        - **Hurdle (RF):** We use the ordering of requests within similar historical weeks to introduce temporal dependence. This assumes that the selected historical weeks provide a representative dependence structure for the coming week.
        - **Gaussian copula (RF):** We generate correlated normally distributed random variables and use their ranks to arrange the same daily requests into weekly scenarios. The correlation structure is estimated from the calibration data, accounting for the possibility of zero requests. We assume that the latent correlations depend only on the distance between forecast days and remain the same across different forecasting situations.

        The Gaussian copula does not assume that water requests themselves are normally distributed. The normal distribution is used only to describe how high and low percentiles of the individual distributions occur together.

        Both approaches use identical daily marginal distributions. They differ only in how these distributions are combined into a joint distribution. This allows us to investigate the importance of modelling statistical dependence separately from the accuracy of individual daily predictions.
    """)
    return


@app.cell(hide_code=True)
def _(
    Y_eval,
    calibration_amount,
    calibration_probability,
    calibration_requests,
    conditional_bank,
    hurdle_bank,
    joint_bank,
    normal_cdf,
    np,
    scenario_count,
    shuffled_bank,
):
    def calibrate_copula(observed, probability, amount):
        from scipy.integrate import fixed_quad
        from scipy.linalg import toeplitz
        from scipy.optimize import minimize_scalar
        from scipy.special import ndtr, ndtri, log_ndtr

        days = observed.shape[1]
        i, j = np.triu_indices(days, 1)
        lag = j - i
        threshold = ndtri(1 - probability)

        def scores(train):
            # Estimate each positive-volume CDF using the calibration summers.
            z = threshold.copy()
            for h in range(days):
                positive = observed[:, h] > 0
                ratio = observed[:, h] / amount[:, h]
                sample = np.sort(ratio[train & positive])
                sample /= sample.mean()
                x = ratio[positive]
                mid = (sample.searchsorted(x) + sample.searchsorted(x, "right")) / 2
                # Half a count at each endpoint keeps new extremes finite.
                u = (mid + 0.5) / (len(sample) + 1)
                z[positive, h] = ndtri(1 - probability[positive, h] * (1 - u))
            return z

        def objective(rows, z):
            x, y = z[rows][:, i], z[rows][:, j]
            a, b = observed[rows][:, i] == 0, observed[rows][:, j] == 0
            # Put the censored coordinate first for mixed pairs.
            x, y = np.where(b, y, x), np.where(b, x, y)
            groups = [(x[m], y[m], np.broadcast_to(lag, x.shape)[m])
                      for m in (a & b, a ^ b, ~(a | b))]
            def loss(r):
                # Two zeros: bivariate Gaussian CDF via Plackett's identity.
                # Deterministic quadrature keeps the optimizer's gradients stable.
                x, y, k = groups[0]
                angle = np.arcsin(r[k])
                def integrand(t):
                    s = np.sin(angle[:, None] * t)
                    return np.exp(-0.5 * (x[:, None]**2 +
                        (y[:, None] - s*x[:, None])**2 / (1 - s*s)))
                p = ndtr(x)*ndtr(y) + angle*fixed_quad(integrand, 0, 1, n=24)[0]/(2*np.pi)
                ll = np.log(np.maximum(p, 1e-300)).sum()
                # Mixed and positive pairs, dropping marginal terms common to both models.
                x, y, k = groups[1]
                rho = r[k]
                ll += log_ndtr((x - rho*y)/np.sqrt(1 - rho**2)).sum()
                x, y, k = groups[2]
                rho = r[k]
                ll -= 0.5 * (np.log1p(-rho**2) +
                    (rho**2*(x*x + y*y) - 2*rho*x*y)/(1 - rho**2)).sum()
                return -ll / (rows.sum() * len(i))
            return loss


        rows = np.ones(len(observed), dtype=bool)
        loss = objective(rows, scores(rows))
        lags = np.arange(days)
        result = minimize_scalar(lambda rho: loss(rho ** lags), bounds=(-.99, .99), method="bounded")
        if not result.success:
            raise RuntimeError(result.message)
        return toeplitz(result.x ** lags)

    copula_correlation = calibrate_copula(
        calibration_requests, calibration_probability, calibration_amount,
    )
    np.testing.assert_allclose(copula_correlation.diagonal(), 1)
    np.linalg.cholesky(copula_correlation)

    def gaussian_copula_paths(correlation, daily_paths, seed, *, match_margins=True):
        """Use matched ranks or sample the empirical hurdle margins directly."""
        rng = np.random.default_rng(seed)
        days = daily_paths.shape[1]
        z = rng.multivariate_normal(np.zeros(days), correlation, size=len(daily_paths),
                                    check_valid="raise")
        u = normal_cdf(z)
        if match_margins:
            indices = u.argsort(axis=0).argsort(axis=0)
        else:
            # Independent rows sampled from the copula and the empirical daily CDFs.
            indices = np.minimum((u * len(daily_paths)).astype(int), len(daily_paths)-1)
        return np.take_along_axis(np.sort(daily_paths, axis=0), indices, axis=0)

    copula_bank = np.stack([
        gaussian_copula_paths(copula_correlation, week, seed=9100+i)
        for i, week in enumerate(hurdle_bank)
    ])
    np.testing.assert_array_equal(np.sort(copula_bank, axis=1), np.sort(hurdle_bank, axis=1))
    scenario_bank = {"Shuffled": shuffled_bank, "Joint": joint_bank,
                     "Conditional": conditional_bank, "Hurdle": hurdle_bank,
                     "Gaussian copula": copula_bank}
    for _paths in scenario_bank.values():
        assert _paths.shape == (len(Y_eval), scenario_count, 7)
        assert np.isfinite(_paths).all() and (_paths >= 0).all()
    return (
        copula_bank,
        copula_correlation,
        gaussian_copula_paths,
        scenario_bank,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Inspect a forecast before making a decision

    Choose a week using its realized total. The selector changes which example we inspect. The forecasts were constructed using only the information available before each week. We use all 40 evaluation weeks to compare methods.
    """)
    return


@app.cell(hide_code=True)
def _(Y_eval, dates_eval, mo, np, pd):
    _totals = Y_eval.sum(axis=1)
    _levels = {"Low": .10, "Mid": .50, "High": .90}
    example_weeks = {}
    _rows = []
    for _label, _p in _levels.items():
        _target = np.quantile(_totals, _p)
        _gap = abs(_totals - _target)
        _ties = np.flatnonzero(np.isclose(_gap, _gap.min(), rtol=0, atol=1e-8))
        _i = int(_ties[0])
        example_weeks[_label] = _i
        _rows.append((_label, f"{_p:.0%}", _target, dates_eval[_i].date(), _totals[_i], len(_ties)))
    demand_level = mo.ui.radio(options=["Low", "Mid", "High"], value="Mid", inline=True, label="Weekly demand")
    mo.vstack([demand_level, mo.Html(pd.DataFrame(_rows, columns=["Example", "Percentile", "Target (m³)", "Start", "Realized (m³)", "Ties"]).round(1).to_html(index=False)),
        mo.md("We choose the closest observed total and take the earliest week in a tie. The middle example need not equal the median.")])
    return demand_level, example_weeks


@app.cell(hide_code=True, expand_output=True)
def _(
    X_eval,
    Y_eval,
    dates_eval,
    demand_level,
    example_weeks,
    hurdle_bank,
    hurdle_mean,
    irrigation_probability,
    mo,
    np,
    pd,
    positive_amount,
):
    dependence_example_index = example_weeks[demand_level.value]
    _i = dependence_example_index
    _x = X_eval.iloc[_i]
    _table = pd.DataFrame({
        "Day": np.arange(1,8),
        "Irrigation chance (%)": 100*irrigation_probability[_i],
        "RF mean if needed (m³)": positive_amount[_i],
        "Product (m³)": hurdle_mean[_i],
        "Scenario mean (m³)": hurdle_bank[_i].mean(axis=0),
        "Realized (m³)": Y_eval[_i],
    })
    mo.vstack([mo.md(f"""#### {demand_level.value} demand · Week starting {dates_eval[_i]:%d %B %Y}

    At booking time the soil held {_x.iloc[0]:.1f} mm. The previous seven days brought {_x.iloc[1]:.1f} mm of rain and mean crop water use over the last three days was {_x.iloc[2]:.1f} mm/day.

    These daily forecasts apply to both Hurdle (RF) and Gaussian copula (RF). Multiply the logistic regression probability by the RF mean volume to get the expected request. The last column was revealed only after booking."""),
        mo.Html(_table.round(1).to_html(index=False))])
    return (dependence_example_index,)


@app.function(hide_code=True)
def forecast_label(name):
    """Label forecasts and policy names without changing the model keys."""
    prefix, separator, method = name.rpartition(" / ")
    if method in {"Hurdle", "Gaussian copula"}:
        method += " (RF)"
    return prefix + separator + method


@app.cell(hide_code=True, expand_output=True)
def _(
    Y_eval,
    dates_eval,
    dependence_example_index,
    mo,
    np,
    plt,
    scenario_bank,
):
    method_colors = {"Shuffled":"#b45309", "Joint":"#2563eb", "Conditional":"#15803d", "Hurdle":"#7c3aed", "Gaussian copula":"#be185d"}
    _i = dependence_example_index
    _fig, _axs = plt.subplots(1, 5, figsize=(11, 4.5), sharey=True, layout="constrained")
    _max = max(Y_eval[_i].max(), *(bank[_i].max() for bank in scenario_bank.values()))
    for _ax, (_name, _bank) in zip(_axs, scenario_bank.items()):
        _paths = _bank[_i]
        _grid = np.vstack([Y_eval[_i], _paths.mean(axis=0), np.full(7,np.nan), _paths[:20]])
        _im = _ax.imshow(_grid, aspect="auto", interpolation="nearest", cmap="Blues", vmin=0, vmax=max(_max,1))
        _ax.set_title(forecast_label(_name), fontsize=10, color=method_colors[_name])
        _ax.set_xticks(range(7), range(1,8))
        _ax.tick_params(length=0, labelsize=9)
        _ax.spines[:].set_visible(False)
    _axs[0].set_yticks([0,1,3,7,12,17,22], ["Realized","Mean","Path 1","5","10","15","20"])
    _fig.colorbar(_im, ax=_axs, label="Daily request (m³)", shrink=.82)
    _fig.supxlabel("Forecast day", fontsize=10)
    mo.vstack([_fig, mo.md(f"**{dates_eval[_i]:%d %B %Y}** · Read across each row. Darker cells mean larger requests. The mean uses all {len(_paths)} paths. Below it are the first 20. Compare shuffled with joint, then hurdle with Gaussian copula. How can matching daily means hide different runs of high demand?")])
    return (method_colors,)


@app.cell(hide_code=True, expand_output=True)
def _(Y_eval, dependence_example_index, method_colors, mo, plt, scenario_bank):
    _fig, _ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    _i = dependence_example_index
    for _style, (_name, _bank) in zip(['-', '--', '-.', ':', (0,(5,2,1,2))], scenario_bank.items()):
        _totals = _bank[_i].sum(axis=1)
        _ax.scatter(0, (_totals == 0).mean(), s=25, color=method_colors[_name], zorder=4)
        _ax.ecdf(_totals, label=forecast_label(_name), color=method_colors[_name], lw=2, ls=_style)
    _ax.axvline(Y_eval[_i].sum(), color="#334155", ls="--", label="Realized total")
    _ax.set(xlabel="Weekly request (m³)", ylabel="Cumulative probability", ylim=(-.02,1.02))
    _fig.legend(loc="outside lower center", ncols=3, fontsize=8)
    mo.vstack([_fig, mo.md("Start at zero. The dot there is the probability of needing no irrigation all week. Now pick a larger volume. The height of each curve gives the fraction of weeks whose total request fits within that volume. The timing of requests still matters when the pond has limited space. Note that our model is not trained to forecast the weekly demand. It just tries to get the daily requests as close to the realized as possible.")])
    return


@app.cell(hide_code=True)
def _(
    dates_eval,
    dependence_example_index,
    method_colors,
    mo,
    np,
    plt,
    shuffled_bank,
):
    from scipy.optimize import minimize as _minimize
    from scipy.stats import truncnorm as _truncnorm

    _i = dependence_example_index
    _totals = shuffled_bank[_i].sum(axis=1)
    _p0 = (_totals == 0).mean()
    _positive = _totals[_totals > 0]

    # Fit in standardized units for numerical stability. The lower bound stays at zero.
    _unit = _positive.mean()
    _y = _positive / _unit
    def _distribution(params):
        loc, log_scale = params
        scale = np.exp(log_scale)
        return _truncnorm(-loc / scale, np.inf, loc=loc, scale=scale)

    _fit = _minimize(lambda p: -_distribution(p).logpdf(_y).mean(),
                     [1., np.log(_y.std())], method="Nelder-Mead")
    if not _fit.success:
        raise RuntimeError(_fit.message)
    _x = np.linspace(0, _totals.max()*1.04, 500)
    _cdf = _p0 + (1 - _p0) * _distribution(_fit.x).cdf(_x / _unit)
    np.testing.assert_allclose(_cdf[0], _p0)
    assert (np.diff(_cdf) >= 0).all() and _cdf[-1] <= 1

    _fig, _ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    _ax.ecdf(_totals, color=method_colors["Shuffled"], lw=2, label="Shuffled weeks")
    _ax.plot(np.r_[0, _x], np.r_[0, _cdf], "--", color="#174a86", lw=2,
             label="Normal fit for positive totals plus mass at zero")
    _ax.set(title=f"How close is the normal approximation? · {dates_eval[_i]:%d %B %Y}",
            xlabel="Weekly request (m³)", ylabel="Cumulative probability",
            ylim=(-.025, 1.035), xlim=(-.035*_x[-1], _x[-1]))
    _ax.spines[["right","top"]].set_visible(False)
    _ax.legend(loc="lower right", frameon=False, fontsize=9)
    mo.vstack([_fig, mo.md(f"""Shuffling breaks up runs of high and low requests, so the weekly total behaves like a sum of seven nearly independent daily amounts. The central limit theorem helps explain the roughly Gaussian shape, even though seven days remains quite far from the infinity, where the convergence happends and thus may be too few for a close fit in the tails, the approximation is already remarkably close. What a remarkable set of results the CLTs constitute!

    The jump at zero represents {_totals.size - _positive.size} of {len(_totals)} simulated weeks with no request. We fit a normal distribution truncated at zero to the positive totals and give it the remaining {1-_p0:.0%} of the probability.""")])
    return


@app.cell(hide_code=True, expand_output=True)
def _(mo):
    mo.md(r"""
    ### What do we learn from all 40 weeks?

    Check three aspects of each forecast.

    1. **Timing and volume.** How far is the scenario mean from the realized request? Calculate mean absolute error (MAE) for individual days and weekly totals.
    2. **Occurrence.** How often is a day free of irrigation? How often does a whole week pass without irrigation?
    3. **Uncertainty.** How often does the weekly total fall below, inside or above the interval from the 10th to the 90th percentile?

    A central 80% interval can contain more than 80% of the forecast probability. If the lower endpoint is zero, a nonnegative request can never fall below it. Compare the share of scenarios inside the interval with the share of realized weeks inside it. Narrower intervals are useful when they retain adequate coverage.
    """)
    return


@app.cell(hide_code=True)
def _(X_history, Y_eval, Y_history, mo, np, positive_amount):
    _history = Y_history[X_history.index.year <= 2013]
    _mean = np.array([day[day > 0].mean() for day in _history.T])
    _positive = Y_eval > 0
    volume_test_rmse = np.array([
        np.sqrt(np.mean((prediction - Y_eval)[_positive]**2))
        for prediction in (_mean, positive_amount)
    ])
    mo.md(f"""**How accurate were the positive-volume forecasts?** Across the {_positive.sum()} positive requests in 2019–2023, the historical mean had an RMSE of {volume_test_rmse[0]:.2f} m³/day and the selected RF had an RMSE of {volume_test_rmse[1]:.2f} m³/day. Each positive observation has equal weight.

    Both Hurdle (RF) and Gaussian copula (RF) use these volume forecasts. The following comparison also includes days with zero requests and the uncertainty in whether irrigation occurs.""")
    return


@app.cell(hide_code=True)
def _(Y_eval, mo, np, pd, scenario_bank):
    def forecast_report(bank, actual):
        total = bank.sum(axis=2)
        truth = actual.sum(axis=1)
        lo, hi = np.quantile(total, [.1, .9], axis=1, method="inverted_cdf")
        return {
            "Daily MAE (m³)": np.abs(bank.mean(axis=1)-actual).mean(),
            "Weekly MAE (m³)": np.abs(total.mean(axis=1)-truth).mean(),
            "Zero days (%)": 100*(bank==0).mean(),
            "Zero weeks (%)": 100*(total==0).mean(),
            "Width (m³)": (hi-lo).mean(),
            "Draws inside (%)": 100*((lo[:,None]<=total)&(total<=hi[:,None])).mean(),
            "Weeks inside (%)": 100*((lo<=truth)&(truth<=hi)).mean(),
            "Below (weeks)": int((truth<lo).sum()),
            "Above (weeks)": int((truth>hi).sum()),
        }
    forecast_diagnostics = pd.DataFrame({name:forecast_report(bank, Y_eval) for name,bank in scenario_bank.items()}).T
    np.testing.assert_allclose(forecast_diagnostics.iloc[0,:3],forecast_diagnostics.iloc[1,:3])
    mo.vstack([mo.md(f"**Observed frequencies.** {(Y_eval==0).mean():.1%} of days and {(Y_eval.sum(axis=1)==0).mean():.1%} of weeks required no irrigation."),
        mo.Html(forecast_diagnostics.iloc[:,:4].rename(index=forecast_label).round(2).to_html()),
        mo.md("**Weekly prediction intervals.** Width is averaged across weeks. Below and above count realized totals outside the endpoints."),
        mo.Html(forecast_diagnostics.iloc[:,4:].rename(index=forecast_label).round(2).to_html())])
    return (forecast_diagnostics,)


@app.cell(hide_code=True, expand_output=True)
def _(Y_eval, dates_eval, method_colors, mo, np, plt, scenario_bank):
    _fig, _axs = plt.subplots(5, 1, figsize=(10, 5.9), sharex=True, sharey=True, layout="constrained")
    _x = np.arange(len(Y_eval))
    _truth = Y_eval.sum(axis=1)
    _starts = np.flatnonzero(np.r_[True, np.diff(dates_eval.year) != 0])
    for _ax, (_name, _bank) in zip(_axs, scenario_bank.items()):
        _lo, _hi = np.quantile(_bank.sum(axis=2), [.1, .9], axis=1, method="inverted_cdf")
        _inside = (_lo <= _truth) & (_truth <= _hi)
        for _start in _starts[1:]:
            _ax.axvline(_start-.5, color="#cbd5e1", lw=.9)
        _ax.vlines(_x, _lo, _hi, color=method_colors[_name], lw=2, alpha=.72)
        _ax.scatter(_x[_inside], _truth[_inside], color="#172335", s=10, zorder=3)
        _ax.scatter(_x[~_inside], _truth[~_inside], color="#991b1b", marker="x", s=22, zorder=3)
        _ax.set_ylabel(f"{forecast_label(_name)}\n{_inside.sum()}/{len(_x)} inside", rotation=0,
                       ha="right", va="center", labelpad=10, fontsize=9)
        _ax.spines[["top","right"]].set_visible(False)
        _ax.set_yticks([0, 1500])
        _ax.tick_params(length=0, labelsize=8, pad=4)
    _axs[0].set_title("Which weekly totals fell outside the 10th–90th percentile range?", fontsize=11)
    _axs[-1].set_xticks(_starts+3.5, dates_eval.year[_starts])
    _axs[-1].set_xlim(-.5,len(_x)-.5)
    mo.vstack([_fig, mo.md("Each column follows one week across all forecasts. Vertical bars show the 10th–90th percentile interval in m³. A dot marks a realized total inside the range and a cross marks a miss. Compare the number of misses and the lengths of the bars.")])
    return


@app.cell(hide_code=True)
def _(Y_eval, forecast_diagnostics, mo, np):
    _daily = forecast_diagnostics["Daily MAE (m³)"]
    _weekly = forecast_diagnostics["Weekly MAE (m³)"]
    def lowest_methods(values):
        return " and ".join(forecast_label(name) for name in values.index[np.isclose(values,values.min())])
    _zero = forecast_diagnostics["Zero weeks (%)"]
    _p = (Y_eval == 0).mean()

    mo.md(rf"""
    For Shuffled, {_zero['Shuffled']:.2f}% of the simulated weeks needed no water.
    Note that this is approximately equal to the expected share of weeks with no
    water requests under the i.i.d. assumption,
    $({100*_p:.2f}\%)^7 \approx {100*_p**7:.2f}\%$.
    For Joint, the figure was {_zero['Joint']:.2f}%.
    Both used exactly the same daily requests.
    The observed frequency was {(Y_eval.sum(axis=1)==0).mean():.1%}.

    The chance of a week without irrigation was {_zero['Hurdle']:.2f}% for Hurdle (RF) and {_zero['Gaussian copula']:.2f}% for Gaussian copula (RF). Compare their interval widths and coverage above.

    The smallest daily MAE was {_daily.min():.1f} m³ ({lowest_methods(_daily)}). For weekly totals it was {_weekly.min():.1f} m³ ({lowest_methods(_weekly)}).

    Shuffling cannot change the daily means or their sum. It can change the chance of using up the entire pond. Keep your preferred forecast in mind as we compare booking costs.""")
    return


@app.cell(hide_code=True, expand_output=True)
def _(
    Y_eval,
    copula_bank,
    copula_correlation,
    dates_eval,
    gaussian_copula_paths,
    hurdle_bank,
    mo,
    np,
    pd,
):
    def _weekly_scores(bank, actual):
        from scipy.spatial.distance import pdist
        i, j = np.triu_indices(actual.shape[1], 1)
        def gaps(x):
            return np.sqrt(np.abs(x[..., i] - x[..., j]))
        variogram = ((gaps(bank).mean(axis=1) - gaps(actual))**2).mean(axis=1)

        # Score the empirical distributions, including self-pairs in the denominator.
        def energy(paths, truth):
            distance = np.linalg.norm(paths - truth[:, None, :], axis=2)
            spread = np.array([pdist(week).sum() for week in paths]) / paths.shape[1]**2
            return distance.mean(axis=1) - spread

        total = bank.sum(axis=2, keepdims=True)
        observed = actual.sum(axis=1, keepdims=True)
        brier = ((total[:, :, 0] == 0).mean(axis=1) - (observed[:, 0] == 0))**2
        return np.column_stack([variogram, energy(bank, actual), energy(total, observed), brier])

    _h = _weekly_scores(hurdle_bank, Y_eval)
    _g = _weekly_scores(copula_bank, Y_eval)
    _delta = _g - _h
    _summers = pd.DataFrame(_delta).groupby(dates_eval.year).mean().to_numpy()
    # Enumerate all ordered bootstrap samples of the five summers.
    from itertools import product as _product
    _n = len(_summers)
    _indices = np.array(list(_product(range(_n), repeat=_n)))
    _lo, _hi = np.quantile(_summers[_indices].mean(axis=1), [.025, .975], axis=0)

    # Vary only the simulated copula ranks, holding the daily samples fixed.
    _wins = np.zeros(4, dtype=int)
    for _run in range(50):
        _bank = np.stack([
            gaussian_copula_paths(copula_correlation, week, seed=12000 + 100*_run + i)
            for i, week in enumerate(hurdle_bank)
        ])
        _wins += (_weekly_scores(_bank, Y_eval) - _h).mean(axis=0) < 0

    _rows = []
    for _k, _label in enumerate(["Variogram · day pairs", "Energy · seven-day path",
                                 "CRPS · weekly total", "Brier · zero week"]):
        _p = 5 if _k == 3 else 2
        _rows.append([_label, f"{_h[:, _k].mean():.{_p}f}", f"{_g[:, _k].mean():.{_p}f}",
                      f"{_delta[:, _k].mean():+.{_p}f}", f"[{_lo[_k]:+.{_p}f}, {_hi[_k]:+.{_p}f}]"])
    _table = pd.DataFrame(_rows, columns=["Score", "Hurdle", "Copula", "Difference", "95% interval"])

    copula_score_wins = _wins.copy()

    mo.vstack([
        mo.md("""
    ### Which model pairs the days better?

    Hurdle (RF) and Gaussian copula (RF) give identical daily forecasts.
    We can distinguish them by scoring the same 40 unseen weeks as seven-day
    paths, weekly totals and weeks without irrigation. Lower scores are better.
    Compare within each row. A negative difference favours the copula
    (copula minus Hurdle).
    """),
        mo.Html(_table.to_html(index=False)),
        mo.md(rf"""
    A small advantage for the copula, with no clear winner. The copula has a
    lower variogram score in {(_summers[:, 0] < 0).sum()} of five summers,
    but all four intervals include zero. With only five summers, the intervals
    give a rough indication of uncertainty.

    Why can Hurdle come closer to the observed frequency of zero weeks yet
    score slightly worse on Brier? A forecast of 25% every week could match
    the overall frequency exactly while telling us nothing about *which*
    weeks will need no irrigation. Brier scores each week separately.
    Here even that ranking is fragile. When we redraw only the copula ranks,
    the copula wins on Brier in {_wins[3]} of 50 runs, compared with
    {_wins[0]} wins on the variogram score.
    """),
    ])
    return (copula_score_wins,)


@app.cell(hide_code=True)
def _(copula_score_wins, mo, scenario_count):
    mo.md(rf"""
    ???- info "How the scores and intervals work"

        **Variogram.** Following Scheuerer and Hamill (2015), for each of the 21 day pairs, compare the observed $\sqrt{{|y_i-y_j|}}$ with its scenario average. Average the squared errors across pairs. This measures how well the forecast captures differences between days.

        Gneiting and Raftery (2007) describe the energy score, CRPS and Brier score used below.

        **Energy and CRPS.** Take the average distance from a scenario to the observation and subtract half the average distance between two independent draws from the scenario bank. Energy uses Euclidean distance between seven-day paths. The continuous ranked probability score (CRPS) uses absolute distance between weekly totals.

        **Brier.** Square the difference between the fraction of scenarios with no request and the observed indicator (one for a zero week, zero otherwise).

        **Uncertainty.** For the paired differences, resample five whole summers with replacement, keeping the eight weeks of each summer together. The interval spans the 2.5th to 97.5th percentiles over all 3,125 ordered samples. This holds the fitted forecasts fixed. The separate simulation check holds Hurdle fixed and redraws {scenario_count} copula paths per week. The copula wins on energy in {copula_score_wins[1]} runs and on CRPS in {copula_score_wins[2]}.
    """)
    return


@app.cell(hide_code=True)
def _(farm, mo, scenario_count):
    mo.md(f"""
    ???- question "What has changed? ☠️☠️"
        Explain why the shuffled and joint sets of scenarios have identical daily MAEs and prediction intervals, but may have different coverage and interval width for the sum of daily requests. Can you explain which distribution might be more relevant for choosing a water reservation schedule?

    ## From predictions to replenishment decisions

    Every optimized schedule chooses both booking days and volumes. Each policy pays €{farm["setup_cost"]:g} per booked day, €{farm["unit_cost"]:.2f} per reserved m³ and €{farm["shortage_cost"]:.2f} per unserved m³.

    | Experiment | Forecast input | Opening stock |
    |---|---|---|
    | Worked week and VSS | {scenario_count} draws | {farm["initial"]:g} m³ |
    | Policy backtests | {scenario_count} draws per week | Carried forward |
    | Equipment study | {scenario_count} draws per week | Carried forward |

    We use {scenario_count} equally weighted paths per forecast to keep the worked problems small. A path represents {100/scenario_count:g}% of the forecast. Small differences in costs can be sensitive to which paths we sampled.

    **Draws and distinct paths.** Historical sampling with replacement can select the same week repeatedly. Each stochastic MILP uses all {scenario_count} draws. If a seven-day path occurs five times, the solver can represent it once with weight 5/{scenario_count}. Both its expected cost and its contribution to the CVaR excess term receive that weight. A path with five occurrences still counts five times when we evaluate the schedule.

    The mean-demand benchmark replaces the draws by one average trajectory. The uniform rule needs no forecast. Start with one week and compare the expected-cost and mean–CVaR schedules. Which days would you book under each objective?
    """)
    return


@app.cell(hide_code=True)
def _(
    comparison_alpha,
    example_weeks,
    farm,
    lru_cache,
    scenario_bank,
    solve_water,
):
    example_banks = {i: {name: bank[i] for name, bank in scenario_bank.items()}
                     for i in example_weeks.values()}
    for _banks in example_banks.values():
        _banks["mean"] = _banks["Joint"].mean(axis=0, keepdims=True)

    @lru_cache(maxsize=240)
    def _solve_example(i, method, alpha, weight):
        return solve_water(example_banks[i][method], farm, alpha, weight)

    def example_solution(i, method, alpha=comparison_alpha, weight=0.):
        return _solve_example(i, method, alpha if weight else comparison_alpha, weight)

    return example_banks, example_solution


@app.cell(hide_code=True)
def _(
    comparison_alpha,
    dependence_example_index,
    example_banks,
    example_solution,
    farm,
    mo,
    scenario_bank,
):
    demo_joint = example_banks[dependence_example_index]["Joint"]

    def demo_solution(method, alpha=comparison_alpha, weight=0.):
        return example_solution(dependence_example_index, method, alpha, weight)

    expected_schedules = {name: demo_solution(name) for name in scenario_bank}
    mo.md(f"""### Booking the pump for one week

    First use Gaussian copula (RF) to see how risk preferences change bookings. Then compare all five forecasts. We use the same {len(demo_joint)} paths for each method at every slider setting. All schedules start with {farm['initial']:g} m³ and pay €{farm['setup_cost']:g} per booking.""")
    return demo_joint, demo_solution, expected_schedules


@app.cell(hide_code=True)
def _(mo):
    # Literal defaults let marimo-book keep the sliders aligned with the initial schedule.
    risk_alpha=mo.ui.slider(.5,.95,step=.15,value=0.8,show_value=True,label="CVaR level (α)")
    risk_lambda=mo.ui.slider(0,1,step=0.25,value=0.5,show_value=True,label="Risk weight (λ)")
    mo.hstack([risk_alpha,risk_lambda])
    return risk_alpha, risk_lambda


@app.cell(hide_code=True)
def _(comparison_alpha, comparison_lambda, mo, risk_alpha, scenario_count):
    mo.md(rf"""
    At α = {risk_alpha.value:.0%}, the upper tail contains the equivalent of {(1-risk_alpha.value)*scenario_count:g} out of {scenario_count} draws. At λ = 0 the two policies coincide. The backtests below keep α = {comparison_alpha:.0%} and λ = {comparison_lambda:g} for risk-sensitive policies.
    """)
    return


@app.cell(hide_code=True)
def _(dates_eval, demand_level, dependence_example_index, farm, mo):
    mo.md(f"""
    **{demand_level.value} demand · {dates_eval[dependence_example_index]:%d %B %Y}.** Use the Weekly demand selector above the forecast examples to switch weeks. Each example starts with {farm['initial']:g} m³, even if a rolling policy would enter that week with a different stock.
    """)
    return


@app.cell(hide_code=True)
def _(demand_level):
    demand_level
    return


@app.cell(hide_code=True)
def _(
    Y_eval,
    demo_solution,
    dependence_example_index,
    empirical_risk,
    evaluate_schedule,
    example_banks,
    farm,
    mo,
    pd,
    risk_alpha,
    risk_lambda,
):
    _i = dependence_example_index
    _sc = example_banks[_i]["Gaussian copula"]
    demo_results = {
        "Expected cost": demo_solution("Gaussian copula"),
        "Mean–CVaR": demo_solution("Gaussian copula", risk_alpha.value, risk_lambda.value),
    }
    _rows=[]
    for _name,_r in demo_results.items():
        _pred=evaluate_schedule(_r["q"],_sc,farm,bookings=_r["z"])
        _real=evaluate_schedule(_r["q"],Y_eval[_i],farm,bookings=_r["z"])
        _rows.append((_name,_r["q"].sum(),_pred["booked_days"],_pred["loss"].mean(),empirical_risk(_pred["loss"],risk_alpha.value)[1],_real["loss"][0],_real["shortage"].sum()))
    mo.Html(pd.DataFrame(_rows,columns=["Schedule","Reserved m³","Booking days","Predicted mean cost EUR","Predicted CVaR EUR","Realized cost EUR","Unserved m³"]).round(1).to_html(index=False))
    return (demo_results,)


@app.cell(hide_code=True, expand_output=True)
def _(
    Y_eval,
    dates_eval,
    demand_level,
    demo_results,
    dependence_example_index,
    evaluate_schedule,
    farm,
    mo,
    np,
    pd,
    plt,
    weather,
):
    _i=dependence_example_index; _days=np.arange(1,8)
    _fig,_axs=plt.subplots(3,1,figsize=(9,6.6),sharex=True,layout="constrained")
    _axs[0].plot(_days,Y_eval[_i],"o--",color="#334155",label="Realized request", zorder=3)
    for _j,(_name,_r) in enumerate(demo_results.items()):
        _color=["#2563eb","#d97706"][_j]
        _sim=evaluate_schedule(_r["q"],Y_eval[_i],farm,bookings=_r["z"])
        _booking_days = _days + (_j - .5) * .32
        _bars = _axs[0].bar(_booking_days, _r["q"], width=.32, label=_name, color=_color, alpha=.8)
        _axs[1].step(np.arange(0,8),_sim["stock"][0],where="post",color=_color,ls=["-","--"][_j],marker=["o","s"][_j],ms=4,lw=2)
        _short=np.flatnonzero(_sim["shortage"][0]>1e-6)
        _axs[1].scatter(_short+1,_sim["stock"][0,_short+1],marker="x",color=_color,s=40)
    _axs[0].set(ylabel="Volume (m³)",title="How do bookings change the water left in the pond?")
    _axs[1].axhline(farm["capacity"],color="#64748b",ls=":",label="Pond capacity")
    _axs[1].set(ylabel="End-of-day inventory (m³)",xticks=np.arange(8),ylim=(0,farm["capacity"]*1.05))
    _week = weather.loc[pd.date_range(dates_eval[_i], periods=7)]
    _axs[2].bar(_days, _week["precipitation_sum"], width=.62, color="#60a5fa", label="Precipitation")
    _axs[2].plot(_days, _week["crop_et"], "o-", color="#b45309", label="Crop evapotranspiration")
    _axs[2].set(ylabel="Depth (mm/day)", xlabel="Day (0 = initial)", ylim=(0, None))
    _fig.legend(loc="outside lower center", ncols=3, fontsize=9)
    _axs[2].margins(y=.3)
    mo.vstack([_fig,mo.md(f"**{demand_level.value} demand** · Opening stock {farm['initial']:g} m³ · {Y_eval[_i].sum():,.1f} m³ · Week starting {dates_eval[_i]:%Y-%m-%d}. Bars show reserved volume (m³). The dark line shows requests. Pond levels start at day 0 and update after each day. Crosses mark days with an unserved request.")])
    return


@app.cell(hide_code=True, expand_output=True)
def _(
    Y_eval,
    dates_eval,
    demand_level,
    dependence_example_index,
    example_banks,
    mo,
    np,
    plt,
):
    _i = dependence_example_index
    _paths = example_banks[_i]["Gaussian copula"]
    _actual = Y_eval[_i]
    _days = np.arange(1, 8)
    _zero = (_paths == 0).mean(axis=0)
    _bin = 40
    _edges = np.arange(0, max(680, _paths.max(), _actual.max()) + _bin, _bin)
    _grid = np.linspace(0, _edges[-1], 300)
    _hist = np.array([np.histogram(_v[_v > 0], _edges)[0] for _v in _paths.T]) / len(_paths)
    np.testing.assert_allclose(_zero + _hist.sum(axis=1), 1)
    _width = .64 / max(.05, _hist.max())
    _fig, (_ax, _risk) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
        gridspec_kw=dict(height_ratios=[5, 1], hspace=.12))
    _fig.subplots_adjust(left=.09, right=.98, bottom=.10, top=.83)
    _fig.suptitle(f"Daily irrigation requests · {demand_level.value} demand · Week of {dates_eval[_i]:%d %b %Y}", fontsize=14)
    _curve_label = "KDE"
    for _d, _values, _bars in zip(_days, _paths.T, _hist):
        _pos = _values[_values > 0]
        _ax.barh(_edges[:-1], _width * _bars, left=_d, height=_bin, align="edge",
                 color="#a6d5f3", edgecolor="white", lw=.65, label="Positive requests" if _d == 1 else None)
        if len(_pos) >= 5:
            # Reflect positive kernels at zero. Keep the atom out of the density.
            _bw = max(20., _pos.std() * len(_pos)**(-.2))
            _u = (_grid[:, None] - np.r_[_pos, -_pos]) / _bw
            _density = np.exp(-.5 * _u**2).sum(axis=1) / (len(_paths) * _bw * np.sqrt(2*np.pi))
            _density[_density < .03 * _density.max()] = np.nan
            _ax.plot(_d + _width * _bin * _density, _grid, color="#1875aa", lw=1.7, label=_curve_label)
            _curve_label = None
    _ax.plot(_days, _paths.mean(axis=0), "o-", color="#bf480b", lw=2.4, ms=7, mec="white", label="Mean incl. zeros")
    _positive_mean = np.array([_v[_v > 0].mean() if np.any(_v > 0) else np.nan for _v in _paths.T])
    _ax.plot(_days, _positive_mean, "^-", color="#802788", lw=2, ms=8, mec="white", label="Mean if positive")
    _ax.plot(_days, _actual, "D--", color="#25374d", lw=1.6, ms=5, label="Realized request")
    _ax.set(xlim=(.72,7.8), ylim=(-40,_edges[-1]), ylabel="Daily request (m³)")
    _ax.grid(axis="y", alpha=.22)
    _ax.set_axisbelow(True)
    _risk.bar(_days, np.ones(7), width=.65, color="#eaf1f3")
    _risk.bar(_days, _zero, width=.65, color="#14756a")
    for _d, _p in zip(_days, _zero):
        _risk.text(_d, 1.12, f"{_p:.0%}", ha="center", color="#115e59", weight="bold", fontsize=10)
    _risk.set(ylim=(0,1.6), yticks=[], ylabel="No request", xticks=_days, xticklabels=[f"Day {_d}" for _d in _days])
    for _panel in (_ax,_risk):
        _panel.spines[:].set_visible(False)
        _panel.tick_params(length=0, pad=6)
    _fig.legend(loc="upper center", bbox_to_anchor=(.52,.93), ncols=5, columnspacing=1.2, frameon=False, fontsize=9)
    mo.vstack([_fig, mo.md(f"""
    Read each day from the bottom up. The green bar gives the probability of no request. Above it, wider blue bars indicate more of the {len(_paths)} Gaussian copula (RF) scenarios in that 40 m³ range. The blue kernel density estimate (KDE) smooths only positive requests and is omitted when fewer than five are available.

    The orange circles show the daily mean including zeros. The purple triangles show the mean when irrigation is needed, using only positive requests. A missing triangle means all scenarios predict zero. The dashed line shows the requests observed after booking. The daily distributions show how uncertainty changes over the week. They do not show which requests occur together in the same scenario.

    Note that we are not making the irrigation decision on the mean request, but we take into account the asymmetric costs between missing and delivering the request as well as the fixed cost.
    """)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Does the forecast change the schedule?

    To compare decisions we need a common test. Suppose we optimize one schedule for shuffled days and another for joint weeks. If we evaluate each schedule only on the scenarios that produced it, the difference can reflect both the schedules and the assumed uncertainty.

    Instead, evaluate every schedule on the same joint historical weeks. For a schedule $x$ and reference distribution $\widehat{\mathbb P}_J$, report

    \[
    J_\lambda(x;\widehat{\mathbb P}_J)
    =(1-\lambda)\mathbb E_{\widehat{\mathbb P}_J}[L(x,Y)]
    +\lambda\operatorname{CVaR}_{\alpha,\widehat{\mathbb P}_J}(L(x,Y)).
    \]

    This tests the cost of departing from the joint forecast if that forecast were correct. We also evaluate each schedule against the request that actually occurred in the simulation. The 40-week backtest below puts all five methods on equal footing.

    Shuffled versus joint and hurdle (RF) versus Gaussian copula (RF) each change only the pairing of days. Conditioning and the hurdle model can also change the daily distributions. Several schedules may tie for the best objective. Compare their costs as well as their booking days.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- question "Comparing decisions under different predictive distributions ☠️"
        Let $\widehat{\mathbb P}_J$ and $\widehat{\mathbb P}_S$ denote the predictive distributions constructed using the joint and shuffled scenarios, respectively. Let $J(x;\mathbb P)$ denote the mean–CVaR objective evaluated under distribution $\mathbb P$.

        The corresponding optimal replenishment schedules are denoted by $x_J^*$ and $x_S^*$.

        1. Explain why the following inequality must hold:

            \[
            J(x_J^*;\widehat{\mathbb P}_J)
            \leq
            J(x_S^*;\widehat{\mathbb P}_J).
            \]

        2. Does this inequality imply that the schedule obtained using the joint scenarios will also perform better under the true distribution of water requirements? Justify your answer.
        3. How could we empirically investigate whether accounting for temporal dependence leads to better decisions in practice?
    """)
    return


@app.cell(hide_code=True, expand_output=True)
def _(
    Y_eval,
    demo_joint,
    demo_solution,
    dependence_example_index,
    empirical_risk,
    evaluate_schedule,
    expected_schedules,
    farm,
    method_colors,
    mo,
    np,
    pd,
    plt,
    risk_alpha,
    risk_lambda,
    scenario_bank,
):
    _i = dependence_example_index
    _alpha, _lam = risk_alpha.value, risk_lambda.value
    _fig, _axs = plt.subplots(1,2,figsize=(10,3.8),sharey=True,layout="constrained")
    _rows = []
    for _ax, _objective, _weight in zip(_axs, ["Expected cost", "Mean–CVaR"], [0.,_lam]):
        _scores = {}
        for _j, _name in enumerate(scenario_bank):
            _sol = expected_schedules[_name] if not _weight else demo_solution(_name,_alpha,_weight)
            _q = _sol["q"]
            _ax.bar(np.arange(1,8)+(_j-2)*.17, _q, width=.17, color=method_colors[_name], label=forecast_label(_name))
            _loss = evaluate_schedule(_q,demo_joint,farm,bookings=_sol["z"])["loss"]
            _actual = evaluate_schedule(_q,Y_eval[_i],farm,bookings=_sol["z"])
            _cv = empirical_risk(_loss,_alpha)[1]
            _scores[_name] = (1-_weight)*_loss.mean()+_weight*_cv
            _rows.append((_objective,forecast_label(_name),_q.sum(),_actual["booked_days"],_loss.mean(),_cv,
                          _scores[_name],_actual["loss"][0],_actual["shortage"].sum()))
        assert _scores["Joint"] <= min(_scores.values()) + 1e-4
        _ax.set(title=_objective, xlabel="Day", ylabel="Reserved volume (m³)", xticks=range(1,8))
    _handles, _labels = _axs[0].get_legend_handles_labels()
    _fig.legend(_handles, _labels, loc="outside lower center", ncols=len(_labels), fontsize=9)
    _table = pd.DataFrame(_rows, columns=["Objective","Forecast","Reserved (m³)","Days","Joint mean (€)",
        "Joint CVaR (€)","Joint objective (€)","Realized (€)","Shortage (m³)"])
    mo.vstack([_fig,mo.Html(_table.round(2).to_html(index=False))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We use Joint as a common historical benchmark here and in the VSS calculation below. For the first five rows the joint objective is the mean cost. For the last five it combines mean cost and CVaR using the selected risk weight. At zero weight both sets coincide. The realized columns use the same single week for all ten schedules.

    ???- question "Choosing a schedule ☠️☠️"
        Which schedule saved the most money in the selected week? Switch to another demand level. Would you be willing to choose a forecasting method using only these examples?
    """)
    return


@app.cell(hide_code=True)
def _(demo_joint, demo_solution, evaluate_schedule, farm, mo):
    _joint = demo_joint
    _ev = demo_solution("mean")
    _eev = evaluate_schedule(_ev["q"], _joint, farm, bookings=_ev["z"])["loss"].mean()
    _rp = demo_solution("Joint")["objective"]
    assert _eev >= _rp - 1e-5
    mo.md(rf"""
    ### Estimated value of the stochastic solution for the worked week

    | Quantity | Expected cost (€) |
    |---|---:|
    | Mean-demand schedule evaluated on joint scenarios (EEV) | {_eev:.2f} |
    | Optimal stochastic expected cost (RP) | {_rp:.2f} |
    | Estimated value of the stochastic solution (VSS) | {_eev - _rp:.2f} |

    $\mathrm{{VSS}}=\mathrm{{EEV}}-\mathrm{{RP}}$ measures the benefit of accounting for uncertainty when both schedules are evaluated under the same predictive distribution. Here we optimize and evaluate on one finite sample of joint historical weeks. The VSS can change with the sample. To check for an advantage from optimizing on those very draws, evaluate both fixed decisions on a fresh sample. The true VSS depends on the unknown distribution, and the difference in realized costs in a held-out week can have either sign.
    """)
    return


@app.cell(hide_code=True)
def _(comparison_alpha, comparison_lambda, farm, mo):
    mo.md(f"""
    ### From one week to a rolling-horizon backtest

    A forecast supplies possible requests. A decision criterion says how to weigh their costs. A policy tells the farmer what to book given the available information and current pond stock. A schedule is the resulting set of bookings for one week.

    1. Start each summer with {farm["initial"]:g} m³. Reset after a gap in observations.
    2. Before each week, each optimized policy uses its own pond stock and the new forecast to decide which days to book and how much to reserve. All decisions for the coming seven days are fixed at once. The risk-sensitive MILPs use α = {comparison_alpha:g} and λ = {comparison_lambda:g}, independently of the sliders.
    3. Operate the pond against realized requests, charge €{farm["setup_cost"]:g} per booked day plus volume and shortage costs, and carry the closing stock forward.

    The forecast horizon is seven days. Water left at the end of day seven has no reward in that week's objective, yet it can reduce next week's purchases. The soil balance still describes a reference irrigation policy. Unserved requests incur penalties and do not change the future request series.

    #### Out-of-sample comparison

    - Uniform reserves the weekly limit equally over seven days and pays seven fees.
    - Mean forecast optimizes for the seven daily means of the joint sample. Shuffling gives exactly the same means.
    - For each of shuffled, joint, conditional, hurdle (RF) and Gaussian copula (RF), optimize expected cost and then mean–CVaR.

    Each policy faces the same realized requests. The starting inventory may differ between policies after the first week because each carries forward its own stock. The examples selected earlier have no special weight in this comparison.
    """)
    return


@app.cell(hide_code=True)
def _(
    NamedTemporaryFile,
    Parallel,
    Path,
    Y_eval,
    ast,
    build_water_model,
    comparison_alpha,
    comparison_lambda,
    cpu_count,
    dates_eval,
    delayed,
    empirical_risk,
    evaluate_schedule,
    farm,
    inspect,
    joint_bank,
    json,
    np,
    operate,
    optimize_water_schedule,
    parallel_config,
    pd,
    scenario_bank,
    sha256,
    solve_water,
    textwrap,
):
    def _run_season(name, indices, bank, weight, params, actual, dates, alpha):
        """Solve weeks in order. Only realized closing stock carries forward."""
        rows = []
        stock = params["initial"]
        for i in indices:
            p = dict(params, initial=stock)
            if bank is None:
                q = np.full(7, min(p["daily_max"], p["weekly_max"]/7))
                z = (q > 0).astype(int)
            else:
                solution = solve_water(bank[i], p, alpha, weight)
                q, z = solution["q"], solution["z"]
            result = evaluate_schedule(q, actual[i], p, bookings=z)
            closing = float(np.clip(result["stock"][0,-1], 0, p["capacity"]))
            rows.append(dict(date=dates[i], strategy=name, start_stock=stock, end_stock=closing,
                             booked_days=int(z.sum()), reserved=float(q.sum()),
                             shortage=float(result["shortage"].sum()), cost=float(result["loss"][0])))
            stock = closing
        return rows

    # Cache complete, independent season paths. Never mix starting stocks across policies.

    def _model_signature(*functions):
        # Include helper definitions reached through module globals or cell closures.
        sources = {}
        todo = list(functions)
        while todo:
            fn = todo.pop()
            if fn.__name__ in sources:
                continue
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
            sources[tree.body[0].name] = ast.dump(tree)
            deps = inspect.getclosurevars(fn)
            for obj in [*deps.globals.values(), *deps.nonlocals.values()]:
                if inspect.isfunction(obj) and obj.__name__ in {
                    "solve_water", "build_water_model", "optimize_water_schedule",
                    "evaluate_schedule", "operate", "empirical_risk"
                }:
                    todo.append(obj)
        return sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()

    _signature = _model_signature(_run_season, solve_water, evaluate_schedule, empirical_risk, build_water_model, optimize_water_schedule, operate)
    _folder = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    _cache_path = _folder / "tyrnava_milp_seasons.json"
    _columns = ["start_stock", "end_stock", "booked_days", "reserved", "shortage", "cost"]

    def _season_key(bank, weight, params, ids):
        payload = [_signature, params, weight, comparison_alpha if weight else None,
                   dates_eval[ids].strftime("%Y-%m-%d").tolist(), bank is None]
        digest = sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode())
        for block in ([Y_eval[ids]] if bank is None else [Y_eval[ids], bank[ids]]):
            digest.update(str(block.shape).encode())
            digest.update(np.asarray(block, dtype="<f8").tobytes())
        return digest.hexdigest()

    def _read_cache():
        try:
            data = json.loads(_cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_cache(updates):
        if not updates:
            return
        try:
            merged = {**_read_cache(), **updates}
            with NamedTemporaryFile("w", dir=_folder, encoding="utf-8", delete=False) as tmp:
                json.dump(merged, tmp, allow_nan=False, separators=(",", ":"))
            Path(tmp.name).replace(_cache_path)
        except OSError:
            pass  # Results still work in read-only environments.

    def _pack(key, values):
        return [sha256((key + json.dumps(values, allow_nan=False)).encode()).hexdigest(), values]

    def roll_policies(specs):
        breaks = np.flatnonzero(np.diff(dates_eval.values) != np.timedelta64(7, "D")) + 1
        spells = np.split(np.arange(len(dates_eval)), breaks)
        cache = _read_cache()
        tasks, missing = [], {}
        for name, (bank, weight, params) in specs.items():
            for ids in spells:
                key = _season_key(bank, weight, params, ids)
                tasks.append((name, ids, key))
                entry = cache.get(key)
                if not (isinstance(entry, list) and len(entry) == 2 and entry == _pack(key, entry[1])):
                    missing[key] = (name, ids, bank, weight, params)

        if missing:
            with parallel_config(backend="loky", n_jobs=min(6, cpu_count(), len(missing)), inner_max_num_threads=1):
                blocks = Parallel(return_as="generator_unordered", batch_size=1)(
                    delayed(_run_season)(*args, Y_eval, dates_eval, comparison_alpha)
                    for args in missing.values()
                )
                # Checkpoint each finished season so an interrupted sweep can resume.
                lookup = {(name, dates_eval[ids[0]]): k for k, (name, ids, *_) in missing.items()}
                for block in blocks:
                    key = lookup[block[0]["strategy"], block[0]["date"]]
                    cache[key] = _pack(key, [[row[col] for col in _columns] for row in block])
                    _save_cache({key: cache[key]})

        records = []
        for name, ids, key in tasks:
            for i, values in zip(ids, cache[key][1], strict=True):
                records.append(dict(date=dates_eval[i], strategy=name, **dict(zip(_columns, values, strict=True))))
        frame = pd.DataFrame(records)
        for name, group in frame.groupby("strategy", sort=False):
            params = specs[name][2]
            np.testing.assert_array_equal(group.date.values, dates_eval.values)
            previous = group.end_stock.shift().where(group.date.diff() == pd.Timedelta(days=7), params["initial"])
            np.testing.assert_allclose(group.start_stock, previous)
            np.testing.assert_allclose(group.cost, params["unit_cost"]*group.reserved
                + params["setup_cost"]*group.booked_days + params["shortage_cost"]*group.shortage)
        frame.attrs["cached_seasons"] = len(tasks) - len(missing)
        frame.attrs["total_seasons"] = len(tasks)
        return frame

    backtest = roll_policies({
        "Uniform": (None, 0., farm),
        "Mean forecast": (joint_bank.mean(axis=1, keepdims=True), 0., farm),
        **{f"{objective} / {name}": (bank, weight, farm)
           for objective, weight in [("Expected", 0.), ("Mean–CVaR", comparison_lambda)]
           for name, bank in scenario_bank.items()},
    })
    return backtest, roll_policies


@app.cell(hide_code=True)
def _(backtest, comparison_alpha, comparison_lambda, empirical_risk, mo, pd):
    _rows=[]
    for _name,_frame in backtest.groupby("strategy",sort=False):
        _cost=_frame["cost"].to_numpy(); _var,_cv=empirical_risk(_cost,comparison_alpha)
        _rows.append(dict(strategy=_name,mean_cost=_cost.mean(),VaR=_var,CVaR=_cv,
                          mean_CVaR=(1-comparison_lambda)*_cost.mean()+comparison_lambda*_cv,
                          mean_shortage=_frame["shortage"].mean(),weeks_with_shortage_pct=100 * (_frame["shortage"] > 1e-6).mean(),
                          mean_days=_frame.booked_days.mean(),mean_reserved=_frame["reserved"].mean(),mean_end_stock=_frame["end_stock"].mean()))
    decision_summary=pd.DataFrame(_rows)
    _display = decision_summary.rename(columns={
        "strategy":"Policy", "mean_days":"Mean booking days", "mean_cost":"Mean (€)", "VaR":"VaR (€)", "CVaR":"CVaR (€)",
        "mean_CVaR":"Weighted cost (€)", "mean_shortage":"Mean shortage (m³)",
        "weeks_with_shortage_pct":"Shortage weeks (%)", "mean_reserved":"Mean reserved (m³)",
        "mean_end_stock":"Mean final stock (m³)"
    })
    _display["Policy"] = _display["Policy"].map(forecast_label)
    _n = backtest.date.nunique()
    mo.vstack([mo.Html(_display.round(2).to_html(index=False)), mo.md(f"""
    RF marks the two policies per objective that use a random forest for positive volumes. Compare forecasts within one objective, then compare objectives for the same forecast. Weighted cost combines the realized mean and pooled CVaR with risk weight {comparison_lambda:g}.

    **How many weeks drive the tail?** Across {_n} weeks in {backtest.date.dt.year.nunique()} summers, CVaR at {comparison_alpha:.0%} averages the worst {_n*(1-comparison_alpha):g} weekly costs. At 95% it would depend on just {_n*.05:g} weeks. One dry spell can affect several weeks, so treat small differences cautiously.
    """)])
    return (decision_summary,)


@app.cell(hide_code=True, expand_output=True)
def _(backtest, decision_summary, method_colors, mo, np, plt, scenario_bank):
    _points = decision_summary[["mean_cost", "CVaR"]].to_numpy()
    _dominated = ((_points[:, None] <= _points).all(axis=2) &
                  (_points[:, None] < _points).any(axis=2)).any(axis=0)
    frontier_policies = set(decision_summary.strategy[~_dominated])
    _fig, (_dist, _mean, _tail) = plt.subplots(
        1, 3, figsize=(10, 5.6), sharey=True, width_ratios=[2.5, 1, 1.25],
        layout="constrained",
    )
    _summary = decision_summary.set_index("strategy")
    _names = ["Uniform", "Mean forecast"] + [
        f"{_objective} / {_method}" for _method in scenario_bank
        for _objective in ("Expected", "Mean–CVaR")
    ]
    _y = np.arange(len(_names))
    _labels = []
    for _ax in (_dist, _mean, _tail):
        _ax.set_axisbelow(True)
        _ax.grid(axis="x", color="#e2e8f0", linewidth=.7)
        _ax.spines[:].set_visible(False)
        _ax.tick_params(length=0, labelsize=9)
        for _start in range(0, len(_names), 4):
            _ax.axhspan(_start-.5, _start+1.5, color="#f4f6f9", zorder=-1)

    for _i, _name in enumerate(_names):
        _method = _name.split(" / ")[-1]
        _color = method_colors.get(_method, "#64748b" if _name=="Uniform" else "#0f172a")
        _objective = _name.split(" / ")[0]
        _labels.append(_name if _i < 2 else f"{forecast_label(_method)}  ·  {_objective}")
        if _name in frontier_policies:
            _labels[-1] = "★ " + _labels[-1]
        _values = backtest.loc[backtest.strategy == _name, "cost"]
        _dist.boxplot(_values, positions=[_i], orientation="horizontal", widths=.56,
                      manage_ticks=False, patch_artist=True, whis=(10, 90),
                      boxprops=dict(facecolor=_color+"30", edgecolor=_color),
                      whiskerprops=dict(color=_color), capprops=dict(color=_color),
                      medianprops=dict(color=_color, linewidth=2.4),
                      flierprops=dict(marker="o", markersize=3, markeredgewidth=0,
                                      markerfacecolor=_color, alpha=.7))
        for _ax, _metric in [(_mean, "mean_cost"), (_tail, "CVaR")]:
            _value = _summary.loc[_name, _metric]
            _ax.scatter(_value, _i, color=_color, s=30)
            _ax.annotate(f"{_value:,.0f}", (_value, _i), xytext=(6, 0),
                         textcoords="offset points", va="center", fontsize=8)

    _dist.set_yticks(_y, _labels)
    _dist.set_ylim(len(_names)-.5, -.5)
    for _ax, _title in zip((_dist, _mean, _tail), ["Weekly cost (€)", "Mean (€)", "CVaR (€)"]):
        _ax.set_title(_title, fontsize=11, pad=10)
        _ax.locator_params(axis="x", nbins=5 if _ax is _dist else 3)
        if _ax is _dist:
            _ax.margins(x=.04)
        else:
            _lo, _hi = _ax.get_xlim()
            _ax.set_xlim(_lo - .06*(_hi-_lo), _hi + .40*(_hi-_lo))
    mo.vstack([_fig, mo.md("Each row shows 40 weeks. The box spans the middle 50% of costs, with a line at the median. Whiskers reach the outermost observations within the 10th and 90th percentiles. Dots beyond them show individual weeks. ★ marks a Pareto-efficient choice in this sample. No other policy has both a mean and a CVaR at least as low, with one strictly lower.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Was the better forecast worth anything?

    An extra booking costs money even in a rainy week. How often must it prevent a large shortage to pay for itself? Compare the three parts of the bill under each decision criterion.
    """)
    return


@app.cell(hide_code=True)
def _(backtest, farm, mo, np, pd):
    _costs = backtest.groupby("strategy", sort=False)[["booked_days","reserved","shortage","cost"]].mean()
    bill_components = pd.DataFrame({
        "Booking fees (€)": farm["setup_cost"]*_costs.booked_days,
        "Volume (€)": farm["unit_cost"]*_costs.reserved,
        "Shortage (€)": farm["shortage_cost"]*_costs.shortage,
    })
    np.testing.assert_allclose(bill_components.sum(axis=1), _costs.cost)
    mo.md(f"With uniform bookings, the farm pays €{bill_components.loc['Uniform'].iloc[:2].sum():.2f} each week before any shortage penalties. How much of that commitment do the other policies avoid?")
    return (bill_components,)


@app.cell(hide_code=True)
def _(bill_components, np, plt, scenario_bank):
    _fig,_axs = plt.subplots(1,2,figsize=(10,3.8),sharex=True,layout="constrained")
    for _ax,_objective in zip(_axs,["Expected","Mean–CVaR"]):
        _names = list(scenario_bank)
        _bills = bill_components.loc[[f"{_objective} / {name}" for name in _names]]
        _left = np.zeros(len(_names))
        for _col,_color in zip(_bills,["#365681","#529a90","#e8a148"]):
            _ax.barh([forecast_label(name) for name in _names],_bills[_col],left=_left,color=_color,label=_col)
            _left += _bills[_col].to_numpy()
        _ax.invert_yaxis()
        _ax.set(title=_objective,xlabel="Mean weekly bill (€)")
    _fig.legend(*_axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=9)
    _fig
    return


@app.cell(hide_code=True)
def _(backtest, mo, pd):
    _pairs = [("Shuffled","Joint"),("Joint","Conditional"),("Conditional","Hurdle"),
              ("Hurdle","Gaussian copula")]
    _weekly = backtest.pivot(index="date", columns="strategy", values="cost")
    _rows = []
    for _obj in ["Expected","Mean–CVaR"]:
        for _old,_new in _pairs:
            _saving = _weekly[f"{_obj} / {_old}"] - _weekly[f"{_obj} / {_new}"]
            _annual = _saving.groupby(_saving.index.year).sum()
            _rows.append((_obj, f"{forecast_label(_old)} → {forecast_label(_new)}", _saving.mean(), int((_saving>1e-5).sum()),
                          int((_annual>1e-5).sum()), _annual.min(), _annual.max()))
    paired_results = pd.DataFrame(_rows,columns=["Objective","Change","Saving (€/week)","Cheaper weeks",
        "Cheaper summers","Worst summer (€)","Best summer (€)"])
    mo.vstack([mo.md("**Savings from switching forecasts.** Subtract the new bill from the old bill for each week. Positive values mean savings. The last two columns give the smallest and largest total savings across the five summers."),
               mo.Html(paired_results.round(2).to_html(index=False))])
    return


@app.cell(hide_code=True, expand_output=True)
def _(backtest, decision_summary, mo, np, plt):
    _s = decision_summary.set_index("strategy")
    _bills = backtest.pivot(index="date", columns="strategy", values="cost")
    _gain = _bills["Expected / Shuffled"] - _bills["Expected / Joint"]
    _upgrade = _bills["Expected / Hurdle"] - _bills["Expected / Gaussian copula"]
    _e = _s.loc["Expected / Gaussian copula"]
    _r = _s.loc["Mean–CVaR / Gaussian copula"]
    _net = _gain.sum()
    _fig, _ax = plt.subplots(figsize=(9.5, 2.6), layout="constrained")
    _x = np.arange(len(_gain))
    _ax.bar(_x, _gain, color=np.where(_gain > 0, "#08766b", "#bb5217"), width=.78)
    _ax.axhline(0, color="#334155", lw=.9)
    for _boundary in range(8, len(_gain), 8):
        _ax.axvline(_boundary-.5, color="#cbd5e1", lw=.8)
    _ax.set(xticks=_x[::8]+3.5, xticklabels=_gain.index.year[::8], xlim=(-.5,len(_gain)-.5),
            ylabel="Weekly saving (€)", title="Expected-cost booking · Shuffled bill minus Joint bill")
    _ax.spines[["top","right"]].set_visible(False)
    _ax.text(.99,.93,f"Net saving over {len(_gain)} weeks: €{_net:,.0f}", transform=_ax.transAxes,
             ha="right", va="top", fontsize=10, bbox=dict(facecolor="white",edgecolor="none",alpha=.9))
    mo.vstack([_fig, mo.md(f"""
    **Count the weeks or add the euros?** Each bar compares the same week. Using Joint cost more in {(_gain < -1e-5).sum()} weeks (below zero) and less in {(_gain > 1e-5).sum()} (above zero). A few large savings brought the average to €{_gain.mean():.2f} per week. So the savings in this case are not coming from anticipating every week better, but from getting those weeks that costs a lot.

    **What is a better forecast worth?** Switching from Hurdle to Gaussian copula under the same criterion saved €{_upgrade.mean():.2f} per week, or €{_upgrade.groupby(_upgrade.index.year).sum().mean():.2f} per eight-week season on average.

    **What would you pay for protection?** With the copula forecast, mean–CVaR booking cost €{_r.mean_cost-_e.mean_cost:.2f} more per week on average. It reduced the average bill in the worst eight weeks by €{_e.CVaR-_r.CVaR:.2f} and mean shortage by {1-_r.mean_shortage/_e.mean_shortage:.0%}. Which of the starred choices would you take?

    These are comparisons across five summers. A different scenario sample can change a booking. A policy chosen using these results needs fresh evaluation.
    """)])
    return


@app.cell(hide_code=True)
def _(backtest, farm, mo, pd, roll_policies, scenario_bank):
    _methods = ["Conditional", "Hurdle", "Gaussian copula"]
    _base = farm["shortage_cost"]
    _cases = {f"{_factor} / {_m}": (scenario_bank[_m], 0., dict(farm, shortage_cost=_base*_factor))
              for _factor in (.5, 2.) for _m in _methods}
    penalty_backtest = roll_policies(_cases)
    _rows = []
    for _factor in (.5, 1., 2.):
        _data = backtest if _factor == 1 else penalty_backtest
        _prefix = "Expected" if _factor == 1 else str(_factor)
        _cost = _data.groupby("strategy").cost.mean()
        _rows.append([f"€{_base*_factor:.3f}"] + [_cost[f"{_prefix} / {m}"] for m in _methods])
    _penalties = pd.DataFrame(_rows, columns=["Penalty per m³"] + [forecast_label(m) for m in _methods])
    mo.vstack([
        mo.md("Each entry is the mean weekly bill (€) after reoptimizing for expected cost at that penalty. Compare forecasts within a row. Across rows, both the schedules and the price of a shortage can change. Does the same forecast always give the lowest bill?"),
        mo.Html(_penalties.round(2).to_html(index=False)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The operational value of storage and pumping capacity

    Hold the Gaussian copula (RF) scenarios fixed and change one piece of equipment at a time. At the same opening stock, a larger pond keeps every previous schedule feasible. It can also let the farmer combine two bookings and save a fixed fee. The optimal forecast cost can only fall or stay unchanged. Realized costs can rise because bookings and the stock carried into later weeks change.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The value of a more powerful pump

    A higher-capacity pump lets the farm reserve more water on a single day. This can help it refill the pond before a large request. The pond must have room for the refill, and the same weekly water limit still applies. For example, reserving 1,200 m³ requires at least four days at 300 m³/day and three at 400 m³/day. Eliminating one booking saves €25 if the timing of requests and available pond space allow it.

    Each curve shows average savings per eight-week season relative to current equipment under the same decision criterion. Positive savings tell us how much operating cost fell. Would that cover the cost of the upgrade? The tables report tail risk for individual weeks.
    """)
    return


@app.cell(hide_code=True, expand_output=True)
def _(
    backtest,
    comparison_alpha,
    comparison_lambda,
    dates_eval,
    empirical_risk,
    farm,
    mo,
    np,
    pd,
    plt,
    roll_policies,
    scenario_bank,
):
    _scenarios = scenario_bank["Gaussian copula"]
    _alpha, _risk_weight = comparison_alpha, comparison_lambda
    _policies = [("Expected-cost policy", 0., "#2563eb"),
                 ("Mean–CVaR policy", _risk_weight, "#15803d")]
    _weeks_by_year = pd.Series(dates_eval.year).value_counts()
    _row_cache = {}
    _n_seasons = len(_weeks_by_year)
    _bootstrap_indices = np.random.default_rng(131).integers(
        _n_seasons, size=(2500, _n_seasons)
    )

    def _simulate(_pond_capacity, _pump_capacity, _weight):
        _key = (_pond_capacity, _pump_capacity, _weight)
        if _key in _row_cache:
            return _row_cache[_key]
        if _pond_capacity == _pond and _pump_capacity == _pump:
            _policy = "Mean–CVaR / Gaussian copula" if _weight else "Expected / Gaussian copula"
            _data = backtest[backtest.strategy == _policy]
        else:
            _data = equipment_backtest[equipment_backtest.strategy == str(_key)]
        _weekly = pd.DataFrame({"Year": _data.date.dt.year, "Cost": _data.cost, "Shortage": _data.shortage})
        _seasonal = _weekly.groupby("Year").sum()
        _row_cache[_key] = (_seasonal["Cost"], {
            "Mean seasonal cost (€)": _seasonal["Cost"].mean(),
            "Mean seasonal shortage (m³)": _seasonal["Shortage"].mean(),
            "Weekly cost CVaR (€)": empirical_risk(_weekly["Cost"].to_numpy(), _alpha)[1],
        })
        return _row_cache[_key]

    _pond = farm["capacity"]
    _pump = farm["daily_max"]
    _specs = [
        ("Storage", "Pond capacity (m³)", np.unique(np.r_[np.linspace(farm["initial"], 2500, 4), _pond]), _pond),
        ("Pump", "Daily pump capacity (m³/day)", np.unique(np.r_[np.geomspace(150, 2 * _pump, 4), _pump]), _pump),
    ]
    # Reuse both baseline paths from the main backtest.
    _variants = {}
    for _kind, _, _levels, _current in _specs:
        for _level in _levels:
            if _level == _current:
                continue
            _cap, _rate = (float(_level), _pump) if _kind == "Storage" else (_pond, float(_level))
            for _, _weight, _ in _policies:
                _variants[str((_cap, _rate, _weight))] = (
                    _scenarios, _weight, dict(farm, capacity=_cap, daily_max=_rate))
    equipment_backtest = roll_policies(_variants)
    _fig, _axs = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    _tables = {}
    for _ax, (_name, _xlabel, _levels, _current) in zip(_axs, _specs):
        _rows = []
        for _label, _weight, _color in _policies:
            _base_costs, _ = _simulate(_pond, _pump, _weight)
            _savings, _lower, _upper = [], [], []
            for _level in _levels:
                _costs, _metrics = (
                    _simulate(float(_level), _pump, _weight)
                    if _name == "Storage" else _simulate(_pond, float(_level), _weight)
                )
                _paired_savings = (_base_costs - _costs).to_numpy()
                _saved = _paired_savings.mean()
                _lo, _hi = np.quantile(
                    _paired_savings[_bootstrap_indices].mean(axis=1), [.05, .95]
                ) if _n_seasons > 1 else (np.nan, np.nan)
                _savings.append(_saved)
                _lower.append(_lo)
                _upper.append(_hi)
                _rows.append({_xlabel: _level, "Booking policy": _label,
                              "Seasonal savings (€)": _saved,
                              "90% lower (€)": _lo, "90% upper (€)": _hi, **_metrics})
            if _n_seasons > 1:
                _ax.fill_between(_levels, _lower, _upper, color=_color, alpha=.18)
            _ax.plot(_levels, np.round(_savings, 2), "o", color=_color, ls="--" if _weight else "-", label=_label)
        _ax.axvline(_current, color="gray", ls=":", label="Current capacity")
        _ax.axhline(0, color="gray", lw=.6)
        _ax.set(title=_name, xlabel=_xlabel, ylabel="Mean seasonal savings (€)")
        _tables[_name] = pd.DataFrame(_rows).round(2).to_html(index=False)
    _fig.legend(*_axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=9)
    _coverage = f"{_weeks_by_year.iloc[0]} weeks per season" if _weeks_by_year.nunique() == 1 else f"{_weeks_by_year.min()}–{_weeks_by_year.max()} weeks per season"
    mo.vstack([
        _fig,
        mo.md("Above zero, the upgrade saves money. Below zero, that equipment costs more to operate than the current setup. Both panels use Gaussian copula (RF) forecasts. Bands show pointwise 90% bootstrap intervals for mean savings, resampling paired summers. With five summers, treat them as descriptive."),
        mo.Html("<details><summary>Storage capacity sensitivity</summary>" + _tables["Storage"] + "</details>"),
        mo.Html("<details><summary>Pump capacity sensitivity</summary>" + _tables["Pump"] + "</details>"),
    ])
    return


@app.cell(hide_code=True, expand_output=True)
def _(farm, mo, np, plt, roll_policies, scenario_bank):
    _pond, _pump = farm["capacity"], farm["daily_max"]
    _ponds = _pond + np.array([-250., 0., 250., 500., 1000.])
    _pumps = _pump + np.array([-100., 0., 100., 200., 400.])
    _x, _y = np.meshgrid(_ponds, _pumps)
    _specs = {
        str(_i): (scenario_bank["Gaussian copula"], 0., dict(farm, capacity=float(_c), daily_max=float(_r)))
        for _i, (_c, _r) in enumerate(zip(_x.flat, _y.flat))
    }
    _runs = roll_policies(_specs)
    _cost = (_runs.groupby(["strategy", _runs.date.dt.year]).cost.sum()
             .groupby(level=0).mean().loc[list(_specs)].to_numpy().reshape(_x.shape))
    assert np.isfinite(_cost).all()
    _current = _cost[(_x == _pond) & (_y == _pump)].item()
    _savings = _current - _cost
    _fig = plt.figure(figsize=(10, 7))
    _ax = _fig.add_subplot(projection="3d", computed_zorder=False)
    _ax.view_init(elev=27, azim=-135)
    _ax.set_box_aspect((1.25, 1, .83), zoom=.89)
    _ax.plot_surface(_x, _y, _savings, cmap="RdBu", norm=plt.matplotlib.colors.TwoSlopeNorm(vcenter=0), edgecolor="white", linewidth=.9, alpha=.9)
    _ax.scatter(_x.ravel(), _y.ravel(), _savings.ravel(), color="#142438", s=28,
                edgecolors="white", depthshade=False, zorder=3)
    from matplotlib import patheffects as _pe
    from mpl_toolkits.mplot3d import proj3d as _proj
    _ax.set_xlim(_ax.get_xlim())
    _ax.set_ylim(_ax.get_ylim())
    _ax.set_zlim(_ax.get_zlim())
    _gain = _savings[-1] - _savings[_pumps == _pump, :][0]
    _steps = np.arange(1, len(_pumps))
    _investments = [
        (_steps, np.full_like(_steps, 1), "#702586", f"Pump at {_pond:g} m³ · €{_gain[1]:,.0f}"),
        (_steps, np.full_like(_steps, -1), "#00765f", f"Pump at {_ponds[-1]:g} m³ · €{_gain[-1]:,.0f}"),
        (_steps, _steps, "#ad4700", f"Both together · €{_savings[-1,-1]:,.0f}"),
    ]
    from matplotlib.patches import FancyArrowPatch as _Arrow
    from matplotlib.path import Path as _Path
    for _letter, _offset, (_rows, _cols, _color, _label) in zip(
        "ABC", [(0, 17), (8, 16), (-22, 0)], _investments
    ):
        _points = np.column_stack(_proj.proj_transform(
            _x[_rows, _cols], _y[_rows, _cols], _savings[_rows, _cols], _ax.get_proj()
        )[:2])
        # Stop just short of the shared endpoint so both arrowheads remain visible.
        _direction = _points[-1] - _points[-2]
        _points[-1] -= .0015 * _direction / np.linalg.norm(_direction)
        _arrow = _Arrow(path=_Path(_points), arrowstyle="-|>,head_length=12,head_width=7",
                       mutation_scale=1, lw=4, color=_color, zorder=6,
                       path_effects=[_pe.withStroke(linewidth=7, foreground="white")])
        _arrow.do_3d_projection = lambda: 0
        _ax.add_artist(_arrow)
        _ax.annotate(_letter, _points[2], xytext=_offset, textcoords="offset points",
                     color="white", fontsize=11, weight="bold", ha="center", va="center",
                     bbox=dict(boxstyle="circle,pad=.32", fc=_color, ec="white", lw=1.5), zorder=8)
        _ax.plot([], [], [], color=_color, lw=4, label=f"{_letter}  {_label}")
    _ax.scatter([_pond], [_pump], [0.], marker="D", s=85, color="#ef5526",
                edgecolors="white", zorder=7, label="Current equipment · €0 savings")
    _ax.set_xticks(_ponds)
    _ax.set_yticks(_pumps)
    _ax.set_xlabel("Pond capacity (m³)", labelpad=10)
    _ax.set_ylabel("Pump capacity (m³/day)", labelpad=10)
    _ax.set_zlabel("Mean seasonal savings (€)", labelpad=9)
    _ax.legend(loc="upper center", ncols=2, fontsize=9, frameon=False)
    _fig.subplots_adjust(left=.05, right=.95, bottom=.04, top=.97)
    mo.vstack([
        mo.md("""
    ### How much is a larger pump worth at different pond sizes?

    A pump can refill only the space available in the pond. To see how that limits the value of an upgrade, compare the savings from increasing pump capacity at different pond sizes. We keep the Gaussian copula (RF) forecasts and use the expected-cost policy throughout.
    """),
        _fig,
        mo.md(f"""
    Each dot shows mean seasonal savings relative to the current {_pond:g} m³ pond and {_pump:g} m³/day pump. We subtract each setup’s operating cost from the current setup’s €{_current:,.0f} per season, including shortage penalties, averaged over five eight-week summers. Positive values mean lower costs. Negative values mean higher costs. The surface connects the tested combinations.

    Follow the arrows from their starting points. Each compares a {_pump:g} m³/day pump with a {_pumps[-1]:g} m³/day pump.

    - <strong style="color: {_investments[0][2]}">A</strong> starts at the orange diamond. Keep the {_pond:g} m³ pond and upgrade only the pump to save €{_gain[1]:,.0f} per season.
    - <strong style="color: {_investments[1][2]}">B</strong> starts with the {_ponds[-1]:g} m³ pond already installed. Upgrading the pump saves an additional €{_gain[-1]:,.0f} per season.
    - <strong style="color: {_investments[2][2]}">C</strong> starts at the orange diamond and upgrades both the pond and the pump. Together they save €{_savings[-1,-1]:,.0f} per season.

    B and C end at the same equipment combination. The difference between their savings is the €{_savings[1,-1]:,.0f} per season saved by enlarging the pond alone. Note that none of these calculations take into account the price of the investment. Expanding pond or buing larger pump may have very different costs, and those costs may also vary depending on the starting situation.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Concluding remarks

    Part I showed when conditional means suffice for linear expected losses. Part II showed how asymmetric loss makes a conditional quantile relevant. Part III extends that progression to joint predictive distributions when shortages accumulate, recourse couples outcomes or decisions target tail risk.

    In the farm experiment, we saw how constructing different scenarios change how realistically we can model the phenomena. We also used different ways to construct the scenarions, model based and sampling historical observations with and without the temporal relationships.

    These requests come from a simulated water balance for a hypothetical farm. Additional scenarios can reduce sampling noise, but they cannot correct a misspecified model.

    Throughout we were trying to embed the inherent uncertainty that we have about the future to our model. To some extent the current model takes this into account and we are able to say something about the uncertainty by different simulations. However, there also exists better ways to do this. Would we have time, we would next talk about how we can naturally take the uncertainty into account by doing Bayesian computations. Unfortunately we won't have time to do that, but if you find the topic interesting you can find more information about that for example from

    - [Bayesian Data Analysis](https://sites.stat.columbia.edu/gelman/book/), by Andrew Gelman, John Carlin, Hal Stern, David Dunson, Aki Vehtari, and Donald Rubin.
    - [Statistical Rethinking](https://xcelab.net/rm/), by Richard McElreath

    There exists also brilliant, less formal, resources scattered throughout the ether. Some such that are related to the topics in this lecture, or otherwise interesting are

    - [A Bayesian decision theory workflow](https://daniel-saunders-phil.github.io/imagination_machine/posts/a-bayesian-decision-theory-workflow/), by Daniel Saunders
    - [From Forecasts to Decisions: Inventory Planning with Probabilistic Programming](https://juanitorduz.github.io/forecast_to_decision/), by Juan Camilo Orduz
    - And the sequel [From Forecasts to Policies: Inventory Planning with Lead Times](https://juanitorduz.github.io/forecast_to_policy/), by Juan Camilo Orduz

    Neither of the lists are by any means exhaustive, but will hopefully give you a good starting point.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Further exercises

    ???- question "Model deficiency ☠️"
        We use 2000–2013 as the initial history, 2014–2018 for choosing the number of neighbors and calibrating the hurdle forecasts and 2019–2023 for evaluation. What problems can arise from this kind of chronological split when the time series changes over time?

    ???- question "A water balance ☠️"
        A pond contains 400 m³ at the start of a day. The booked pump can deliver up to 350 m³, the pond has capacity 600 m³ and the day's water request is 500 m³. Calculate the water added, unserved request, unused booked capacity and end-of-day inventory using the fill-then-serve rule.

    ???- question "The value of information ☠️☠️"
        Suppose the manager knows the exact seven-day water request before booking the pump. Write the expected cost of this perfect-information decision and compare it to the expected cost of choosing a single schedule before demand is known. How would you estimate the value of perfect information using a set of scenarios? Use the same feasible schedules and fees in both cases.

    ???- question "Risk constraints ☠️☠️"
        Reformulate the scenario MILP so that it minimizes expected cost subject to an upper bound on CVaR. Explain what happens if the specified risk limit is too low.

    ???- question "Inventory, replenishment and binary decisions ☠️☠️"
        Limit bookings to three days per week. What is the greatest volume the farm can reserve with its current pump? Compare the restricted and unrestricted mean–CVaR policies on the same weeks. Carry forward each policy's own pond stock and report booking fees, shortages and total cost. Why does the uniform seven-day rule become infeasible?

    ???- question "Soil moisture and rolling decisions ☠️☠️☠️"
        Modify the reference balance to use actual deliveries. How should the model track depletion beyond the stress threshold? How would the model change if the farm were allowed to update its pumping reservations every morning? Explain why it would be incorrect to choose a separate full-week schedule for every scenario and assume all these schedules could be implemented without knowing the future.

    ???- question "How important is the ordering of hurdle requests? ☠️☠️☠️"

        1. Take the Hurdle (RF) scenarios and independently shuffle each day's column. Verify that the predicted frequency of irrigation and the distribution of positive amounts are unchanged for each day.
        2. Compare the probability of a completely irrigation-free week and the distribution of weekly totals before and after shuffling.
        3. Run both forecasts through the same rolling policy. Compare mean cost, realized CVaR and shortages. Repeat with several shuffle seeds. Does the conclusion depend on the particular shuffle?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Afterword

    While working on this chapter, I discovered a whole new world of potatoes. There is an entire potato subculture! I came across [PotatoPro](https://www.potatopro.com/), which publishes potato-themed news and describes itself in these terms.

    !!! quote "About PotatoPro"

        PotatoPro is a top online platform for the global potato industry, offering news, insights, and updates on all things potato, from farming to processing.

    On the news site, you can find, for example, [coverage of the tragic potato fire in Tyrnävä](https://www.potatopro.com/news/2026/finnish-firms-plan-store-4000-tonnes-fire-damaged-seed-potatoes-under-snow-biogas). PotatoPro has also developed [a potato-themed AI agent](https://www.potatopro.ai/), helping you with all your potato-related decisions.

    I also learned that Finland has a [Potato Research Institute](https://petla.fi/en/). It publishes its own potato-themed magazine, [Productive Potato](https://petla.fi/tuottavaperuna/) (Tuottava Peruna), in Finnish. An earlier publication was Starch Potato (Tärkkelysperuna). The English titles are my translations.

    I sincerely hope that you have enjoyed your time working with potato-related topics! Perhaps you have even caught the potato bug and will decide to pursue a career in the world of potatoes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## References

    - Clark, M., Gangopadhyay, S., Hay, L., Rajagopalan, B., and Wilby, R. (2004). [The Schaake Shuffle: A Method for Reconstructing Space–Time Variability in Forecasted Precipitation and Temperature Fields](https://pubs.usgs.gov/publication/70027101). *Journal of Hydrometeorology*, 5(1), 243–262.
    - Gneiting, T., and Raftery, A. E. (2007). [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437). *Journal of the American Statistical Association*, 102(477), 359–378.
    - Hirth, L. (2013). [The Market Value of Variable Renewables: The Effect of Solar Wind Power Variability on Their Relative Price](https://doi.org/10.1016/j.eneco.2013.02.004). *Energy Economics*, 38, 218–236.
    - Möller, A., Lenkoski, A., and Thorarinsdottir, T. L. (2013). [Multivariate Probabilistic Forecasting Using Ensemble Bayesian Model Averaging and Copulas](https://doi.org/10.1002/qj.2009). *Quarterly Journal of the Royal Meteorological Society*, 139(673), 982–991.
    - Scheuerer, M., and Hamill, T. M. (2015). [Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities](https://doi.org/10.1175/MWR-D-14-00269.1). *Monthly Weather Review*, 143(4), 1321–1334.
    - Artzner, P., Delbaen, F., Eber, J.-M., and Heath, D. (1999). [Coherent Measures of Risk](https://doi.org/10.1111/1467-9965.00068). *Mathematical Finance*, 9(3), 203–228.
    - Birge, J. R., and Louveaux, F. (2011). [*Introduction to Stochastic Programming*](https://doi.org/10.1007/978-1-4614-0237-4), 2nd edition. Springer.
    - Gneiting, T., Balabdaoui, F., and Raftery, A. E. (2007). [Probabilistic Forecasts, Calibration and Sharpness](https://doi.org/10.1111/j.1467-9868.2007.00587.x). *Journal of the Royal Statistical Society: Series B*, 69(2), 243–268.
    - Shapiro, A., Dentcheva, D., and Ruszczyński, A. (2021). [*Lectures on Stochastic Programming: Modeling and Theory*](https://doi.org/10.1137/1.9781611976595), 3rd edition. SIAM.
    - Bertsimas, D., and Kallus, N. (2020). [From Predictive to Prescriptive Analytics](https://doi.org/10.1287/mnsc.2018.3253). *Management Science*.
    - Allen, R. G., Pereira, L. S., Raes, D., and Smith, M. (1998). *Crop Evapotranspiration: Guidelines for Computing Crop Water Requirements*. FAO Irrigation and Drainage Paper 56. Food and Agriculture Organization of the United Nations. [Chapter 6, single crop coefficient](https://www.fao.org/4/x0490e/x0490e0b.htm) and [Chapter 8, soil water stress](https://www.fao.org/4/x0490e/x0490e0e.htm).
    - Gohari, A., et al. (2026). [Computational reservoir operation framework for climate-smart agricultural water management under summer drought](https://oulurepo.oulu.fi/items/6698ec53-d555-4366-aa21-0072874c1f9c). *Environmental Impact Assessment Review*, 121, 108572.
    - Hersbach, H., et al. (2020). [The ERA5 global reanalysis](https://doi.org/10.1002/qj.3803). *Quarterly Journal of the Royal Meteorological Society*. ERA5 reanalysis is produced by ECMWF for the Copernicus Climate Change Service.
    - Natural Resources Institute Finland (Luke). [Farmland management and irrigation 2023](https://www.luke.fi/en/statistics/farmland-management-and-irrigation/farmland-management-and-irrigation-2023).
    - Natural Resources Institute Finland (Luke). [Profitability and security of supply through irrigation (KAUKO)](https://www.luke.fi/en/projects/kauko-0).
    - Open-Meteo. [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) and [data licence](https://open-meteo.com/en/license) (CC BY 4.0). The free API is intended for non-commercial use. Check the provider terms for other uses.
    - Rockafellar, R. T., and Uryasev, S. (2000). [*Optimization of Conditional Value-at-Risk*](https://doi.org/10.21314/JOR.2000.038). Journal of Risk.
    - Rockafellar, R. T., & Uryasev, S. (2002). [*Conditional value-at-risk for general loss distributions.*](https://doi.org/10.1016/s0378-4266(02)00271-6) Journal of Banking & Finance, 26(7), 1443–1471.
    - WATERAGRI. [Finland I – Municipality of Tyrnävä](https://wateragri.eu/finland-i-municipality-of-tyrnava/). See also the [University of Oulu project description](https://www.oulu.fi/en/projects/water-retention-and-nutrient-recycling-in-soils-and-streams-for-improved-agricultural-production).
    """)
    return


if __name__ == "__main__":
    app.run()
