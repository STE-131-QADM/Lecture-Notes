# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.25.1",
#     "numpy>=1.26",
#     "pandas>=2.2",
#     "matplotlib>=3.8",
#     "scikit-learn>=1.5",
#     "ucimlrepo>=0.0.7",
#     "pyomo>=6.8",
#     "highspy>=1.8",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Data-driven Decision Making Part I: Statistical Models for Optimization

    <style>
    .md-typeset a[href^="http://"],
    .md-typeset a[href^="https://"] {
        color: #1976D2 !important;
    }

    .md-typeset a[href^="http://"]:hover,
    .md-typeset a[href^="https://"]:hover {
        color: #0D47A1 !important;
    }
    </style>

    In our earlier optimization examples, transportation costs, inventory demand, and other numerical inputs were usually provided. In practice, decision-makers often have to estimate these quantities using historical observations. The important question is not simply whether we can fit a statistical model: it is whether the model supplies the information needed for a good decision and whether we are able to capture the process in our model.

    We will connect statistical inference to an operational problem: scheduling maintenance on a highway when traffic varies throughout the week. We have real hourly traffic measurements, so we can forecast traffic, choose maintenance windows with a mixed-integer linear programme (MILP), and evaluate the chosen schedule using measurements from a later period. This example provides an example that contains all of the main steps needed to estimate parameters for an optimization model. However, in other respects it is still quite lacking and we will build alternative specifications in the forthcoming lectures.

    In this chapter we will study:

    1. Conditional statistical decision problems and decision-relevant expectations.
    2. The distinction between predictive associations and causal effects.
    3. Information available when decisions are made and the possibility of data leakage.
    4. Chronological validation of statistical predictions.
    5. Using estimated coefficients in an optimization model and evaluating the resulting decisions.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
    import pyomo.environ as pyo
    import highspy
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
    from pandas.tseries.holiday import USFederalHolidayCalendar
    from sklearn.impute import SimpleImputer
    import urllib.parse
    import urllib.request
    import json
    from ucimlrepo import fetch_ucirepo

    return (
        Circle,
        ColumnTransformer,
        FancyArrowPatch,
        FancyBboxPatch,
        GridSearchCV,
        OneHotEncoder,
        RandomForestRegressor,
        Ridge,
        SimpleImputer,
        StandardScaler,
        TimeSeriesSplit,
        USFederalHolidayCalendar,
        clone,
        fetch_ucirepo,
        make_pipeline,
        mean_absolute_error,
        mo,
        np,
        pd,
        plt,
        pyo,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Statistical decision problems

    Consider the deterministic optimization problem

    \[
    \min_{x\in\mathcal F}f(x),
    \]

    where \(x\) represents decisions we control, \(\mathcal F\) denotes the feasible decisions, and \(f\) evaluates their costs. In an uncertain environment, the cost may also depend on a random outcome \(Y\). We write this cost as \(L(x,Y)\).

    If the objective is to minimize expected cost, we solve

    \[
    \min_{x\in\mathcal F}\mathbb E[L(x,Y)].
    \]

    In many applications we also observe information before deciding. Let \(Z\) describe this information, such as the day of the week, the time of day, or forecasts available when a maintenance schedule is prepared.

    !!! definition "Conditional statistical decision problem"
        Suppose \(Z\) is observed before choosing \(x\), while the uncertain outcome \(Y\) is not yet known. If \(\mathcal F\) is the set of feasible decisions, the ideal conditional decision is

        \[
        x^*(z)\in\operatorname*{arg\,min}_{x\in\mathcal F}
        \mathbb E[L(x,Y)\mid Z=z].
        \]

        A statistical model estimates information about the conditional distribution of \(Y\), and optimization uses that information to choose \(x\).

    This perspective is central to [Bertsimas and Kallus (2020), *From Predictive to Prescriptive Analytics*](https://doi.org/10.1287/mnsc.2018.3253).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### When is the conditional mean sufficient?

    Suppose a maintenance schedule is represented by a fixed vector \(x\in\mathcal F\), and \(C\) is a random vector of costs. If the constraints are deterministic, the schedule is chosen before \(C\) is observed, and our objective is risk-neutral expected cost, then

    \[
    \begin{aligned}
    \min_{x\in\mathcal F}\mathbb E[C^\top x\mid Z=z]
    &=\min_{x\in\mathcal F}\sum_{j=1}^n\mathbb E[C_j\mid Z=z]x_j\\
    &=\min_{x\in\mathcal F}\mathbb E[C\mid Z=z]^\top x.
    \end{aligned}
    \]

    The last equality follows from the linearity of expectation. Consequently, it is sufficient to estimate the conditional expected coefficients; we do not need to know their complete joint distribution for *this* risk-neutral linear objective.

    !!! proposition "Expected coefficients in linear optimization"
        If \(x\) is chosen using the available information \(Z=z\), the feasible set is fixed, and the objective is linear in a random coefficient vector \(C\), then replacing \(C\) by \(\mathbb E[C\mid Z=z]\) does not change the conditional expected-cost optimization problem.

    The conclusion does not necessarily hold if uncertain outcomes affect feasibility or if the objective penalizes extreme realizations. We will return to risk-sensitive objectives in the later lectures.

    ???- question "An uncertain transportation cost ☠️"
        A route costs 4€ per tonne with probability 0.8 and 12€ per tonne with probability 0.2. If the route carries \(x\) tonnes, derive its expected cost. If this is the only uncertain coefficient and the constraints are deterministic, must we know the full cost distribution to minimize expected total cost?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why the mean is not always enough

    Suppose the cost of disruption grows rapidly when traffic exceeds a threshold. A simplified penalty is

    \[
    g(V)=\max\{0,V-4 000\},
    \]

    where \(V\) is the traffic volume in one hour, measured in vehicles. Consider two equally likely traffic volumes: 2 000 and 6 000 vehicles per hour. Their mean is 4 000, but

    \[
    \mathbb E[g(V)]=\tfrac12(0)+\tfrac12(2000)=1000,
    \]

    whereas

    \[
    g(\mathbb E[V])=g(4000)=0.
    \]

    For a nonlinear payment or loss function, it is generally not valid to exchange the order of a function and an expectation:

    \[
    \mathbb E[g(V)]\ne g(\mathbb E[V]).
    \]

    For our principal maintenance model, we will minimize the number of vehicles passing during maintenance shifts. This objective is linear in hourly volumes, so expected hourly traffic is sufficient. If we subsequently decide to penalize unusually busy windows or avoid severe congestion, we may need predictive distributions rather than only point forecasts.

    !!! note "Connection to earlier models"
        The same distinction appeared in the newsvendor problem, where sales depend on \(\min\{q,D\}\). Forecasting expected demand does not by itself determine expected sales under every order quantity.

    ???- question "A threshold-based penalty ☠️☠️"
        Suppose maintenance incurs a fixed extra cost of 5 000€ if hourly traffic exceeds 5 000 vehicles and no extra cost otherwise. Express the expected extra cost using a probability. Which statistical quantity would be more useful for this cost than a forecast of mean hourly traffic?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## From observations to optimization coefficients

    Suppose we have observations

    \[
    \mathcal D_n=\{(Z_i,Y_i):i=1,\ldots,n\}.
    \]

    A statistical estimator uses these observations to estimate a property of the conditional distribution of \(Y\) given \(Z=z\). For example, a regression may estimate

    \[
    m(z)=\mathbb E[Y\mid Z=z].
    \]

    The model's statistical target is often called the *estimand*. The optimization problem has its own requirements. These quantities should be aligned.

    ### Why least-squares regression targets a conditional mean

    Let \(m(z)=\mathbb E[Y\mid Z=z]\). If \(Y\) has a finite conditional second moment, then for any proposed prediction \(a\),

    \[
    \begin{aligned}
    \mathbb E[(Y-a)^2\mid Z=z]
    &=\mathbb E[(Y-m(z)+m(z)-a)^2\mid Z=z]\\
    &=\operatorname{Var}(Y\mid Z=z)+(m(z)-a)^2.
    \end{aligned}
    \]

    The variance does not depend on \(a\), and the final squared term is minimized at \(a=m(z)\). This establishes why minimizing expected squared prediction error leads to conditional-mean estimation. By contrast, minimizing expected absolute error leads to a conditional median (when appropriately defined).

    Our regression methods use squared-error fitting, while we report mean absolute error as an interpretable forecast-evaluation criterion. These are related but distinct statistical choices. For the linear maintenance objective, the conditional *mean* of hourly traffic is the quantity we ultimately need.

    | Statistical model | Possible decision | Required quantity |
    |---|---|---|
    | Forecast of expected hourly traffic | Select low-traffic maintenance shifts | Expected volume during each candidate shift |
    | Probability traffic exceeds a threshold | Avoid severely congested maintenance periods | Conditional exceedance probabilities |
    | Forecast of average electricity price | Schedule energy purchases | Expected purchasing cost or a relevant risk measure |
    | Association between roadworks and congestion | Estimate consequences of closing a lane | A causal effect of roadworks, not merely an association |

    In the empirical example, the predicted maintenance-shift cost will be the sum of four predicted hourly traffic volumes. It is this sum—not an abstract measure of model fit—that enters the optimization objective.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Prediction is not the same as a causal effect

    A forecast can be useful without identifying what would happen if we intervened in the system. For example, a statistical model might predict unusually heavy traffic on Friday afternoons, but that does not tell us how much a lane closure itself would delay road users. Predicting an outcome under existing conditions and predicting how the outcome changes following an intervention are two different statistical problems.

    ### An example from supply and demand

    To illustrate this distinction, consider a familiar economic example. Suppose demand is

    \[
    Q^d=a-bP+u,\qquad b>0,
    \]

    and supply is

    \[
    Q^s=c+dP+v,\qquad d>0.
    \]

    Here \(u\) and \(v\) represent demand and supply shocks. The demand curve slopes downward because an increase in price reduces quantity demanded when other factors are held fixed. However, the prices and quantities observed in a market are generally determined simultaneously by supply and demand.

    At an observed market equilibrium, \(Q^d=Q^s\), so

    \[
    P=\frac{a-c+u-v}{b+d}.
    \]

    Consider what happens when demand increases while the supply shock remains unchanged. A positive demand shock changes equilibrium price by

    \[
    \frac{\partial P}{\partial u}=\frac{1}{b+d}>0
    \]

    and equilibrium quantity by

    \[
    \frac{\partial Q}{\partial u}=\frac{d}{b+d}>0.
    \]

    Therefore, the observed equilibrium price and quantity can move in the same direction even though the demand curve has the negative slope

    \[
    \frac{\partial Q^d}{\partial P}=-b<0.
    \]

    The distinction is that the first two derivatives describe changes in market equilibrium caused by a demand shock, whereas the final derivative describes how quantity demanded responds to a change in price when the demand curve is held fixed.

    Consequently, an ordinary regression of observed quantities on market prices does not, without further assumptions, identify the causal effect of changing the price. The observed price is not an externally assigned variable: it is itself affected by demand and supply shocks.
    """)
    return


@app.cell(hide_code=True)
def _(np, plt):

    # Structural supply and demand illustration, not observed market data.
    plot_prices = np.linspace(1.0, 13.0, 300)
    plot_a, plot_b, plot_c, plot_d = 120, 7, 15, 5
    plot_low_shock, plot_high_shock = -10, 30

    plot_equilibrium_prices = [
        (plot_a - plot_c + shock) / (plot_b + plot_d)
        for shock in (plot_low_shock, plot_high_shock)
    ]
    plot_equilibrium_quantities = [
        plot_c + plot_d * price for price in plot_equilibrium_prices
    ]

    # Consistent colors for the two demand curves and the supply curve.
    demand_color = "#2563eb"
    supply_color = "#d97706"
    annotation_color = "#334155"
    guide_color = "#94a3b8"

    fig_market, ax_market = plt.subplots(figsize=(9, 5.6), dpi=140)

    # Demand curves.
    ax_market.plot(
        plot_a + plot_low_shock - plot_b * plot_prices,
        plot_prices,
        color=demand_color,
        linewidth=2.6,
    )
    ax_market.plot(
        plot_a + plot_high_shock - plot_b * plot_prices,
        plot_prices,
        color=demand_color,
        linewidth=2.6,
    )

    # Supply curve.
    ax_market.plot(
        plot_c + plot_d * plot_prices,
        plot_prices,
        color=supply_color,
        linewidth=2.6,
    )

    # Equilibrium points and dashed guides to the axes.
    for plot_i, (plot_q, plot_p) in enumerate(
        zip(plot_equilibrium_quantities, plot_equilibrium_prices),
        start=1,
    ):
        ax_market.hlines(
            plot_p, 0, plot_q,
            color=guide_color,
            linestyle=(0, (4, 3)),
            linewidth=1.25,
            zorder=1,
        )
        ax_market.vlines(
            plot_q, 0, plot_p,
            color=guide_color,
            linestyle=(0, (4, 3)),
            linewidth=1.25,
            zorder=1,
        )

        # Equilibrium point.
        ax_market.scatter(
            plot_q, plot_p,
            s=65,
            color="white",
            edgecolor=annotation_color,
            linewidth=1.8,
            zorder=5,
        )

        # Equilibrium label.
        ax_market.annotate(
            rf"$E_{plot_i}$",
            (plot_q, plot_p),
            xytext=(-10, 12),
            textcoords="offset points",
            ha="right",
            color=annotation_color,
            fontsize=12,
            zorder=6,
        )

        # Price label on the vertical axis.
        ax_market.text(
            -0.018, plot_p, rf"$P_{plot_i}$",
            transform=ax_market.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=12,
            color=annotation_color,
            clip_on=False,
        )

        # Quantity label on the horizontal axis.
        ax_market.text(
            plot_q, -0.028, rf"$Q_{plot_i}$",
            transform=ax_market.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=12,
            color=annotation_color,
            clip_on=False,
        )

    # Label the curves directly instead of using a legend.
    ax_market.annotate(
        r"$D$",
        xy=(plot_a + plot_low_shock - plot_b * 2.5, 2.5),
        xytext=(5, 10),
        textcoords="offset points",
        color=demand_color,
        fontsize=15,
    )

    ax_market.annotate(
        r"$D'$",
        xy=(plot_a + plot_high_shock - plot_b * 2.5, 2.5),
        xytext=(5, 10),
        textcoords="offset points",
        color=demand_color,
        fontsize=15,
    )

    ax_market.annotate(
        r"$S$",
        xy=(plot_c + plot_d * 12.6, 12.6),
        xytext=(10, 0),
        textcoords="offset points",
        color=supply_color,
        fontsize=15,
    )

    # Axes and title.
    ax_market.set_xlim(0, 150)
    ax_market.set_ylim(0, 14)
    ax_market.set_xlabel("Quantity", fontsize=12, labelpad=36)
    ax_market.set_ylabel("Price", fontsize=12, labelpad=20)
    ax_market.set_title(
        "A demand shock changes the market equilibrium",
        fontsize=15,
        loc="left",
        pad=17,
    )

    # Minimal, textbook-style appearance.
    ax_market.spines[["top", "right"]].set_visible(False)
    ax_market.spines[["left", "bottom"]].set_color(annotation_color)
    ax_market.spines[["left", "bottom"]].set_linewidth(1.2)

    # Show equilibrium prices and quantities instead of numerical ticks.
    ax_market.set_xticks([])
    ax_market.set_yticks([])

    fig_market.tight_layout(pad=2)
    fig_market
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What would an ordinary regression estimate?

    Suppose we observe prices and quantities from several market periods and attempt to estimate the demand relationship using ordinary least squares:

    \[
    Q_i=\beta_0+\beta_1P_i+\varepsilon_i.
    \]

    Since the demand function is \(Q_i=a-bP_i+u_i\), we might expect the estimated coefficient \(\widehat\beta_1\) to be close to \(-b\). However, this reasoning overlooks the fact that the observed prices are determined by market equilibrium.

    Recall that

    \[
    P_i=\frac{a-c+u_i-v_i}{b+d}.
    \]

    Thus, the observed price depends on the demand shock \(u_i\), which also directly affects quantity demanded. The regressor \(P_i\) is consequently correlated with the unobserved part of the demand equation.

    To see what this means for the regression, recall that the population slope coefficient of an ordinary linear regression with an intercept is

    \[
    \beta_1^{\mathrm{OLS}}
    =\frac{\operatorname{Cov}(P,Q)}{\operatorname{Var}(P)}.
    \]

    Substituting the demand equation \(Q=a-bP+u\), we obtain

    \[
    \begin{aligned}
    \beta_1^{\mathrm{OLS}}
    &=\frac{\operatorname{Cov}(P,a-bP+u)}{\operatorname{Var}(P)}\\
    &=-b+\frac{\operatorname{Cov}(P,u)}{\operatorname{Var}(P)}.
    \end{aligned}
    \]

    The first term, \(-b\), is the slope of the demand curve that we would like to estimate. The second term arises because the price and demand shock are correlated. This is an example of *endogeneity*, which can cause ordinary least squares to produce a biased estimate of the causal relationship.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Optimization with feedback

    Consider a shopkeeper trying to set a price for a product under uncertain demand. This is a statistical decision problem. However, it may be unrealistic to assume that the problem can be accurately represented by our earlier formulation:

    \[
    x^*(z)\in\operatorname*{arg\,min}_{x\in\mathcal F}\mathbb E[L(x,Y)\mid Z=z].
    \]

    ???- question "Why might this specification be unrealistic? ☠️"

        Think about why the original formulation may not accurately represent the pricing problem. In particular, how might the decision \(x\) affect the outcome \(Y\)? How should the expected loss be modified?

    Suppose we have recorded two days of sales data.

    | Day | Price chosen | Quantity sold |
    |---|---|---|
    | Quiet day | 5€ | 20 |
    | Busy day | 10€ | 22 |

    Now consider two possible demand scenarios.

    **Demand scenario 1**

    | Day | Demand at 5€ | Demand at 10€ |
    |---|---|---|
    | Quiet | 20 | 20 |
    | Busy | 22 | 22 |

    **Demand scenario 2**

    | Day | Demand at 5€ | Demand at 10€ |
    |---|---|---|
    | Quiet | 20 | 2 |
    | Busy | 40 | 22 |

    If quiet and busy days are equally likely and we must choose one price for both, the revenue-maximizing price is 10€ in scenario 1 but 5€ in scenario 2.

    Notice that both scenarios are consistent with our observed data. However, they describe very different relationships between price and demand.

    In scenario 1, demand does not depend on the price, so the original formulation is appropriate. In scenario 2, demand decreases as the price increases. We cannot distinguish between these scenarios using the observed data alone, because we never observe what would have happened had we chosen a different price, *i.e.* other column is hidden for each row.

    If demand depends on our decision, the optimization problem takes the form

    \[
    x^*(z)\in\operatorname*{arg\,min}_{x\in\mathcal F}\mathbb E[L(x,Y(x))\mid Z=z].
    \]

    Here, \(Y(x)\) denotes the outcome that would occur if we chose \(x\). Instead of simply forecasting demand, we now need to estimate how demand would respond to different prices. For expected revenue maximization, this requires estimating the expected demand \(\mathbb E[Y(x)\mid Z=z]\) for every possible price.

    Such problems are extremely common, particularly when our decisions affect the behavior of other people who are also trying to make optimal decisions.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why this matters for highway maintenance

    A similar problem arises when we use historical traffic observations to estimate the consequences of road maintenance.

    Suppose we have a dataset containing information about when maintenance took place and the congestion observed during those periods. We might be tempted to compare average congestion during maintenance with average congestion when no maintenance was taking place.

    However, maintenance periods are not generally selected at random. Road authorities deliberately schedule work during periods when they expect traffic volumes and congestion to be relatively low. Therefore, the periods with and without maintenance may differ systematically even before any maintenance begins. Additionally, if drivers are aware of the  maintanance times, they may adjust their routes as they see fit. This would also bias our analysis.

    As a consequence, we might observe that congestion is lower during maintenance periods, even if maintenance itself increases congestion.

    Consider the following hypothetical example:

    | Traffic conditions | Average delay without maintenance | Average delay with maintenance |
    |---|---:|---:|
    | Low-traffic hours | 5 minutes | 8 minutes |
    | High-traffic hours | 20 minutes | 23 minutes |

    Suppose the road authority schedules maintenance only during low-traffic hours. The observed data would then contain maintenance periods with an average delay of 8 minutes and periods without maintenance with an average delay of 20 minutes.

    A naive comparison would suggest that maintenance reduces delays by 12 minutes. Yet in this example, maintenance actually increases delays by 3 minutes, regardless of when it takes place.

    The problem is that the comparison mixes two effects: differences in the underlying traffic conditions and the effect of maintenance itself. This is an example of *selection bias*, or more specifically, confounding caused by the non-random timing of maintenance.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Equilibria in traffic

    There is a well-known example of how we can *worsen* traffic congestion by *adding* a new road. This phenomenon is called *Braess' paradox*.

    Consider a road network where two routes connect points \(S\) and \(T\). Each route consists of two road segments. One segment has a constant travel time of 45 minutes, regardless of the number of vehicles using it. The travel time on the other segment depends on traffic volume according to

    \[
    t(f)=\frac{f}{100},
    \]

    where \(f\) denotes the number of vehicles using that particular road segment and \(t(f)\) is the travel time in minutes.

    Suppose 4 000 drivers travel from \(S\) to \(T\) every morning. We assume that the drivers know the travel times on the available roads and choose the route that minimizes their individual travel time. We also assume that the number of drivers is sufficiently large that one driver's decision has a negligible effect on congestion.

    Initially, there are two available routes: \(S\to A\to T\) and \(S\to B\to T\). Because the routes are symmetric, traffic is divided equally between them at equilibrium. Thus, 2 000 drivers use each route, and the travel time is

    \[
    t=\frac{2000}{100}+45=65\text{ minutes}.
    \]

    Neither group of drivers can improve its travel time by switching routes. This is an example of a *Wardrop equilibrium*: no individual driver can reduce their travel time by unilaterally changing routes.

    Now consider the following situation. You are the city's traffic planner, and you are offered an opportunity to build a new road connecting \(A\) and \(B\). For simplicity, suppose that travelling between \(A\) and \(B\) takes zero minutes, regardless of the direction or traffic volume.

    Should you build it?

    Surprisingly, adding this road would make the equilibrium traffic conditions worse. The problem arises because the new road changes the incentives of individual drivers.

    Consider yourself as a driver at point \(S\). You need to reach point \(T\). Which route should you choose?

    There are now four possible routes:

    - \(S\to A\to T\)
    - \(S\to B\to T\)
    - \(S\to A\to B\to T\)
    - \(S\to B\to A\to T\)

    Suppose that traffic initially remains divided equally between the two original routes. Each of those routes still takes 65 minutes. However, the travel time along the new route \(S\to A\to B\to T\) would be approximately

    \[
    t=\frac{2000}{100}+0+\frac{2000}{100}
    =40\text{ minutes}.
    \]

    The other new route, \(S\to B\to A\to T\), would take

    \[
    t=45+0+45=90\text{ minutes}.
    \]

    Naturally, you would prefer the route \(S\to A\to B\to T\).

    Unfortunately, you are not the only driver who notices this opportunity. Other drivers have the same incentive, so traffic begins to move towards the shortcut.

    If all 4 000 drivers choose \(S\to A\to B\to T\), each of the two congestible segments carries 4,000 vehicles. The travel time on this route becomes

    \[
    t=\frac{4000}{100}+0+\frac{4000}{100}
    =80\text{ minutes}.
    \]

    Would you now want to switch to another route?

    If you switched to either of the original routes, you would still encounter one congested segment carrying approximately 4 000 vehicles, followed by a segment with a constant travel time of 45 minutes. Your journey would therefore take

    \[
    t=\frac{4000}{100}+45
    =85\text{ minutes}.
    \]

    Taking the route \(S\to B\to A\to T\) would still take 90 minutes.

    Therefore, the travel times available to an individual driver are

    | Route | Travel time |
    |---|---:|
    | \(S\to A\to T\) | 85 minutes |
    | \(S\to B\to T\) | 85 minutes |
    | \(S\to A\to B\to T\) | 80 minutes |
    | \(S\to B\to A\to T\) | 90 minutes |

    Consequently, no individual driver can improve their travel time by switching away from \(S\to A\to B\to T\). The situation where everyone uses this route is therefore an equilibrium.

    However, this equilibrium is worse than the original one:

    \[
    t_{\text{without shortcut}}=65\text{ minutes},
    \]

    \[
    t_{\text{with shortcut}}=80\text{ minutes}.
    \]

    Adding the new road has increased everyone's travel time by 15 minutes, even though each driver is individually choosing the fastest available route.

    !!! note "What if the shortcut is not instantaneous?"

        The paradox does not require the new road to have zero travel time. Suppose travelling between \(A\) and \(B\) takes \(c\) minutes in either direction.

        If \(0\leq c\leq5\), all drivers use \(S\to A\to B\to T\) at equilibrium, with travel time \(80+c\) minutes.

        For \(5<c<25\), drivers divide themselves between the two original routes and \(S\to A\to B\to T\). The equilibrium travel time is then \(90-c\) minutes, which is still greater than the original 65 minutes.

        The fourth route, \(S\to B\to A\to T\), takes \(90+c\) minutes and is never attractive in these equilibria.

        Thus, the paradox persists whenever \(0\leq c<25\).

    Braess' paradox illustrates an important distinction between individual optimization and collective outcomes. Even though every driver minimizes their own travel time, the resulting equilibrium need not minimize the total travel time of all drivers.

    The phenomenon has also been investigated experimentally. For example, Rapoport et al. (2009) and Morgan et al. (2009)studied how participants choose routes in networks susceptible to Braess' paradox. Further examples and discussion can be found in the [Wikipedia article on Braess' paradox](https://en.wikipedia.org/wiki/Braess%27s_paradox#Examples).

    This example also connects to our earlier discussion of statistical models and decision-making. If we use historical traffic observations to predict the consequences of building a new road, we cannot necessarily assume that drivers will continue choosing the same routes. The new road changes their incentives and, consequently, the equilibrium traffic flows. A prediction based on the old road network may therefore fail to describe what happens after the intervention.
    """)
    return


@app.cell(hide_code=True)
def _(Circle, FancyArrowPatch, FancyBboxPatch, plt):
    # Classic Braess network: 4,000 vehicles, travel times in minutes.
    _traffic = 4_000
    _variable_time = lambda _flow: _flow / 100
    _constant_time = 45
    _shortcut_time = 0

    _without_flow = _traffic / 2
    _without_time = _variable_time(_without_flow) + _constant_time
    _with_time = 2 * _variable_time(_traffic) + _shortcut_time

    # Create the figure.
    _fig_braess, _ax = plt.subplots(figsize=(13.8, 7.7), dpi=150)
    _fig_braess.patch.set_facecolor("#ffffff")
    _ax.set_facecolor("#ffffff")
    _ax.set_xlim(-0.2, 15.4)
    _ax.set_ylim(-3.55, 4.05)
    _ax.axis("off")

    _navy = "#14283e"
    _blue = "#2675d8"
    _blue_soft = "#eaf2fe"
    _orange = "#ed8b2c"
    _gray = "#b7c1cc"
    _muted = "#5c6e7c"


    def _draw_node(_x, _y, _label):
        _ax.add_patch(
            Circle(
                (_x, _y),
                0.27,
                facecolor="white",
                edgecolor=_navy,
                lw=2,
                zorder=10,
            )
        )
        _ax.text(
            _x, _y, _label,
            ha="center",
            va="center",
            color=_navy,
            fontweight="bold",
            fontsize=13,
            zorder=11,
        )


    def _road(
        _p1,
        _p2,
        _active=True,
        _special=False,
        _label="",
        _label_shift=(0, 0),
        _flow_text=None,
        _flow_shift=(0, 0),
    ):
        _color = _orange if _special else _blue if _active else _gray
        _arrowstyle = "<|-|>" if _special else "-|>"
        _lw = 4.3 if _active else 2.0

        _ax.add_patch(
            FancyArrowPatch(
                _p1,
                _p2,
                arrowstyle=_arrowstyle,
                mutation_scale=20 if _active else 14,
                linewidth=_lw,
                color=_color,
                shrinkA=19,
                shrinkB=19,
                zorder=4 if _active else 2,
            )
        )

        _cx = (_p1[0] + _p2[0]) / 2
        _cy = (_p1[1] + _p2[1]) / 2

        if _label:
            _ax.text(
                _cx + _label_shift[0],
                _cy + _label_shift[1],
                _label,
                fontsize=12,
                ha="center",
                va="center",
                color=_navy,
                zorder=12,
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    pad=2.2,
                ),
            )

        if _flow_text:
            _ax.text(
                _cx + _flow_shift[0],
                _cy + _flow_shift[1],
                _flow_text,
                color=_color,
                fontsize=9.6,
                ha="center",
                va="center",
                zorder=13,
            )


    def _draw_network(_offset, _shortcut):
        _S = (_offset + 0.0, 0.0)
        _U = (_offset + 2.1, 1.65)
        _L = (_offset + 2.1, -1.65)
        _T = (_offset + 4.2, 0.0)

        _upper_in = "4,000 veh" if _shortcut else "2,000 veh"
        _lower_out = "4,000 veh" if _shortcut else "2,000 veh"

        _road(
            _S, _U,
            _label=r"$t=f/100$",
            _label_shift=(-0.18, 0.33),
            _flow_text=_upper_in,
            _flow_shift=(-0.34, -0.28),
        )

        _road(
            _U, _T,
            _active=not _shortcut,
            _label=r"$t=45$",
            _label_shift=(0.12, 0.33),
            _flow_text=None if _shortcut else "2,000 veh",
            _flow_shift=(0.34, -0.26),
        )

        _road(
            _S, _L,
            _active=not _shortcut,
            _label=r"$t=45$",
            _label_shift=(-0.15, -0.33),
            _flow_text=None if _shortcut else "2,000 veh",
            _flow_shift=(-0.35, 0.28),
        )

        _road(
            _L, _T,
            _label=r"$t=f/100$",
            _label_shift=(0.15, -0.33),
            _flow_text=_lower_out,
            _flow_shift=(0.38, 0.28),
        )

        if _shortcut:
            _road(
                _U, _L,
                _special=True,
                _label=r"$t=0$",
                _label_shift=(0.67, -0.07),
                _flow_text="4,000 veh",
                _flow_shift=(-0.70, 0.18),
            )

        for _p, _label in (
            (_S, "S"),
            (_U, "A"),
            (_L, "B"),
            (_T, "T"),
        ):
            _draw_node(*_p, _label)


    # Draw the two networks.
    _draw_network(0.65, _shortcut=False)
    _draw_network(9.15, _shortcut=True)

    _ax.text(
        2.75, 2.92,
        "WITHOUT THE SHORTCUT",
        color=_navy,
        fontsize=15,
        fontweight="bold",
        ha="center",
    )
    _ax.text(
        11.25, 2.92,
        "WITH THE SHORTCUT",
        color=_navy,
        fontsize=15,
        fontweight="bold",
        ha="center",
    )
    _ax.text(
        2.75, 2.48,
        "Two routes share the traffic",
        color=_muted,
        fontsize=11,
        ha="center",
    )
    _ax.text(
        11.25, 2.48,
        "All drivers choose S → A → B → T",
        color=_muted,
        fontsize=11,
        ha="center",
    )

    # Equilibrium travel times.
    for _cx, _value, _expression, _face, _edge in [
        (
            2.75,
            f"{_without_time:.0f} min",
            "2,000 / 100 + 45",
            _blue_soft,
            _blue,
        ),
        (
            11.25,
            f"{_with_time:.0f} min",
            "4,000 / 100 + 0 + 4,000 / 100",
            "#fff3e7",
            _orange,
        ),
    ]:
        _w, _h = 4.55, 1.00

        _ax.add_patch(
            FancyBboxPatch(
                (_cx - _w / 2, -3.30),
                _w,
                _h,
                boxstyle="round,pad=0.08,rounding_size=0.18",
                linewidth=0,
                facecolor=_face,
                zorder=1,
            )
        )

        _ax.text(
            _cx, -2.57, _value,
            ha="center",
            va="center",
            color=_edge,
            fontsize=19,
            fontweight="bold",
        )
        _ax.text(
            _cx, -2.98, _expression,
            ha="center",
            va="center",
            color=_navy,
            fontsize=10.4,
        )

    # Comparison of travel times.
    _time_increase = _with_time - _without_time
    _percentage_increase = 100 * _time_increase / _without_time

    _ax.text(
        7.05, -2.72,
        f"+{_time_increase:.0f} min",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#c35a1a",
    )
    _ax.text(
        7.05, -3.12,
        f"(+{_percentage_increase:.1f}%)",
        ha="center",
        va="center",
        fontsize=11,
        color=_muted,
    )

    _fig_braess.suptitle(
        "Braess' paradox: an extra road can make everyone slower",
        fontsize=19,
        fontweight="bold",
        color=_navy,
        x=0.51,
        y=0.98,
    )

    _fig_braess.text(
        0.52, 0.922,
        "4,000 drivers  ·  Each chooses the shortest available route"
        "  ·  Link times depend on their own flow",
        ha="center",
        color=_muted,
        fontsize=11,
    )

    _fig_braess.text(
        0.51, 0.038,
        "Wardrop equilibrium: no individual driver can improve "
        "travel time by changing routes alone.",
        ha="center",
        fontsize=10.5,
        color=_muted,
    )

    _fig_braess
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- question "Compute the equilibrium for \(5<c<25\)"

        Compute the number of drivers \(f\) choosing each route for \(5<c<25\). You should write the number of drivers as function of c \(f(c)\), which allows you to calculate times.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### The causal effect of maintenance

    We can formalize the distinction between the forecasting problems and causal inference problems using potential outcomes. Let \(C_t(1)\) denote the congestion that would occur during period \(t\) if maintenance were carried out, and let \(C_t(0)\) denote congestion during the same period if maintenance were not carried out. In our previous notation \(C_t(0)\) corresponds to the column "Average delay without maintenance" and \(C_t(1)\) "Average delay with maintenance" in the traffic condition table.

    The causal effect of maintenance during period \(t\) is

    \[
    \tau_t=C_t(1)-C_t(0).
    \]

    If congestion is measured as average delay, a positive value of \(\tau_t\) means that maintenance increases delays.

    The fundamental difficulty is that we cannot directly observe both outcomes for the same period under the same circumstances. We observe either \(C_t(1)\) or \(C_t(0)\), depending on whether maintenance actually took place.

    Let \(M_t\in\{0,1\}\) indicate whether maintenance was carried out. The average difference observed in historical data is

    \[
    \mathbb E[C_t\mid M_t=1]
    -
    \mathbb E[C_t\mid M_t=0].
    \]

    This is generally not equal to the average causal effect

    \[
    \mathbb E[C_t(1)-C_t(0)].
    \]

    For example, the observed difference may be negative because maintenance is preferentially scheduled during quiet periods, even when the actual causal effect of maintenance is positive.

    To estimate the causal effect credibly, we would need additional assumptions or a research design that provides a suitable comparison. Possibilities include a randomized scheduling experiment, a credible natural experiment, or observational comparisons in which the relevant factors determining maintenance timing are adequately controlled for.
    """)
    return


@app.cell(hide_code=True)
def _(mo):

    _img = mo.image(
        src="content/Media/controlling_for_party.jpg",
        width=600,
    )

    mo.md(f"""
    !!! note "Causality and control"

        It is a relatively common misconception that controlling for additional variables automatically brings us closer to identifying a causal relationship. This is not generally true. In some situations, controlling for appropriately selected variables allows us to identify a causal effect, even using an ordinary linear regression model. In other situations, however, including additional control variables can introduce bias or remove part of the causal effect we are interested in estimating.

        This distinction is particularly important when deciding which variables should be included in a statistical model. One class of variables that are inappropriate to control for in a particular causal analysis are sometimes called *bad controls*.

        One recent and controversial example comes from the US Supreme Court decision in [*Louisiana v. Callais* (2026)](https://www.law.cornell.edu/supremecourt/text/24-109_2026-04-29). The case concerned congressional redistricting and the interpretation of Section 2 of the Voting Rights Act, which prohibits voting practices that discriminate on the basis of race. The Court substantially changed the requirements for demonstrating racial vote dilution.

        In the majority opinion, Justice Samuel Alito argued that evidence showing that Black and White voters consistently supported different candidates was insufficient because "*their analysis did not control for partisan preferences*" (608 U.S. ___, 2026).

        At first, controlling for party affiliation might sound like a reasonable way to isolate the relationship between race and voting preferences. However, this reasoning has been criticized from a causal-inference perspective. In particular, party affiliation may itself be influenced by racial identity and the social experiences associated with it.

        Consider the following causal relationship:

        {_img}

        **Figure** Party affiliation as a potential mediator between race and voting preferences. Source: [G. Elliott Morris (2026)](https://www.gelliottmorris.com/p/2026-05-08-simple-math-error-scotus-callais-vra).

        In this example, party affiliation is a *mediator*: it lies on a causal pathway between racialized social experiences and voting preferences. If our objective is to understand the overall relationship, controlling for party affiliation may remove an important part of the effect we want to study.

        This does not mean that controlling for party affiliation is necessarily incorrect for every research question. For example, studying voting differences within political parties is a different question from studying overall racial polarization. The statistical problem is that these two analyses estimate different quantities, and the choice of controls must reflect the question we are trying to answer.

        Were you ever to rise in a position of a judge in a supreme court of any country, I hope you keep this example in mind when making causal claims about statistical analyses.

        Similar problems arise when studying gender differences in wages. It is sometimes argued that an analysis of the gender pay gap should control for occupation, seniority, and job level.

        Such controls can be useful when studying wage differences between employees performing comparable work. However, if occupational choices or promotion opportunities are themselves influenced by discrimination, controlling for them may remove an important part of the overall gender-related wage disparity.

        An additional problem can arise when both ability and gender influence the probability of reaching a particular position. Suppose that a firm discriminates against women in promotions, so women must, on average, demonstrate higher ability than men to reach the same senior position.

        Among employees who have reached that position, women may consequently have higher average ability. If wages also depend positively on ability, a comparison restricted to that job level could even show higher average wages among women, despite the existence of discrimination in promotions.

        This is an example of *selection bias*. More specifically, conditioning on a job level influenced by both ability and gender can produce *collider bias*: a statistical association between gender and ability may arise within the selected group even if no such association exists in the underlying population.

        A related issue attracted public attention in 2019, when Google's internal pay-equity analysis found that male Level 4 software engineers received less discretionary compensation than female engineers in the same job category ([Schwartz, 2019](https://www.kpbs.org/news/2019/03/05/google-pay-study-finds-it-underpaid-men-for-some)).

        This finding did not necessarily mean that men were disadvantaged in Google's overall employment structure. A comparison within a particular job level does not tell us whether hiring, promotion, or job-level assignments are equitable. Google itself acknowledged the need to examine these broader processes.

        This example, or related questions, are also relevant for the management of many organizations. However, it can be even counterproductive if the analysis is not done and interpreted carefully (Frake, J., et al., 2024).

        These examples illustrate why the selection of control variables should be based on an understanding of the underlying causal relationships, rather than simply including as many variables as possible.

        There are many other pitfalls in causal inference. Consequently, it is important to establish whether our decision-making problem requires causal estimates or whether accurate predictions are sufficient. A statistical model can be useful for forecasting without identifying any causal effects.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### What does our optimization model actually estimate?

    In our highway maintenance example, the statistical model predicts traffic volumes under the conditions represented by the historical data. The MILP then schedules maintenance during periods with relatively low predicted traffic volumes.

    This provides a reasonable starting point for reducing the number of vehicles exposed to roadworks. However, it does not estimate the additional congestion caused by maintenance. It remains our responsibility as an analyst to decide whether this is something we can trust.

    Indeed, a lane closure may reduce the observed number of vehicles passing a traffic counter because some drivers change their routes or departure times. A lower observed traffic volume therefore does not necessarily imply that maintenance has reduced congestion or improved traffic conditions.

    A more complete decision model could instead minimize the expected additional delay caused by maintenance:

    \[
    \min_{x\in\mathcal F}
    \sum_t
    \mathbb E[C_t(1)-C_t(0)\mid Z_t]x_t,
    \]

    where \(x_t=1\) indicates that maintenance is scheduled during period \(t\), and \(Z_t\) contains information available when the scheduling decision is made. This formulation assumes that the expected effects of different maintenance periods can be added together.

    The statistical coefficients in this formulation are conditional causal effects, not ordinary traffic-volume predictions. Estimating them would require information beyond the historical traffic-volume dataset used in this lecture. Having experimental data for the whole road network would be close to impossible, and developing this kind of estimands would usually be done using simulation methods. There exists in both open source software like [SUMO](https://eclipse.dev/sumo/) and [MATSim](https://matsim.org/), as well as proprietary programs like products by [PTV](https://www.ptvgroup.com/en), [Aimsum](https://www.aimsun.com/?gad_source=1&gad_campaignid=20009763308&gbraid=0AAAAAD-qOVMT04QCyqViUMtYUEKVbImBK&gclid=Cj0KCQiA2rTYBhDKARIsAG12UanMZg139qzyJqXCHRwO3--Mp-GyN6XgSYzafr1n0bTcC58VC_pcIKoaAh-PEALw_wcB) or [TransCAD](https://www.caliper.com/transcad/default.htm?srsltid=AY6E960zOIgAkQr3BdDdiQ2mu90y5gr4LDYghC5CV3rwOE08HgDSsctB) to achieve this.

    !!! note "Prediction and intervention"

        - A predictive model estimates what outcomes are expected under the conditions represented by the available observations.
        - A causal model estimates how those outcomes would change if we implemented a particular intervention.
        - An optimization model requires the statistical quantities that correspond to its intended objective. Whether these are predictions or causal effects depends on the decision being modelled.

        Our present maintenance MILP minimizes expected traffic exposure during selected maintenance windows. It does not claim to minimize the additional congestion caused by roadworks.

    ???- question "Does maintenance reduce congestion? ☠️☠️"

        Suppose historical data show that average traffic delays are smaller during road maintenance than during periods without maintenance. Does this imply that maintenance reduces congestion?

        Explain why the timing of maintenance might create a misleading statistical relationship. How could the analysis be improved if the objective were to estimate the additional delay caused by a lane closure?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    !!! note "What can be inferred from historical road traffic?"
        - A predictive model can estimate the traffic volume that would normally be expected during a proposed maintenance period.
        - A causal model would be needed to estimate how a lane closure changes traffic, travel time, safety, or emissions.
        - Our scheduling objective uses observed normal traffic as a proxy for the number of vehicles potentially affected. It is not an estimate of additional congestion costs caused by maintenance.

    ???- question "Prediction versus intervention ☠️☠️☠️"
        Suppose roads with more maintenance also have greater observed congestion. Explain why this association does not prove that maintenance causes the entire congestion difference. What additional study design or data would help estimate the causal effect of closing a lane?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Information available before a decision

    Suppose the maintenance schedule for the coming week is finalized at 00:00 on Monday, before any of that week's traffic is observed. The day of the week, hour, calendar date, and publicly known holidays are known, as are traffic counts from earlier weeks. Traffic and weather during the upcoming maintenance periods are not yet observed. This Monday decision time is assumed consistently throughout the forecasting and scheduling exercise. It is important to keep these constraints in mind while training or choosing the model.

    | Variable | Available before scheduling? | Use in this chapter |
    |---|---|---|
    | Day, hour, month | Yes | Main forecast predictors |
    | Known public holidays | Yes | Main forecast predictor |
    | Earlier observed traffic volumes | Yes | Model fitting and historical lag predictors |
    | Weather observed during the maintenance hour | No | Excluded from operational forecasting |
    | Actual traffic in the scheduled hour | No | Held-out outcome for evaluation |

    Including actual weather from the future could reduce prediction error in a retrospective analysis, but it would introduce information unavailable when the schedule was chosen. Weather forecasts could be legitimate inputs if archived forecasts for each decision date were available; we are not including those to our analysis.

    We will use calendar information and lagged traffic observations from previous weeks. The lagged variables are constructed by matching earlier timestamps, not by using the previous row, and they are available by Monday at 00:00. We exclude realized weather and traffic from the week being scheduled, even if adding them would improve retrospective predictions.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Case study: Interstate 94 traffic volumes

    We use the [Metro Interstate Traffic Volume dataset](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) from the UCI Machine Learning Repository. It reports hourly westbound traffic volume at Minnesota Department of Transportation automatic traffic recorder station 301, between Minneapolis and Saint Paul, over 2012–2018. The original file contains 48 204 rows, with calendar, holiday, and weather variables. The dataset was donated by John Hogue (2019), [DOI: 10.24432/C5X60B](https://doi.org/10.24432/C5X60B), under CC BY 4.0.

    This is a single monitored direction of a single roadway, not a traffic network. The observations can be used to assess schedules based on westbound traffic exposure. They cannot identify network-wide diversion or delay impacts.

    The source includes multiple rows for some timestamps, associated with different weather descriptions. We collapse these to one hourly traffic observation and keep the median traffic count if a timestamp has conflicting values. Some hours are absent. Neither duplicate rows nor absent hours should be interpreted as additional vehicles or zero traffic.

    The following cell downloads the original observations directly from UCI.
    """)
    return


@app.cell
def _(fetch_ucirepo, pd):
    traffic_dataset = fetch_ucirepo(id=492)
    raw_traffic = traffic_dataset.data.features.copy()
    raw_traffic["traffic_volume"] = (
        traffic_dataset.data.targets["traffic_volume"].to_numpy().reshape(-1)
    )
    raw_traffic["date_time"] = pd.to_datetime(raw_traffic["date_time"])
    raw_traffic = raw_traffic.sort_values("date_time").reset_index(drop=True)
    return (raw_traffic,)


@app.cell
def _(USFederalHolidayCalendar, np, pd, raw_traffic):
    # Keep one observation per timestamp.
    duplicate_timestamp_rows = len(raw_traffic) - raw_traffic["date_time"].nunique()
    conflicting_timestamp_counts = int(
        (raw_traffic.groupby("date_time")["traffic_volume"].nunique() > 1).sum()
    )
    traffic = (
        raw_traffic.groupby("date_time", as_index=False)
        .agg(traffic_volume=("traffic_volume", "median"))
        .sort_values("date_time")
        .reset_index(drop=True)
    )

    all_calendar_hours = pd.date_range(
        traffic["date_time"].min(), traffic["date_time"].max(), freq="h"
    )
    missing_recorded_hours = len(all_calendar_hours) - len(traffic)

    # Calendar features
    traffic["hour"] = traffic["date_time"].dt.hour
    traffic["weekday"] = traffic["date_time"].dt.day_of_week
    traffic["month"] = traffic["date_time"].dt.month
    traffic["is_weekend"] = (traffic["weekday"] >= 5).astype(int)
    traffic["hour_sin"] = np.sin(2 * np.pi * traffic["hour"] / 24)
    traffic["hour_cos"] = np.cos(2 * np.pi * traffic["hour"] / 24)
    traffic["season_sin"] = np.sin(
        2 * np.pi * traffic["date_time"].dt.day_of_year / 365.25
    )
    traffic["season_cos"] = np.cos(
        2 * np.pi * traffic["date_time"].dt.day_of_year / 365.25
    )

    federal_holidays = USFederalHolidayCalendar().holidays(
        start=traffic["date_time"].min().normalize(),
        end=traffic["date_time"].max().normalize(),
    )
    traffic["federal_holiday"] = (
        traffic["date_time"].dt.normalize().isin(federal_holidays).astype(int)
    )

    calendar_features = [
        "hour", "weekday", "month", "is_weekend", "federal_holiday",
        "hour_sin", "hour_cos", "season_sin", "season_cos",
    ]

    # At 00:00 on Monday, all observations from the previous week are known.
    # Exact timestamp lookups avoid the error of shifting by a number of rows
    # when the source contains missing hours.
    known_hourly_volumes = traffic.set_index("date_time")["traffic_volume"]
    for lag_weeks in (1, 2, 4):
        traffic[f"traffic_{lag_weeks}w_ago"] = known_hourly_volumes.reindex(
            traffic["date_time"] - pd.Timedelta(weeks=lag_weeks)
        ).to_numpy()

    past_four_same_hours = pd.DataFrame({
        f"week_{past_week}": known_hourly_volumes.reindex(
            traffic["date_time"] - pd.Timedelta(weeks=past_week)
        ).to_numpy()
        for past_week in (1, 2, 3, 4)
    })
    traffic["same_hour_previous_4w_mean"] = (
        past_four_same_hours.mean(axis=1).to_numpy()
    )

    # The complete previous occurrence of this weekday, not a future
    # day's mean from the week we are attempting to schedule.
    historical_days = known_hourly_volumes.resample("D").agg(["mean", "count"])
    historical_days.loc[historical_days["count"] < 18, "mean"] = np.nan
    traffic["previous_week_same_day_mean"] = historical_days["mean"].reindex(
        (traffic["date_time"] - pd.Timedelta(days=7)).dt.normalize()
    ).to_numpy()

    # Previous complete calendar week's mean, identical for all forecast
    # hours within the coming week. Incomplete historical weeks are missing.
    traffic["week_start"] = (
        traffic["date_time"].dt.normalize()
        - pd.to_timedelta(traffic["date_time"].dt.day_of_week, unit="D")
    )
    historical_weeks = traffic.groupby("week_start")["traffic_volume"].agg(
        ["mean", "count"]
    )
    historical_weeks.loc[historical_weeks["count"] < 120, "mean"] = np.nan
    traffic["previous_week_mean"] = historical_weeks["mean"].reindex(
        traffic["week_start"] - pd.Timedelta(weeks=1)
    ).to_numpy()

    lag_feature_groups = {
        "Calendar only": [],
        "Previous week": [
            "traffic_1w_ago", "previous_week_same_day_mean",
            "previous_week_mean",
        ],
        "Previous four weeks": [
            "traffic_1w_ago", "traffic_2w_ago", "traffic_4w_ago",
            "same_hour_previous_4w_mean", "previous_week_same_day_mean",
            "previous_week_mean",
        ],
    }
    lag_features = lag_feature_groups["Previous four weeks"]
    forecast_features = [*calendar_features, *lag_features]
    assert traffic["date_time"].is_unique
    assert traffic["traffic_volume"].notna().all()
    return (
        calendar_features,
        conflicting_timestamp_counts,
        duplicate_timestamp_rows,
        forecast_features,
        lag_feature_groups,
        missing_recorded_hours,
        traffic,
    )


@app.cell(hide_code=True)
def _(
    conflicting_timestamp_counts,
    duplicate_timestamp_rows,
    missing_recorded_hours,
    mo,
    pd,
    raw_traffic,
    traffic,
):
    traffic_summary = pd.DataFrame({
        "Statistic": [
            "Original dataset rows", "Unique hourly observations",
            "Duplicate timestamp rows removed", "Timestamps with conflicting counts",
            "Hours absent from complete timestamp sequence",
            "First observation", "Last observation",
            "Median vehicles per hour", "Mean vehicles per hour",
        ],
        "Value": [
            len(raw_traffic), len(traffic), duplicate_timestamp_rows,
            conflicting_timestamp_counts, missing_recorded_hours,
            str(traffic["date_time"].min()),
            str(traffic["date_time"].max()),
            round(traffic["traffic_volume"].median()),
            round(traffic["traffic_volume"].mean()),
        ],
    })
    mo.vstack([
        mo.md("### Coverage and quality of the recorded traffic data"),
        traffic_summary,
    ])
    return


@app.cell(hide_code=True)
def _(plt, traffic):
    weekday_hour_profile = (
        traffic.groupby(["weekday", "hour"])["traffic_volume"].mean()
        .unstack("hour")
    )
    fig_patterns, (ax_weekly, ax_series) = plt.subplots(1, 2, figsize=(12, 4.1))
    profile_image = ax_weekly.imshow(weekday_hour_profile.to_numpy(),
                                     aspect="auto", cmap="viridis")
    ax_weekly.set(yticks=range(7),
                  yticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                  xticks=range(0,24,3), xlabel="Hour of day", title="Mean traffic by hour and weekday")
    fig_patterns.colorbar(profile_image, ax=ax_weekly, label="Vehicles / hour")
    plot_period = traffic.loc[
        (traffic["date_time"] >= "2018-04-01")
        & (traffic["date_time"] < "2018-04-15")
    ]
    ax_series.plot(plot_period["date_time"], plot_period["traffic_volume"],
                   linewidth=1.0)
    ax_series.set(xlabel="Date", ylabel="Vehicles / hour",
                  title="Example observed two-week period")
    ax_series.tick_params(axis="x", rotation=30)
    fig_patterns.tight_layout()
    fig_patterns
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The data show strong hourly and weekly patterns. Forecasting with calendar information is therefore plausible, and previous weeks' traffic may capture changes in demand not explained by the calendar. We will compare a seasonal average, a previous-week benchmark, and models that can combine calendar with past traffic.

    You can take a look at the above code to see how each variable is constructted. If you try to change or add variables, you should note that the lags are constructed by explicitly choosing the dates. As the dataset contains some missing rows *i.e.*, missing time points, creating lags based on the row count would result in wrong result.

    There is an important restriction: a missing hourly count does not mean that zero vehicles passed. In the scheduling experiment, we will accept a week only when *every hour needed to evaluate every allowed maintenance window* is present. This requirement is independent of whether the traffic volumes themselves are high or low.

    ???- question "What does an observed traffic count measure? ☠️"
        Suppose a 4-hour period has observed traffic volumes of 4 500, 4 000, 3 200, and 2 500 vehicles per hour. How many vehicle passages occurred during the period? Does this number tell us how many minutes of congestion delay a maintenance closure would cause?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Validation when observations are dependent

    Hourly traffic observations are not independent draws from an unchanged distribution. Consecutive hours share commute patterns and weather, and there may be long-term changes in road use. A random split of individual hours therefore gives an unrealistic picture of forecasting future traffic.

    We use two chronological data partitions:

    - **Development data (before 2018):** used to train models, tune hyperparameters, compare all four forecasting methods, and select the maintenance decision rule. `TimeSeriesSplit` creates several expanding-window training and validation folds within this period.
    - **Test data (2018):** reserved for evaluating the selected method on later observations.

    In each cross-validation fold, models are fitted using earlier observations and evaluated on a later period. After choosing the models and decision rule, the selected model configuration is fitted using all development observations before the 2018 test.

    !!! definition "Chronological cross-validation"
        Chronological cross-validation estimates how a forecasting procedure performs on observations that occur *after* its training data. For weekly maintenance decisions, all predictors must be available by Monday at 00:00, before the traffic for that week is observed.

    The same folds are used here for hyperparameter tuning and method comparison. This is convenient for teaching, but the CV performance of the selected configuration may be somewhat optimistic because we chose its settings using those folds. An untouched later test period is therefore especially important.

    This is related to the validation strategies discussed in [Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881).
    """)
    return


@app.cell
def _(traffic):
    development_traffic = traffic.loc[
        traffic["date_time"] < "2018-01-01"
    ].copy()
    test_traffic = traffic.loc[
        traffic["date_time"] >= "2018-01-01"
    ].copy()
    return development_traffic, test_traffic


@app.cell(hide_code=True)
def _(development_traffic, mo, pd, test_traffic, traffic):
    assert min(len(development_traffic), len(test_traffic)) > 0
    periods_table = pd.DataFrame([
        {
            "Period": "Development (CV)",
            "Start": development_traffic["date_time"].min(),
            "End": development_traffic["date_time"].max(),
            "Recorded hours": len(development_traffic),
            "Share of total dataset": round(len(development_traffic) / len(traffic), 3),
        },
        {
            "Period": "Test",
            "Start": test_traffic["date_time"].min(),
            "End": test_traffic["date_time"].max(),
            "Recorded hours": len(test_traffic),
            "Share of total dataset": round(len(test_traffic) / len(traffic), 3),
        },
    ])
    mo.vstack([mo.md("### Chronological data partitions"), periods_table])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Forecasting hourly traffic

    We will compare four forecasting methods. The first two are simple and interpretable benchmarks; the other two use regression methods that you may have encountered in their earlier statistics and data science courses.

    1. **Seasonal historical average:** predict traffic using the historical mean for that weekday and hour.
    2. **Previous week:** use the count from the same hour one week earlier, falling back on the seasonal average if it is missing.
    3. **Ridge regression:** combine calendar terms and selected historical traffic features through a regularized linear regression.
    4. **Random forest regression:** allow nonlinear relationships and interactions among calendar and selected historical features.

    All methods predict traffic in vehicles per hour. For our linear scheduling objective, the conditional mean of traffic is the relevant forecasting target. We assess the models using mean absolute error (MAE), which is easy to interpret in vehicles per hour; choosing MAE for validation does not imply that the forest and ridge estimators are conditional-median estimators.

    ### Historical information and feature selection

    For an hour \(t\) in the coming week, we consider historical predictors such as \(v_{t-7\,\mathrm{days}}\), \(v_{t-14\,\mathrm{days}}\), and the average volume at the same hour over the preceding four weeks. We also use the mean traffic on the corresponding day of the preceding week and the previous week's overall mean.

    Rather than automatically selecting arbitrary individual columns based on the final test set, we compare three interpretable feature groups: calendar only, calendar plus the previous week's measurements, and calendar plus up to four weeks of history. Both feature-group choice and hyperparameter tuning occur inside `GridSearchCV` with expanding-window `TimeSeriesSplit` folds drawn from the pre-2018 development data. The preprocessing and missing-value imputation are refitted separately in each fold.

    The seasonal average and previous-week same-hour forecast remain untuned benchmarks. We evaluate all four methods on the same chronological CV validation folds, comparing both hourly MAE and maintenance scheduling regret. The 2018 data are kept separate for later evaluation.

    `TimeSeriesSplit` uses the order of observations, not calendar-year boundaries. Missing hours imply that equally sized folds may cover different calendar durations. We set an explicit validation-set size to avoid very small initial training sets and leave a buffer of 168 recorded observations before each validation fold. This buffer is not necessarily 168 calendar hours because the data contain gaps. All historical features use actual timestamps and only past weeks' information. It is valid for a CV validation week to use lagged traffic from an earlier week, even if those observations fall within the CV validation period: those counts would be known at the corresponding Monday scheduling date. The regression models, however, are fitted only on the training portion of each fold.

    We also inspect the difference between training-fold and CV-validation-fold prediction errors for the selected ridge and forest configurations. A large difference may indicate overfitting, but changing traffic patterns or differing difficulty across periods can contribute as well. These are *diagnostic* training-period results, not a second independent performance estimate: the same folds helped select the hyperparameters.

    We use MAE to tune each regression model. The preferred forecasting method for maintenance scheduling is then chosen by mean regret on complete CV-validation weeks; it may differ from the smallest-MAE method. Because the same folds also informed hyperparameter selection, these comparisons are for *model selection*, not an independent performance claim.

    !!! note "Why use a baseline?"
        A complex model should not be assumed useful merely because its test error seems small. A seasonal average may already capture much of the predictable variation. The additional statistical model is worthwhile only if it improves forecasting or decisions in held-out data.
    """)
    return


@app.cell
def _(np, pd):
    def predict_weekly_average(reference_traffic, forecast_hours):
        seasonal_means = reference_traffic.groupby(
            ["weekday", "hour"]
        )["traffic_volume"].mean()
        forecast_keys = pd.MultiIndex.from_frame(
            forecast_hours[["weekday", "hour"]]
        )
        predicted = seasonal_means.reindex(forecast_keys).to_numpy(dtype=float)
        return np.where(
            np.isfinite(predicted), predicted,
            float(reference_traffic["traffic_volume"].mean()),
        )

    return (predict_weekly_average,)


@app.cell
def _(np, predict_weekly_average):
    def predict_last_week(reference_traffic, forecast_hours):
        # Observed traffic before Monday 00:00 of the target week.
        previous_week = forecast_hours["traffic_1w_ago"].to_numpy(dtype=float)
        seasonal_fallback = predict_weekly_average(
            reference_traffic, forecast_hours
        )
        return np.where(
            np.isfinite(previous_week), previous_week, seasonal_fallback
        )

    return (predict_last_week,)


@app.cell
def _(
    ColumnTransformer,
    GridSearchCV,
    OneHotEncoder,
    RandomForestRegressor,
    Ridge,
    SimpleImputer,
    StandardScaler,
    TimeSeriesSplit,
    calendar_features,
    clone,
    development_traffic,
    forecast_features,
    lag_feature_groups,
    make_pipeline,
    pd,
    predict_last_week,
    predict_weekly_average,
):
    assert development_traffic["date_time"].is_monotonic_increasing
    time_cv = TimeSeriesSplit(n_splits=3, test_size=4000, gap=168)
    cv_splits = list(time_cv.split(development_traffic))
    cv_fold_table = pd.DataFrame([
        {
            "Fold": fold_number,
            "CV training from": development_traffic.iloc[train_rows[0]]["date_time"],
            "CV training through": development_traffic.iloc[train_rows[-1]]["date_time"],
            "CV holdout from": development_traffic.iloc[holdout_rows[0]]["date_time"],
            "CV holdout through": development_traffic.iloc[holdout_rows[-1]]["date_time"],
            "Training observations": len(train_rows),
            "Holdout observations": len(holdout_rows),
            "Gap (calendar days)": round(
                (development_traffic.iloc[holdout_rows[0]]["date_time"]
                 - development_traffic.iloc[train_rows[-1]]["date_time"])
                / pd.Timedelta(days=1), 1
            ),
        }
        for fold_number, (train_rows, holdout_rows) in enumerate(cv_splits, start=1)
    ])
    first_training_duration = (
        cv_fold_table.iloc[0]["CV training through"]
        - cv_fold_table.iloc[0]["CV training from"]
    )
    if first_training_duration < pd.Timedelta(days=365):
        raise ValueError("The first CV training fold covers less than one year.")

    categorical_features = ["hour", "weekday", "month"]
    numerical_calendar_features = [
        name for name in calendar_features if name not in categorical_features
    ]

    # Select both historical feature groups and hyperparameters within CV.
    ridge_feature_options = []
    forest_feature_options = []
    for history_columns in lag_feature_groups.values():
        ridge_feature_options.append(ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore"),
             categorical_features),
            ("numbers", make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler()
            ), numerical_calendar_features + history_columns),
        ]))
        forest_feature_options.append(ColumnTransformer([
            ("selected", "passthrough", calendar_features + history_columns),
        ]))

    ridge_search = GridSearchCV(
        estimator=make_pipeline(
            ridge_feature_options[0], Ridge(solver="lsqr")
        ),
        param_grid={
            "columntransformer": ridge_feature_options,
            "ridge__alpha": [0.1, 1.0, 100.0],
        },
        scoring="neg_mean_absolute_error",
        cv=time_cv,
        n_jobs=-1,
        return_train_score=True,
        refit=True,
    )
    forest_search = GridSearchCV(
        estimator=make_pipeline(
            forest_feature_options[0],
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=120, random_state=131, n_jobs=1,
            )
        ),
        param_grid={
            "columntransformer": forest_feature_options,
            "randomforestregressor__max_depth": [8, 14],
            "randomforestregressor__min_samples_leaf": [5, 20, 50],
            "randomforestregressor__max_features": [0.7, 1.0],
        },
        scoring="neg_mean_absolute_error",
        cv=time_cv,
        n_jobs=-1,
        return_train_score=True,
        refit=True,
    )

    tuning_X = development_traffic[forecast_features]
    tuning_y = development_traffic["traffic_volume"]
    ridge_search.fit(tuning_X, tuning_y)
    forest_search.fit(tuning_X, tuning_y)
    # With refit=True, these have already been fitted on all development data.
    ridge_traffic_model = ridge_search.best_estimator_
    forest_traffic_model = forest_search.best_estimator_

    ridge_numbers = (
        ridge_traffic_model.named_steps["columntransformer"]
        .transformers_[1][2]
    )
    forest_columns = (
        forest_traffic_model.named_steps["columntransformer"]
        .transformers_[0][2]
    )
    selected_ridge_lags = [
        name for name in ridge_numbers if name not in calendar_features
    ]
    selected_forest_lags = [
        name for name in forest_columns if name not in calendar_features
    ]
    feature_group_lookup = {
        tuple(columns): label for label, columns in lag_feature_groups.items()
    }
    ridge_feature_group = feature_group_lookup[tuple(selected_ridge_lags)]
    forest_feature_group = feature_group_lookup[tuple(selected_forest_lags)]

    tuning_summary = pd.DataFrame([
        {
            "Model": "Ridge",
            "Selected features": ridge_feature_group,
            "Best alpha": ridge_search.best_params_["ridge__alpha"],
            "Maximum tree depth": "–",
            "Minimum leaf size": "–",
            "Features per split": "–",
            "Mean chronological-CV MAE": -ridge_search.best_score_,
        },
        {
            "Model": "Random forest",
            "Selected features": forest_feature_group,
            "Best alpha": "–",
            "Maximum tree depth": str(forest_search.best_params_[
                "randomforestregressor__max_depth"
            ]),
            "Minimum leaf size": forest_search.best_params_[
                "randomforestregressor__min_samples_leaf"
            ],
            "Features per split": forest_search.best_params_[
                "randomforestregressor__max_features"
            ],
            "Mean chronological-CV MAE": -forest_search.best_score_,
        },
    ])
    cv_generalization_table = pd.DataFrame([
        {
            "Model": label,
            "Fold": fold_i + 1,
            "Training MAE": -float(
                search.cv_results_[f"split{fold_i}_train_score"][search.best_index_]
            ),
            "CV holdout MAE": -float(
                search.cv_results_[f"split{fold_i}_test_score"][search.best_index_]
            ),
        }
        for label, search in (("Ridge", ridge_search), ("Random forest", forest_search))
        for fold_i in range(time_cv.n_splits)
    ])
    cv_generalization_table["Holdout minus training MAE"] = (
        cv_generalization_table["CV holdout MAE"]
        - cv_generalization_table["Training MAE"]
    )

    model_columns = {
        "Seasonal average": "forecast_seasonal",
        "Previous week": "forecast_last_week",
        "Ridge": "forecast_ridge",
        "Random forest": "forecast_forest",
    }

    # Produce out-of-fold predictions for ALL four methods on the SAME rows.
    # Each benchmark uses only its fold's training period as a reference.
    # The regression settings were selected by CV, so the resulting scores
    # are useful for method selection but are not independent of that tuning.
    cv_prediction_parts = []
    for fold_number, (train_rows, holdout_rows) in enumerate(cv_splits, start=1):
        fold_train = development_traffic.iloc[train_rows]
        fold_holdout = development_traffic.iloc[holdout_rows]
        fold_predictions = fold_holdout[["date_time", "traffic_volume"]].copy()
        fold_predictions["CV fold"] = fold_number
        fold_predictions["forecast_seasonal"] = predict_weekly_average(
            fold_train, fold_holdout
        )
        fold_predictions["forecast_last_week"] = predict_last_week(
            fold_train, fold_holdout
        )
        fold_ridge = clone(ridge_traffic_model).fit(
            fold_train[forecast_features], fold_train["traffic_volume"]
        )
        fold_forest = clone(forest_traffic_model).fit(
            fold_train[forecast_features], fold_train["traffic_volume"]
        )
        fold_predictions["forecast_ridge"] = fold_ridge.predict(
            fold_holdout[forecast_features]
        )
        fold_predictions["forecast_forest"] = fold_forest.predict(
            fold_holdout[forecast_features]
        )
        for column in model_columns.values():
            fold_predictions[column] = fold_predictions[column].clip(lower=0.0)
        cv_prediction_parts.append(fold_predictions)

    cv_predictions = pd.concat(cv_prediction_parts, ignore_index=True)
    cv_predictions = cv_predictions.sort_values("date_time").reset_index(drop=True)
    assert cv_predictions["date_time"].is_unique
    return (
        cv_fold_table,
        cv_generalization_table,
        cv_predictions,
        forest_traffic_model,
        model_columns,
        ridge_traffic_model,
        tuning_summary,
    )


@app.cell(hide_code=True)
def _(cv_fold_table, cv_generalization_table, mo, tuning_summary):
    mo.vstack([
        mo.md("### Expanding-window cross-validation with TimeSeriesSplit"),
        cv_fold_table,
        mo.md(
            "All holdout folds are drawn from the pre-2018 development data. "
            "The 7 day-observation gap corresponds to different elapsed durations "
            "when hours are missing."
        ),
        mo.md("### Selected feature groups and model hyperparameters"),
        tuning_summary.round(1),
        mo.md("### Training versus CV holdout: overfitting diagnostic"),
        cv_generalization_table.round(1),
        mo.md(
            "A large holdout-minus-training MAE may indicate overfitting, "
            "although temporal change can also contribute. These scores are "
            "diagnostics for the CV-selected settings, not independent estimates."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(cv_predictions, mean_absolute_error, mo, model_columns, np, pd):
    candidate_hour_mask = cv_predictions["date_time"].dt.hour.between(9, 18)
    cv_errors = pd.DataFrame([
        {
            "Model": method_name,
            "CV MAE (vehicles/hour)": mean_absolute_error(
                cv_predictions["traffic_volume"], cv_predictions[column]
            ),
            "CV MAE for eligible hours (vehicles/hour)": mean_absolute_error(
                cv_predictions.loc[candidate_hour_mask, "traffic_volume"],
                cv_predictions.loc[candidate_hour_mask, column],
            ),
            "CV RMSE (vehicles/hour)": np.sqrt(np.mean(
                (cv_predictions["traffic_volume"] - cv_predictions[column]) ** 2
            )),
        }
        for method_name, column in model_columns.items()
    ]).sort_values("CV MAE (vehicles/hour)").reset_index(drop=True)
    forecast_mae_choice = cv_errors.iloc[0]["Model"]
    mo.vstack([
        mo.md("### Forecasting performance on the CV holdout folds"),
        cv_errors.round(1),
        mo.md(
            "These MAEs combine the three chronological CV holdout folds. "
            "Every method is evaluated on the same hours, and its predictions "
            "use only the training portion of each fold. Eligible hours are "
            "09:00–18:00."
        ),
        mo.md(
            f"The smallest CV MAE belongs to **{forecast_mae_choice}**. "
            "Ridge and random forest settings were also selected using these "
            "folds, so this is a model-selection comparison, not an independent "
            "performance estimate. The 2018 test data have not been used."
        ),
    ])
    return cv_errors, forecast_mae_choice


@app.cell(hide_code=True)
def _(cv_predictions, model_columns, pd, plt):
    # Select an illustrative week entirely inside the first CV holdout fold.
    _cv_fold = cv_predictions["CV fold"].min()

    _cv_fold_data = cv_predictions.loc[
        cv_predictions["CV fold"] == _cv_fold
    ]

    # Choose the first Monday after the fold begins.
    _cv_first_time = _cv_fold_data["date_time"].min()
    _cv_plot_monday = (
        _cv_first_time.normalize()
        + pd.Timedelta(days=7 - _cv_first_time.day_of_week)
    )

    _cv_plot_rows = _cv_fold_data.loc[
        (_cv_fold_data["date_time"] >= _cv_plot_monday)
        & (
            _cv_fold_data["date_time"]
            < _cv_plot_monday + pd.Timedelta(days=7)
        )
    ]

    _fig_forecasts, _ax_forecasts = plt.subplots(figsize=(10.8, 4.1))

    _ax_forecasts.plot(
        _cv_plot_rows["date_time"],
        _cv_plot_rows["traffic_volume"],
        label="Observed",
        linewidth=1.9,
    )

    for _forecast_method, _forecast_col in model_columns.items():
        _ax_forecasts.plot(
            _cv_plot_rows["date_time"],
            _cv_plot_rows[_forecast_col],
            label=_forecast_method,
            alpha=0.85,
            linewidth=1.0,
        )

    _ax_forecasts.set(
        xlabel="Date",
        ylabel="Vehicles per hour",
        title="Actual and predicted traffic in one CV holdout week",
    )
    _ax_forecasts.tick_params(axis="x", rotation=25)
    _ax_forecasts.legend(ncol=2, fontsize=8)
    _ax_forecasts.grid(alpha=0.15)

    _fig_forecasts.tight_layout()
    _fig_forecasts
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Prediction error is not decision loss

    The cross-validation MAE is

    \[
    \operatorname{MAE}=
    \frac1n\sum_{t=1}^n |v_t-\widehat v_t|.
    \]

    It measures typical absolute forecasting error at individual hours. But our management problem chooses *sets of maintenance windows*. Errors in hours that are never candidates for maintenance might inflate MAE without affecting any decision. Conversely, a small error in ranking two nearly equally attractive maintenance windows can change the chosen schedule.

    We should therefore evaluate both the forecasting metric and the objective value of the schedule chosen using the forecasts.

    ???- question "Forecast accuracy and the chosen schedule ☠️☠️"
        Suppose two potential maintenance windows have forecast traffic totals of 11 000 and 11 200 vehicles. The corresponding actual totals are 12 000 and 9 000. Which window is selected using the forecast? What would a decision-maker with perfect advance knowledge choose, and how much greater is the realized traffic exposure from the forecast-based decision?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A mixed-integer model for weekly maintenance

    Consider a maintenance authority that needs to schedule three four-hour shifts each week on the monitored westbound road. A shift may start at 09:00, 11:00, 13:00, or 15:00 on any day. For simplicity, at most one shift can occur per day, and the crew requires at least one full day without a scheduled shift between workdays.

    These are illustrative planning assumptions, not observed contractual rules. They are chosen to make the trade-off between candidate times explicit.

    Let \(D=\{0,\ldots,6\}\) index days (Monday to Sunday), and let \(S=\{9,11,13,15\}\) denote allowed starting hours. Let \(\widehat v_{dh}\) be the predicted number of westbound vehicle passages in hour \(h\) of day \(d\). The predicted number of passages within the four-hour window beginning at \(s\) is

    \[
    \widehat c_{ds}=\sum_{h=s}^{s+3}\widehat v_{dh}.
    \]

    Define binary decision variables

    \[
    x_{ds}=\begin{cases}
    1,&\text{if a shift begins at hour }s\text{ on day }d,\\
    0,&\text{otherwise}.
    \end{cases}
    \]

    The weekly MILP is

    \[
    \begin{aligned}
    \min_x\quad &\sum_{d\in D}\sum_{s\in S}\widehat c_{ds}x_{ds}\\
    \text{subject to}\quad
    &\sum_{d\in D}\sum_{s\in S}x_{ds}=3,\\
    &\sum_{s\in S}x_{ds}\leq1 &&\forall d\in D,\\
    &\sum_{s\in S}(x_{ds}+x_{d+1,s})\leq1
    &&d=0,\ldots,5,\\
    &x_{ds}\in\{0,1\}.
    \end{aligned}
    \]

    The first constraint requires exactly three maintenance shifts. The second prevents two shifts on the same day. The third prevents shifts on two consecutive days within the same planning week.

    Notice that the model is linear even when a nonlinear random forest produces the forecasts. The statistical predictions are numerical input coefficients \(\widehat c_{ds}\), not optimization variables.

    !!! note "Interpretation of the objective"
        Summed traffic volume measures *vehicle passages during the proposed work periods*. It is useful for ranking normal-traffic exposure across feasible schedules. It does not measure congestion delays, accident risk, emissions, or economic welfare. Estimating those would require additional data and, potentially, causal information about lane closures.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Defining valid planning weeks

    The permissible windows cover hours 09:00 through 18:00. For a fair ex-post evaluation we require all those hours on all seven days of a planning week to have genuine observed traffic counts. A week is not discarded because its traffic is unexpectedly high or low; it is discarded only if required timestamps are missing.

    To avoid comparing winter and summer, we consider weeks beginning in May, June, July, or August for both CV and testing. We evaluate up to 16 complete weeks from the CV holdouts and up to 16 weeks in 2018. A CV week must lie entirely within one holdout fold, so every hour of that week is predicted using the same fitted models. Selection uses timestamp availability only, never the observed traffic counts. The actual weeks are reported alongside the results.

    This is a seasonally restricted retrospective evaluation, not a random sample of all weeks. The CV holdouts select the scheduling method, and 2018 evaluates it later. The CV weeks may come from more than one year; seasonality, incomplete weeks, and sample size still limit generalization.
    """)
    return


@app.cell
def _(cv_predictions, pd):
    # These are illustrative scheduling rules, not variables learned from data.
    maintenance_starts = (9, 11, 13, 15)
    maintenance_length = 4
    shifts_per_week = 3

    evaluation_week_count = 16
    evaluation_months = (5, 6, 7, 8)

    necessary_hours = sorted({
        hour
        for start in maintenance_starts
        for hour in range(start, start + maintenance_length)
    })


    def complete_maintenance_weeks(hourly_frame, max_weeks=16):
        observed_times = pd.DatetimeIndex(hourly_frame["date_time"])

        min_time = observed_times.min()
        max_time = observed_times.max()

        first_week = (
            min_time.normalize()
            - pd.Timedelta(days=min_time.day_of_week)
        )
        last_week = (
            max_time.normalize()
            - pd.Timedelta(days=max_time.day_of_week)
        )

        valid = []

        for monday in pd.date_range(first_week, last_week, freq="7D"):
            if monday.month not in evaluation_months:
                continue

            required_times = pd.DatetimeIndex([
                monday + pd.Timedelta(days=d, hours=h)
                for d in range(7)
                for h in necessary_hours
            ])

            if required_times.isin(observed_times).all():
                valid.append(monday)

        return valid[:max_weeks]


    # Only use weeks lying entirely within a single CV holdout fold.
    # This ensures that all predictions within a week come from
    # the same fitted forecasting model.
    cv_week_fold_pairs = sorted(
        (monday, int(fold_number))
        for fold_number, fold_frame in cv_predictions.groupby("CV fold")
        for monday in complete_maintenance_weeks(
            fold_frame, evaluation_week_count
        )
    )[:evaluation_week_count]

    cv_weeks = [
        monday for monday, _fold in cv_week_fold_pairs
    ]

    if len(cv_weeks) < 3:
        raise ValueError(
            "Too few complete CV holdout weeks for a useful comparison."
        )
    return (
        complete_maintenance_weeks,
        cv_weeks,
        evaluation_week_count,
        maintenance_length,
        maintenance_starts,
        shifts_per_week,
    )


@app.cell
def _(maintenance_length, maintenance_starts, np, pd, pyo, shifts_per_week):
    # Convert a week of hourly values to a (7 days) x (4 start times)
    # matrix of total vehicle passages during each candidate shift.
    def maintenance_window_costs(hourly_frame, monday, volume_column):
        hourly_values = hourly_frame.set_index("date_time")[volume_column]
        return np.array([
            [sum(float(hourly_values.loc[
                monday + pd.Timedelta(days=day, hours=hour)
            ]) for hour in range(start, start + maintenance_length))
             for start in maintenance_starts]
            for day in range(7)
        ], dtype=float)

    # One MILP solve is used for each forecast-based and hindsight schedule.
    def optimize_maintenance(cost_matrix):
        if cost_matrix.shape != (7, len(maintenance_starts)):
            raise ValueError("Expected seven days and four allowed start hours.")
        schedule_model = pyo.ConcreteModel()
        schedule_model.D = pyo.RangeSet(0, 6)
        schedule_model.S = pyo.RangeSet(0, len(maintenance_starts) - 1)
        schedule_model.x = pyo.Var(
            schedule_model.D, schedule_model.S, domain=pyo.Binary
        )
        schedule_model.objective = pyo.Objective(
            expr=sum(
                float(cost_matrix[d, s]) * schedule_model.x[d, s]
                for d in schedule_model.D for s in schedule_model.S
            ),
            sense=pyo.minimize,
        )
        schedule_model.total_shifts = pyo.Constraint(
            expr=sum(schedule_model.x[d, s]
                     for d in schedule_model.D for s in schedule_model.S)
            == shifts_per_week
        )
        schedule_model.one_shift_per_day = pyo.Constraint(
            schedule_model.D,
            rule=lambda m, d: sum(m.x[d, s] for s in m.S) <= 1,
        )
        schedule_model.rest_between_days = pyo.Constraint(
            range(6),
            rule=lambda m, d: sum(m.x[d, s] + m.x[d + 1, s]
                                  for s in m.S) <= 1,
        )
        schedule_solver = pyo.SolverFactory("highs")
        if not schedule_solver.available():
            raise RuntimeError("HiGHS is required; install highspy.")
        schedule_result = schedule_solver.solve(schedule_model)
        pyo.assert_optimal_termination(schedule_result)
        return np.array([
            [round(pyo.value(schedule_model.x[d, s]))
             for s in schedule_model.S]
            for d in schedule_model.D
        ], dtype=int)

    # A fully predetermined, feasible schedule for comparison: Tue/Thu/Sat 09:00.
    fixed_maintenance_schedule = np.zeros((7, len(maintenance_starts)), dtype=int)
    fixed_maintenance_schedule[[1, 3, 5], 0] = 1
    return (
        fixed_maintenance_schedule,
        maintenance_window_costs,
        optimize_maintenance,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Evaluate decisions, not only forecasts

    For an observed week, let \(c_{ds}\) be the *actual* number of vehicles passing during the candidate maintenance window, and let \(\widehat c_{ds}\) be its predicted count.

    The forecast-based schedule is \(x^*(\widehat c)\), whereas a hypothetical decision-maker who knew the actual weekly traffic beforehand would choose \(x^*(c)\). We measure the opportunity lost through imperfect information by

    \[
    \begin{aligned}
    \operatorname{Regret}(\widehat c,c)
    &=\sum_{d,s}c_{ds}x^*_{ds}(\widehat c)
    -\sum_{d,s}c_{ds}x^*_{ds}(c).
    \end{aligned}
    \]

    Because \(x^*(c)\) is optimal for the same feasible set when actual traffic is known, regret is nonnegative. It has a direct interpretation: the additional observed vehicle passages during the chosen maintenance shifts relative to the best feasible schedule in hindsight.

    The hindsight schedule is an evaluation benchmark, not a deployable procedure. The fixed Tue/Thu/Sat schedule and forecast-based schedules represent feasible decisions that can be made before traffic is observed.

    !!! note "Connection to decision-focused learning"
        Forecast error and decision regret need not rank models identically. A statistically accurate model might make errors at precisely the hours where the choice of maintenance window changes. This distinction is central to [Elmachtoub and Grigas (2022), *Smart “Predict, then Optimize”*](https://doi.org/10.1287/mnsc.2020.3922).
    """)
    return


@app.cell
def _(
    cv_predictions,
    cv_weeks,
    fixed_maintenance_schedule,
    maintenance_window_costs,
    model_columns,
    np,
    optimize_maintenance,
    pd,
):
    def evaluate_maintenance_weeks(prediction_frame, week_mondays):
        evaluation_rows = []
        for week_monday in week_mondays:
            weekly_actual = maintenance_window_costs(
                prediction_frame, week_monday, "traffic_volume"
            )
            hindsight_schedule = optimize_maintenance(weekly_actual)
            hindsight_cost = float(np.sum(hindsight_schedule * weekly_actual))
            for method_name, method_column in model_columns.items():
                weekly_predicted = maintenance_window_costs(
                    prediction_frame, week_monday, method_column
                )
                schedule = optimize_maintenance(weekly_predicted)
                realized_cost = float(np.sum(schedule * weekly_actual))
                evaluation_rows.append({
                    "Week starting": week_monday,
                    "Rule": method_name,
                    "Predicted exposure": float(np.sum(schedule * weekly_predicted)),
                    "Realized exposure": realized_cost,
                    "Hindsight minimum": hindsight_cost,
                    "Regret": max(0.0, realized_cost - hindsight_cost),
                })
            fixed_realized = float(np.sum(
                fixed_maintenance_schedule * weekly_actual
            ))
            evaluation_rows.append({
                "Week starting": week_monday,
                "Rule": "Fixed Tue/Thu/Sat",
                "Predicted exposure": np.nan,
                "Realized exposure": fixed_realized,
                "Hindsight minimum": hindsight_cost,
                "Regret": max(0.0, fixed_realized - hindsight_cost),
            })
        return pd.DataFrame(evaluation_rows)

    cv_schedule_results = evaluate_maintenance_weeks(cv_predictions, cv_weeks)
    cv_decision_table = (
        cv_schedule_results.groupby("Rule", as_index=False)
        .agg(
            weeks=("Regret", "size"),
            mean_realized_exposure=("Realized exposure", "mean"),
            mean_regret=("Regret", "mean"),
        )
        .sort_values("mean_regret")
    )
    # Select a forecast-based decision rule using CV holdout weeks ONLY.
    # The fixed schedule is a comparator, not a trainable forecast method.
    decision_candidates = cv_decision_table.loc[
        cv_decision_table["Rule"].isin(model_columns)
    ]
    forecast_decision_choice = decision_candidates.iloc[0]["Rule"]
    return (
        cv_decision_table,
        evaluate_maintenance_weeks,
        forecast_decision_choice,
    )


@app.cell(hide_code=True)
def _(cv_decision_table, forecast_decision_choice, forecast_mae_choice, mo):
    mo.vstack([
        mo.md("### CV holdout performance of maintenance schedules"),
        cv_decision_table.round(1),
        mo.md(
            "Among the forecasting methods, the lowest mean CV scheduling regret "
            f"belongs to **{forecast_decision_choice}**. Compare this with "
            f"the smallest-CV-MAE method (**{forecast_mae_choice}**). "
            "The preferred model can differ because forecasting error and "
            "scheduling regret measure different things."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(cv_decision_table, cv_errors, plt):
    cv_joint_table = cv_errors[[
        "Model", "CV MAE (vehicles/hour)"
    ]].merge(
        cv_decision_table[["Rule", "mean_regret"]],
        left_on="Model", right_on="Rule", how="left"
    ).drop(columns="Rule")
    fig_cv_tradeoff, ax_cv_tradeoff = plt.subplots(figsize=(7.2, 4.8))
    ax_cv_tradeoff.scatter(
        cv_joint_table["CV MAE (vehicles/hour)"],
        cv_joint_table["mean_regret"], s=80,
    )
    for _row_idx, tradeoff_row in cv_joint_table.iterrows():
        ax_cv_tradeoff.annotate(
            tradeoff_row["Model"],
            (tradeoff_row["CV MAE (vehicles/hour)"],
             tradeoff_row["mean_regret"]),
            xytext=(5, 5), textcoords="offset points", fontsize=9,
        )
    ax_cv_tradeoff.set(
        xlabel="CV holdout MAE (vehicles / hour)",
        ylabel="Mean scheduling regret (vehicle passages / week)",
        title="Forecasting accuracy versus decision quality (CV)",
    )
    ax_cv_tradeoff.grid(alpha=0.2)
    fig_cv_tradeoff.tight_layout()
    fig_cv_tradeoff
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    !!! note "Law of Large Numbers and forecasting accuracy"

        Why would we expect the seasonal average to perform better than using traffic from the previous week?

        The [*Law of Large Numbers*](https://en.wikipedia.org/wiki/Law_of_large_numbers) tells us that, under suitable assumptions, the average of many observations approaches their expected value as the number of observations increases. By averaging traffic volumes from several comparable periods, we can reduce the influence of random fluctuations, such as unusually high or low traffic during a particular week.

        In contrast, using only the previous week's traffic makes the forecast sensitive to these fluctuations. However, the seasonal average is not necessarily always better: if traffic patterns change over time, recent observations may be more informative than older ones.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Why can the rankings disagree?

    The forecasting MAE gives each evaluated hour weight \(1/n\). The optimization objective instead considers the hours that belong to one of the feasible maintenance windows. Only differences in the *relative predicted costs of feasible schedules* can affect the chosen schedule.

    Suppose a forecasting model makes an error of 500 vehicles in a busy hour during which maintenance could never be scheduled. This increases its MAE but has no effect on the maintenance decision. A 100-vehicle prediction error between two nearly tied candidate windows, by contrast, might change the schedule. The corresponding regret depends on their *actual* traffic totals.

    The results are specific to the simplified maintenance objective and the chosen historical period. If the objective involved actual travel delay, a different forecast or additional causal model could be necessary.

    ???- question "Which statistical criterion should select the model? ☠️☠️"
        Compare the method selected by minimum CV MAE with the method selected by minimum CV scheduling regret. If they differ, explain why. Which method would you favour for the stated scheduling problem, and what additional uncertainty remains after model selection?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Held-out evaluation on later traffic data

    The pre-2018 chronological CV folds have now been used to choose the model configurations and preferred forecasting rule for maintenance scheduling. With `GridSearchCV(refit=True)`, the selected Ridge and random forest configurations have already been fitted on all pre-2018 development observations. We use these models to forecast traffic in 2018.

    We report results for all four forecasting methods, but we do not change the CV-selected scheduling rule after inspecting 2018. The predetermined fixed schedule remains a benchmark. Both CV and test decision evaluations use complete weeks beginning in May–August, although CV weeks can be drawn from multiple years.

    A more realistic deployment would update the models each week using the latest available information. Here, we keep the regression models fixed during 2018 to keep the temporal evaluation understandable. Lagged traffic features are still updated using observations that would be known by the relevant Monday.
    """)
    return


@app.cell
def _(
    complete_maintenance_weeks,
    development_traffic,
    evaluation_week_count,
    forecast_features,
    forest_traffic_model,
    model_columns,
    predict_last_week,
    predict_weekly_average,
    ridge_traffic_model,
    test_traffic,
):
    # GridSearchCV(refit=True) already trained the selected Ridge and RF
    # settings on the full development sample, so no additional fit is needed.
    test_predictions = test_traffic[["date_time", "traffic_volume"]].copy()
    test_predictions["forecast_seasonal"] = predict_weekly_average(
        development_traffic, test_traffic
    )
    test_predictions["forecast_last_week"] = predict_last_week(
        development_traffic, test_traffic
    )
    test_predictions["forecast_ridge"] = ridge_traffic_model.predict(
        test_traffic[forecast_features]
    )
    test_predictions["forecast_forest"] = forest_traffic_model.predict(
        test_traffic[forecast_features]
    )
    for final_col in model_columns.values():
        test_predictions[final_col] = test_predictions[final_col].clip(lower=0.0)

    test_weeks = complete_maintenance_weeks(
        test_predictions, evaluation_week_count
    )
    if len(test_weeks) < 3:
        raise ValueError("Too few complete test weeks for a useful evaluation.")
    return test_predictions, test_weeks


@app.cell(hide_code=True, expand_output=True)
def _(
    evaluate_maintenance_weeks,
    forecast_decision_choice,
    mean_absolute_error,
    mo,
    model_columns,
    pd,
    test_predictions,
    test_weeks,
):
    # Once selected, the evaluation procedure is applied without changing it.
    test_eligible_mask = test_predictions["date_time"].dt.hour.between(9, 18)
    test_forecast_table = pd.DataFrame([
        {
            "Model": method_name,
            "Test MAE (vehicles/hour)": mean_absolute_error(
                test_predictions["traffic_volume"], test_predictions[prediction_col]
            ),
            "MAE for eligible hours (vehicles/hour)": mean_absolute_error(
                test_predictions.loc[test_eligible_mask, "traffic_volume"],
                test_predictions.loc[test_eligible_mask, prediction_col],
            ),
        }
        for method_name, prediction_col in model_columns.items()
    ]).sort_values("Test MAE (vehicles/hour)")

    test_schedule_results = evaluate_maintenance_weeks(test_predictions, test_weeks)
    test_decision_table = (
        test_schedule_results.groupby("Rule", as_index=False)
        .agg(
            weeks=("Regret", "size"),
            mean_realized_exposure=("Realized exposure", "mean"),
            mean_hindsight_minimum=("Hindsight minimum", "mean"),
            mean_regret=("Regret", "mean"),
        )
        .sort_values("mean_regret")
    )

    mo.vstack([
        mo.md("### Held-out results: hourly predictions (2018)"),
        test_forecast_table.round(1),
        mo.md("### Held-out results: maintenance decisions (2018)"),
        test_decision_table.round(1),
        mo.md(
            f"There are {len(test_weeks)} complete test weeks. "
            f"Based on its CV holdout scheduling regret, "
            f"{forecast_decision_choice} was selected as the preferred "
            "forecasting method for maintenance scheduling. "
            "The table above instead reports the 2018 held-out results. "
            "Another method may in some case achieve lower regret in 2018, but the selected "
            "method is not changed after inspecting the test data. "
            "This would illustrate why CV performance does not guarantee "
            "the best performance on future observations. "
            "In this case however the random forest maintains its lead through every stage."
        ),
    ])
    return test_decision_table, test_schedule_results


@app.cell(hide_code=True)
def _(cv_weeks, mo, pd, test_weeks):
    # Report actual selected weeks so the reader can check seasonal coverage.
    week_coverage = pd.DataFrame([
        {
            "Period": label,
            "Complete weeks": len(weeks),
            "First week starting": str(weeks[0].date()),
            "Last week starting": str(weeks[-1].date()),
            "Years represented": ", ".join(str(y) for y in sorted(set(w.year for w in weeks))),
        }
        for label, weeks in (("CV holdout", cv_weeks), ("2018 test", test_weeks))
    ])
    mo.vstack([
        mo.md("### Calendar coverage of the maintenance decision evaluation"),
        week_coverage,
        mo.md(
            "Both samples use the same May–August eligibility rule. CV weeks "
            "must be complete within one holdout fold. Counts may differ because "
            "the original data contain missing hours."
        ),
    ])
    return


@app.cell(hide_code=True, expand_output=True)
def _(forecast_decision_choice, mo, np, pd, plt, test_schedule_results):
    # Pair the two methods within each SAME observed week. Positive differences
    # mean the selected method has greater regret than the seasonal baseline.
    paired_weekly_regret = test_schedule_results.pivot(
        index="Week starting", columns="Rule", values="Regret"
    ).sort_index()
    paired_regret_difference = (
        paired_weekly_regret[forecast_decision_choice]
        - paired_weekly_regret["Seasonal average"]
    )

    # An exploratory interval under an iid-week bootstrap assumption.
    # Adjacent weeks may be dependent: this is NOT a definitive superiority test.
    weekly_values = paired_regret_difference.to_numpy(dtype=float)
    paired_rng = np.random.default_rng(131)
    boot_means = paired_rng.choice(
        weekly_values, size=(2000, len(weekly_values)), replace=True
    ).mean(axis=1)
    interval_low, interval_high = np.quantile(boot_means, [0.025, 0.975])
    paired_summary = pd.DataFrame([{
        "Chosen model": forecast_decision_choice,
        "Compared with": "Seasonal average",
        "Paired weeks": len(weekly_values),
        "Mean regret difference (vehicles/week)": np.mean(weekly_values),
        "Median regret difference": np.median(weekly_values),
        "Weeks the chosen method did better": int(np.sum(weekly_values < 0)),
        "Exploratory bootstrap 95% interval – low": interval_low,
        "Exploratory bootstrap 95% interval – high": interval_high,
    }])

    paired_fig, paired_ax = plt.subplots(figsize=(9.0, 3.8))
    paired_ax.axhline(0, color="0.4", linewidth=1.1, linestyle="--")
    paired_ax.plot(
        paired_regret_difference.index, weekly_values,
        marker="o", linewidth=1.3, markersize=5,
    )
    paired_ax.set(
        xlabel="Week beginning",
        ylabel="Selected method regret − seasonal regret",
        title="Paired scheduling-regret differences in the 2018 test weeks",
    )
    paired_ax.tick_params(axis="x", rotation=30)
    paired_ax.grid(axis="y", alpha=0.2)
    paired_fig.tight_layout()
    mo.vstack([
        mo.md("### How stable is the scheduling advantage?"),
        paired_summary.round(1),
        mo.md(
            "Negative differences favour the method selected through CV; "
            "positive values favour the seasonal baseline. The interval "
            "comes from resampling entire weeks rather than individual hours. "
            "It is exploratory because weeks may be dependent and the sample is "
            "small; it is not evidence that a model is definitively superior. "
            "No model is reselected using these test outcomes."
        ),
        paired_fig,
    ])
    return


@app.cell(hide_code=True)
def _(plt, test_decision_table):
    # Compare the actual vehicle passages under competing rules on the test weeks.
    fig_comparison, ax_comparison = plt.subplots(figsize=(8.2, 4.6))
    comparison_labels = test_decision_table["Rule"].tolist()
    comparison_values = test_decision_table["mean_realized_exposure"].to_numpy()
    ax_comparison.barh(comparison_labels, comparison_values)
    ax_comparison.invert_yaxis()
    ax_comparison.set(
        xlabel="Mean actual vehicle passages during 3 weekly shifts",
        title="Out-of-sample decision performance (2018)",
    )
    ax_comparison.grid(axis="x", alpha=0.2)
    fig_comparison.tight_layout()
    fig_comparison
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We compare the scheduling regret of the selected forecasting method with the seasonal-average benchmark for each test week. A negative difference means that the selected method performed better, while a positive difference favours the seasonal average.

    Although the random forest produces more accurate traffic forecasts, it does not consistently improve the resulting maintenance decisions. In our 16 test weeks, its average regret is approximately 37 vehicle passages higher per week than that of the seasonal average, with considerable variation between weeks.

    This shows how better forecasting accuracy does not always result in better decisions.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Inspect one maintenance schedule

    For one complete held-out week, we can display the predicted cost of each candidate shift. The optimization model selects three feasible windows. It is useful to compare the predicted traffic pattern with the actual pattern, but remember that the actual weekly counts are only available to us after the hypothetical decisions have been made.
    """)
    return


@app.cell
def _(
    forecast_decision_choice,
    maintenance_starts,
    maintenance_window_costs,
    mo,
    model_columns,
    np,
    optimize_maintenance,
    pd,
    test_predictions,
    test_weeks,
):
    illustration_monday = test_weeks[0]
    illustration_predicted = maintenance_window_costs(
        test_predictions, illustration_monday,
        model_columns[forecast_decision_choice]
    )
    illustration_observed = maintenance_window_costs(
        test_predictions, illustration_monday, "traffic_volume"
    )
    illustration_plan = optimize_maintenance(illustration_predicted)
    illustration_oracle = optimize_maintenance(illustration_observed)

    def schedule_table_for_week(choice_matrix, monday, expected, actual):
        selected = np.argwhere(choice_matrix == 1)
        return pd.DataFrame([
            {
                "Date": (monday + pd.Timedelta(days=int(day))).date(),
                "Starts at": f"{maintenance_starts[int(start_pos)]:02d}:00",
                "Predicted passages": round(float(expected[day, start_pos])),
                "Actual passages": round(float(actual[day, start_pos])),
            }
            for day, start_pos in selected
        ])

    illustration_schedule_table = schedule_table_for_week(
        illustration_plan, illustration_monday,
        illustration_predicted, illustration_observed
    )
    mo.vstack([
        mo.md(f"### Maintenance schedule for week beginning {illustration_monday.date()}"),
        mo.md(f"Scheduled using the CV-selected method: **{forecast_decision_choice}**"),
        illustration_schedule_table,
        mo.md(
            f"Actual exposure: **{np.sum(illustration_plan * illustration_observed):,.0f}** "
            "vehicle passages. Minimum in hindsight: "
            f"**{np.sum(illustration_oracle * illustration_observed):,.0f}**."
        ),
    ])
    return illustration_observed, illustration_plan, illustration_predicted


@app.cell(hide_code=True)
def _(
    illustration_observed,
    illustration_plan,
    illustration_predicted,
    maintenance_starts,
    np,
    plt,
):
    fig_windows, (ax_predicted_windows, ax_realized_windows) = plt.subplots(
        1, 2, figsize=(11, 4.7), sharey=True
    )
    for window_axis, values, subtitle in [
        (ax_predicted_windows, illustration_predicted, "Forecasted vehicle passages"),
        (ax_realized_windows, illustration_observed, "Actual vehicle passages"),
    ]:
        window_image = window_axis.imshow(values, aspect="auto", cmap="viridis")
        window_axis.set(xticks=range(len(maintenance_starts)),
                        xticklabels=[f"{start:02d}:00" for start in maintenance_starts],
                        xlabel="Maintenance shift start", title=subtitle)
        fig_windows.colorbar(window_image, ax=window_axis, shrink=0.75)
        for chosen_day, chosen_start in np.argwhere(illustration_plan):
            window_axis.scatter(chosen_start, chosen_day, s=170,
                                facecolors="none", edgecolors="white", linewidths=2.6)
    ax_predicted_windows.set(
        yticks=range(7), yticklabels=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    )
    fig_windows.suptitle("Circled windows are chosen using forecasts, not future observations")
    fig_windows.tight_layout()
    fig_windows
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What do these results tell us?

    There are three distinct questions to interpret:

    1. **Prediction:** Which model forecasts hourly traffic most accurately in new observations?
    2. **Decision:** Which forecast-based rule produces the lowest actual vehicle exposure when its planned maintenance windows are implemented?
    3. **Generalization:** Would similar performance hold in other years, on another road, or under an actual lane closure?

    The first two can be investigated using the held-out traffic counts in this dataset. The third requires additional evidence.

    If a sophisticated statistical model fails to outperform the seasonal average, we should not describe the optimization as a success simply because the MILP solver found an exact optimum for the estimated coefficients. Conversely, even a model with moderate MAE may support good decisions if it reliably ranks the candidate windows. The random forest may improve hourly accuracy while producing nearly identical maintenance choices to a seasonal mean. We should examine both the CV training–holdout gap and the weekly paired regret differences before claiming overfitting or a meaningful improvement.

    The retrospective *perfect-hindsight* schedule is only a lower bound on the traffic exposure attainable for the same feasible set. It is not a realistic policy because it uses outcomes that were unknown at scheduling time. Even when both models are evaluated in the same May–August months, a small number of complete weeks and changes between years limit inference. Furthermore, choices made after inspecting 2018 outcomes would make 2018 a development sample rather than a pristine independent test set.

    ### What remains outside our model?

    Our decision objective is not the complete cost of maintenance. The model omits crew wages, project duration variability, the social value of travel time, the effects of closing lanes, and travel diverted to other roads. These quantities would require additional operational, traffic-network, and possibly causal data.

    There is also a temporal limitation. The UCI observations end in 2018. We can test a retrospective scheduling procedure on the historical period, but not claim that the fitted forecast is currently reliable for Minnesota traffic without newer observations and monitoring for changes in road use.

    !!! note "From forecasting to prescriptive analytics"
        The key point is that accurate forecasting is not the final objective. We estimate conditional quantities because they help compare decisions. A statistical procedure should ultimately be assessed by whether it supports good decisions under the information and constraints that actually exist.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Extending the optimization model

    The maintenance objective has so far been linear in hourly traffic, so point estimates of expected volumes are sufficient. Suppose instead the authority wants to avoid very busy maintenance windows or limit the chance of excessive traffic disruption.

    One possible risk constraint is

    \[
    \mathbb P\!\left(\sum_{d,s} C_{ds}x_{ds}>R\mid Z=z\right)\le\alpha,
    \]

    where \(C_{ds}\) is the uncertain traffic exposure of the selected window, \(R\) is a tolerable weekly exposure threshold, and \(\alpha\) is the chosen risk limit.

    Unlike the expected-value model, this chance constraint generally requires information about the *joint distribution* of the candidate traffic volumes. Predicting only their means is insufficient. It would also be important to respect the temporal dependence of the hours within a four-hour shift.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Further exercises

    ???- question "A new maintenance requirement ☠️"
        Modify the MILP so that exactly four maintenance shifts must be scheduled each week. Is the problem feasible with the existing constraint requiring a rest day between workdays? If not, propose a reasonable change to the operational rules, and explain its consequences.

    ???- question "A different planning horizon ☠️☠️"
        Suppose the authority schedules maintenance two weeks ahead rather than one week ahead. Which of our calendar predictors remain available? Which additional forecast uncertainties would become important? How would you modify the validation experiment?

    ???- question "Prediction and decision error ☠️☠️"
        Using `validation_errors` and `validation_decision_table`, compare the four forecasting methods. Do they have the same ranking by hourly MAE and mean scheduling regret? Give an example of a prediction error that changes MAE but does not change the selected maintenance schedule.

    ???- question "A decision-relevant nonlinear cost ☠️☠️☠️"
        Suppose a four-hour window incurs an additional fixed disruption penalty when any hourly traffic volume exceeds 5,000 vehicles. Explain why simply applying this penalty to the four forecasted hourly means may produce an incorrect expected cost. What statistical predictions would be useful instead?

    ???- question "What can we infer about road closures? ☠️☠️☠️"
        The observed traffic counts measure volumes without the proposed experimental maintenance schedule. Would it be justified to claim that the MILP minimizes total congestion caused by lane closures? Explain how an intervention could change route choices and what additional evidence would be required.

    ???- question "Out-of-sample policy evaluation ☠️☠️☠️"
        Examine the paired weekly regret differences and the exploratory interval. Why do observations from the same week provide a fairer comparison than two unrelated averages? What could make uncertainty estimates based on resampling weeks unreliable? If a different evaluation period were chosen after inspecting the 2018 rankings, would it still count as an independent test?

    ## References

    - [Hogue (2019), *Metro Interstate Traffic Volume*](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume), UCI Machine Learning Repository, [DOI: 10.24432/C5X60B](https://doi.org/10.24432/C5X60B), CC BY 4.0. Source of the observed road traffic volumes.
    - [Bertsimas and Kallus (2020), *From Predictive to Prescriptive Analytics*](https://doi.org/10.1287/mnsc.2018.3253). How predictive information enters a decision problem.
    - [Elmachtoub and Grigas (2022), *Smart “Predict, then Optimize”*](https://doi.org/10.1287/mnsc.2020.3922). Why prediction accuracy and decision quality are not identical criteria.
    - [Roberts et al. (2017), *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure*](https://doi.org/10.1111/ecog.02881). Choosing evaluation strategies for dependent observations.
    - Cunningham, S. (2026). [*Causal Inference: The Remix (2nd ed.)*](https://mixtape.scunning.com/). Yale University Press.
    - *Louisiana v. Callais*, 608 U.S. ___ (2026). [https://www.supremecourt.gov/opinions/25pdf/24-109_21o3.pdf](https://www.supremecourt.gov/opinions/25pdf/24-109_21o3.pdf).
    - Elliot G. Morris, Strength in numbers, [The simple statistical error Republican Supreme Court justices used to gut the VRA](https://www.gelliottmorris.com/p/2026-05-08-simple-math-error-scotus-callais-vra).
    - Frake, J., Hagemann, A., & Uribe, J. (2024). *Collider bias in strategy and management research: An illustration using women CEO's effect on other women's career outcomes*. Strategic Management Journal, 45(7), 1393–1419. [https://doi.org/10.1002/smj.3588](https://doi.org/10.1002/smj.3588)
    - Schwartz M S. (2019), NPR, [Google Pay Study Finds It Underpaid Men For Some Jobs](https://www.npr.org/2019/03/05/700288695/google-pay-study-finds-its-underpaying-men-for-some-jobs).
    - Rapoport, A., Kugler, T., Dugar, S., & Gisches, E. J. (2009). Choice of routes in congested traffic networks: Experimental tests of the Braess Paradox. Games and Economic Behavior, 65(2), 538-571. [https://doi.org/10.1016/j.geb.2008.02.007](https://doi.org/10.1016/j.geb.2008.02.007)
    - Morgan, J., Orzen, H., & Sefton, M. (2009). Network architecture and traffic flows: Experiments on the pigou–knight–downs and braess paradoxes. Games and Economic Behavior, 66(1), 348–372. [https://doi.org/10.1016/j.geb.2008.04.012](https://doi.org/10.1016/j.geb.2008.04.012)
    """)
    return


if __name__ == "__main__":
    app.run()
