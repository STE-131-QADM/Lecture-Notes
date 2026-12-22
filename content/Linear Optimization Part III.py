import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Linear Optimization Part III: Duality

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
    """)
    return


@app.cell(hide_code=True)
def _():
    blue, green, red = "#126782", "#247A57", "#a33227"
    return blue, green, red


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pyomo.environ as pyo
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    return StrMethodFormatter, mo, np, plt, pyo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Parts I and II asked how to cover a Finnish electricity shortage at minimum cost. Suppose an operator now offers extra transmission capacity for a fee. How much should we be willing to pay? Would the answer change if we needed more electricity instead?

    We will first calculate the effect of small changes directly. Then we will see how a second optimization problem, the dual, assigns values to constraints and helps us verify that a plan is optimal.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Revisiting the electricity-import problem

    Recall the example from Parts I and II. Fingrid's assessment of electricity adequacy for winter 2026–2027 motivated a simplified scenario in which Finnish electricity consumption could exceed domestic production by 3 200 MW. We modelled imports over one hour, so this corresponds to a requirement of 3 200 MWh.

    We considered only imports from Sweden and Estonia, subject to the following assumptions:

    | | Sweden | Estonia |
    |:--|--:|--:|
    | Import cost | 40 €/MWh | 60 €/MWh |
    | Maximum available imports in one hour | 3 100 MWh | 1 000 MWh |

    The prices are hypothetical. The capacity and electricity-adequacy figures were presented in Part I, based on
    [Fingrid's winter 2026–2027 assessment](https://www.fingrid.fi/en/news/news/2026/electricity-is-expected-to-be-sufficient-this-winter-provided-that-domestic-production-and-transmission-lines-operate-reliably/).

    Let \(x_S\) be imports from Sweden and \(x_E\) imports from Estonia, both measured in MWh. The optimization problem is

    \[
    \begin{aligned}
    \min_{x_S,x_E}\quad &40x_S+60x_E\\
    \text{subject to}\quad
        &x_S+x_E\geq 3\,200 &&\text{(import requirement)},\\
        &x_S\leq3\,100 &&\text{(Swedish connection)},\\
        &x_E\leq1\,000 &&\text{(Estonian connection)},\\
        &x_S,x_E\geq0.
    \end{aligned}
    \]

    In the language of duality, this is the primal problem: it determines the quantities we should choose.

    Because Swedish imports cost less, we first use all 3 100 MWh of Swedish capacity. Estonia supplies the remaining 100 MWh. Thus,

    \[
      x_S^*=3\,100,\qquad x_E^*=100,
    \]

    and the minimum total cost is

    \[
      C^*=40(3\,100)+60(100)=130\,000\text{ €}.
    \]

    Notice an important difference: all Swedish import capacity is used, but 900 MWh of Estonian import capacity remains unused. The Swedish limit binds. The Estonian limit has 900 MWh of slack.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Value of additional transmission

    Suppose the connection from Sweden could deliver 100 MWh more during the hour. Its limit would increase from 3 100 MWh to 3 200 MWh.

    Sweden could then cover the entire import requirement:

    \[
       x_S^*=3\,200,\qquad x_E^*=0.
    \]

    The new minimum cost would be

    \[
      40(3\,200)=128\,000\text{ €}.
    \]

    Compared with the original cost of €130 000, this would save €2 000:

    \[
       \frac{128\,000-130\,000}{3\,200-3\,100}
          =-20\text{ €/MWh}.
    \]

    So, near the original solution, one additional MWh of Swedish import capacity reduces minimum cost by €20. That makes sense: it lets us replace one MWh of €60 electricity from Estonia with €40 electricity from Sweden. The savings are \(60-40=20\) € per MWh.

    Now consider Estonia instead. If its capacity increased from 1 000 to 1 100 MWh, our cheapest import plan would stay exactly the same. The extra capacity would have no immediate value in this model.

    !!! definition "Shadow price and marginal saving"
        Write \(V(s)\) for minimum cost at Swedish capacity \(s\). Where the derivative exists, the shadow price is the signed rate of change of the optimal value with respect to the original right-hand side, holding other parameters fixed. Here \(V'(3100)=-20\) €/MWh. The marginal saving is its negative, \(+20\) €/MWh.

        At a corner, increasing and decreasing a limit may have different marginal effects. A single derivative then cannot describe both.

    ???- question "Value of a constraint ☠️"
        Suppose the Swedish connection could carry an additional 20 MWh during the hour, with everything else unchanged.

        Predict the new minimum import cost without solving the entire optimization problem again. Would the same reasoning work for 20 additional MWh of Estonian connection capacity?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The value of Swedish connection capacity

    The value function gives the minimum cost for each capacity \(s\). Estonia can supply at most 1,000 MWh, so Sweden must supply at least 2,200 MWh. Until Sweden covers the full requirement, we buy \(s\) MWh from Sweden and \(3200-s\) from Estonia. Substitution gives

    \[
        V(s)=\begin{cases}
            +\infty & s<2200\quad\text{(infeasible)},\\
            192\,000-20s & 2200\le s\le3200,\\
            128\,000 & s>3200.
        \end{cases}
    \]

    The slope rises from \(-20\) to zero. This is a convex, piecewise-affine function on its feasible domain. The first 100 MWh added at 3,100 MWh save €2,000. Adding 200 MWh saves the same total, an average of only €10 per added MWh.

    Try 2,100, 2,200, 3,100 and 3,200 MWh. Compare the cost of losing one MWh of capacity with the saving from gaining one. The code solves both the import problem and its dual. We derive the dual below.
    """)
    return


@app.cell
def _(np, pyo):
    def solve_imports(swedish_capacity, demand=3200.0, estonian_capacity=1000.0):
        """Solve both the primal import LP and its explicit dual with HiGHS."""
        solver = pyo.SolverFactory("highs")
        if not solver.available():
            raise RuntimeError("HiGHS is unavailable; install highspy and pyomo.")

        primal = pyo.ConcreteModel()
        primal.sweden = pyo.Var(domain=pyo.NonNegativeReals)
        primal.estonia = pyo.Var(domain=pyo.NonNegativeReals)
        primal.cost = pyo.Objective(
            expr=40 * primal.sweden + 60 * primal.estonia,
            sense=pyo.minimize,
        )
        primal.requirement = pyo.Constraint(
            expr=primal.sweden + primal.estonia >= demand,
        )
        primal.sweden_limit = pyo.Constraint(
            expr=primal.sweden <= swedish_capacity,
        )
        primal.estonia_limit = pyo.Constraint(
            expr=primal.estonia <= estonian_capacity,
        )
        def solve(problem):
            result = solver.solve(problem, load_solutions=False)
            if pyo.check_optimal_termination(result):
                problem.solutions.load_from(result)
            return result.solver.termination_condition

        primal_status = solve(primal)

        # Nonnegative dual variables represent the demand cost and the
        # cost-saving magnitudes of relaxing the two capacity limits.
        dual = pyo.ConcreteModel()
        dual.requirement_value = pyo.Var(domain=pyo.NonNegativeReals)
        dual.sweden_value = pyo.Var(domain=pyo.NonNegativeReals)
        dual.estonia_value = pyo.Var(domain=pyo.NonNegativeReals)
        dual.objective = pyo.Objective(
            expr=(
                demand * dual.requirement_value
                - swedish_capacity * dual.sweden_value
                - estonian_capacity * dual.estonia_value
            ),
            sense=pyo.maximize,
        )
        dual.sweden_condition = pyo.Constraint(
            expr=dual.requirement_value - dual.sweden_value <= 40,
        )
        dual.estonia_condition = pyo.Constraint(
            expr=dual.requirement_value - dual.estonia_value <= 60,
        )
        dual_status = solve(dual)
        status = dict(primal_status=primal_status, dual_status=dual_status,
                      swedish_capacity=float(swedish_capacity))
        if primal_status == pyo.TerminationCondition.infeasible:
            return status
        if not (primal_status == dual_status == pyo.TerminationCondition.optimal):
            raise RuntimeError(f"Unexpected termination: {status}")

        cost = pyo.value(primal.cost)
        dual_bound = pyo.value(dual.objective)
        if not np.isclose(cost, dual_bound, rtol=1e-10, atol=1e-6):
            raise RuntimeError("Unexpected primal–dual objective mismatch.")

        return {
            "sweden": pyo.value(primal.sweden),
            "estonia": pyo.value(primal.estonia),
            "cost": cost,
            **status,
            "demand_value": pyo.value(dual.requirement_value),
            "swedish_capacity_value": pyo.value(dual.sweden_value),
            "estonian_capacity_value": pyo.value(dual.estonia_value),
            "dual_bound": dual_bound,
        }

    return (solve_imports,)


@app.cell(hide_code=True)
def _(mo):
    swedish_capacity_slider = mo.ui.slider(
        start=2000,
        stop=3500,
        step=50,
        value=3100,
        show_value=True,
        label="Available import capacity from Sweden (MWh)",
    )
    swedish_capacity_slider
    return (swedish_capacity_slider,)


@app.cell(hide_code=True)
def _(StrMethodFormatter, blue, current_imports, green, plt, red):
    _r = current_imports
    _s = _r["swedish_capacity"]
    _fig = plt.figure(figsize=(10.5, 5.3), layout="constrained")
    _grid = _fig.add_gridspec(2, 2, width_ratios=[.85, 1.4], height_ratios=[2, 1])
    _mix = _fig.add_subplot(_grid[:, 0])
    _cost = _fig.add_subplot(_grid[0, 1])
    _save = _fig.add_subplot(_grid[1, 1], sharex=_cost)
    _feasible = "cost" in _r
    _mix.set(xlim=(0,3600), ylim=(-.55,1.65), yticks=[], xlabel="Energy over one hour (MWh)",
             title="Imports and capacity" if _feasible else "Available capacity")
    for _y, _name, _limit, _color in [(1,"Sweden",_s,blue),(0,"Estonia",1000,green)]:
        _mix.barh(_y, _limit, .23, color="#dae2e7")
        _label = f"{_name} · {_limit:,.0f} MWh available"
        if _feasible:
            _used = _r[_name.lower()]
            _mix.barh(_y, _used, .23, color=_color)
            _label = f"{_name} · {_used:,.0f} of {_limit:,.0f} MWh"
            _mix.text(0,_y-.25,f"{_limit-_used:,.0f} MWh unused",color="0.35")
        _mix.text(0,_y+.2,_label,weight="bold",color=_color)
    _mix.spines[["top","right","left"]].set_visible(False)
    _cost.plot([2200,3200,3500],[148000,128000,128000],color=blue,lw=2.5)
    _cost.set(title="Minimum import cost", ylabel="Cost for one hour (€)", ylim=(125000,151000))
    _cost.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    _cost.text(2350,147000,"−€20/MWh",color=blue)
    _cost.text(3350,131000,"€0/MWh",ha="center",color=blue)
    _save.plot([2200,3200],[20,20],color=green,lw=2.5)
    _save.plot([3200,3500],[0,0],color=green,lw=2.5)
    _save.scatter([2200,3200,3200],[20,20,0],ec=green,fc="white",zorder=4)
    _save.set(ylim=(-6,26),yticks=[0,20],xlabel="Swedish capacity (MWh)",
              ylabel="€/MWh",title="Marginal saving")
    for _ax in (_cost,_save):
        _ax.set(xlim=(1960,3540),xticks=[2000,2200,2500,2800,3200,3500])
        _ax.axvspan(1960,2200,color=red,alpha=.09)
        _ax.axvline(3200,color="0.5",ls=":")
        _ax.axvline(_s,color=red,ls="--",lw=1.3)
        _ax.grid(axis="y",alpha=.16)
    _cost.tick_params(labelbottom=False)
    _cost.text(2080,138000,"Infeasible",rotation=90,ha="center",va="center",color=red)
    if _feasible:
        _cost.scatter(_s,_r["cost"],color=red,zorder=5)
        if _s not in (2200,3200):
            _save.scatter(_s,_r["swedish_capacity_value"],color=red,zorder=5)
    _fig
    return


@app.cell(hide_code=True)
def _(current_imports, mo, solve_imports):
    _r = current_imports
    _s = _r["swedish_capacity"]
    if "cost" not in _r:
        _text = (f"**Infeasible.** Even at both limits, imports fall {2200-_s:,.0f} MWh short. "
                 f"HiGHS reports the dual as **{_r['dual_status']}**. No finite shadow prices apply.")
    else:
        _plus = solve_imports(_s+1)
        _minus = solve_imports(_s-1)
        _loss = f"raises cost by €{_minus['cost']-_r['cost']:.0f}" if "cost" in _minus else "makes the problem infeasible"
        _text = f"""
    | Primal plan | Result | Dual weights from HiGHS | Result |
    |:--|--:|:--|--:|
    | Swedish imports | {_r['sweden']:,.0f} MWh | Requirement λ | €{_r['demand_value']:.0f}/MWh |
    | Estonian imports | {_r['estonia']:,.0f} MWh | Swedish limit μₛ | €{_r['swedish_capacity_value']:.0f}/MWh |
    | Minimum cost | €{_r['cost']:,.0f} | Estonian limit μₑ | €{_r['estonian_capacity_value']:.0f}/MWh |
    | Duality gap | €{abs(_r['cost']-_r['dual_bound']):.2f} | Dual lower bound | €{_r['dual_bound']:,.0f} |

    **Changing Swedish capacity by 1 MWh.** Adding capacity saves €{_r['cost']-_plus['cost']:.0f}. Removing capacity {_loss}.
    """
        if _s in (2200,3200):
            _text += "\nHiGHS returns one of several optimal dual solutions here. Open circles mark one-sided limits of marginal savings."
    mo.md(_text)
    return


@app.cell(hide_code=True)
def _(solve_imports, swedish_capacity_slider):
    current_imports = solve_imports(swedish_capacity_slider.value)
    return (current_imports,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The value of meeting additional electricity demand

    So far, we have changed the capacity of a connection. What if instead the required quantity of imports increases?

    Return to the original limits: Sweden can supply at most 3 100 MWh, and Estonia at most 1 000 MWh. Suppose the import requirement rises from 3 200 to 3 300 MWh.

    Swedish imports remain at 3 100 MWh, so Estonia must supply 200 MWh. The new minimum cost becomes

    \[
      40(3\,100)+60(200)=136\,000\text{ €}.
    \]

    Thus, one additional MWh of required imports increases the cost by \(60\) € near the original solution:

    \[
       \frac{136\,000-130\,000}{3\,300-3\,200}
          =60\text{ €/MWh}.
    \]

    This is the shadow price of the import-requirement constraint. It differs from the €20/MWh value of Swedish transmission capacity. An extra MWh of demand must be purchased from Estonia for €60, whereas an extra MWh of Swedish capacity merely replaces one MWh of expensive imports with a cheaper one.

    At the original optimum, the three constraints have the following interpretations:

    | Constraint | Status | Marginal change in minimum cost |
    |:--|:--|:--|
    | Required imports: at least 3 200 MWh | Binding | +60 € per additional required MWh |
    | Sweden: at most 3 100 MWh | Binding | −20 € per additional available MWh |
    | Estonia: at most 1 000 MWh | Nonbinding | 0 € per additional available MWh |

    These are signed effects at the original limits. A nonbinding inequality has a zero optimal multiplier. A binding constraint may also have a zero multiplier. At 3,200 MWh the Swedish limit binds, yet further capacity has no value. We will explain both observations using complementary slackness.

    ???- question "Demand and capacity are not the same ☠️"
        Suppose the import requirement increases by 10 MWh, with capacities unchanged. Predict the increase in the minimum cost.

        Now suppose that Swedish import capacity instead increases by 10 MWh, while the requirement stays at 3 200 MWh. How much would that save? Explain why the answers differ.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The dual problem

    We can now describe the electricity problem from two viewpoints:

    - The primal problem asks which import quantities minimize cost.
    - The dual problem asks which values can be assigned to the import requirement and transmission capacities while remaining consistent with the costs of the available import options.

    Assign one nonnegative weight to each of the three supply and capacity constraints. We keep nonnegativity in the variable domain. The table gives the interpretation at the original optimum.

    | Dual variable | Meaning | Units |
    |:--|:--|:--|
    | \(\lambda\) | Additional cost of requiring one more MWh of imports | €/MWh |
    | \(\mu_S\) | Cost-saving value of one more MWh of Swedish capacity | €/MWh |
    | \(\mu_E\) | Cost-saving value of one more MWh of Estonian capacity | €/MWh |

    The dual linear program is

    \[
    \begin{aligned}
    \max_{\lambda,\mu_S,\mu_E}\quad
       &3\,200\lambda-3\,100\mu_S-1\,000\mu_E\\
    \text{subject to}\quad
       &\lambda-\mu_S\leq40 &&\text{(Sweden)},\\
       &\lambda-\mu_E\leq60 &&\text{(Estonia)},\\
       &\lambda,\mu_S,\mu_E\geq0.
    \end{aligned}
    \]

    The objective is built from each constraint's right-hand side multiplied by its resource value. Capacity terms have negative signs because making an upper capacity limit less restrictive can only maintain or reduce the minimum cost.

    One MWh from Sweden contributes one MWh toward the requirement and consumes one MWh of Swedish capacity. Its assigned net value is \(\lambda-\mu_S\). To give a valid lower bound, we require this value to be no higher than its €40 purchase cost. Each import option gives one such restriction.

    Unlike the primal, the dual is a maximization problem. Its purpose is to find the strongest lower bound on the minimum import cost. We will see below why this is useful.

    At the original capacity limits, an optimal dual solution is

    \[
       \lambda^*=60,\qquad \mu_S^*=20,\qquad \mu_E^*=0.
    \]

    The signed marginal costs with respect to the original requirement and limits are \((\lambda^*,-\mu_S^*,-\mu_E^*)=(60,-20,0)\). A feasible weight need not have this interpretation. For example, all three weights could be zero and satisfy the dual constraints.

    ???- question "Read the dual constraints ☠️☠️"
        Substitute \(\lambda=60\), \(\mu_S=20\), and \(\mu_E=0\) into the two dual constraints. Are they both satisfied?

        In your own words, explain why \(\mu_E=0\) is consistent with using only 100 MWh of the available 1 000 MWh of Estonian transmission capacity.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Weak and strong duality

    The primal chooses imports and arrives at the minimum cost

    \[
       40(3\,100)+60(100)=130\,000.
    \]

    The dual chooses resource values. At its optimum, its objective is

    \[
       3\,200(60)-3\,100(20)-1\,000(0)
            =130\,000.
    \]

    So the two optimization problems have the same optimal objective value, even though their decision variables have very different meanings.

    ### Weak duality: establishing a lower bound

    In a cost-minimization problem, every feasible dual solution provides a lower bound on the cost of every feasible primal
    solution. This is called weak duality.

    For example, \((\lambda,\mu_S,\mu_E)=(40,0,0)\) satisfies both dual constraints and gives a lower bound of €128,000. A feasible import plan costing €130,000 gives an upper bound. Even without knowing which plan is best, we can conclude

    \[
    128\,000\le C^*\le130\,000.

    \]
    The duality gap is the feasible primal cost minus the feasible dual bound. Here the gap of €2,000 is the most we could still save. Raising the weights to \((60,20,0)\) closes the gap. Weak duality alone certifies both feasible solutions as optimal when their values match.

    ### Strong duality: optimal values coincide

    Strong duality is an extension for the weak duality. Strong duality tells us that when a LP has a feasible solution and a finite optimum, its associated dual also has an optimum. Moreover, the objective values at the optimum are equal.

    Using weak duality we know when the optimality gap has been closed, while the strong duality guarantees that it is doable.

    ???- question "Verify optimality ☠️☠️"
        A colleague proposes the import plan \(x_S=3\,100\) MWh and \(x_E=100\) MWh. You already have the
        feasible dual solution \(\lambda=60,\ \mu_S=20,\ \mu_E=0\).

        Show that the objective values match. Why does this establish that the proposed import plan is optimal?

    !!! info "Deriving lower bounds"

        Let \(x_S,x_E\) be any feasible import plan and
        \(\lambda,\mu_S,\mu_E\) any feasible dual solution.
        From the dual constraints,

        \[
          (\lambda-\mu_S)x_S+(\lambda-\mu_E)x_E
            \leq 40x_S+60x_E.
        \]

        Using the original import requirement and capacity limits, together with nonnegative dual variables, gives

        \[
        \begin{aligned}
        40x_S+60x_E
        &\geq \lambda(x_S+x_E)-\mu_Sx_S-\mu_Ex_E\\
        &\geq 3\,200\lambda-3\,100\mu_S-1\,000\mu_E.
        \end{aligned}
        \]

        Thus every feasible dual objective value is at most the cost of every feasible import plan. This proves weak duality for our particular model. No calculus is required.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Deriving the dual for a general linear program

    The electricity example shows what a dual problem looks like, but how can we construct the dual of any linear program? Rather than memorizing rules, we can derive the formulation from one simple idea: find a lower bound on the cost of every feasible decision.

    ### Step 1: Start with a general primal problem

    Consider a cost-minimization problem with nonnegative decision variables, written using the matrix notation from Part II:

    !!! definition "Primal linear program"

        \[
        \begin{aligned}
        (P)\qquad \min_{x\geq0}\quad &c^\top x\\
        \text{subject to}\quad &Ax\geq b.
        \end{aligned}
        \]

    Here, \(x\) contains the decisions, \(c\) contains their unit costs, and each row of \(Ax\geq b\) describes one
    requirement. Suppose there are \(n\) decision variables and \(m\) constraints, so that \(A\) has \(m\) rows and \(n\) columns.

    Part II introduced another inequality form, with constraints \(Ax\leq b\), and allowed unrestricted decision variables.
    We use \(Ax\geq b\) and \(x\geq0\) here because it makes the derivation especially transparent for a purchasing problem. This is a standard form, not a restriction on what LPs can represent: an inequality can be reversed by multiplying by \(-1\), and an unrestricted variable can be written as the difference of two nonnegative variables. We return to the Part II form in the optional Lagrangian note at the end.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 2: Put a nonnegative weight on every requirement

    Give constraint \(i\) a weight \(y_i\geq0\). There is one weight for each of the \(m\) constraints. Because every constraint must be satisfied, multiplying by nonnegative weights and adding the results gives

    \[
       y^\top Ax\geq y^\top b.
    \]

    The weighted sum \(b^\top y=\sum_i b_i y_i\) is independent of the chosen plan \(x\). Some terms can be negative, for example when we reverse a capacity limit. Which weights ensure that this sum is a lower bound on every feasible cost?

    ### Step 3: Require the weighted activities to cost no more than their actual prices

    Notice that

    \[
       y^\top Ax=(A^\top y)^\top x.
    \]

    The vector \(A^\top y\) has one entry for each decision variable. Its \(j\)-th entry tells us how much value the weights assign to one unit of activity \(j\). If we require

    \[
       A^\top y\leq c,
    \]

    then the assigned value of every activity is at most its actual unit cost. Since the activities satisfy \(x\geq0\), we can multiply these inequalities by the activity levels and add them:

    \[
       (A^\top y)^\top x\leq c^\top x.
    \]

    Combining this with Step 2 produces the important result

    \[
       \underbrace{b^\top y}_{\text{lower bound}}
       \ \leq\ y^\top Ax\ \leq\
       \underbrace{c^\top x}_{\text{cost of a feasible plan}}.
    \]

    This inequality holds for every feasible primal decision \(x\) and every nonnegative \(y\) satisfying \(A^\top y\leq c\). We have therefore found a systematic way to construct lower bounds on the minimum cost. This is also a derivation of weak duality for the general formulation.

    ???- question "Why must the weights be feasible? ☠️☠️"
        In Step 2 we required \(y\geq0\), and in Step 3 we required \(A^\top y\leq c\).

        1. Why would multiplying a \(\geq\) constraint by a negative weight make the argument in Step 2 invalid?
        2. Why do we need \(x\geq0\) to conclude that \((A^\top y)^\top x\leq c^\top x\)?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 4: Choose the strongest lower bound

    All feasible weights give valid lower bounds, but some bounds may be more informative than others. We therefore maximize the lower bound \(b^\top y\) while maintaining the conditions that made it valid.

    !!! definition "Dual linear program"
        The dual of the primal problem above is

        \[
        \begin{aligned}
        (D)\qquad \max_{y\geq0}\quad &b^\top y\\
        \text{subject to}\quad &A^\top y\leq c.
        \end{aligned}
        \]

    This is a second LP. Each of the \(m\) primal rows gives one dual variable. Each of the \(n\) primal columns gives one dual inequality. If the primal has a finite optimal value, strong duality tells us that the best lower bound equals the minimum cost itself.

    | Primal problem | Dual problem |
    |:--|:--|
    | Choose activity levels \(x\) | Choose constraint weights \(y\) |
    | Minimize \(c^\top x\) | Maximize \(b^\top y\) |
    | Requirements \(Ax\geq b\) | Value restrictions \(A^\top y\leq c\) |
    | \(n\) variables, \(m\) constraints | \(m\) variables, \(n\) constraints |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Step 5: Recover the electricity dual

    The same general derivation applies to our electricity problem. First rewrite the upper capacity limits as lower inequalities:

    \[
       -x_S\geq-3\,100,\qquad -x_E\geq-1\,000.
    \]

    The vectors and matrix in the standard form become

    \[
       x=\begin{pmatrix}x_S\\x_E\end{pmatrix},\quad
       c=\begin{pmatrix}40\\60\end{pmatrix},\quad
       A=\begin{pmatrix}
          1&1\\-1&0\\0&-1
       \end{pmatrix},\quad
       b=\begin{pmatrix}3\,200\\-3\,100\\-1\,000\end{pmatrix}.
    \]

    In Part II the last two rows imposed nonnegativity. Here those bounds are in the variable domain, leaving three rows instead of five. We therefore introduce three nonnegative weights \(y=(\lambda,\mu_S,\mu_E)^\top\). The general dual objective becomes

    \[
       b^\top y=3\,200\lambda-3\,100\mu_S-1\,000\mu_E,
    \]

    and \(A^\top y\leq c\) becomes

    \[
       \lambda-\mu_S\leq40,\qquad
       \lambda-\mu_E\leq60.
    \]

    These are exactly the objective and constraints of the electricity dual introduced earlier. Notice that the capacity values have negative coefficients in \(b\), because we reversed the original inequalities. Hence \(\mu_S=20\) represents a saving of €20 per additional MWh of Swedish capacity, while the change in minimum cost is \(-20\) €/MWh.

    ???- question "Construct another dual ☠️☠️☠️"
        Consider a simpler electricity-import problem:

        \[
            \begin{aligned}
                \min_{x_S,x_E\geq0}\quad &30x_S+50x_E\\
                \text{subject to}\quad &x_S+x_E\geq100,\\
                                       &x_S\leq70.
            \end{aligned}
        \]

        First rewrite the Swedish capacity constraint in \(\geq\) form. Then identify \(A\), \(b\), and \(c\), and use \(A^\top y\leq c\) to construct the dual. What do the two dual variables represent? Try to identify their optimal values without using a solver.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- info "Sign rules for other minimization problems"
        Use the original row directions directly, or reverse rows first and apply the rules to the transformed problem. The objective of the dual is to maximize \(b^\top y\).

        | Primal row | Dual weight | Primal variable | Dual condition |
        |---|---|---|---|
        | \(a_i^\top x\ge b_i\) | \(y_i\ge0\) | \(x_j\ge0\) | \((A^\top y)_j\le c_j\) |
        | \(a_i^\top x\le b_i\) | \(y_i\le0\) | \(x_j\le0\) | \((A^\top y)_j\ge c_j\) |
        | \(a_i^\top x=b_i\) | unrestricted | unrestricted | \((A^\top y)_j=c_j\) |

        Read the two pairs of columns independently. For example, keeping the original Swedish upper bound gives a nonpositive weight \(-\mu_S\). Reversing the row gives our nonnegative \(\mu_S\).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Complementary slackness

    Why did unused Estonian capacity have zero value? In the formulation \(Ax\ge b,\ x\ge0\), insert and subtract \(y^\top Ax\) in the duality gap:

    \[
        \begin{aligned}
            c^\top x-b^\top y
            &=c^\top x-y^\top Ax+y^\top Ax-b^\top y\\
            &=x^\top(c-A^\top y)+y^\top(Ax-b).
        \end{aligned}
    \]

    Every product in these sums is nonnegative for a feasible pair. At optimality the sum is zero, so every product must vanish.

    !!! proposition "Complementary slackness"
        A primal-feasible \(x\) and a dual-feasible \(y\) are optimal exactly when

        \[
            \begin{aligned}
                y_i((Ax)_i-b_i)&=0 &&(i=1,\ldots,m),\\
                x_j(c_j-(A^\top y)_j)&=0 &&(j=1,\ldots,n).
            \end{aligned}
        \]

        A positive weight requires a binding primal row. A positive activity requires a binding dual inequality. In either pair, positive slack forces the corresponding variable to zero.

    ???- question "Recover the shadow prices ☠️☠️"
        Use the original plan \((3100,100)\) to find all three optimal weights without solving the dual numerically. Start with Estonia's unused capacity.

    Estonia has 900 MWh of slack, so \(900\mu_E^*=0\) implies \(\mu_E^*=0\). Both import quantities are positive, so both dual constraints bind:

    \[
        \lambda^*-\mu_E^*=60,\qquad \lambda^*-\mu_S^*=40.
    \]

    It follows that \(\lambda^*=60\) and \(\mu_S^*=20\). We have recovered the values from the original cost comparisons.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### A unique plan with several optimal prices

    At \(s=3200\), the only cheapest plan is \((3200,0)\). The Swedish limit binds, so \(\mu_S(3200-x_S)=0\) holds even for \(\mu_S=0\). Swedish imports are positive, but Estonian imports are zero. Only the Swedish dual inequality is forced to bind by positive imports.

    ???- question "Which dual prices are possible? ☠️☠️☠️"
        Verify that \((40,0,0)\) and \((60,20,0)\) both give €128,000 at this capacity. Use Part II to explain why the segment between them is optimal.

    ???- proof "All optimal weights at the corner"
        Estonia has slack, so \(\mu_E=0\). The Swedish dual equality gives \(\mu_S=\lambda-40\). Nonnegativity and the remaining dual inequality give

        \[
            40\le\lambda\le60,\qquad \mu_S=\lambda-40,\qquad \mu_E=0.
        \]

        Every such choice gives \(3200(\lambda-\mu_S)=128\,000\). Reducing required imports by one MWh saves €40, but increasing them by one MWh costs €60. A single solver value cannot describe both changes.

    ???- question "What happens below the feasibility boundary? ☠️☠️☠️"
        At \(s=2100\), try \((\lambda,\mu_S,\mu_E)=(60+t,20+t,t)\) for \(t\ge0\). Check feasibility and show that the dual objective is \(150\,000+100t\). Why does weak duality rule out a feasible import plan? In general, an unbounded dual implies an infeasible primal. The reverse need not hold because both problems can be infeasible.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Using shadow prices in management decisions

    Shadow prices are most useful when we interpret them alongside the decision problem rather than as isolated numbers.

    Suppose the Finnish electricity system could temporarily obtain another 50 MWh of Swedish import capacity for the modelled hour. At the original optimum, this reduces the total cost by

    \[
        50\text{ MWh}\times20\text{ €/MWh}=1\,000\text{ €}.
    \]

    If the additional capacity cost €600 to arrange for that hour, it would yield an immediate net saving of €400 under the model's assumptions. However, we should not automatically extend this calculation to an entire year: electricity demand, import prices, and connection availability change from hour to hour.

    Holding other inputs fixed, these ranges give exact changes from the original cost. At a range endpoint the same expression still gives the cost, but a further step may change the slope or make the problem infeasible.

    | Parameter varied | Range (MWh) | Change in cost per MWh |
    |---|---:|---:|
    | Swedish capacity | 2,200–3,200 | −€20 |
    | Estonian capacity | 100 or more | €0 |
    | Import requirement | 3,100–4,100 | +€60 |

    Remember also that the shadow prices describe this simplified optimization model. They are not observed market prices or
    necessarily what a transmission operator should charge. The model omits many relevant features of electricity systems, including other production sources, simultaneous exports, losses, congestion within countries, and the responses of market participants.

    ???- question "An investment crossing a breakpoint ☠️☠️"
        An operator offers an additional 200 MWh of Swedish capacity for €3,000. Compare the prediction from \(200\times20\) with the actual savings. Should we accept?

        What further information would you need before recommending a long-term transmission investment?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Optional mathematical notes
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- info "Mathematical derivation of the dual problem"

        We can derive the dual of a linear programming problem using *Lagrangian relaxation*. The idea is to construct a lower bound for the optimal objective value and then find the largest possible lower bound.

        Consider the primal problem

        $$
            \begin{aligned}
                \min_{x\geq0}\quad &c^\top x\\
                \text{subject to}\quad &Ax\geq b.
            \end{aligned}
        $$

        We rewrite the constraints as $b-Ax\leq0$ and associate a nonnegative multiplier $y_i$ with each constraint. This gives the *Lagrangian function*

        $$
            \begin{aligned}
                \mathcal L(x,y)
                &=c^\top x+y^\top(b-Ax)\\
                &=b^\top y+(c-A^\top y)^\top x,
                \qquad y\geq0.
            \end{aligned}
        $$

        For every feasible $x$, we have $b-Ax\leq0$. Since $y\geq0$, it follows that

        $$
            \mathcal L(x,y)\leq c^\top x.
        $$

        We can therefore obtain a lower bound for the optimal primal value by minimizing the Lagrangian over $x\geq0$. This defines the *Lagrange dual function*

        $$
            \begin{aligned}
                \theta(y)
                &=\inf_{x\geq0}\mathcal L(x,y)\\
                &=b^\top y+\inf_{x\geq0}\{(c-A^\top y)^\top x\}.
            \end{aligned}
        $$

        Because $x\geq0$, the last term equals zero if every component of $c-A^\top y$ is nonnegative. Otherwise, the expression is unbounded below, since a variable with a negative coefficient can increase without bound.

        Consequently,

        $$
        \theta(y)=
        \begin{cases}
            b^\top y, & A^\top y\leq c,\\
            -\infty, & \text{otherwise}.
        \end{cases}
        $$

        The dual function provides a lower bound for the optimal primal value $p^*$:

        $$
            \theta(y)\leq p^*.
        $$

        We obtain the best lower bound by maximizing $\theta(y)$ over $y\geq0$. Since only multipliers satisfying $A^\top y\leq c$ give a finite value, the resulting *dual problem* is

        $$
            \begin{aligned}
                \max_{y\geq0}\quad &b^\top y\\
                \text{subject to}\quad &A^\top y\leq c.
            \end{aligned}
        $$

        This establishes the dual formulation and the weak duality relationship $d^*\leq p^*$.

        Finally, the *strong duality theorem* states that if a linear program has a finite optimal solution, its dual also has an optimal solution and their optimal objective values agree:

        $$
            d^*=p^*.
        $$

        The equality of the optimal objective values explains why the dual problem provides an exact alternative characterization of the primal optimum.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- info "Deriving the dual for the exact Part II formulation"
        In Part II we used \(Ax\le b\) with \(x\in\mathbb R^n\) unrestricted. In particular, the two nonnegativity bounds in the electricity problem were rows of \(A\). With \(u\ge0\),

        \[
        \mathcal L(x,u)=c^\top x+u^\top(Ax-b)
        =-b^\top u+(c+A^\top u)^\top x.
        \]

        Any nonzero coefficient of an unrestricted variable lets us drive this expression to \(-\infty\) by choosing the appropriate direction. A finite lower bound therefore requires \(A^\top u=-c\). The dual is

        \[
        \max_{u\ge0}\{-b^\top u\mid A^\top u=-c\}.
        \]

        Setting \(y=-u\) gives the equivalent form \(\max_{y\le0}\{b^\top y\mid A^\top y=c\}\). The five rows now give five weights and the two free variables give two equalities.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- info "When does a shadow price equal a derivative?"
        Let \(V(s)\) be the minimum of \(f(z)\) over \(z\in X\) subject to \(g(z)\le s\). The fixed set \(X\) contains all other restrictions. For \(\nu\ge0\),

        \[
            \begin{aligned}
                \mathcal L(z,\nu;s)&=f(z)+\nu(g(z)-s),\\
                \theta(\nu;s)&=\inf_{z\in X}\mathcal L(z,\nu;s)=h(\nu)-\nu s,\\
                h(\nu)&=\inf_{z\in X}\{f(z)+\nu g(z)\}.
            \end{aligned}
        \]

        Each fixed multiplier with finite \(h(\nu)\) gives an affine lower bound on \(V(s)\). Suppose strong duality holds at \(s_0\) and a dual optimum \(\nu^*\) is attained there. Then

        \[
            V(s_0)=h(\nu^*)-\nu^*s_0.
        \]

        Weak duality at any other \(s\) gives

        \[
            V(s)\ge h(\nu^*)-\nu^*s=V(s_0)-\nu^*(s-s_0).
        \]

        This line touches the value function at \(s_0\) and lies below or on it elsewhere. At a differentiable interior point, \(V'(s_0)=-\nu^*\). For a minimum requirement \(g(z)\ge s\), the term becomes \(\nu(s-g(z))\), giving the opposite sign, \(V'(s_0)=+\nu^*\), under the same assumptions.

        For Swedish capacity, \(V'(s)=-\mu_S^*=-20\) for \(2200<s<3200\), and \(V'(s)=0\) for \(s>3200\). At 2,200 MWh only a rightward change is feasible. At 3,200 MWh the left derivative is \(-20\) and the right derivative is zero. Every supporting slope in \([-20,0]\) is a *subgradient* there.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    support_slider = mo.ui.slider(0, 20, step=1, value=10, show_value=True,
                                  label="Swedish capacity multiplier μₛ (€/MWh)")
    return (support_slider,)


@app.cell(hide_code=True)
def _(StrMethodFormatter, blue, mo, np, plt, red, support_slider):
    _mu = support_slider.value
    _s = np.linspace(2850,3550,141)
    _fig, _ax = plt.subplots(figsize=(7,3.8),layout="constrained")
    _ax.plot(_s,np.maximum(192000-20*_s,128000),color=blue,lw=3,label="Minimum cost")
    _ax.plot(_s,128000-_mu*(_s-3200),ls="--",color=red,lw=2,
             label=f"Supporting slope {(-_mu):g} €/MWh")
    _ax.scatter(3200,128000,color=red,zorder=4)
    _ax.set(xlabel="Swedish capacity (MWh)",ylabel="Cost for one hour (€)",ylim=(120000,136000))
    _ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    _ax.legend(loc="upper right")
    _ax.grid(alpha=.15)
    mo.vstack([
        mo.md("Keep the point of contact fixed. How far can you rotate the dashed bound without crossing the cost curve?"),
        support_slider, _fig
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Further reading

    **Optimization theory**

    - Boyd, S., & Vandenberghe, L. (2004). [*Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf). Cambridge University Press. See Chapter 5, especially Section 5.6 on sensitivity.
    - Hillier, F. S., & Lieberman, G. J. (1980). [*Introduction to Operations Research*](https://cuklib.cuk.ac.ke/cgi-bin/koha/opac-MARCdetail.pl?biblionumber=12017) (3rd ed.). Holden-Day.
    - Oliveira, F. [*Linear optimisation course notes*](https://github.com/gamma-opt/linopt-notes). Graduate-level material at Aalto University.

    **Applications**

    - Papavasiliou, A. (2024). [*Optimization Models in Electricity Markets*](https://www.cambridge.org/highereducation/books/optimization-models-in-electricity-markets/0D2D36891FB5EB6AAC3A4EFC78A8F1D3). Cambridge University Press.
    - Buongiorno, J., & Gilless, J. K. (2003). [*Decision Methods for Forest Resource Management*](https://shop.elsevier.com/books/decision-methods-for-forest-resource-management/buongiorno/978-0-08-049104-2). Academic Press.
    - Kangas, A., Kurttila, M., Hujala, T., Eyvindson, K., & Kangas, J. (2015). [*Decision Support for Forest Management*](https://link.springer.com/book/10.1007/978-3-319-23522-6) (2nd ed.). Springer.
    """)
    return


if __name__ == "__main__":
    app.run()
