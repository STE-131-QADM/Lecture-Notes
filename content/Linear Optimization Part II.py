import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Linear Optimization Part II: General Formulation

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
    from matplotlib.patches import Circle, Polygon

    return Circle, Polygon, mo, np, plt, pyo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## General formulation

    Part I used two variables to allocate electricity imports. A larger procurement problem might have thousands of suppliers and constraints. Matrix notation lets us describe both models in the same way, even though their computational costs may differ.

    We will use this notation to answer three questions. Which decisions are possible? Can a decision that looks best locally be improved elsewhere? If a solver returns one optimal decision, could another decision be equally good?

    Let

    - \(x\in\mathbb{R}^n\) denote the vector of \(n\) decision variables,
    - \(c\in\mathbb{R}^n\) denote the vector of objective-function coefficients,
    - \(A\in\mathbb{R}^{m\times n}\) denote the matrix of constraint coefficients,
    - \(b\in\mathbb{R}^m\) denote the vector of right-hand sides of the \(m\) constraints.

    !!! definition "Inequality form of the LP"

        \[
        \begin{aligned}
        \min_{x\in\mathbb{R}^n}\quad & c^\top x\\
        \text{subject to}\quad & Ax\leq b.
        \end{aligned}
        \]

        Here the variables are unrestricted unless constrained by the rows of \(A\).

    Think of \(x,c,b\) as column vectors. The transpose \(c^\top\) is a row vector, so \(c^\top x\) is a single number. In the electricity example, multiplying prices in €/MWh by quantities in MWh and summing gives the total cost in euros.

    The inequality \(Ax\leq b\) is interpreted componentwise: each row of \(A\) defines a linear inequality constraint.

    Equivalently, writing \(a_{ij}\) for the entry in row \(i\), column \(j\),

    \[
        \min_x\sum_{j=1}^n c_jx_j
        \quad\text{subject to}\quad
        \sum_{j=1}^n a_{ij}x_j\le b_i,\quad i=1,\ldots,m.
    \]

    The columns of \(A\) follow the same order as the variables in \(x\). To read a row, multiply each coefficient by its corresponding decision variable and add the products. The result is compared with the entry in the same row of \(b\).

    Every finite LP can be put in this form. Multiply a \(\geq\) inequality by \(-1\) to reverse it. Replace an equality by two opposite inequalities. A lower bound such as nonnegativity becomes \(-x_j\le0\). Dropping an objective constant shifts the value but preserves the optimal decisions.

    If a maximum is attained on \(\mathcal F\), negating the objective reverses the value's sign while preserving the decisions:

    \[
        \begin{aligned}
            \max_{\mathcal F} f &= -\min_{\mathcal F}(-f),\\
            \operatorname*{arg\,max}_{x\in\mathcal F} f(x)
            &=\operatorname*{arg\,min}_{x\in\mathcal F}(-f(x)).
        \end{aligned}
    \]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- question "Problem formulation ☠️☠️"
        For the original Part I problem, buy at least 3,200 MWh from Sweden and Estonia at €40 and €60 per MWh, with limits of 3,100 and 1,000 MWh respectively. Specify \(x,c,A,b\) for the inequality form. Include nonnegativity as two rows. Check each constraint.

    ???- question "Check linearity ☠️☠️"
        Use additivity and homogeneity to prove that \(f(x)=c^\top x\) is linear for fixed \(c\).

    ???- question "Minimization and maximization ☠️☠️"
        Prove both identities above by comparing \(f(x^*)\) with \(f(x)\) for an arbitrary feasible \(x\). Do the identities require linearity?

    !!! info "Why a dot product is enough"
        Every linear functional \(f:\mathbb R^n\to\mathbb R\) has this representation. Let \(e_i\) have a one in position \(i\) and zeros elsewhere. Then

        \[
            f(x)=f\left(\sum_i x_i e_i\right)=\sum_i x_i f(e_i)=c^\top x.
        \]

        Evaluating at each \(e_i\) forces \(c_i=f(e_i)\), so the coefficients are unique.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Feasible sets and convexity

    The feasible set contains every decision satisfying all the constraints simultaneously. In two dimensions, drawing one inequality generally gives a boundary line and a permitted side. Intersecting the permitted sides leaves the decisions that satisfy every inequality.

    Each nontrivial linear inequality defines a closed half-space. Their finite intersection is a polyhedron, such as the feasible set \(\mathcal F=\{x\in\mathbb R^n\mid Ax\le b\}\). A bounded polyhedron is a polytope.

    !!! definition "Convex combination and convex set"
        For \(x,y\in X\subseteq\mathbb R^n\), a convex combination is

        \[
        z(\lambda)=(1-\lambda)x+\lambda y,\qquad 0\le\lambda\le1.
        \]

        The set \(X\) is convex if this entire line segment belongs to \(X\) for every pair \(x,y\in X\).

    Move the slider from \(x\) to \(y\). At \(\lambda=0.5\) the moving point is their midpoint. One point outside the set disproves convexity. A single segment inside the set cannot establish convexity for all pairs.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    lambda_slider = mo.ui.slider(
        start=0.0,
        stop=1.0,
        step=0.1,
        value=0.5,
        show_value=True,
        label="λ"
    )
    lambda_slider
    return (lambda_slider,)


@app.cell(hide_code=True)
def _(Circle, Polygon, blue, green, lambda_slider, np, plt, red):
    _fig, _axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
    _lam = lambda_slider.value
    _style = dict(fc="#d6ede3", ec=green, lw=2)
    _axes[0].add_patch(Circle((1.5, 1.5), 1.15, **_style))
    _axes[1].add_patch(Polygon([(0.3,0.3),(2.8,0.3),(2.8,1.1),(1.1,1.1),
                                (1.1,2.8),(0.3,2.8)], **_style))
    for _i, _ax in enumerate(_axes):
        _x, _y = np.array([[.7,2.4],[2.4,.7]] if _i else [[.95,1.9],[2.05,1.1]])
        _z = (1-_lam)*_x + _lam*_y
        _inside = not _i or min(_z) <= 1.1
        _ax.plot(*np.stack([_x,_y]).T, "o-", color=blue)
        if _i:
            _ax.plot([1.1,2],[2,1.1], "--", color=red, lw=2)
        for _p, _label in [(_x,"$x$"),(_y,"$y$")]:
            _ax.annotate(_label, _p, (-13,-12), textcoords="offset points")
        _ax.scatter(*_z, s=95, color=green if _inside else red, ec="white", zorder=4)
        _ax.annotate(r"$z(\lambda)$", _z, (6,8), textcoords="offset points")
        _ax.set(xlim=(0,3.2), ylim=(0,3.2), aspect="equal",
                title=("L-shaped region" if _i else "Disk") + (" · inside" if _inside else " · outside"))
        _ax.axis("off")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The disk is convex, although its curved boundary cannot be described exactly by finitely many linear inequalities. LP feasible sets have a stronger geometric structure.

    !!! proposition "Every LP feasible set is convex"
        If two decisions are feasible, so is any convex combination of them.

    ???- proof "Proof"
        Take \(x,y\in\mathcal F\) and \(0\le\lambda\le1\). Since \(Ax\le b\), \(Ay\le b\) and both weights are nonnegative, linearity gives

        \[
        \begin{aligned}
        A((1-\lambda)x+\lambda y)&=(1-\lambda)Ax+\lambda Ay\\
        &\le(1-\lambda)b+\lambda b=b.
        \end{aligned}
        \]

        Thus \(z(\lambda)\in\mathcal F\). The restriction \(0\le\lambda\le1\) matters. Moving beyond an endpoint makes one weight negative, so the inequality step need no longer hold.

    ???- question "Mixing import plans ☠️"
        The plans \((3100,100)\) and \((2200,1000)\) are feasible in Part I. Find their midpoint. Verify feasibility and compare its cost with the average cost of the two plans.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Convex and concave functions

    !!! definition "Convex and concave functions"

        Let \(X\subseteq\mathbb R^n\) be a convex set and let \(f:X\to\mathbb R\) be a function.

        The function \(f\) is *convex* if, for every \(x,y\in X\) and \(\lambda\in[0,1]\),

        \[
            f((1-\lambda)x+\lambda y)
            \leq (1-\lambda)f(x)+\lambda f(y).
        \]

        Similarly, \(f\) is *concave* if

        \[
            f((1-\lambda)x+\lambda y)
            \geq (1-\lambda)f(x)+\lambda f(y).
        \]

        The function is *strictly convex* or *strictly concave* if the corresponding inequality is strict whenever \(x\neq y\) and \(\lambda\in(0,1)\).

    Geometrically, a convex function lies below or on the straight line segment connecting any two points on its graph. A concave function lies above or on the corresponding line segment.

    The dashed chord shows the weighted average of endpoint values. Compare it with the function value at the midpoint. For affine functions the two coincide for every weight, so every affine function is both convex and concave.
    """)
    return


@app.cell(hide_code=True)
def _(blue, np, plt, red):
    _fig, _axes = plt.subplots(1,3,figsize=(9,2.9),layout="constrained")
    _t = np.linspace(-1,1,101)
    for _ax, _f, _name in zip(_axes, (_t**2,_t,-_t**2),
                              ("Convex $x^2$", "Affine $x$", "Concave $-x^2$")):
        _ax.plot(_t,_f,color=blue,lw=3)
        _ax.plot([-1,1],_f[[0,-1]],"o--",color=red)
        _ax.scatter(0,_f[50],color=blue,zorder=3)
        _ax.scatter(0,(_f[0]+_f[-1])/2,ec=red,fc="none",s=90,zorder=4)
        _ax.set(title=_name,xticks=[-1,0,1],yticks=[-1,0,1],ylim=(-1.25,1.25))
        _ax.grid(alpha=.15)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    !!! note "Testing curvature"
        For a twice differentiable function on an open interval, convexity is equivalent to \(f''\ge0\) throughout the interval, and concavity to \(f''\le0\). Thus a convex function has nondecreasing slope. A positive second derivative everywhere suffices for strict convexity, but \(x^4\) is strictly convex even though its second derivative vanishes at zero.

    A convex optimization problem minimizes a convex function or maximizes a concave function over a convex feasible set. Both the direction of optimization and the shape of the objective matter.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Local and global optimizers

    !!! definition "Local and global minimizers"
        Let \(f:\mathcal F\to\mathbb R\) and \(x^*\in\mathcal F\subseteq\mathbb R^n\). A local minimizer satisfies

        \[
        f(x^*)\le f(x)\quad\text{for all }x\in\mathcal F\text{ with }\|x-x^*\|<\delta
        \]

        for some \(\delta>0\). A global minimizer satisfies the inequality for every \(x\in\mathcal F\). Reverse the objective inequalities for maximizers.

    The distance \(\|x-x^*\|\) measures the size of a change in the decision. For a single variable it is simply \(|x-x^*|\). At a boundary we compare only with nearby feasible decisions, just as we did for the generator at its capacity limit in Part I.

    Every global minimizer is local. The converse can fail even on an interval. The curve below has \(f(-1)=-1\) and \(f(1)=-5\). The shaded neighborhood below contains no better point than the left minimum, but the right minimum is lower.
    """)
    return


@app.cell(hide_code=True)
def _(blue, green, np, plt, red):
    _x = np.linspace(-1.6,1.6,801)
    # The derivative is 12(x+1)(x-1)(x+1/4), so the minima are at ±1.
    def _f(t):
        return 3*t**4 + t**3 - 6*t**2 - 3*t
    _fig, _ax = plt.subplots(figsize=(8,3.8),layout="constrained")
    _ax.plot(_x,_f(_x),color=blue,lw=2)
    _ax.axvspan(-1.5,-.5,color=green,alpha=.12)
    _ax.hlines(_f(-1),-1.5,-.5,color=green,ls=":")
    for _p,_label,_color in [(-1,"Local minimum",green),(1,"Global minimum",red)]:
        _ax.scatter(_p,_f(_p),color=_color,zorder=3)
        _ax.annotate(_label,(_p,_f(_p)),(0,-18),textcoords="offset points",
                     ha="center",color=_color)
    _ax.set(ylim=(-7,6),xlim=(-1.7,1.7),xlabel="$x$",ylabel="$f(x)$",
            title="Minimizing a nonconvex function")
    _ax.set_xticks([-1.5,-1,-.5,0,1],[r"$x^*-\delta$","$x^*$",r"$x^*+\delta$","0","1"])
    _ax.grid(alpha=.15)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The example above has a convex domain but a nonconvex objective. What prevents a similar situation in a convex minimization problem? If a better decision existed, moving even a small fraction of the way toward it would improve the objective. Convexity of the set keeps the move feasible. Convexity of the function guarantees the improvement.

    !!! proposition "Local and global optimality in convex optimization"

        Let \(\mathcal F\subseteq\mathbb R^n\) be a nonempty convex feasible set.

        - If \(f:\mathcal F\to\mathbb R\) is convex, every local minimizer of \(f\) over \(\mathcal F\) is also a global minimizer.
        - If \(f:\mathcal F\to\mathbb R\) is concave, every local maximizer of \(f\) over \(\mathcal F\) is also a global maximizer.

        Furthermore, if the objective function is strictly convex in a minimization problem, or strictly concave in a maximization problem, the global optimizer is unique whenever it exists.

    ???- proof "Proof"

        We prove the result for a convex function \(f\). The concave case follows by considering the function \(-f\).

        Let \(x^*\in\mathcal F\) be a local minimizer. Suppose that \(x^*\) is not a global minimizer. Then there must exist some \(y\in\mathcal F\) such that

        \[
            f(y)<f(x^*).
        \]

        Since \(\mathcal F\) is convex, the point

        \[
            z=\lambda y+(1-\lambda)x^*
        \]

        belongs to \(\mathcal F\) for every \(\lambda\in[0,1]\).

        By the convexity of \(f\),

        \[
        \begin{aligned}
            f(z)
            &\leq\lambda f(y)+(1-\lambda)f(x^*)\\
            &<\lambda f(x^*)+(1-\lambda)f(x^*)\\
            &=f(x^*)
        \end{aligned}
        \]

        whenever \(0<\lambda<1\).

        In fact, \(\|z-x^*\|=\lambda\|y-x^*\|\). Choosing \(0<\lambda<\min\{1,\delta/\|y-x^*\|\}\) puts this better feasible decision inside the local neighborhood, a contradiction.

        Therefore, every local minimizer must also be a global minimizer.

    ???- question "Why does strict convexity guarantee uniqueness? ☠️☠️☠️"
        Suppose two distinct global minimizers exist. What does strict convexity imply about their midpoint?

    ???- proof "Uniqueness under strict convexity"
        If \(u\ne v\) both minimize \(f\) with value \(f^*\), their midpoint is feasible. Strict convexity gives

        \[
        f((u+v)/2)<\tfrac12 f(u)+\tfrac12 f(v)=f^*,
        \]

        a contradiction. By applying the same argument to \(-f\) for strict concavity and maximization problem.

    Every LP has the local-to-global guarantee because its feasible set is convex and its objective is affine. Strict convexity is sufficient for uniqueness in minimization, but the original import problem has a unique optimum even with a linear objective.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Feasibility, boundedness and uniqueness

    For an LP with finitely many non-strict linear constraints, ask three questions in order.

    1. **Is any decision feasible?** If the feasible set is empty, the LP is infeasible.
    2. **Can the objective improve indefinitely?** If so, the LP is unbounded. Otherwise a feasible LP attains its finite optimum.
    3. **How many decisions attain that value?** There is either one optimal decision or infinitely many.

    For example, \(\min_{x\ge0}(-x)\) is unbounded because \(-x\to-\infty\) as \(x\to\infty\).

    ???- question "Unbounded set or unbounded objective? ☠️☠️"
        Compare minimizing and maximizing \(x\) on \([0,\infty)\). Which problem has a finite optimum? What does this tell you about the feasible set?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### When a whole edge is optimal

    Consider

    \[
    \begin{aligned}
    \max_{x\in\mathbb R_+^2}\quad &x_1+x_2\\
    \text{subject to}\quad &5x_1+5x_2\le6.
    \end{aligned}
    \]

    Here \(\mathbb R_+^n=\{x\in\mathbb R^n\mid x_i\ge0,\ i=1,\ldots,n\}\).

    Move the contour \(x_1+x_2=Z\). How high can you raise \(Z\) before the line loses contact with the triangle?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    nu_slider = mo.ui.slider(
        start=0.0,
        stop=2.0,
        step=0.2,
        value=1.2,
        show_value=True,
        label="Objective function value Z"
    )
    nu_slider
    return (nu_slider,)


@app.cell(hide_code=True)
def _(blue, green, np, nu_slider, plt, red):
    _z = nu_slider.value
    _bound = 6/5
    _best = np.isclose(_z, _bound)
    _label, _color = (("Optimal", green) if _best else
                      ("Feasible but suboptimal", blue) if _z < _bound else ("Unattainable", red))
    _fig, _ax = plt.subplots(figsize=(5.6,4.2), layout="constrained")
    _ax.fill([0,_bound,0],[0,0,_bound],color="#d6ede3",ec=green,label="Feasible set")
    _ax.plot([0,_z],[_z,0],color=_color,ls="-" if _best else "--",lw=4 if _best else 2,
             label="Optimal edge" if _best else "Objective contour")
    if _z == 0:
        _ax.scatter(0,0,color=blue,zorder=3)
    _ax.set(xlim=(-.05,1.45),ylim=(-.05,1.45),aspect="equal",xlabel="$x_1$",ylabel="$x_2$",
            title=f"Z = {_z:.1f} · {_label}")
    _ax.legend(loc="upper left",bbox_to_anchor=(1,1))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Dividing the constraint by five gives \(Z\le6/5\). Every point between \((0,1.2)\) and \((1.2,0)\), including both endpoints, attains \(Z^*=1.2\).

    ???- question "Can an LP have exactly two optimal solutions? ☠️☠️"
        Let \(u\ne v\) be optimal. Evaluate the objective at their convex combinations.

    !!! proposition "The set of optimal LP decisions is convex"
        If \(c^\top u=c^\top v=z^*\), then \(w=(1-\lambda)u+\lambda v\) is feasible for every \(\lambda\in[0,1]\), and

        \[
        c^\top w=(1-\lambda)c^\top u+\lambda c^\top v=z^*.
        \]

        Two distinct optimal decisions therefore give infinitely many others. The solver may return any one of them.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Applying the matrix formulation

    For the Part I electricity problem, use \(x=(x_S,x_E)^\top\) and \(c=(40,60)^\top\). The supply requirement, two capacity limits and two nonnegativity bounds give

    \[
    \underbrace{\begin{bmatrix}
    -1&-1\\1&0\\0&1\\-1&0\\0&-1
    \end{bmatrix}}_{A}
    \underbrace{\begin{bmatrix}x_S\\x_E\end{bmatrix}}_x
    \le
    \underbrace{\begin{bmatrix}-3200\\3100\\1000\\0\\0\end{bmatrix}}_b.
    \]

    Check the first row by multiplying it by \(-1\). There are \(m=5\) rows and \(n=2\) columns.

    For example, substituting the original plan \(x=(3100,100)^\top\) gives

    \[
    b-Ax=(0,0,900,3100,100)^\top.
    \]

    These are the slacks in row order. Every entry is nonnegative, so the plan is feasible. The zeros identify the binding supply requirement and Swedish capacity. The last two entries tell us how far each import quantity is above zero.

    Part I built a Pyomo `ConcreteModel` for one numerical instance. Here an `AbstractModel` defines the indexed variables, sums and inequalities once. Supplying different data creates new instances without rewriting the rules.
    """)
    return


@app.cell
def _(pyo):
    def create_lp_model():
        lp = pyo.AbstractModel()
        lp.M = pyo.Set()  # Rows
        lp.N = pyo.Set()  # Columns
        lp.A = pyo.Param(lp.M, lp.N)
        lp.b = pyo.Param(lp.M)
        lp.c = pyo.Param(lp.N)
        lp.x = pyo.Var(lp.N, within=pyo.Reals)

        def row(m, i):
            return sum(m.A[i,j] * m.x[j] for j in m.N) <= m.b[i]

        def cost(m):
            return sum(m.c[j] * m.x[j] for j in m.N)

        lp.constraints = pyo.Constraint(lp.M, rule=row)
        lp.obj = pyo.Objective(rule=cost, sense=pyo.minimize)
        return lp

    return (create_lp_model,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The helper converts NumPy arrays into indexed Pyomo data. Python counts from zero, so the first mathematical row has index 0.
    """)
    return


@app.function
def create_parameters(A, b, c):
    M, N = A.shape
    if b.shape != (M,) or c.shape != (N,):
        raise ValueError("Incompatible LP dimensions")
    return {
        None: {
            "N": {None: list(range(N))},
            "M": {None: list(range(M))},
            "c": {i: float(c[i]) for i in range(N)},
            "A": {
                (m, i): float(A[m, i])
                for m in range(M)
                for i in range(N)
            },
            "b": {m: float(b[m]) for m in range(M)},
        }
    }


@app.cell
def _(np):
    # Use Ax <= b throughout. Each row encodes one constraint.
    A = np.array([[-1,-1], [1,0], [0,1], [-1,0], [0,-1]])
    b = np.array([-3200, 3100, 1000, 0, 0])
    c = np.array([40, 60])
    return A, b, c


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Original import limits

    We solve each instance with HiGHS. Using `load_solutions=False` lets us inspect the termination condition before loading any values. Pyomo can handle either inequality direction. We choose the same direction in every row so the code mirrors the mathematics. In this model, changing a limit changes only the data. The reported cost is in euros for one hour.
    """)
    return


@app.cell
def _(A, b, c, create_lp_model, mo, pyo):
    model = create_lp_model()

    def solve_lp(A, b, c):
        problem = model.create_instance(create_parameters(A, b, c))
        result = pyo.SolverFactory("highs").solve(problem, load_solutions=False)
        if pyo.check_optimal_termination(result):
            problem.solutions.load_from(result)
        return problem, result.solver.termination_condition

    def report_lp(problem, status):
        if status != pyo.TerminationCondition.optimal:
            return mo.md(f"**Solver status — {status}**")
        return mo.md(f"""
    | Sweden (MWh) | Estonia (MWh) | Minimum cost | Status |
    |---:|---:|---:|---|
    | {problem.x[0].value:,.0f} | {problem.x[1].value:,.0f} | €{pyo.value(problem.obj):,.0f} | {status} |
    """)

    instance, status_original = solve_lp(A, b, c)
    return instance, report_lp, solve_lp, status_original


@app.cell
def _(instance, report_lp, status_original):
    report_lp(instance, status_original)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Reduced Swedish capacity

    Reduce the Swedish limit to 2,100 MWh. Which entry of the right-hand side changes?
    """)
    return


@app.cell
def _(A, b, c, solve_lp):
    b_reduced = b.copy()
    b_reduced[1] = 2100
    instance_infeasible, status_reduced = solve_lp(A, b_reduced, c)
    return b_reduced, instance_infeasible, status_reduced


@app.cell
def _(instance_infeasible, report_lp, status_reduced):
    report_lp(instance_infeasible, status_reduced)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The feasible set is empty. Together the suppliers can deliver only \(2100+1000=3100\) MWh. Even at both limits, the plan falls 100 MWh short. The figure zooms in on the gap between the capacity region and the minimum purchase requirement.
    """)
    return


@app.cell(hide_code=True)
def _(b_reduced, blue, green, np, plt, red):
    _fig, _ax = plt.subplots(figsize=(7,4.6), layout="constrained")
    _s, _e = b_reduced[1:3]
    _x = np.array([1750,2500])
    _need = -b_reduced[0] - _x
    _ax.fill_between([_x[0],_s], 650, _e, color="#c6e4ee", label="Within both limits")
    _ax.fill_between(_x, _need, 1450, color="#d6ede3", label="Sufficient imports")
    _ax.plot(_x,_need,color=green)
    _ax.plot([1750,_s,_s],[_e,_e,650],color=blue)
    _top = -b_reduced[0]-_s
    _ax.annotate("",(_s,_top),(_s,_e),arrowprops=dict(arrowstyle="<->",color=red,lw=2))
    _ax.text(_s-15, (_top+_e)/2, f"{_top-_e} MWh short", ha="right",va="center",color=red)
    _ax.set(xlim=_x,ylim=(700,1350),aspect="equal",xlabel="Swedish imports (MWh)",
            ylabel="Estonian imports (MWh)",title="Infeasible electricity imports")
    _ax.legend(loc="upper left",bbox_to_anchor=(1,1))
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Equal prices and additional capacity

    Restore Sweden's limit to 3,100 MWh and raise its price to match Estonia's €60/MWh. Every allocation meeting demand exactly now costs \(60\times3200=192\,000\)€. With the original limits, Swedish imports can range from 2,200 to 3,100 MWh at that cost.

    Now suppose a new 700 MW cable raises Estonia's limit to 1,700 MWh over the hour. Equal prices make suppliers interchangeable at the margin. The cable expands the range of optimal allocations:

    \[
        \mathcal{X}^*=\{(x_S,3200-x_S)\mid 1500\leq x_S\leq 3100\}.
    \]

    To check the endpoints, subtract the maximum Estonian import from the requirement. Sweden must supply at least \(3200-1700=1500\) MWh. At the other endpoint Sweden supplies its full capacity and Estonia supplies the remaining 100 MWh. Moving along the edge replaces one MWh from one supplier with exactly one from the other, at zero change in cost.

    HiGHS reports one allocation. An optimal termination status alone cannot establish uniqueness.
    """)
    return


@app.cell
def _(A, b, np, solve_lp):
    b_expanded = b.copy()
    b_expanded[2] = 1700
    equal_prices = np.array([60, 60])
    instance_nonunique, status_equal = solve_lp(A, b_expanded, equal_prices)
    return b_expanded, instance_nonunique, status_equal


@app.cell
def _(instance_nonunique, report_lp, status_equal):
    report_lp(instance_nonunique, status_equal)
    return


@app.cell(hide_code=True)
def _(
    b_expanded,
    blue,
    green,
    instance_nonunique,
    np,
    plt,
    pyo,
    red,
    status_equal,
):
    _fig, _ax = plt.subplots(figsize=(8,5.5),layout="constrained")
    _s, _e = b_expanded[1:3]
    _d = -b_expanded[0]
    _x = np.array([_d-_e,_s])
    _y = _d-_x
    _ax.fill([*_x,_s], [*_y,_e], fc="#d6ede3",ec=green,label="Feasible region")
    _ax.plot(_x,_y,lw=4,color=blue,label="All optimal plans")
    _ax.scatter(_x,_y,fc="white",ec=blue,s=90,zorder=3)
    if status_equal == pyo.TerminationCondition.optimal:
        _ax.scatter(instance_nonunique.x[0].value,instance_nonunique.x[1].value,
                    marker="*",color=red,s=145,zorder=4,label="HiGHS solution")
    _ax.set(xlim=(1250,3350),ylim=(0,1900),aspect="equal",xlabel="Swedish imports (MWh)",
            ylabel="Estonian imports (MWh)",title="Every plan on the blue edge costs €192,000")
    _ax.legend(loc="lower left")
    _ax.grid(alpha=.15)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ???- question "How far can imports vary at the optimum? ☠️☠️☠️"
        Fix the optimal cost by adding \(c^\top x=z^*\) to the original constraints. Minimize and then maximize \(x_S\) over that set. Why do different answers rule out uniqueness? How would you check uniqueness for a model with many variables?

    Part III asks how much a change in a constraint is worth. Would extra Swedish capacity save as much at equal prices as it did in Part I?
    """)
    return


if __name__ == "__main__":
    app.run()
