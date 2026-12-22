import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Inventory Models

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


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import scipy.optimize as opt

    return mo, np, opt, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Inventory is a stock measured at a point in time. Receipts and sales are flows measured over an interval. If there are no other inflows or losses, the balance is

    \[
        I_{t+1}=I_t+A_t-S_t.
    \]

    Here \(I_t\) is opening stock, \(A_t\) is the quantity received and \(S_t\) is the quantity sold during period \(t\). If all demand is satisfied, \(S_t=D_t\). An order placed today may arrive later, so we distinguish orders from receipts.

    The same accounting applies to a forest, where growth adds to standing volume and harvesting and natural losses reduce it. Our question for a firm is how much to replenish and when.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Economic order quantity

    The economic order quantity (EOQ) model can be derived from the inventory balance equation together with assumptions about demand, replenishment, and inventory costs. We will consider it in continuous time, which makes the derivation particularly convenient by allowing the use of calculus. The model uses the following variables and parameters:

    | Symbol | Description | Unit | Assumptions |
    |---|---|---|---|
    | $D$ | Demand rate | Units/time | Demand is constant, known, and continuous over time. $D>0$. |
    | $Q$ | Order quantity | Units/order | Every order contains the same quantity $Q>0$. This is the decision variable. |
    | $I(t)$ | Inventory level at time $t$ | Units | Inventory decreases at rate $D$ between deliveries. Shortages are not allowed, so $I(t)\geq 0$. |
    | $K$ | Fixed ordering cost | €/order | Each order incurs the same fixed cost $K>0$, independent of the order quantity. |
    | $h$ | Inventory holding cost | €/(unit·time) | Holding costs are constant and proportional to the inventory level and the time held. $h>0$. |
    | $T$ | Length of an ordering cycle | Units of time | Each cycle has the same length, which we will show is $T=Q/D$. |

    We also make the following assumptions, which are reflected in the formulation of the model:

    | Assumption | Description |
    |---|---|
    | Instantaneous replenishment | The entire order quantity $Q$ arrives at once, rather than gradually. |
    | No shortages | Demand is always satisfied, and inventory cannot become negative. |
    | No quantity discounts | The purchase price per unit does not depend on the order quantity. |
    | Unlimited planning horizon | The inventory cycle repeats indefinitely under identical conditions. We minimize long-run average annual costs. |
    | No capacity constraints | There are no restrictions on storage capacity or maximum order quantity. |

    Use a consistent time unit for demand and holding costs. We use years here and weeks in the simulation. The simplified model gives us a benchmark for both.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Inventory dynamics

    How do we move from the discrete-time balance equation to a continuous-time model? Suppose that demand occurs at the constant rate \(D\), and consider a short time interval \(\Delta t\) during which no delivery arrives. Inventory falls by \(D\Delta t\), so

    \[
        I(t+\Delta t)-I(t)=-D\Delta t.
    \]

    Dividing by \(\Delta t\) and taking the limit as \(\Delta t\) approaches zero gives the differential equation

    \[
        \frac{dI(t)}{dt}=-D.
    \]

    This equation holds *between deliveries*. When a new order arrives, inventory instead increases instantaneously by \(Q\).

    Integrating the differential equation gives

    \[
        \begin{aligned}
            \int\frac{dI(t)}{dt}dt &= I(t) \\
            &= \int-Ddt \\
            &= -Dt+C_0
        \end{aligned}
    \]

    where \(C_0\) is an integration constant. Let \(t=0\) be the moment immediately after receiving an order. With positive holding costs, delaying a delivery until the last unit is used saves holding costs without causing a shortage. Thus the initial condition is \(I(0)=Q\). Therefore, \(C_0=Q\), and

    \[
        I(t)=Q-Dt,\qquad 0\leq t<T.
    \]

    To find when inventory reaches zero, we solve

    \[
        \begin{aligned}
            I(T^-)&=Q-DT=0,\\
            T&=\frac{Q}{D}.
        \end{aligned}
    \]

    At replenishment \(I(T^+)=Q\). Thus, each ordering cycle lasts \(Q/D\) years. The same process then repeats: inventory jumps up to \(Q\) when the next delivery arrives and decreases at the constant demand rate until the following delivery.

    The illustration uses \(D=1200\) units/year and \(Q=240\) units.
    """)
    return


@app.cell(hide_code=True)
def _(plt):
    # Illustrative inventory trajectory: three identical ordering cycles
    demand_rate = 1200  # Units/year
    order_size = 240    # Units/order
    cycle_length = order_size / demand_rate  # Years

    fig_cycle, ax_cycle = plt.subplots(figsize=(9, 4.5))

    for cycle in range(3):
        start = cycle * cycle_length
        end = (cycle + 1) * cycle_length
        ax_cycle.plot([start, end], [order_size, 0], color="tab:blue", linewidth=2.5)
        if cycle < 2:
            # Inventory arrives instantaneously at the start of the next cycle.
            ax_cycle.plot([end, end], [0, order_size], color="tab:blue", linewidth=2.5)

    ax_cycle.axhline(
        order_size / 2,
        color="tab:green",
        linestyle="--",
        linewidth=1.8,
        label=r"Average inventory $\overline{I}=Q/2$",
    )

    ax_cycle.set_xticks(
        [i * cycle_length for i in range(4)],
        [r"$0$", r"$T$", r"$2T$", r"$3T$"],
    )
    ax_cycle.set_yticks([0, order_size / 2, order_size],
                  [r"$0$", r"$Q/2$", r"$Q$"])
    ax_cycle.set_xlim(0, 3 * cycle_length + 0.02)
    ax_cycle.set_ylim(0, 1.15 * order_size)
    ax_cycle.set_xlabel("Time")
    ax_cycle.set_ylabel("Inventory (units)")
    ax_cycle.set_title("Inventory over three ordering cycles")
    ax_cycle.grid(alpha=0.2)
    ax_cycle.legend(loc="upper right")

    fig_cycle.tight_layout()
    fig_cycle
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Average inventory and ordering frequency

    We now want to calculate the cost of keeping products in inventory. Since holding costs accumulate over time, we first need to know the *average inventory level* during an ordering cycle.

    As the figure shows, inventory decreases linearly from \(Q\) to zero, so we would expect the average to be \(Q/2\). We can verify this by integrating the inventory level over a cycle and dividing by the cycle length:

    \[
        \begin{aligned}
            \overline{I}
            &=\frac{1}{T}\int_0^T I(t)dt\\
            &=\frac{1}{T}\int_0^T(Q-Dt)dt\\
            &=\frac{1}{T}\left[Qt-\frac{Dt^2}{2}\right]_0^T\\
            &=\frac{1}{T}\left(QT-\frac{DT^2}{2}\right)\\
            &=Q-\frac{DT}{2}.
        \end{aligned}
    \]

    Substituting \(T=Q/D\) gives

    \[
        \overline{I}=Q-\frac{D}{2}\frac{Q}{D}=\frac{Q}{2}.
    \]

    We also need to determine how frequently orders are placed, because each order incurs a fixed cost. Since one cycle lasts \(T\) years, the long-run number of orders per year is

    \[
        N(Q)=\frac{1}{T}=\frac{D}{Q}.
    \]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Constructing the cost function

    The relevant annual cost consists of two components: fixed ordering costs and inventory holding costs.

    The annual ordering cost is the cost of one order multiplied by the number of orders per year:

    \[
        C_K(Q)=KN(Q)=K\frac{D}{Q}.
    \]

    The annual holding cost equals the average inventory multiplied by the holding cost per unit per year:

    \[
        C_h(Q)=h\overline{I}=h\frac{Q}{2}.
    \]

    Adding these components gives the relevant annual cost function

    \[
        C(Q)=K\frac{D}{Q}+h\frac{Q}{2}.
    \]

    Why are purchasing costs not included? If the purchase price is \(p\) euros per unit, the total annual cost would be

    \[
        C_{\mathrm{total}}(Q)=pD+K\frac{D}{Q}+h\frac{Q}{2}.
    \]

    Since annual demand \(D\) and the unit price \(p\) are constant, \(pD\) does not depend on the decision variable \(Q\). Omitting this constant changes the value of the objective function but not the optimal order quantity.

    We have now constructed the EOQ optimization problem. Holding costs increase with the order quantity, whereas ordering costs decrease. Choosing the optimal order size requires us to balance these two costs. With \(D=1200\), \(K=50\)€ and \(h=2\)€ per unit per year, the figure below illustrates the trade-off and marks the optimal order quantity by \(Q^*\).
    """)
    return


@app.cell(hide_code=True)
def _(np, plt):

    # EOQ model parameters
    D = 1200  # Annual demand (units/year)
    K = 50    # Fixed ordering cost (€/order)
    h = 2     # Annual holding cost (€/unit/year)

    # Optimal economic order quantity
    Q_star = np.sqrt(2 * K * D / h)

    # Order quantities for plotting
    Q = np.linspace(0.1 * Q_star, 3 * Q_star, 500)

    # Annual cost components
    ordering_cost = K * D / Q
    holding_cost = h * Q / 2
    total_cost = ordering_cost + holding_cost

    # Minimum annual cost
    C_star = K * D / Q_star + h * Q_star / 2

    # Plot
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.plot(Q, ordering_cost, label="Ordering cost $C_K(Q)$", linewidth=2)
    ax.plot(Q, holding_cost, label="Holding cost $C_h(Q)$", linewidth=2)
    ax.plot(Q, total_cost, label="Total cost $C(Q)$", linewidth=2.5)

    # Mark the optimal order quantity
    ax.scatter(Q_star, C_star, color="red", s=75, zorder=5, marker="*")
    ax.axvline(Q_star, color="red", linestyle="--", alpha=0.7)

    ax.annotate(
        rf"$Q^* = {Q_star:.1f}$",
        xy=(Q_star, C_star),
        xytext=(Q_star * 1.4, C_star * 1.4),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=12,
    )

    ax.set_xlabel("Order quantity Q (units)")
    ax.set_ylabel("Annual cost (€)")
    ax.set_title("Economic Order Quantity (EOQ) Model")

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Finding the optimal order quantity

    We can now formulate the EOQ cost-minimization problem as

    \[
        \min_{Q>0}\;C(Q)=\min_{Q>0}\left\{K\frac{D}{Q}+h\frac{Q}{2}\right\}.
    \]

    We restrict \(Q\) to be strictly positive because the ordering-cost term is not defined at \(Q=0\). To find a candidate optimum, we set the first derivative equal to zero:

    \[
        \begin{aligned}
            C'(Q)&=-\frac{KD}{Q^2}+\frac{h}{2}=0,\\
            Q^2&=\frac{2KD}{h},\\
            Q^*&=\sqrt{\frac{2KD}{h}}.
        \end{aligned}
    \]

    We can also check that this candidate is indeed the unique global minimum. The second derivative is

    \[
        C''(Q)=\frac{2KD}{Q^3}>0 \qquad\text{for all }Q>0.
    \]

    Therefore, \(C(Q)\) is strictly convex on its domain, and the stationary point \(Q^*\) is its unique global minimizer.

    Substitution gives \(C(Q^*)=\sqrt{2KDh}\). How costly is a rounding error? For \(\alpha>0\),

    \[
        \frac{C(\alpha Q^*)}{C(Q^*)}=\frac{\alpha+1/\alpha}{2}.
    \]

    An order 20% above the optimum increases relevant cost by only 1.67%. Near the minimum, practical considerations such as pack sizes may matter more than precise rounding.

    ???- question "Optimal costs and sensitivity ☠️☠️"
        Verify by substituting \(Q^*\) into the cost components that the annual ordering cost and annual holding cost are equal at the optimum:

        \[
            C_K(Q^*)=C_h(Q^*).
        \]

        What happens to the optimal order quantity if the demand rate \(D\) doubles while \(K\) and \(h\) remain unchanged? Is \(Q^*\) doubled as well?

    !!! note "What EOQ does and does not optimize"
        The EOQ model assumes that the same order quantity is used in every cycle, and it optimizes only this quantity. In a general multiperiod inventory model, the replenishment quantities can instead be separate decision variables for each period. The balance equation still applies, but we no longer need to assume that every ordering cycle is identical.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Economic production quantity model

    In the EOQ model, we assumed that orders arrive instantaneously, meaning that the entire order quantity $Q$ becomes available at once. However, this assumption is not always realistic. For example, a manufacturing company might produce its own products gradually rather than ordering them from an external supplier.

    The economic production quantity (EPQ) model extends EOQ by allowing inventory to be replenished gradually through production. We replace instantaneous replenishment with production at a finite rate and introduce one additional parameter:

    | Symbol | Description | Unit | Assumptions |
    |---|---|---|---|
    | $P$ | Production rate | Units/year | Production occurs at a constant rate $P>D$. |

    Here, $D$ is still the constant demand rate, and $Q$ now represents the number of units produced during one production run.

    The important difference is that demand continues while production takes place. Consequently, inventory does not accumulate at rate $P$, but at the net rate $P-D$.

    We can express the inventory dynamics as

    $$
        \frac{\text{d}I(t)}{\text{d}t}=
        \begin{cases}
            P-D, & \text{during production},\\
            -D, & \text{when production stops}.
        \end{cases}
    $$

    If $P<D$, production cannot cover long-run demand. If $P=D$, continuous production just meets demand. We require $P>D$ to build stock and allow breaks between runs.

    ### Maximum and average inventory

    Suppose that production begins when inventory reaches zero. Since production takes place at the constant rate $P$, producing a lot of $Q$ units takes

    $$
        T_P=\frac{Q}{P}
    $$

    years.

    During this period, inventory accumulates at rate $P-D$. Therefore, the maximum inventory level is

    $$
        \begin{aligned}
            I_{\max}
            &=(P-D)T_P\\
            &=(P-D)\frac{Q}{P}\\
            &=Q\left(1-\frac{D}{P}\right).
        \end{aligned}
    $$

    This differs from the EOQ model, where the maximum inventory equals $Q$.

    Since inventory increases linearly during production and decreases linearly after production stops, the average inventory over a complete production cycle is

    $$
        \overline I
        =\frac{I_{\max}}{2}
        =\frac{Q}{2}\left(1-\frac{D}{P}\right).
    $$

    Because $P>D$, we have

    $$
        \overline I<\frac Q2.
    $$

    Thus, gradual replenishment reduces the average inventory level compared with instantaneous replenishment.

    ### The optimization problem

    We can now construct the cost function in the same way as in the EOQ model.

    Let $K$ denote the fixed cost of starting a production run and $h$ the annual holding cost per unit.

    Depletion takes $I_{\max}/D=Q/D-Q/P$ years. Adding production time $Q/P$ gives a cycle of $Q/D$ years. Since each production run produces $Q$ units, the number of production runs per year remains $D/Q$. Therefore, the annual setup cost is

    $$
        C_K(Q)=K\frac{D}{Q}.
    $$

    However, the holding cost changes because average inventory is now lower:

    $$
        C_h(Q)=h\frac{Q}{2}\left(1-\frac DP\right).
    $$

    The total relevant annual cost is consequently

    $$
        C(Q)=K\frac{D}{Q}+h\frac{Q}{2}\left(1-\frac{D}{P}\right).
    $$

    The optimization problem becomes

    $$
        \min_{Q>0}\left\{
        K\frac{D}{Q}
        +h\frac{Q}{2}\left(1-\frac{D}{P}\right)
        \right\}.
    $$

    Differentiating the cost function with respect to $Q$ gives

    $$
        C'(Q)=-\frac{KD}{Q^2}+\frac h2\left(1-\frac DP\right).
    $$

    Setting the derivative equal to zero and solving for $Q$ gives the optimal production lot size:

    $$
        Q_{\mathrm{EPQ}}^*
        =\sqrt{\frac{2KD}{h\left(1-\frac{D}{P}\right)}}.
    $$

    Compare this with the EOQ solution:

    $$
        Q_{\mathrm{EOQ}}^*=\sqrt{\frac{2KD}{h}}.
    $$

    Since $0<1-D/P<1$, it follows that

    $$
        Q_{\mathrm{EPQ}}^*>Q_{\mathrm{EOQ}}^*.
    $$

    For identical $D,K,h$, the optimal lot is larger and the minimum relevant cost is lower, $C^*_{\rm EPQ}=\sqrt{2KDh(1-D/P)}$. The figure uses the previous cost parameters and $P=2400$ units/year.

    This follows from the fact that gradual production reduces average inventory and, consequently, holding costs. Because holding costs are lower for any given lot size, it becomes economically optimal to produce larger batches and incur setup costs less frequently.

    An interesting limiting case occurs when the production rate becomes very large:

    $$
        \lim_{P\to\infty}Q_{\mathrm{EPQ}}^*=\lim_{P\to\infty}\sqrt{\frac{2KD}{h\left(1-\frac{D}{P}\right)}}
        =\sqrt{\frac{2KD}{h}}
        =Q_{\mathrm{EOQ}}^*.
    $$

    Thus, the EOQ model can be understood as a limiting case of the EPQ model in which replenishment becomes instantaneous.

    ???- question "Economic production quantity ☠️☠️"

        Suppose that a manufacturing company produces goods at twice the rate at which they are demanded, so that $P=2D$.

        1. Determine the maximum inventory level during a production cycle as a function of $Q$.
        2. Determine the average inventory level during a production cycle.
        3. Show that the optimal production lot size satisfies

            \[
                Q_{\mathrm{EPQ}}^*=\sqrt{2}\,Q_{\mathrm{EOQ}}^*.
            \]

        4. Explain why gradual production leads to a larger optimal production lot size than instantaneous replenishment.
    """)
    return


@app.cell(hide_code=True)
def _(np, plt):

    # Model parameters
    _epq_D = 1200
    _epq_P = 2400
    _epq_K = 50
    _epq_h = 2

    # Optimal lot sizes
    _epq_Q_eoq = np.sqrt(2 * _epq_K * _epq_D / _epq_h)
    _epq_Q_epq = np.sqrt(
        2 * _epq_K * _epq_D /
        (_epq_h * (1 - _epq_D / _epq_P))
    )

    # Inventory levels and cycle durations
    _epq_I_max = _epq_Q_epq * (1 - _epq_D / _epq_P)

    _epq_T_eoq = _epq_Q_eoq / _epq_D
    _epq_T_epq = _epq_Q_epq / _epq_D
    _epq_T_prod = _epq_Q_epq / _epq_P

    # Create figure
    epq_corrected_fig, (_epq_ax1, _epq_ax2) = plt.subplots(
        1, 2, figsize=(14, 5.5)
    )

    # --------------------------------------------------
    # 1. Inventory trajectories at optimal lot sizes
    # --------------------------------------------------

    _epq_horizon = 3 * _epq_T_epq

    # EOQ: instantaneous replenishment
    for _epq_i in range(5):
        _epq_start = _epq_i * _epq_T_eoq
        _epq_end = min(_epq_start + _epq_T_eoq, _epq_horizon)

        if _epq_start >= _epq_horizon:
            break

        # Instantaneous delivery
        _epq_ax1.plot(
            [_epq_start, _epq_start],
            [0, _epq_Q_eoq],
            color="tab:blue",
            linestyle="--",
            linewidth=1.8,
        )

        # Inventory depletion
        _epq_ax1.plot(
            [_epq_start, _epq_end],
            [_epq_Q_eoq,
             _epq_Q_eoq - _epq_D * (_epq_end - _epq_start)],
            color="tab:blue",
            linestyle="--",
            linewidth=2,
            label=(
                rf"EOQ: $Q^*={_epq_Q_eoq:.1f}$"
                if _epq_i == 0 else None
            ),
        )

    # EPQ: gradual production and depletion
    for _epq_i in range(3):
        _epq_start = _epq_i * _epq_T_epq

        _epq_ax1.plot(
            [
                _epq_start,
                _epq_start + _epq_T_prod,
                _epq_start + _epq_T_epq,
            ],
            [0, _epq_I_max, 0],
            color="tab:green",
            linewidth=2.5,
            label=(
                rf"EPQ: $Q^*={_epq_Q_epq:.1f}$"
                if _epq_i == 0 else None
            ),
        )

    _epq_ax1.set_xlim(0, _epq_horizon)
    _epq_ax1.set_ylim(bottom=0)
    _epq_ax1.set_xlabel("Time (years)")
    _epq_ax1.set_ylabel("Inventory level (units)")
    _epq_ax1.set_title("Inventory at Optimal Lot Sizes")
    _epq_ax1.grid(alpha=0.25)
    _epq_ax1.legend()

    # --------------------------------------------------
    # 2. Annual cost comparison
    # --------------------------------------------------

    _epq_Q_values = np.linspace(
        0.4 * _epq_Q_eoq,
        2.2 * _epq_Q_epq,
        500,
    )

    # EOQ and EPQ total costs
    _epq_C_eoq = (
        _epq_K * _epq_D / _epq_Q_values
        + _epq_h * _epq_Q_values / 2
    )

    _epq_C_epq = (
        _epq_K * _epq_D / _epq_Q_values
        + _epq_h * _epq_Q_values / 2
        * (1 - _epq_D / _epq_P)
    )

    # Optimal costs
    _epq_C_eoq_star = (
        _epq_K * _epq_D / _epq_Q_eoq
        + _epq_h * _epq_Q_eoq / 2
    )

    _epq_C_epq_star = (
        _epq_K * _epq_D / _epq_Q_epq
        + _epq_h * _epq_Q_epq / 2
        * (1 - _epq_D / _epq_P)
    )

    # Cost curves
    _epq_ax2.plot(
        _epq_Q_values, _epq_C_eoq,
        color="tab:blue",
        linestyle="--",
        linewidth=2,
        label="EOQ total cost",
    )

    _epq_ax2.plot(
        _epq_Q_values, _epq_C_epq,
        color="tab:green",
        linewidth=2.5,
        label="EPQ total cost",
    )

    # Mark the two optimal lot sizes
    for _epq_q, _epq_c, _epq_color, _epq_label in [
        (_epq_Q_eoq, _epq_C_eoq_star, "tab:blue", "EOQ"),
        (_epq_Q_epq, _epq_C_epq_star, "tab:green", "EPQ"),
    ]:
        _epq_ax2.scatter(
            _epq_q, _epq_c,
            color=_epq_color, s=85, zorder=5,
        )

        _epq_ax2.axvline(
            _epq_q,
            color=_epq_color,
            linestyle=":",
            alpha=0.7,
        )

        _epq_ax2.annotate(
            rf"{_epq_label}: $Q^*={_epq_q:.1f}$",
            xy=(_epq_q, _epq_c),
            xytext=(20, 35),
            textcoords="offset points",
            arrowprops=dict(arrowstyle="->", color=_epq_color),
            color=_epq_color,
        )

    _epq_ax2.set_xlabel("Lot size Q (units)")
    _epq_ax2.set_ylabel("Annual cost (€)")
    _epq_ax2.set_title("Optimal Lot Size: EOQ vs EPQ")
    _epq_ax2.grid(alpha=0.25)
    _epq_ax2.legend()

    epq_corrected_fig.tight_layout()
    epq_corrected_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Uncertain demand simulation

    EOQ and EPQ assume constant, known demand. However, in many practical applications, demand is uncertain and may vary considerably between periods. This uncertainty can make it difficult to determine when and how much inventory should be replenished.

    We can extend our inventory models by allowing demand to be stochastic. Instead of assuming a constant demand rate, we assume that demand in each period follows a Poisson distribution:

    $$
    D_t\sim\operatorname{Poisson}(\lambda),
    $$

    where $\lambda$ denotes the expected demand per period. We assume independent counts across periods. The Poisson distribution imposes \(\operatorname{Var}(D_t)=\lambda\). At 50 units per week the standard deviation is about 7.07 units. Check this assumption against data, as demand can be more variable.

    We will use a simulation model to investigate how different ordering policies perform under uncertain demand. The model allows us to specify different ordering rules, delivery lead times, and economic costs. We can then compare these policies by simulating inventory dynamics over multiple periods.

    ### Model parameters and variables

    In addition to the variables introduced in the EOQ model, we introduce the following parameters and variables:

    | Symbol | Description | Unit | Assumptions |
    |---|---|---|---|
    | $D_t$ | Demand during period $t$ | Units | Independent Poisson random variables with expected value $\lambda$. |
    | $\lambda$ | Expected demand per period | Units/period | Constant and known, with $\lambda\geq 0$. |
    | $I_0$ | Initial inventory | Units | Known and nonnegative. |
    | $I_t$ | Inventory before arrivals in period $t$ | Units | Inventory cannot be negative. |
    | $q_t$ | Quantity ordered during period $t$ | Units | Determined by the ordering policy. |
    | $R$ | Reorder threshold | Units | An order is placed when the inventory position is at or below $R$ under the fixed-lot policy. |
    | $\ell$ | Delivery lead time | Periods | Known, constant, and a nonnegative integer. |
    | $A_t$ | Quantity received during period $t$ | Units | Includes immediate deliveries. |
    | $L_t$ | Lost sales during period $t$ | Units | Demand that cannot be satisfied is lost rather than backordered. |
    | $c$ | Unit purchasing cost | €/unit | Constant for all orders. |
    | $p$ | Lost-sales penalty | €/unit | Constant cost for each unit of unsatisfied demand. |
    | $T$ | Simulation horizon | Periods | Number of periods simulated. |
    | $N$ | Number of simulations | Simulations | Independent demand realizations used to estimate expected costs. |

    The fixed ordering cost $K$ and holding cost $h$ retain their earlier interpretations, but $h$ is now measured in euros per unit per simulation period. Here, $T$ denotes the number of discrete simulation periods, rather than the ordering-cycle duration used in the EOQ derivation.

    ### Inventory dynamics

    The model operates in discrete time. At the beginning of each period, previously ordered products scheduled for delivery arrive. The ordering policy then determines whether a new order should be placed.

    If the delivery lead time is zero, the new order arrives immediately. Otherwise, it is scheduled to arrive in a future period. Demand is then realized, and the remaining inventory is recorded.

    Let $A_t$ denote all deliveries received during period $t$, including any immediately delivered orders. The inventory balance equation becomes

    $$
        I_{t+1}=I_t+A_t-S_t,
    $$

    where $S_t$ denotes the quantity of demand actually satisfied:

    $$
        S_t=\min\{D_t,I_t+A_t\}.
    $$

    If demand exceeds available inventory, the difference is recorded as lost sales:

    $$
        L_t=D_t-S_t.
    $$

    Consequently, the inventory balance can also be written as

    $$
        I_{t+1}=I_t+A_t-D_t+L_t.
    $$

    Unlike the deterministic EOQ model, inventory now follows a stochastic trajectory because demand varies between periods.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Ordering policies

    An ordering policy determines how much to order based on the information available when the decision is made.

    For example, a simple fixed-lot policy orders $Q$ units whenever the inventory position falls to or below a threshold $R$:

    $$
        q_t=
        \begin{cases}
            Q, & IP_t\leq R,\\
            0, & IP_t>R,
        \end{cases}
    $$

    where $IP_t$ is the inventory position, defined as the inventory currently available after scheduled deliveries plus the quantity of outstanding orders.

    For example, 10 units on hand and 40 outstanding give \(IP_t=10+40=50\). At \(R=20\) we wait. We allow at most one lot per review, so a small \(Q\) can limit service even with frequent orders.

    With known independent demand, past sales cannot improve the demand forecast. The policy can still improve. An order-up-to policy orders \(\max(0,S-IP_t)\) each period. An \((s,S)\) policy orders \(S-IP_t\) only when \(IP_t\le s\), where \(s<S\).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Economic costs

    We evaluate the performance of an ordering policy using four cost components: fixed ordering costs, purchasing costs, holding costs, and the costs associated with lost sales.

    The cost incurred during period $t$ is

    $$
        C_t
        =
        K\mathbf{1}_{\{q_t>0\}}
        +cq_t
        +hI_{t+1}
        +pL_t,
    $$

    where $\mathbf{1}_{\{q_t>0\}}$ equals one if an order is placed and zero otherwise.

    Purchasing and fixed ordering costs are incurred when orders are placed, even if delivery occurs after the simulation ends. Holding costs are approximated using inventory remaining at the end of each period. The model assigns no remaining value to inventory at the end of the simulation horizon. We start with no outstanding orders and treat initial inventory as already paid for. These assumptions matter over 52 weeks. To study steady-state costs, check sensitivity to the horizon and consider discarding an initial warm-up period.

    Our objective is to find an ordering policy that minimizes the expected total cost:

    $$
        \min_{\pi}\;
        \mathbb E_\pi\left[
        \sum_{t=0}^{T-1}C_t
        \right],
    $$

    where $\pi$ denotes the ordering policy.

    Because the costs depend on random demand, we can approximate their expected value using Monte Carlo simulation. If we simulate $N$ independent demand trajectories, the expected total cost can be estimated as

    $$
        \widehat C(\pi)
        =
        \frac{1}{N}
        \sum_{j=1}^{N}
        \sum_{t=0}^{T-1}C_{t,j}(\pi).
    $$

    We can then use numerical optimization to find the parameters of an ordering policy that minimize this estimated cost. The stock limit on sales and the reorder indicator can change order timing abruptly, making the objective difficult to optimize with derivatives.

    An important advantage of simulation is that we can investigate inventory policies even when deriving an analytical solution is difficult. However, the results depend on our assumptions about demand, costs, and the ordering process.

    ## Implementation

    The following Python class defines the simulation model. We specify the cost parameters, delivery lead time, and an ordering policy. The ordering policy is a function that receives a dictionary called `state`, containing the information supplied by the model when the ordering decision is made. It returns the quantity to order. We can change the policy without rewriting the simulation.

    For simplicity, the model assumes that even unmet demand is observed. In practice, demand is often only partly observable during stockouts, because we may only see completed sales.

    We measure service by the unit fill rate \(\sum_{j,t} S_{t,j}/\sum_{j,t}D_{t,j}\) for positive total demand. Frequent small shortages can coexist with a high fill rate.
    """)
    return


@app.cell
def _(np, plt):
    class InventorySimulator:
        """Periodic-review inventory simulation with interchangeable ordering rules.

        Each period: receive scheduled deliveries, choose an order,
        receive immediate orders and observe demand.
        Unmet demand is lost, not backordered.

        Costs:
          setup_cost: fixed amount per nonzero order (€/order)
          unit_cost: purchase cost (€/unit ordered)
          holding_cost: inventory holding cost (€/unit/period)
          lost_sale_cost: cost per unit of unsatisfied demand (€/unit)

        Costs are charged when an order is placed, at each period end
        for remaining inventory, and when demand is lost.
        """

        def __init__(self, policy, lead_time=0, *, setup_cost=0.0,
                     unit_cost=0.0, holding_cost=0.0, lost_sale_cost=0.0):
            if not callable(policy):
                raise TypeError("policy must be callable")
            if not isinstance(lead_time, (int, np.integer)) or lead_time < 0:
                raise ValueError("lead_time must be a nonnegative integer")
            for name, value in {
                "setup_cost": setup_cost,
                "unit_cost": unit_cost,
                "holding_cost": holding_cost,
                "lost_sale_cost": lost_sale_cost,
            }.items():
                if not np.isscalar(value) or not np.isfinite(value) or value < 0:
                    raise ValueError(f"{name} must be finite and nonnegative")

            self.policy = policy
            self.lead_time = int(lead_time)
            self.setup_cost = float(setup_cost)
            self.unit_cost = float(unit_cost)
            self.holding_cost = float(holding_cost)
            self.lost_sale_cost = float(lost_sale_cost)

        @staticmethod
        def _as_matrix(demand, T, N):
            arr = np.asarray(demand, dtype=float)
            if arr.ndim == 1 and N == 1:
                arr = arr[:, None]
            if arr.shape != (T, N) or not np.all(np.isfinite(arr)) or np.any(arr < 0):
                raise ValueError("demand must be nonnegative with shape (T, N)")
            return arr

        def simulate(self, I0, T, *, lam=50, N=1, demand=None, seed=None,
                     policy=None):
            """Return a dictionary of arrays with shape (T, N).
            Inventory and cumulative cost have T+1 rows. N=1 drops the path axis.
            A policy override applies to this run only. With custom demand, set
            lam to the forecast supplied to the policy.
            """
            if not isinstance(T, (int, np.integer)) or T < 1:
                raise ValueError("T must be a positive integer")
            if not isinstance(N, (int, np.integer)) or N < 1:
                raise ValueError("N must be a positive integer")
            if not np.isfinite(I0) or I0 < 0 or not np.isfinite(lam) or lam < 0:
                raise ValueError("I0 and lam must be finite and nonnegative")
            active_policy = self.policy if policy is None else policy
            if not callable(active_policy):
                raise TypeError("policy must be callable")

            demands = (np.random.default_rng(seed).poisson(lam, size=(T, N))
                       if demand is None else self._as_matrix(demand, T, N))

            names = ("orders", "receipts", "sold", "lost_sales", "on_order",
                     "setup_cost", "purchase_cost", "holding_cost", "lost_sale_cost")
            result = {name: np.zeros((T, N), dtype=float) for name in names}
            result["inventory"] = np.zeros((T + 1, N), dtype=float)
            result["inventory"][0, :] = I0
            result["demand"] = demands

            def history(values):
                view = values.view()
                view.flags.writeable = False
                return view

            for j in range(N):
                stock = float(I0)
                # Accounting for the arrival of orders
                pipeline = {}

                for t in range(T):
                    # Add arrived orders to stock, if none then add 0
                    arriving = pipeline.pop(t, 0.0)
                    stock += arriving
                    # Received orders in period t
                    result["receipts"][t, j] = arriving
                    # Sum of orders at period t
                    outstanding = sum(pipeline.values())

                    state = {
                        "t": t,
                        "on_hand": stock,
                        "on_order": outstanding,
                        "inventory_position": stock + outstanding,
                        "last_demand": None if t == 0 else float(demands[t - 1, j]),
                        # History slices are views. Policies must treat them as read-only.
                        "demand_history": history(demands[:t, j]),
                        "order_history": history(result["orders"][:t, j]),
                        "lost_sales_history": history(result["lost_sales"][:t, j]),
                        "lead_time": self.lead_time,
                        "expected_demand": lam,
                    }
                    # Compute the order quantity according to the policy
                    quantity = active_policy(state)
                    if not np.isscalar(quantity) or not np.isfinite(quantity) or quantity < 0:
                        raise ValueError("policy must return a finite nonnegative quantity")
                    quantity = float(quantity)
                    result["orders"][t, j] = quantity

                    # If lead time is assumed to zero i.e. immediate delivery add order to stock
                    if self.lead_time == 0:
                        stock += quantity
                        result["receipts"][t, j] += quantity
                    # If lead time is positive add to pipeline
                    elif quantity > 0:
                        due = t + self.lead_time
                        pipeline[due] = pipeline.get(due, 0.0) + quantity

                    # Compute sold, unsold and stock items
                    units_sold = min(stock, float(demands[t, j]))
                    units_lost = float(demands[t, j]) - units_sold
                    stock -= units_sold

                    result["sold"][t, j] = units_sold
                    result["lost_sales"][t, j] = units_lost
                    result["inventory"][t + 1, j] = stock
                    result["on_order"][t, j] = sum(pipeline.values())
                    result["setup_cost"][t, j] = self.setup_cost * (quantity > 0)
                    result["purchase_cost"][t, j] = self.unit_cost * quantity
                    result["holding_cost"][t, j] = self.holding_cost * stock
                    result["lost_sale_cost"][t, j] = self.lost_sale_cost * units_lost

            result["total_cost"] = sum(result[k] for k in
                ("setup_cost", "purchase_cost", "holding_cost", "lost_sale_cost"))
            result["cumulative_cost"] = np.vstack((
                np.zeros((1, N)), np.cumsum(result["total_cost"], axis=0)))

            if N == 1:
                return {name: arr[:, 0] for name, arr in result.items()}
            return result

        @staticmethod
        def cost(results, *, per_period=False):
            """Return mean simulated cost

            By default, each path's costs are summed across all T periods
            If per_period=True, divide by T for an average cost per period
            """
            costs = np.asarray(results["total_cost"], dtype=float)
            if costs.ndim not in (1, 2) or costs.shape[0] == 0:
                raise ValueError("total_cost must have shape (T,) or (T, N)")
            value = costs.sum(axis=0).mean()
            if per_period:
                value /= costs.shape[0]
            return float(value)

        @staticmethod
        def summarize(results):
            """Average performance across simulated paths."""
            def matrix(key):
                a = np.asarray(results[key])
                return a[:, None] if a.ndim == 1 else a

            demands = matrix("demand")
            sold = matrix("sold")
            orders = matrix("orders")
            inv = matrix("inventory")
            total_dem = demands.sum()
            out = {
                "mean_total_cost": float(matrix("total_cost").sum(axis=0).mean()),
                "mean_cost_per_period": float(matrix("total_cost").sum(axis=0).mean() / len(demands)),
                "mean_end_of_period_inventory": float(inv[1:].mean()),
                "mean_orders_per_path": float((orders > 0).sum(axis=0).mean()),
                "fill_rate": float(sold.sum() / total_dem) if total_dem > 0 else 1.0,
                "mean_lost_sales_per_path": float(matrix("lost_sales").sum(axis=0).mean()),
            }
            for key in ("setup_cost", "purchase_cost", "holding_cost", "lost_sale_cost"):
                out["mean_" + key] = float(matrix(key).sum(axis=0).mean())
            return out

        def plot(self, results, *, max_paths=10, show_flows=True,
                 show_costs=True, figsize=(11, 8)):
            """Plot inventory, optional flows, and cost components."""
            def matrix(key):
                a = np.asarray(results[key])
                return a[:, None] if a.ndim == 1 else a

            inv = matrix("inventory")
            T = inv.shape[0] - 1
            N = inv.shape[1]
            nrows = 1 + int(show_flows) + int(show_costs)
            fig, axes = plt.subplots(nrows, 1, figsize=figsize, sharex=True,
                                     squeeze=False)
            axes = axes[:, 0]
            ax = axes[0]
            time = np.arange(T + 1)
            if N == 1:
                ax.step(time, inv[:, 0], where="post", linewidth=2, label="Inventory")
            else:
                for j in range(min(N, max_paths)):
                    ax.step(time, inv[:, j], where="post", color="tab:blue",
                            alpha=0.3, linewidth=1,
                            label="Individual paths" if j == 0 else None)
                ax.plot(time, inv.mean(axis=1), color="tab:red", linewidth=2.5,
                        label="Mean inventory")
            ax.set_ylabel("Inventory (units)")
            ax.set_title("Inventory simulation")
            ax.grid(alpha=0.25)
            ax.legend()

            periods = np.arange(T) + 0.5
            next_ax = 1
            if show_flows:
                ax = axes[next_ax]
                next_ax += 1
                for label, key in (("Demand", "demand"), ("Orders", "orders"),
                                   ("Deliveries", "receipts"),
                                   ("Lost sales", "lost_sales")):
                    a = matrix(key)
                    y = a[:, 0] if N == 1 else a.mean(axis=1)
                    ax.plot(periods, y, linewidth=1.5, label=label)
                ax.set_ylabel("Units per period" if N == 1 else "Mean units / period")
                ax.grid(alpha=0.25)
                ax.legend(ncol=4)

            if show_costs:
                ax = axes[next_ax]
                for label, key in (("Setup", "setup_cost"),
                                   ("Purchasing", "purchase_cost"),
                                   ("Holding", "holding_cost"),
                                   ("Lost sales", "lost_sale_cost"),
                                   ("Total", "total_cost")):
                    a = matrix(key)
                    y = a[:, 0] if N == 1 else a.mean(axis=1)
                    ax.plot(periods, y, linewidth=2 if key == "total_cost" else 1.2,
                            label=label)
                ax.set_ylabel("€/period" if N == 1 else "Mean €/period")
                ax.grid(alpha=0.25)
                ax.legend(ncol=5)

            axes[-1].set_xlabel("Time period")
            axes[0].set_xlim(0, T)
            fig.tight_layout()
            return fig


    return (InventorySimulator,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Let us define a simple ordering policy. The `fixed_lot_policy` function creates the threshold rule described above. The first argument, \(Q\), is the order quantity and the optional `reorder_point` argument is the threshold \(R\).
    """)
    return


@app.function
def fixed_lot_policy(Q, reorder_point=0):
    """Order Q units when inventory position is at or below the threshold."""
    if Q <= 0:
        raise ValueError("Q must be positive")

    def rule(state):
        return Q if state["inventory_position"] <= reorder_point else 0.0

    return rule


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    We simulate 500 independent paths of 52 weeks each, starting with 63 units and no outstanding orders.
    """)
    return


@app.cell
def _(InventorySimulator):
    # Order 63 units whenever inventory position is zero.
    baseline_policy = fixed_lot_policy(Q=63, reorder_point=0)
    baseline_simulator = InventorySimulator(
        baseline_policy,
        lead_time=0,
        setup_cost=50,
        holding_cost=1.25,
        lost_sale_cost=0,
    )
    return (baseline_simulator,)


@app.cell
def _(baseline_simulator):
    baseline_results = baseline_simulator.simulate(
        I0=63, T=52, lam=50, N=500, seed=123
    )
    return (baseline_results,)


@app.cell(hide_code=True)
def _(baseline_results, mo, np):
    _mean_sales = np.asarray(baseline_results["sold"]).sum(axis=0).mean()
    _mean_lost = np.asarray(baseline_results["lost_sales"]).sum(axis=0).mean()
    mo.md(rf"""
    ### Comparing simulation with the classical EOQ benchmark

    Let us simulate a simple inventory system for 52 weeks, using an expected weekly demand of $\lambda=50$ units, an ordering cost of €50 per order, and a holding cost of €1.25 per unit per week. We begin with an order quantity of 63 units and an initial inventory of 63 units. The classical EOQ formula gives

    \[
        Q_{{\mathrm{{EOQ}}}}^*=\sqrt{{\frac{{2(50)(50)}}{{1.25}}}}\approx63.25.
    \]

    However, our simulation differs from EOQ in two important ways. First, demand is random and inventory is reviewed only at the beginning of each week, whereas classical EOQ replenishes inventory as soon as it reaches zero. Second, we initially set the lost-sales penalty to zero, meaning that demand left unsatisfied is not counted as a cost.

    In the classical EOQ model, all annual demand is satisfied, giving $50\cdot52=2600$ units sold. With the simple periodic-review policy $Q=63$ and $R=0$, our simulation sells on average {_mean_sales:.1f} units and loses {_mean_lost:.1f} units of demand over 52 weeks.

    We should therefore not interpret a lower simulated cost as evidence that the stochastic policy is more efficient: it may simply be serving fewer customers.

    The next cell checks the inventory and demand balances and reports mean annual cost in euros.
    """)
    return


@app.cell
def _(baseline_results, baseline_simulator, np):
    assert np.allclose(np.diff(baseline_results["inventory"], axis=0),
                       baseline_results["receipts"] - baseline_results["sold"])
    assert np.allclose(baseline_results["demand"],
                       baseline_results["sold"] + baseline_results["lost_sales"])
    assert np.all(baseline_results["inventory"] >= 0)
    baseline_simulator.cost(baseline_results)
    return


@app.cell(hide_code=True)
def _(mo, np):
    mo.md(f"""
    We can compare this with the classical EOQ long-run cost benchmark, calculated from the same weekly demand and holding cost. We multiply weekly costs by 52 to obtain annual costs.

    | Classical benchmark | Value |
    |---|---|
    | EOQ optimum | {np.sqrt((2*50*50)/1.25):.1f} |
    |EOQ annual order cost | {(52*50*50/np.sqrt((2*50*50)/1.25)):.1f} |
    | EOQ annual holding cost | {(52*1.25*np.sqrt((2*50*50)/1.25)/2):.1f} |
    | EOQ annual relevant cost | {(52*50*50/np.sqrt((2*50*50)/1.25)+52*1.25*np.sqrt((2*50*50)/1.25)/2):.1f} |
    """)
    return


@app.cell(hide_code=True)
def _(baseline_results, baseline_simulator, mo, np):
    _baseline_stats = baseline_simulator.summarize(baseline_results)
    _eoq_q = np.sqrt(2 * 50 * 50 / 1.25)
    _eoq_orders = 52 * 50 / _eoq_q
    _baseline_orders = _baseline_stats["mean_orders_per_path"]
    _baseline_avg_stock = _baseline_stats["mean_end_of_period_inventory"]
    _order_cost_difference = 50 * (_eoq_orders - _baseline_orders)
    mo.md(rf"""
    The classical EOQ model predicts approximately

    \[
        N_{{\mathrm{{EOQ}}}}=\frac{{2600}}{{63.25}}\approx41.1
    \]

    orders per year, whereas the simulation places an average of {_baseline_orders:.1f} orders. This accounts for approximately €{_order_cost_difference:.1f} of the difference in annual ordering costs.

    Classical EOQ also predicts an average inventory of

    \[
        \overline I=\frac{{Q_{{\mathrm{{EOQ}}}}^*}}{{2}}\approx31.6
    \]

    units. The simulation has a mean end-of-week inventory of {_baseline_avg_stock:.1f} units, which reduces its reported holding costs. Note that end-of-week inventory is not the same measure as the continuous-time average inventory used in EOQ.

    For a fixed policy, adding a penalty changes cost but leaves orders and sales unchanged. Weekly review and lost sales affect replenishment. The simulation also starts with 63 paid-for units and ends after 52 weeks.

    Holding cost depends on timing. If 50 units sell uniformly over one week, average stock is 25 units (€31.25 holding cost), yet closing stock is zero (€0 under our convention).
    """)
    return


@app.cell
def _(baseline_results, baseline_simulator):
    baseline_simulator.plot(baseline_results)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Optimizing the order quantity

    For \(R=0\) we enumerate all 146 feasible quantities. With \(N\) independent paths of \(T\) weeks, we minimize estimated mean weekly cost

    \[
        \min_{Q\in\{5,\ldots,150\}}\widehat{\overline C}(Q,0),
        \qquad
        \widehat{\overline C}(Q,R)=\frac{1}{NT}\sum_{j=1}^N\sum_{t=0}^{T-1} C_{t,j}(Q,R).
    \]

    Dividing by the fixed horizon leaves the minimizer unchanged. We reuse the same demand paths for every policy (common random numbers). When policy costs are positively correlated, this reduces the variance of their difference.

    For speed, the following function evaluates all paths together for zero lead time, zero unit cost and our fixed starting stock. We check its results against the general simulator.
    """)
    return


@app.cell
def _(baseline_results, np):
    shared_demand = baseline_results["demand"]

    def weekly_costs(demand, Q, R=0, penalty=0):
        """One average weekly cost per path, using the baseline cost parameters."""
        stock = 63
        costs = 0
        for requests in demand:
            order = stock <= R
            balance = stock + Q * order - requests
            stock = np.maximum(balance, 0)
            lost = np.maximum(-balance, 0)
            costs = costs + 50 * order + 1.25 * stock + penalty * lost
        return costs / len(demand)

    quantities = np.arange(5, 151)
    quantity_costs = np.array([weekly_costs(shared_demand, q).mean() for q in quantities])
    best_quantity = int(quantities[quantity_costs.argmin()])
    print("Best Q on these paths:", best_quantity)
    return (
        best_quantity,
        quantities,
        quantity_costs,
        shared_demand,
        weekly_costs,
    )


@app.cell(hide_code=True)
def _(best_quantity, np, plt, quantities, quantity_costs):
    quantity_cost_fig, _quantity_ax = plt.subplots(figsize=(9, 4.5))
    _quantity_ax.plot(quantities, quantity_costs, marker="o", markersize=3,
                      label="Simulated mean cost")
    _quantity_ax.axvline(np.sqrt(2 * 50 * 50 / 1.25), color="tab:gray",
                         linestyle="--", label="Classical EOQ optimum")
    _quantity_ax.scatter(best_quantity, quantity_costs.min(),
                         color="tab:red", zorder=5, label="Simulated optimum")
    _quantity_ax.set_xlabel("Order quantity Q (units)")
    _quantity_ax.set_ylabel("Mean simulated cost (€/week)")
    _quantity_ax.set_title("Order quantity under weekly stochastic demand")
    _quantity_ax.legend()
    _quantity_ax.grid(alpha=0.25)
    quantity_cost_fig.tight_layout()
    quantity_cost_fig
    return


@app.cell(hide_code=True)
def _(best_quantity, mo):
    mo.md(rf"""
    At \(Q={best_quantity}\) we minimize the sample cost within this policy class. Check the fill rate below.

    ???- question "What if the firm could choose never to order? ☠️"
        With no reward for sales and no penalty for shortages, never ordering avoids all future setups and minimizes holding costs. The fixed-lot rule forces replenishment at zero stock. Which objective would better reflect the firm's goals?
    """)
    return


@app.cell
def _(baseline_simulator, best_quantity, shared_demand):
    quantity_result = baseline_simulator.simulate(
        I0=63, T=52, N=500, demand=shared_demand, policy=fixed_lot_policy(best_quantity)
    )
    return (quantity_result,)


@app.cell
def _(
    baseline_simulator,
    best_quantity,
    np,
    quantity_result,
    shared_demand,
    weekly_costs,
):
    assert np.allclose(quantity_result["total_cost"].mean(axis=0),
                       weekly_costs(shared_demand, best_quantity))
    print(f'Fill rate: {baseline_simulator.summarize(quantity_result)["fill_rate"]:.1%}')
    return


@app.cell
def _(quantity_costs):
    print(f"Estimated weekly cost: €{quantity_costs.min():.2f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Optimizing quantity and threshold

    Suppose a sale earns revenue \(v\). Since \(vS_t=vD_t-vL_t\), maximizing profit with policy-independent demand is equivalent to minimizing costs including \(vL_t\) when purchasing costs are already charged separately. If avoided unit costs are accounted for through lost margin instead, avoid counting those costs twice. Lost goodwill may justify an additional penalty.

    We illustrate with \(p=1.50\)€ per lost unit. First we repeat the quantity search with \(R=0\). We keep the same quantity bounds and allow earlier ordering. SciPy's differential evolution searches the integer domain

    \[
        \min_{Q\in\{5,\ldots,150\},\,R\in\{0,\ldots,300\}}
        \widehat{\overline C}(Q,R).
    \]

    The algorithm searches without derivatives. Convergence does not guarantee a global minimum.
    """)
    return


@app.cell
def _(InventorySimulator, opt, quantities, shared_demand, weekly_costs):
    penalty = 1.50
    threshold_simulator = InventorySimulator(
        fixed_lot_policy(63), setup_cost=50, holding_cost=1.25, lost_sale_cost=penalty
    )
    penalized_quantity = int(min(quantities, key=lambda q:
        weekly_costs(shared_demand, q, penalty=penalty).mean()))

    def inventory_objective(x):
        return weekly_costs(shared_demand, *map(int, x), penalty).mean()

    inventory_optimum = opt.differential_evolution(
        inventory_objective, bounds=[(5, 150), (0, 300)],
        integrality=[True, True], seed=123,
    )
    assert inventory_optimum.success
    best_Q, best_R = map(int, inventory_optimum.x)
    return (
        best_Q,
        best_R,
        inventory_objective,
        inventory_optimum,
        penalized_quantity,
        penalty,
        threshold_simulator,
    )


@app.cell
def _(
    best_Q,
    best_R,
    np,
    penalty,
    shared_demand,
    threshold_simulator,
    weekly_costs,
):
    threshold_result = threshold_simulator.simulate(
        I0=63, T=52, N=500, demand=shared_demand,
        policy=fixed_lot_policy(best_Q, best_R),
    )
    assert np.allclose(threshold_result["total_cost"].mean(axis=0),
                       weekly_costs(shared_demand, best_Q, best_R, penalty))
    return


@app.cell(hide_code=True)
def _(best_Q, best_R, inventory_optimum, mo, penalty, validation_demand):
    mo.md(rf"""
    ### Does the policy perform well on new demand paths?

    The search selected a lot size of {best_Q} units and a reorder threshold of {best_R} units. Its estimated cost on the training paths was €{inventory_optimum.fun:.3f} per week.

    We compare the policies on the same {validation_demand.shape[1]:,} new, independent 52-week demand paths. We charge every policy €{penalty:.2f} per lost unit, including those chosen without a penalty.

    **Reading the table.** Each validation result gives the mean weekly cost and its approximate 95% confidence interval,

    \[
        \bar Y \pm 1.96\,\frac{{s_Y}}{{\sqrt{{N}}}}.
    \]

    Here \(Y_j\) is the average weekly cost on path \(j\), and \(s_Y\) is the sample standard deviation of these averages. We use the number of paths \(N\) because inventory carries over between weeks within each path.
    """)
    return


@app.cell(hide_code=True)
def _(
    best_Q,
    best_R,
    best_quantity,
    inventory_objective,
    mo,
    np,
    penalized_quantity,
    threshold_simulator,
):
    validation_demand = np.random.default_rng(456).poisson(50, (52, 2000))
    policies = [
        ("Baseline", 63, 0), ("Selected without penalty", best_quantity, 0),
        ("Penalty, fixed R", penalized_quantity, 0), ("Joint search", best_Q, best_R),
        ("Nearby policy", min(150, best_Q + 1), max(0, best_R - 1)),
    ]
    _rows = ["| Policy | Q | R | Training €/week | Validation €/week (95% CI) | Fill |",
             "|---|---:|---:|---:|---:|---:|"]
    _samples = []
    for _label, _q, _r in policies:
        _train = inventory_objective((_q, _r))
        _run = threshold_simulator.simulate(
            63, 52, N=2000, demand=validation_demand, policy=fixed_lot_policy(_q, _r))
        _y = _run["total_cost"].mean(axis=0)
        _samples.append(_y)
        _margin = 1.96 * _y.std(ddof=1) / np.sqrt(len(_y))
        _fill = threshold_simulator.summarize(_run)["fill_rate"]
        _rows.append(f"| {_label} | {_q} | {_r} | {_train:.3f} | {_y.mean():.3f} ± {_margin:.3f} | {_fill:.1%} |")
    _diff = _samples[-1] - _samples[-2]
    _rows.append(f"\nNearby minus joint search, paired by year, gives €{_diff.mean():+.3f}/week "
                 f"(standard error €{_diff.std(ddof=1)/np.sqrt(len(_diff)):.3f}). "
                 "How much service would you trade for a few cents per week?\n\nNext, we hold the selected policy fixed and delay deliveries.")
    mo.md("\n".join(_rows))
    return (validation_demand,)


@app.cell(hide_code=True)
def _(InventorySimulator, best_Q, best_R, shared_demand):
    # Compare delivery delays using the same policy and demand paths.
    for _delay in (0, 1, 2, 4):
        _sim = InventorySimulator(fixed_lot_policy(best_Q, best_R), lead_time=_delay)
        _trial = _sim.simulate(63, 52, N=500, demand=shared_demand)
        print(f"Lead time {_delay} weeks, fill rate {_sim.summarize(_trial)['fill_rate']:.1%}")
    return


@app.cell(hide_code=True)
def _(best_Q, best_R, np, penalty, plt, shared_demand, weekly_costs):
    _qs = np.arange(10, 131, 3)
    _rs = np.arange(0, 61, 3)
    _cost = np.empty((len(_rs), len(_qs)))
    _fill = np.empty_like(_cost)
    _setup_holding = np.empty_like(_cost)
    for _i, _r in enumerate(_rs):
        for _j, _q in enumerate(_qs):
            _operating = weekly_costs(shared_demand, _q, _r)
            _total = weekly_costs(shared_demand, _q, _r, penalty)
            _setup_holding[_i, _j] = _operating.mean()
            _cost[_i, _j] = _total.mean()
            # The difference in costs equals the penalty times mean lost units.
            _fill[_i, _j] = 100 * (1 - (_total - _operating).mean() /
                                   (penalty * shared_demand.mean()))

    _fig, (_left, _right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    _map = _left.pcolormesh(_qs, _rs, _cost, shading="nearest", cmap="viridis_r")
    _fig.colorbar(_map, ax=_left, label="Estimated €/week including penalty")
    _left.scatter(best_Q, best_R, marker="*", color="red", s=110, label="Joint search")
    _left.legend()
    _left.set(xlabel="Lot size Q", ylabel="Threshold R", title="Weekly cost")

    # For each target, keep the cheapest grid policy that meets or exceeds it.
    _targets = np.arange(60, 100)
    _min_cost = np.array([_setup_holding[_fill >= _t].min() for _t in _targets])
    _right.plot(_targets, _min_cost, color="#126782", linewidth=2.5)
    _right.fill_between(_targets, _min_cost, 0, color="#126782", alpha=.08)
    for _t in (60, 80, 95, 99):
        _y = _min_cost[_t - 60]
        _right.scatter(_t, _y, color="#126782", zorder=3)
        _right.annotate(f"€{_y:.2f}", (_t, _y), xytext=(-19 if _t == 95 else 0, 9),
                        textcoords="offset points", ha="center", color="#12455b")
    _right.set(xlim=(57, 103), ylim=(25, _min_cost.max()+6),
               xticks=[60, 70, 80, 90, 95, 99], xlabel="Minimum unit fill rate (%)",
               ylabel="Setup and holding costs (€/week)", title="Minimum weekly cost by service target")
    _right.grid(axis="y", alpha=.25)
    _right.spines[["top", "right"]].set_visible(False)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The delay experiment holds the policy fixed. Over \(\ell\) independent weeks, demand is Poisson with mean \(\ell\lambda\) and standard deviation \(\sqrt{\ell\lambda}\). A reorder threshold must also account for the wait until the next review.

    The plots use all 500 training paths on a smaller grid (steps of three units). The star marks the optimizer's choice, which can fall between grid points. For each target from 60% to 99%, the right panel shows the lowest weekly setup and holding cost among grid policies that meet or exceed that fill rate. It excludes lost-sales penalties.

    ???- question "Choosing a service target ☠️☠️☠️"
        Which policies meet a 95% fill-rate target? How would you minimize operating cost subject to that target? Would a longer delivery delay change your choice of threshold?

    ## Possible extensions to the model

    For seasonal demand, estimate time-varying means \(\lambda_t\) from historical data. For persistent random variation, one option is

    \[
        \log\lambda_t=\alpha+\beta\log\lambda_{t-1}+\varepsilon_t,\qquad
        \varepsilon_t\overset{\mathrm{iid}}{\sim}\mathcal N(0,\sigma^2),\qquad
        D_t\mid\lambda_t\sim\operatorname{Poisson}(\lambda_t).
    \]

    With conditionally independent counts given the intensity path, this model can generate correlated demand with variance exceeding its mean. The logarithm keeps intensity positive and \(|\beta|<1\) allows a stationary log intensity.

    If a fraction \(\delta\in(0,1]\) of opening stock survives before arrivals and sales, the complete balance becomes

    \[
        \begin{aligned}
            W_t&=(1-\delta)I_t,& S_t&=\min(D_t,\delta I_t+A_t),\\
            L_t&=D_t-S_t,& I_{t+1}&=\delta I_t+A_t-S_t.
        \end{aligned}
    \]

    Disposal costs can depend on waste \(W_t\). Fractional loss suits bulk materials. For individual items with independent survival, draw the surviving count from \(\operatorname{Binomial}(I_t,\delta)\).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Additional material

    For a review of the classical model, see [MIT's inventory notes](https://www.ocw.mit.edu/courses/2-854-introduction-to-manufacturing-systems-fall-2016/6c8fec8f99bcf7059b73b82e96d43901_MIT2_854F16_Inventory.pdf). For a textbook treatment, see Silver, Pyke and Thomas, *Inventory and Production Management in Supply Chains*, 4th edition. The following papers apply inventory models to biomass, perishable goods and emissions.

    + Akhtari, S., Sowlati, T., Siller-Benitez, D. G., & Roeser, D. (2019). *Impact of inventory management on demand fulfilment, cost and emission of forest-based biomass supply chains using simulation modelling.* Biosystems Engineering, 178, 184–199. [https://doi.org/10.1016/j.biosystemseng.2018.11.015](https://doi.org/10.1016/j.biosystemseng.2018.11.015)
    + Hendrix, E. M. T., Pauls-Worm, K. G. J., & de Jong, M. V. (2023). *On order policies for a perishable product in retail.* Informatica, 34(2), 271–283. [https://doi.org/10.15388/23-infor520](https://doi.org/10.15388/23-infor520)
    + Battini, D., Persona, A., & Sgarbossa, F. (2014). *A sustainable EOQ model: Theoretical formulation and applications.* International Journal of Production Economics, 149, 145–153. [https://doi.org/10.1016/j.ijpe.2013.06.026](https://doi.org/10.1016/j.ijpe.2013.06.026)
    + Hua, G., Cheng, T. C. E., & Wang, S. (2011). *Managing carbon footprints in inventory management.* International Journal of Production Economics, 132(2), 178–185. [https://doi.org/10.1016/j.ijpe.2011.03.024](https://doi.org/10.1016/j.ijpe.2011.03.024)
    """)
    return


if __name__ == "__main__":
    app.run()
