# Notation and terminology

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

Entries follow the course chapters. Symbols can change meaning between models. For instance, \(p\) can be a price or a probability. Check the local definition and units.

## Linear Optimization Part I

**Derivative and prime.** \(f'(x)\) is the derivative at \(x\). The condition \(f'(x)=0\) identifies a flat tangent. Check whether the point is a maximum, a minimum or neither, and check boundaries too. In a comparison of two choices, \(x'\) can simply label a second choice.

**Numbers, sets and membership.** \(\mathbb R\) is the set of real numbers, including fractions and negatives. \(\mathbb Z\) contains the integers. \(g\in G\) indicates membership of \(g\) in \(G\). Braces list elements, as in \(G=\{1,2,3\}\). The symbol \(\ne\) denotes inequality.

**Scalar, vector and dimension.** A scalar is one number. A vector \(x=(x_1,\ldots,x_n)\in\mathbb R^n\) is an ordered list of \(n\) real numbers. The subscript selects an entry. The dots indicate omitted entries. A superscript in \(x^k\) usually means a power, but the \(n\) in \(\mathbb R^n\) counts coordinates.

**Function signature.** \(f:\mathbb R^n\to\mathbb R\) takes a vector and returns one number. For example, the rule \(f(x)=40x_1+60x_2\) turns two import quantities into one bill. Writing numbers or letters next to each other means multiplication.

**Linearity.** A linear function preserves weighted sums. For all vectors \(x,y\) and real weights \(\alpha,\beta\),

\[
f(\alpha x+\beta y)=\alpha f(x)+\beta f(y).
\]

This combines **additivity**, \(f(x+y)=f(x)+f(y)\), and **homogeneity of degree one**, \(f(\alpha x)=\alpha f(x)\). Doubling all quantities doubles the bill. More generally, degree \(k\) means the output scales by \(\alpha^k\). Adding a constant fee gives an *affine* rule such as \(40x+5\), which has a nonzero value at zero.

**Bounds and feasibility.** \(0\le x_g\le\bar x_g\) means that generator \(g\) can produce anything from zero through its capacity. A feasible choice obeys every constraint. The collection of such choices is the feasible set \(\mathcal F\). Both \(\ge\) and \(\le\) allow equality at the bound.

**Optimum, max and arg max.** The star in \(x^*\) marks an optimal choice. \(\max\) gives the best value and \(\arg\max\) gives the choice or choices attaining it. If \(R(x)=5x\) on \([0,3]\), the maximum revenue is 15 and the maximizing quantity is 3. The same distinction applies to \(\min\) and \(\arg\min\).

**Solver.** An algorithm or program that searches for a feasible solution and tries to establish whether it is optimal.

**Vertex, binding constraint and slack.** A vertex is a corner of the feasible region. A binding constraint holds with equality. Using 100 of 1,000 MWh leaves 900 MWh of slack. Divisibility allows fractional amounts. Certainty means the calculation treats inputs as known.

## Linear Optimization Part II

**Linear program (LP).** An optimization model with a linear objective and linear constraints. *Programming* here means planning. In \(\min c^\top x\) subject to \(Ax\le b\), \(x\) lists choices, \(c\) lists unit costs and \(b\) lists limits.

**Matrix, rows and columns.** \(A\in\mathbb R^{m\times n}\) is a rectangular table with \(m\) rows and \(n\) columns. Entry \(a_{ij}\) is in row \(i\), column \(j\). Usually each row describes one constraint and each column one decision variable.

**Transpose, dot product and summation.** \(c^\top\) or \(c^T\) turns a column into a row. \(c^\top x=\sum_{j=1}^n c_jx_j\) means multiply matching entries and add them. The limits on \(\sum\) specify the first and last indices to include.

**Matrix inequality.** \(Ax\le b\) requires \(\sum_j a_{ij}x_j\le b_i\) for every row \(i\). Multiplying both sides by a negative number reverses an inequality. The unit vector \(e_i\) has a 1 at position \(i\) and zeros elsewhere, so \(f(e_i)\) isolates coefficient \(i\) of a linear function.

**Set notation.** \(X\subseteq Y\) means every member of \(X\) belongs to \(Y\), allowing equality. The set \(\{x\in\mathbb R^2_+\mid x_1+x_2=6/5\}\) contains all nonnegative pairs whose entries add to 1.2. The condition after the vertical bar restricts membership. \(\forall\) applies a condition to every element, while \(\exists\) requires at least one element to satisfy it.

**Intervals and convex combinations.** \([0,1]\) includes both endpoints. \((0,1)\) excludes both. In \(\lambda x+(1-\lambda)y\), \(\lambda\) between zero and one chooses a point on the line segment from \(y\) to \(x\). A convex set contains the entire segment between any two of its points.

**Convex and concave functions.** A convex function lies on or below the straight chord between any two points on its graph. A concave one lies on or above it. *Strictly* rules out equality inside the chord for distinct endpoints. For a twice differentiable function of one variable, \(f''\ge0\) gives convexity and \(f''\le0\) gives concavity.

**Local, global and unique.** \(\lVert x-x^*\rVert<\varepsilon\) means the distance from \(x\) to \(x^*\) is less than a positive radius epsilon. A local optimum is best among nearby feasible choices. A global one is best over all feasible choices. There may be ties. An infeasible problem has no feasible choice. An unbounded objective can improve without limit.

## Food Network

**Network and arcs.** A node represents a location. An arc \((i,j)\in A\) is a directed connection from node \(i\) to node \(j\). The reverse direction needs its own arc.

**Flow and capacity.** \(x_{ij}\) measures the quantity moving along an arc. Capacity limits that quantity. Flow balance at a node with no production, consumption or storage means total inflow equals total outflow.

**Indexed totals.** \(C(x)=\sum_{(i,j)\in A}c_{ij}x_{ij}\) adds unit cost times tonnes over allowed routes. Replacing \(c_{ij}\) by emissions per tonne \(e_{ij}\) gives total emissions \(E(x)\). CO₂e means carbon dioxide equivalent. An emissions budget \(\overline E\) caps the total.

**Pareto frontier.** A plan dominates another if it is at least as good on both cost and emissions and strictly better on one. The frontier contains the outcomes no other feasible plan dominates.

**Changes and approximations.** \(\Delta C\) means new cost minus old cost. \(\Delta C/C\) is the relative change from an initial cost \(C\). Multiply by 100 for a percentage. \(\approx\) denotes approximate equality. A change from 10% to 12% is 2 percentage points, or a 20% relative increase.

**Elasticity and marginal abatement cost.** Elasticity divides a percentage change in one quantity by a percentage change in another. If a 1% emissions reduction raises cost by about 2%, cost elasticity with respect to emissions is about \(-2\). The marginal abatement cost measures extra euros per additional unit of emissions avoided.

## Linear Optimization Part III

**Sensitivity and shadow price.** How much does the best attainable value change if a limit changes slightly? If an extra MWh of capacity reduces minimum cost by €20, the capacity is worth €20 locally. The cost slope is \(-20\). This rate may change when another constraint becomes binding.

**Primal and dual.** The primal chooses physical activities. Its dual chooses weights on constraints to bound what those activities can achieve.

**Weak and strong duality.** For the minimization model \(Ax\ge b,\ x\ge0\), feasible dual weights satisfy \(y\ge0,\ A^\top y\le c\). Weak duality gives \(b^\top y\le c^\top x\). Strong duality says the optimal values \(d^*\) and \(p^*\) coincide when the LP has a finite optimum. The two sets of variables still have different meanings.

**Multiplier and value function.** A multiplier weights a constraint in a combined expression. For \(g(z)\le s\), the term \(\lambda(g(z)-s)\) is nonpositive at feasible choices when \(\lambda\ge0\). \(V(s)\) tracks the best objective as the limit varies. A kink is a point where the slope changes.

**Dual function.** \(\theta(y)\) gives a lower bound on the minimum for a choice of nonnegative multipliers \(y\). A value of \(-\infty\) means the expression can decrease without limit.

## Mixed Integer Linear Programming

**Integer and binary variables.** An ILP requires integer decisions. A mixed integer linear program (MILP) can combine continuous and integer variables. \(n\in\mathbb Z_{\ge0}\) counts whole packages. A binary variable \(y\in\{0,1\}\) records a yes or no decision.

**LP relaxation.** Replacing \(y\in\{0,1\}\) by \(0\le y\le1\) lets a solver choose fractions. For minimization this gives a lower bound because every original solution remains allowed. Rounding a fractional solution can break constraints.

**Fixed charge and Big M.** In \(0\le x\le My\), switching \(y\) off forces \(x=0\). Switching it on allows up to \(M\). A term \(Fy\) charges the activation fee once. Choose a valid upper bound as tight as possible. An unnecessarily large \(M\) can make the relaxation much too optimistic.

**Implication.** \(a^\top x\le b+M(1-y)\) enforces the limit \(b\) when \(y=1\). With \(y=0\), a sufficiently large \(M\) makes that limit harmless. An implication works in one direction. For example, \(y_A\le y_B\) means choosing A requires B, but B can be chosen alone.

**Optimality gap.** For minimization, a lower bound \(L\) and a feasible cost \(U\) bracket the optimum. The absolute gap \(U-L\) bounds how much improvement is still possible. The notebook scales it by \(\max(1,|U|)\) for a relative gap. Vertical bars around a number give its magnitude, so \(|-5|=5\).

**Semi-continuous quantity.** \(Ly\le x\le Uy\) with binary \(y\) and positive \(L\) permits zero or any amount from \(L\) to \(U\). Here the letters describe purchase limits. The constraint \(\sum_i y_i=1\) selects exactly one option, while \(\sum_i y_i\le k\) permits at most \(k\).

## Probability Theory and Mathematical Preliminaries

**Newsvendor and payoff.** Choose a quantity \(q\) before demand \(D\) is known. Sales are \(\min\{q,D\}\), the smaller of the two. Profit \(\pi(q)\) is random because sales depend on demand. Expected profit averages over possible demands.

**Outcome, event and random variable.** \(\Omega\) contains all possible outcomes. \(\omega\) is one outcome and an event is a set of outcomes. \(X:\Omega\to\mathbb R\) gives each outcome a number. Uppercase \(X\) usually denotes the random quantity and lowercase \(x\) a possible value. \(X\sim\mathcal U(0,100)\) indicates a uniform distribution between 0 and 100.

**Probability and distribution.** \(\mathbb P(A)\) is the probability of event \(A\). The support lists or describes the values a variable can take. The cumulative distribution function (CDF) \(F_X(x)=\mathbb P(X\le x)\) gives the probability up to **and including** \(x\). A jump gives the probability at that exact value.

**Limits and operators.** \(\lim_{x\to\infty}F_X(x)=1\) indicates that cumulative probability approaches 1 as the cutoff grows. The arrow \(\Longrightarrow\) denotes logical implication. A centred dot \(\cdot\) means multiplication.

**Discrete distributions.** A probability mass function (PMF) \(p_X(x)=\mathbb P(X=x)\) assigns probabilities to individual values.

- **Bernoulli** records one success (1) or failure (0), with success probability \(p\).
- **Binomial** counts successes in \(n\) independent trials with the same \(p\). \(\binom nk=n!/[k!(n-k)!]\) counts ways to select \(k\) successes. Factorial means multiplication down to 1, so \(3!=6\) and \(0!=1\).
- **Geometric** counts trials through the first success. Success on trial \(n\) requires \(n-1\) failures first.
- **Poisson** counts events in an interval. At rate \(\lambda\) per hour, the expected count in \(t\) hours is \(\lambda t\).

**Continuous distributions.** A probability density function (PDF) \(f_X\) describes how probability is spread. The integral \(\int_a^b f_X(x)\,dx\) is the area under the curve from \(a\) to \(b\). The probability at any single point is zero for a variable with a density. A density can exceed 1.

- **Uniform** gives equal probability to equal-length subintervals within its range.
- **Exponential** models waiting time at constant event rate \(\lambda\). Its mean is \(1/\lambda\). The expression \(e^{-\lambda t}\) gives the probability of waiting longer than \(t\).
- **Normal or Gaussian** means a symmetric bell-shaped distribution. In \(\mathcal N(\mu,\sigma^2)\), mu is the mean and sigma is the standard deviation. The second parameter here is the variance. Software often asks for the standard deviation instead.

**Events and independence.** \(A\cap B\) means both, \(A\cup B\) means at least one, and \(A^c\) means A does not occur. Independent events obey \(\mathbb P(A\cap B)=\mathbb P(A)\mathbb P(B)\). Mutually exclusive events cannot occur together.

**Conditioning and Bayes' theorem.** \(\mathbb P(A\mid B)\) is the probability of \(A\) among cases where \(B\) occurred. For \(\mathbb P(B)>0\), this gives \(\mathbb P(A\cap B)/\mathbb P(B)\). Bayes' theorem reverses the conditioning by writing the numerator as \(\mathbb P(B\mid A)\mathbb P(A)\).

**Total probability.** A partition splits all possibilities into non-overlapping groups \(A_i\). Weighting each group's probability of B by its share gives \(\mathbb P(B)=\sum_i\mathbb P(B\mid A_i)\mathbb P(A_i)\) for groups of positive probability.

**Expectation and moments.** \(\mathbb E[X]\) is a probability-weighted average. Use \(\sum_x x p_X(x)\) for discrete values or \(\int x f_X(x)\,dx\) over the support for a density. The \(k\)th raw moment is \(\mathbb E[X^k]\). Generally \(\mathbb E[g(X)]\) differs from \(g(\mathbb E[X])\).

**Variance and standard deviation.** \(\operatorname{Var}(X)=\mathbb E[(X-\mu)^2]=\mathbb E[X^2]-\mu^2\) measures average squared distance from the mean. Its square root \(\sigma\) has the original units. \(\mathbb E[X\mid A]\) averages only within event A.

**Dynamics and steady state.** In \(x_{t+1}=f(x_t,u_t)\), the next state depends on today's state and input. Continuous time uses a rate of change \(dx/dt\). A fixed point satisfies \(x^*=f(x^*)\). A stochastic process is a family of random variables indexed by time. Its distribution may settle even as individual values fluctuate. \(t\to\infty\) means looking further and further ahead.

## Inventory Models

**Stock, flow and time.** \(I(t)\) measures units on hand at time \(t\). Demand rate \(D\) measures units per unit of time. Over a short interval \(\Delta t\), constant demand removes \(D\Delta t\) units. Keep the time units consistent throughout.

**Economic order quantity (EOQ).** An order of \(Q\) units lasts \(T=Q/D\) time units. With immediate replenishment and steady use, average inventory is \(\overline I=Q/2\). There are \(D/Q\) orders per unit of time. Fixed ordering cost \(K\) and holding cost \(h\) per unit per time give

\[
C(Q)=K D/Q+hQ/2,\qquad Q^*=\sqrt{2KD/h}.
\]

The square root is the positive number whose square equals its argument. Small orders raise ordering costs and large orders raise holding costs.

**Economic production quantity (EPQ).** Production at rate \(P>D\) adds stock gradually. Demand continues during production, so inventory grows at the net rate \(P-D\). Peak inventory is \(Q(1-D/P)\).

**Simulation and lead time.** A simulation applies the model to generated demand paths. \(D_t\) is demand in period \(t\), \(q_t\) the new order, \(\ell\) the delay before arrival and \(A_t\) deliveries received. Sales \(S_t\) cannot exceed available stock. Lost sales \(L_t=D_t-S_t\) disappear. Backorders would wait for later delivery.

**Reorder policy.** Inventory position \(IP_t\) includes available stock and outstanding orders. A fixed-lot policy orders \(Q\) when \(IP_t\le R\), where \(R\) is the reorder threshold. The indicator \(\mathbf 1_{\{q_t>0\}}\) equals 1 when an order is placed and 0 otherwise. Multiplying it by \(K\) charges the fee only on ordering days.

**Estimating cost.** \(\pi\) now labels a policy. \(\widehat C(\pi)\) estimates its cost by averaging simulated runs. In \(C_j(Q;R)\), \(j\) labels the run and the semicolon highlights that \(R\) is held fixed while \(Q\) varies. A random seed lets you reproduce a sequence of simulated draws.

**Numerical search.** A grid search evaluates a predefined set of candidate combinations. Differential evolution searches by combining and modifying candidate solutions.

**Logarithm and time dependence.** The natural logarithm reverses exponentiation, so \(\log(e^x)=x\). Modelling \(\log\lambda_t\) lets the equation vary freely while the demand rate \(\lambda_t\) stays positive. The subscript \(t-1\) refers to the previous period and \(\varepsilon_t\) represents a new random disturbance.

## Queue Theory

**Kendall queue notation.** The four positions in \(I/F/S/N\) specify the interarrival distribution, service-time distribution, number of servers and maximum number in the system, respectively. \(M/M/1\) has exponential gaps between arrivals, exponential service times and one server. Omitting capacity allows an unlimited line. \(M\) refers to the memoryless property. Elapsed time gives no information about the remaining wait for the next exponential event.

**Rates and state.** \(A(t)\) counts arrivals up to time \(t\). \(\lambda\) is the arrival rate and \(\mu\) the service rate of a busy server. At 10 services per hour the mean service time is \(1/10\) hour, or 6 minutes. \(N(t)\) counts customers present, including anyone being served.

**Markov chain and balance.** Given the current state, the earlier history adds no information about the next transition in this model. \(P_n\) is the stationary probability of \(n\) customers. The balance equation \(\lambda P_n=\mu P_{n+1}\) matches long-run rates of crossing between adjacent states in opposite directions.

**Utilization and stability.** \(\varrho=\lambda/\mu\) compares offered work with capacity. An unlimited \(M/M/1\) queue needs \(\varrho<1\) for a stationary distribution. Waiting times grow sharply near 1.

**Little's law.** \(L\) is the average number in the system and \(W\) average time spent there. \(L_Q,W_Q\) count only waiting. With admitted rate \(\lambda_a\), \(L=\lambda_a W\) and \(L_Q=\lambda_a W_Q\). For example, 12 arrivals per hour spending a quarter hour each give 3 customers on average.

**Finite capacity.** \(M/M/1/K\) allows \(K\) customers including the one in service. The blocking probability is \(P_K\). The rate admitted is \(\lambda_a=\lambda(1-P_K)\). The fraction of time busy is \(1-P_0\).

**General service times.** In \(M/G/1\), \(G\) allows a general service-time distribution. \(S\) is service duration and \(R\) remaining service time on arrival, zero if idle. PASTA means Poisson arrivals see time averages. The Pollaczek–Khinchine formula relates waiting to the second moment \(\mathbb E[S^2]\). More variable service increases average waiting at the same mean service time and arrival rate.

**Coefficient of variation.** \(c_S^2=\operatorname{Var}(S)/\mathbb E[S]^2\) is the squared coefficient of variation, a unit-free measure.

## Data Driven Decision Making Part I

**Decision under uncertainty.** \(x\) is the action, \(Y\) the uncertain outcome and \(L(x,Y)\) the loss. \(Z\) represents information available before choosing. \(Z=z\) means we observed particular values. \(\mathbb E[L(x,Y)\mid Z=z]\) averages losses over outcomes possible given that information.

**Conditional mean.** \(m(z)=\mathbb E[Y\mid Z=z]\) averages the target among cases with information \(z\). If the loss is \(C^\top x\) and the decision cannot change \(C\), expected cost for a fixed choice is \(\mathbb E[C\mid Z=z]^\top x\). This explains why a mean forecast works for that objective.

**Regression and residuals.** Regression estimates how an outcome varies with inputs. A hat marks an estimate, as in \(\widehat y_i\). The residual \(y_i-\widehat y_i\) is the signed error on observation \(i\). Least squares minimizes the sum of squared residuals. Squaring prevents positive and negative errors from cancelling. The conditional mean minimizes expected squared error.

**Association, causation and equilibrium.** A fitted slope \(\widehat\beta_1\) describes an observed relationship. In a market, demand \(Q^d\) and supply \(Q^s\) jointly determine the equilibrium where \(Q^d=Q^s\). A regression on observed prices can mix shifts in both curves. A causal effect asks what would change if we intervened.

**Partial derivative.** \(\partial Q^d/\partial P\) asks how demand changes as price changes while other inputs to the demand equation stay fixed. A superscript \(d\) labels demand here. A positive derivative means an increase, a negative one a decrease.

**Potential outcomes.** \(Y(1)\) and \(Y(0)\) represent the outcome with and without an intervention under otherwise identical conditions. The causal effect is \(\tau=Y(1)-Y(0)\). Only one outcome is observed for a particular case.

**Feature, lag and leakage.** A feature is a model input. A lag uses an earlier observation, such as traffic at the same hour seven days ago. Leakage occurs when information unavailable at decision time influences the forecast or its evaluation.

**Training, validation and testing.** Training fits the model. Validation compares choices. A held-out test period measures performance after choices are fixed. In chronological cross-validation (CV), each fold trains on earlier data and validates on later observations.

**Baseline, ridge and random forest.** A baseline is a simple comparison forecast. Ridge regression penalizes large squared coefficients. A decision tree splits cases into groups called leaves, and a random forest (RF) for regression averages predictions from many trees. Overfitting means fitting details of training data that do not carry over well.

**Pipeline and tuning.** A pipeline applies steps such as scaling and regression in order. A hyperparameter is a setting such as tree depth. Tuning means comparing settings using validation data.

**Mean absolute error (MAE).** \(\frac{1}{n}\sum_{i=1}^n |y_i-\widehat y_i|\) is the average magnitude of the prediction errors, measured in the same units as the outcome. **Root mean squared error (RMSE)** is \(\sqrt{\frac1n\sum_{i=1}^n(y_i-\widehat y_i)^2}\). Squaring gives large errors more influence.

**Regret and hindsight.** \(x^*(\widehat c)\) is chosen using forecasts. \(x^*(c)\) uses actual outcomes. The difference \(c^\top x^*(\widehat c)-c^\top x^*(c)\) measures extra cost relative to the best feasible decision in hindsight. It is nonnegative when both use the same feasible set and the hindsight solution is optimal.

**Paired comparison and bootstrap.** Compare two methods on the same week before averaging their differences. A bootstrap repeatedly samples observations with replacement, so a week can appear twice or be left out. An i.i.d. assumption treats observations as independent and identically distributed. Adjacent weeks may violate independence.

**Chance constraint.** \(\mathbb P(L>R\mid Z=z)\le\alpha\) limits the probability that loss \(L\) exceeds a threshold \(R\). It places no limit on the size of an excess.

## Data Driven Decision Making Part II

**Conditional quantile.** \(Q_Y(\tau\mid z)=\inf\{y:F_{Y\mid Z=z}(y)\ge\tau\}\) is the first value where cumulative probability reaches or exceeds level \(\tau\). At 0.5 this gives a median. A jump can carry the CDF past the target. An infimum is the greatest lower bound. For \((0,1)\) it is zero even though there is no smallest member.

**Positive part and asymmetric loss.** \((u)_+=\max(u,0)\) keeps a positive number and replaces a negative one by zero. In \(a(q-W)_++b(W-q)_+\), \(a\) is the unit cost of choosing too much and \(b\) the unit cost of choosing too little.

**Critical fractile.** For fixed positive penalties the optimal quantile level is \(\tau^*=b/(a+b)\). With \(a=60\) and \(b=40\), choose the 40th percentile. A larger penalty for overcommitting makes a lower commitment attractive. Bounds \([\ell,u]\) can be enforced by clipping the choice to the nearest allowed value.

**Value of information.** \(V_0,V_Z,V_{\mathrm{PI}}\) are minimized expected losses with no signal, with forecast information \(Z\), and with perfect information. The value of the forecast is \(\operatorname{VOI}(Z)=V_0-V_Z\). The expected value of perfect information is \(\operatorname{EVPI}=V_0-V_{\mathrm{PI}}\). These savings give a benchmark for what information is worth before paying for it.

**Quantile regression and pinball loss.** For residual \(u=y-q\), \(\rho_\tau(u)=\tau(u)_++(1-\tau)(-u)_+\) weights underprediction and overprediction differently. At \(\tau=0.5\) this is half the absolute error. Quantile regression fits a rule such as \(\beta_0+z^\top\beta\) by minimizing total pinball loss. \(\beta_0\) is the intercept. Splitting a residual into \(u_i-v_i\) with both parts nonnegative permits a linear program.

**Forecast error.** \(w_t-\widehat W_t\) is the observed value minus its forecast. A positive error means the forecast was too low.

**Covariance.** Covariance \(\operatorname{Cov}(X,Y)=\mathbb E[XY]-\mathbb E[X]\mathbb E[Y]\) measures whether deviations from the two means tend to have the same sign. Conditional independence means that after fixing the available information, learning one variable gives no further information about the other.

## Data Driven Decision Making Part III

**Marginal and joint distributions.** A marginal describes one day. The joint distribution describes which values occur together. \(p_{ij}=\mathbb P(D_1=d_i^{(1)},D_2=d_j^{(2)})\) is the probability of a pair. Here superscripts in parentheses label days. Summing a row or column gives a marginal probability.

**Dependence and aggregation.** The mean of a sum is the sum of the means. Its variance also includes twice the covariance for each distinct pair. Two days each equally likely to need 0 or 10 can total exactly 10 if they alternate, or total 0 or 20 if they match. A separable loss adds day-specific terms, each depending only on that day's outcome. A shortage based on cumulative demand couples days.

**Independence symbol.** \(P\perp W\) means that learning the value of one random variable gives no information about the other.

**Recourse and information timing.** Choose \(x\) before uncertainty is resolved. \(v_s\) is a later action in scenario \(s\). \(Q(x,y_s)\) is the least feasible cost of that response. Nonanticipativity requires identical decisions wherever the observed histories are still identical. A scenario tree branches when new information arrives.

**Deterministic equivalent.** A finite scenario model puts the shared decision, scenario-specific responses and their constraints in one optimization problem. Its coefficients are known to the solver. The decision maker still does not know which scenario will occur.

**Value benchmarks for minimizing expected cost.**

- **EV** solves the expected-value problem by replacing uncertain inputs with their means. **EEV** evaluates that fixed decision across outcomes.
- **RP** is the optimal expected cost with recourse under the stated timing. **WS** is the wait-and-see cost if the outcome is known before choosing.
- **VSS** \(=\mathrm{EEV}-\mathrm{RP}\) values using the distribution instead of its mean. **EVPI** \(=\mathrm{RP}-\mathrm{WS}\) values advance knowledge. Keep the costs and feasible actions comparable.

**Scenarios and sample-average approximation.** A scenario is one possible realization of all uncertain quantities. Sample-average approximation replaces an expectation by an average over simulated scenarios. \(\mathbb P\) denotes the underlying distribution, \(\widehat{\mathbb P}_n\) the fitted distribution from \(n\) observations and \(\widehat{\mathbb P}_{n,S}\) a sample of \(S\) scenarios. More draws improve the approximation to a fixed model in the long run. They do not add historical observations. “a.s.” means almost surely, or with probability one.

**Calibration, coverage and sharpness.** When a forecast assigns an event a 30% chance, the event should occur in about 30% of comparable cases with that forecast. Coverage is the fraction of observations inside an interval. Sharpness describes concentration.

**VaR and CVaR.** Value at Risk at level \(\alpha\) is a loss quantile. Conditional Value at Risk averages the worst \(1-\alpha\) fraction, taking only the necessary share of any ties at the threshold. For 40 equally weighted weeks at 80%, average the eight largest bills. The threshold \(\eta\) and excess \(u_s=(L_s-\eta)_+\) are auxiliary variables used to compute this tail average.

**Mean–CVaR.** In \((1-\lambda)\mathbb E[L]+\lambda\operatorname{CVaR}_\alpha(L)\), \(\alpha\) sets the size of the tail and \(\lambda\) sets the importance of that tail in the objective. Zero weight uses only mean cost. A weight of one uses only CVaR.

**Nearest neighbours.** The \(k\) nearest neighbours are the \(k\) past examples closest to a new case under a chosen distance measure. Scaling inputs prevents differences in units from dominating the distance.

**Hurdle model.** One model estimates the probability \(p\) of a positive outcome. A second estimates the mean \(a\) among positive outcomes. For a nonnegative variable the overall mean is \(pa\).

**Ranks and Gaussian copula.** A rank is a position after sorting. The copula uses correlated normal scores to assign ranks to each variable while preserving its marginal distribution.

**Empirical CDF and probability mass.** The empirical CDF at \(x\) is the fraction of observations at most \(x\). A jump at zero equals the fraction that are exactly zero. A truncated distribution restricts the allowed range and rescales the remaining probabilities to sum to one.

**Forecast scores.** The variogram score assesses differences between pairs of variables. The energy score evaluates a joint distribution. The continuous ranked probability score (CRPS) evaluates the distribution of a single quantity. The Brier score \((p-y)^2\) compares an event probability \(p\) with the observed outcome \(y\in\{0,1\}\). Lower is better for each score.

**Policy and backtest.** A policy maps available information to actions. A backtest evaluates a policy on historical outcomes using only information available at each decision time.
