# Welcome to STE-131 Management Science – Quantitative Analysis for Decision Making!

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

## Course topics and materials

This website serves as lecture notes throughout the course and provides complementary material in addition to the course textbook, [*An Introduction to Management Science: Quantitative Approaches to Decision Making* by Anderson et al.](https://helka.helsinki.fi/permalink/358UOH_INST/1r0ctnh/alma9934145505206253)

As the title of the course suggests, this course is about analysing data and processes and using this analysis as a basis for making decisions. The course consists of three broad themes:

1. **Numerical optimization:** linear and mixed-integer optimization
2. **Operations modeling:** queue and inventory models
3. **Statistical inference and forecasting:** forecasting and embedding statistical inference into decision-making

The first part will take a significant amount of time. In the second part, we will use optimization techniques to derive key properties of queue and inventory models using tools from mathematical optimization. The last part will also build on the tools acquired earlier in the course. We will use statistical methods indirectly to estimate and interpret model parameters, but also directly by using forecasting results to parameterize optimization problems.

## Decision-making as a field of study

Decision-making can be studied from many different perspectives. In quantitative applications of decision-making we are required to somehow rank the different actions available in a given situation.

A function that assigns a value to a given action may have different names depending on the context, such as a *utility function* or an *objective function*. Its values can have a straightforward interpretation. For example, a profit function could measure the amount of money obtained from a particular combination of inputs in euros. Similarly the objective could measure the time required for a particular logistics network to operate in minutes or it could measure the amount of land conserved in square metres.

However, the value need not always have a direct measurement scale. In some cases, we may only have ordinal information about the ranking of different solutions. This is the case, for example, in many economic applications of utility functions.

Regardless of the exact form and properties of this function, our goal is usually to find inputs that either maximize or minimize it, although decision-making can also be studied using frameworks other than the standard optimization formulations introduced here.[^1] This often leads to problems of the form

$$
    \max_{x\in\text{dom}f} f(x).
$$

Usually, the problem is also complicated by the fact that we are not completely free to choose $x$: some constraints apply. For example, companies need to take their budget constraints into account. The problem therefore typically takes the form

$$
    \begin{align*}
        \max_{x\in\text{dom}f}&\ f(x) \\
        \text{subject to}& \\
        & g(x)\leq b.
    \end{align*}
$$

Here, the function $g$ encode problem-specific constraints. This formulation also allows us to analyse the problem mathematically when we make additional assumptions about the functional forms and regularity properties of $f$ and $g$.

Optimization is therefore of central importance when analysing the actions available in a decision-making process. It also introduces many interesting questions that can be asked after an optimal action has been identified. For example, we are often interested in how much the result would change if there were a small change in a constraint or in some other specification of the problem. Such questions can be analysed rigorously within the mathematical optimization framework. The same general formulation can be applied in countless different situations.

For example, in inventory management, we are often interested in questions such as how much inventory to hold or how much to order at a given time. Optimal quantities can be derived using methods from mathematical optimization.

In queueing theory, we can derive many quantities of interest that describe the behaviour of a queueing process. While having this information is useful in itself, it is even more useful if we can use it to make informed decisions about how resources should be allocated. This can be achieved, for example, by minimizing waiting time subject to resource constraints.

The tools introduced in data science courses are also often used together with optimization methods. For example, a company may be interested in forecasting demand for some future period. However, having a forecast alone does not yet determine what action should be taken. There must also be a way to react to that information. Determining the best response may, for example, require solving an optimization problem that maximizes expected profit.

By the end of this course, you should feel comfortable applying this type of analysis to a range of applied problems, particularly in the field of natural resource management. This includes developing a good understanding of how to formulate such problems mathematically, how to solve them using appropriate programming tools, and how to analyse them theoretically in order to determine whether the chosen methods are suitable for the problem at hand.

While these tools are powerful, the person constructing the model ultimately bears responsibility for the assumptions used to represent the phenomenon being studied. It is therefore essential not only to understand how the methods work, but also to recognise situations in which their underlying assumptions are not appropriate.

## Quantitative methods for decision-making

It is, of course, possible to make decisions without having a quantitative model of the process. In many situations, it is even necessary and beneficial to make decisions in this way. So what do we gain from taking the time and effort to formulate our problems quantitatively? After all, aren't all models imperfect in some respect?

While it is true that constructing a perfect model of any complex real-world system is an overwhelming, if not impossible, challenge, this does not mean that modelling is useless. A model can provide useful and even accurate information about certain aspects of a system without capturing every detail of the underlying process. Therefore, the first reason for modelling decision-making quantitatively is the most obvious one: to obtain quantitative information that allows us to compare different choices and their consequences.

However, an equally important reason for constructing a quantitative model is to help structure our thinking about the problem. This requires qualitative knowledge of the decision-making situation, as we must first determine which aspects of the problem are important enough to include in the model. By explicitly writing down the assumptions and mathematical relationships underlying the model, we can clarify our understanding of the problem and potentially uncover insights that would otherwise remain unnoticed.

Furthermore, by taking the model seriously and analysing its mathematical properties, we may also gain new qualitative insights into the situation. For example, we may discover which factors have the greatest influence on the outcome or identify relationships between different aspects of the problem that were not initially obvious. However, this approach requires us to critically examine and test the assumptions and conclusions of the model. After all, a mathematical model is only an approximation of the real-world phenomenon being studied, and its usefulness ultimately depends on how well its assumptions capture the relevant aspects of reality.

## Purpose of the lecture notes

These lecture notes are intended to give more rigorous treatment of the course topics compared to the textbook. Additionally, the goal is to give more context in problems connected to natural resource use. These notes assume some preliminary knowledge on mathematics. You should have basic calculus skills, some knowledge on statistics and probability, and knowledge of linear algebra at least at the level of matrix and vector notation. If you feel unsure about this you can find brilliant resources for reviewing your linear algebra skills. For example, [Introduction to Linear Algebra for Applied Machine Learning with Python](https://pabloinsente.github.io/intro-linear-algebra) and [Mathematics for Machine Learning](https://mml-book.github.io/) give more applied treatment and
[Introduction to linear algebra](https://helka.helsinki.fi/permalink/358UOH_INST/1ohdnot/alma9931769133506253) gives good introduction with more mathematical take.

## Running the lecture notes

In the upper-right corner of the forthcoming chapters, next to the search button, you will find options to download the notebooks or open them in [Molab](https://molab.marimo.io/notebooks), an online environment for running and editing marimo notebooks.

This introductory chapter does not contain executable code, so there is nothing to run in Molab. However, subsequent chapters contain executable Python code that you can explore and modify. You can experiment with the examples, change model parameters, and observe how these changes affect the results.

Some parts of these lecture notes use formatting and features that are supported by marimo-book but not by standard marimo notebooks. Consequently, certain elements may not render correctly when you open a chapter in Molab. For the complete lecture notes, including all explanations and formatting, I recommend using the marimo-book website *i.e.* the website you are currently reading. Use Molab when you want to experiment with the code.

!!! warning "Not displayed correctly in Molab"
    Boxes like this one, which are used for exercises and notes, will not render correctly in Molab.

These notes also includes multiple different kind of special boxes with slightly different purposes.

???+ question "Small exercises"
    These are meant to be small exercises on which you can practice your understanding of the topic. These exercises aren't returned and won't yield any points. These exercises are measured in scale of ☠️ to ☠️☠️☠️, more skulls and bones denoting harder exercises. However, the variation within the classes is quite large.

!!! note "Notes"
    Notes signify some extra facts around the topic.

!!! info "Info"
    Info boxes overlap with notes for some part, but are meant to indicate that the content in these boxes introduce some more advanced concepts.

## Disclosure on the use of AI

While preparing these lecture notes, I have used AI. The main models used to generate these notes have been OpenAI’s GPT 6.3 Astra, 6.2 Astra and 6.2 Sol. AI has been used to generate code, text and plots for the notes. The Notation chapter is mainly machine-generated, and the main function of that chapter is to serve as a centralized dictionary for the concepts and notation used throughout the other chapters. I hope that it can help you if you find some mathematical notation cumbersome, but otherwise, you are free to ignore it.

The use of AI has been particularly helpful for finding the data sets that are used for the examples in the lecture notes. I hope that using real data sets connected to the course themes has made the notes a more interesting read for you and given you an interesting look at how quantitative methods can be used to make decisions with real data.

As always, any mistakes that are left in the text are entirely mine.

[^1]: One such approach is the [Free Energy Principle](https://web.archive.org/web/20260610001030/https://www.noumenal.ai/post/wtf-is-the-fep-a-short-explainer-on-the-free-energy-principle).