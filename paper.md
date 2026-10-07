# Setting equal false discovery rates for recidivism risk scores with conformal prediction
Andrew P. Wheeler

# Introduction

Someone has to turn a recidivism risk score into a decision. A parole board, a pretrial agency, or a police department that keeps a list of people it thinks are likely to be involved in gun violence ([Wheeler, Worden, and Silver 2019](#ref-wheeler2019void)) ends up with a threshold: above this score, treat the person as high risk. Where that line sits determines who is flagged, and it can sit in a different place for different groups of people even when the same number is used for everyone.

The National Institute of Justice’s 2021 recidivism forecasting challenge made that problem explicit ([National Institute of Justice 2021](#ref-nij2021challenge); [Circo and Wheeler 2025](#ref-circo2025replication)). Entrants forecasted the probability of a new arrest for people released from Georgia prisons to parole, and one of the ways the entries were ranked penalized the gap in false positive rates between Black and White parolees ([Mohler and Porter 2021](#ref-mohler2021note); [Wheeler 2021a](#ref-wheeler2021prelim)). The rate in that penalty is the share of people who are not arrested whose forecast is 0.5 or higher ([National Institute of Justice 2021](#ref-nij2021challenge)). The way to drive the gap to zero was to never predict anyone above one half, so that both rates were zero ([Circo and Wheeler 2025](#ref-circo2025replication)). That wins the penalty and throws the score away.

This paper keeps the score and sets a rate directly, but it is a different rate: the false discovery rate, the share of people above the threshold who are not arrested. That is the rate a decision maker sees, since it says how many of the people they flag would not have been arrested anyway. I sketched the calculation earlier for a single population ([Wheeler 2024a](#ref-wheeler2024recall), [2024b](#ref-wheeler2024precision)). The false discovery rate at a threshold is fixed once you know what share of each outcome class falls above the threshold and what share of people have the outcome. The class-conditional shares are what a conformal prediction set estimates ([Sadinle, Lei, and Wasserman 2019](#ref-sadinle2019least)). They do not require the score to be a probability that is calibrated to the outcome. Estimating them separately for Black and White men and for Black and White women, and reading off a threshold for each of those four groups, is how you hold the rate at a value you chose. Women have to be separate from men. In the training sample the arrest rate is 31.1% for men and 20.6% for women, and that gap is larger than the gap between Black and White parolees.

The short version, on the NIJ data: for men, a false discovery rate of 50% is attainable, Black and White men need nearly the same threshold, and the test sample comes within a few points of the calibration estimate. For women, the calibration sample cannot get the rate down to 50% once 50 people are flagged. The scores are not separated enough, and there are many fewer women in the file. The random forest takes its calibration scores from the out-of-bag predictions on the NIJ training sample. CatBoost has no out-of-bag scores, so a slice of that same training sample is held out to set the thresholds, and the model is fit on the rest. Both are then scored on the NIJ test sample. Their Brier scores sit near the year-1 leaderboard ([Wheeler 2021b](#ref-wheeler2021variance); [Circo and Wheeler 2025](#ref-circo2025replication)).

<a href="#tbl-samples" class="quarto-xref">Table 1</a> is that file. The training sample is the one the models are fit on. The test sample is the challenge’s original holdout, and it is not used to fit the model or to pick a threshold.

| Group       | Train N | Train arrested | Test N | Test arrested |
|:------------|:--------|:---------------|:-------|:--------------|
| All         | 18,028  | 29.8%          | 7,807  | 30.1%         |
| Men         | 15,811  | 31.1%          | 6,857  | 31.2%         |
| Women       | 2,217   | 20.6%          | 950    | 21.9%         |
| Black       | 10,313  | 31.0%          | 4,534  | 31.5%         |
| White       | 7,715   | 28.2%          | 3,273  | 28.1%         |
| Black men   | 9,570   | 31.7%          | 4,195  | 32.2%         |
| Black women | 743     | 22.2%          | 339    | 23.0%         |
| White men   | 6,241   | 30.2%          | 2,662  | 29.7%         |
| White women | 1,474   | 19.8%          | 611    | 21.3%         |

# Two ways to set a fairness constraint

An equal error rate is one constraint among several, and they conflict ([R. Berk 2016](#ref-berk2016primer); [Kleinberg et al. 2018](#ref-kleinberg2018algorithmic); [Corbett-Davies et al. 2017](#ref-corbett2017algorithmic)). Holding fixed the share of flagged people who do not recidivate, the false discovery rate used here, is a different requirement from holding fixed the share of non-recidivists who are flagged, the false positive rate NIJ used. Both differ from giving the two groups the same threshold, or from making the score mean the same thing in both groups. Pick one and the others move. The primer in R. Berk ([2016](#ref-berk2016primer)) is the short version for criminal justice risk assessment; Kleinberg et al. ([2018](#ref-kleinberg2018algorithmic)) and Corbett-Davies et al. ([2017](#ref-corbett2017algorithmic)) make the same point and show that equalizing an error rate has a cost in whatever the decision was for.

Work that takes the constraint seriously has gone in two directions. One changes the model. R. Berk et al. ([2017](#ref-berk2017convex)) add a convex penalty to the linear or logistic regression loss so that a group-fairness term is part of what gets minimized. Mohler et al. ([2018](#ref-mohler2018penalized)) do the same thing for a predictive-policing likelihood, trading a penalty on imbalance against fit. The fitted scores already reflect the constraint, and a single threshold is then applied to everyone.

The other direction leaves the fitted scores alone and changes the decision. Corbett-Davies et al. ([2017](#ref-corbett2017algorithmic)) set different thresholds by group to equalize an error rate, and count what that costs. Wheeler ([2020a](#ref-wheeler2020allocating)) does the analogous thing for hot-spots policing: rank places by crime, then choose a set of places subject to a cap on the racial composition of the stops that would follow. An earlier note on the ProPublica risk-assessment data plots, for each group, the false discovery rate you should expect at each threshold, and reads the group-specific thresholds off that plot ([Wheeler 2020b](#ref-wheeler2020balancing)). That plot needs either a calibrated probability or a batch of cases whose outcomes you treat as known. The calculation below replaces both with the class-conditional coverage of the score.

Conformal prediction has already been used on criminal justice risk scores. Kuchibhotla and Berk ([2023](#ref-kuchibhotla2023nested)) return a set of outcome classes for probation forecasts, with a coverage guarantee, instead of a single label. R. A. Berk, Kuchibhotla, and Tchetgen Tchetgen ([2024](#ref-berk2024transport)) put that together with an optimal-transport adjustment of the covariates, so people in one racial group are scored as if they had the covariate distribution of the other, and then use the conformal sets to check whether the risk algorithm treats the groups fairly. R. Berk ([2026](#ref-berk2026unreliable)) uses Mondrian conformal prediction sets on probation forecasts ([Vovk et al. 2003](#ref-vovk2003mondrian)). A Mondrian conformal predictor splits the calibration sample into cells and calibrates inside each one. Berk’s cells are the outcome classes, so the coverage guarantee holds for each class: of the people who really are high risk, a chosen share get high risk in their prediction set. Race enters afterwards, as a check that coverage is similar for White and Nonwhite offenders. The use here is narrower. I only need the threshold on a single score that puts a chosen share of each outcome class above it. Sadinle, Lei, and Wasserman ([2019](#ref-sadinle2019least)) is the classification version of that idea: the threshold is a quantile of the scores in the class you want to cover. Wheeler ([2024b](#ref-wheeler2024precision)) is the extra step, from those two quantiles and the base rate to the false discovery rate among the people the threshold flags.

# From coverage to a false discovery rate

Consider a score $S$ and a binary outcome $Y$, with $Y = 1$ an arrest. Flag a person when $S \ge t$. Write $\pi = P(Y = 1)$ for the base rate. In a sample of 100 people with $\pi = 0.20$, suppose the threshold sits so that 60% of the people who are not arrested fall below it, and 90% of the people who are arrested fall above it. The counts are the ones in <a href="#tbl-counts" class="quarto-xref">Table 2</a>.

|              | No arrest | Arrest |
|--------------|----------:|-------:|
| Not flagged  |        48 |      2 |
| Flagged      |        32 |     18 |
| Column total |        80 |     20 |

Thirty-two of the 50 people who are flagged were not arrested, so the false discovery rate is $32 / (32 + 18) = 0.64$. Precision is the complement, 0.36. The NIJ false positive rate reads the same table down the column instead of across the row: 32 of the 80 people who were not arrested are flagged, $32 / (32 + 48) = 0.40$. The same arithmetic without building the counts uses the column shares and the base rate. Let $c_1(t) = P(S \ge t \mid Y = 1)$ be the share of arrests the threshold catches, and let $c_0(t) = P(S \ge t \mid Y = 0)$ be the share of people with no arrest who are flagged anyway. With $m = \pi / (1 - \pi)$,

```math
P(Y = 0 \mid S \ge t) = \frac{c_0(t)}{c_0(t) + c_1(t)\, m}.
```

Here $c_0 = 0.40$, $c_1 = 0.90$, and $m = 0.20 / 0.80 = 0.25$, so $0.40 / (0.40 + 0.90 \times 0.25) = 0.64$. The NIJ false positive rate is $c_0(t)$ by itself, which is why it needs neither $c_1$ nor the base rate. This is an identity on a given sample. It is an estimate for a new sample when the new sample has the same base rate and the same distribution of scores within each outcome class. That is the exchangeability the conformal coverage result uses ([Sadinle, Lei, and Wasserman 2019](#ref-sadinle2019least)). Nothing in the formula uses $S$ as a calibrated probability. Any score with the same ordering would do, which is why a badly scaled model can still have a usable threshold.

To hold the rate at a target $\tau$, search a grid of thresholds and keep a cut whose estimated rate is at or below $\tau$. Several cuts will usually qualify. I take the one with the highest recall, $c_1(t)$, so the threshold flags as many of the people who will be arrested as the cap allows. The estimated rate in a small tail is jumpy and need not fall as the threshold rises ([Wheeler 2024b](#ref-wheeler2024precision)). I ignore cuts that flag fewer than 50 people in the calibration sample. If no remaining cut meets $\tau$, the target is below what the score can support at that sample size.

Doing this inside one group is the same calculation with that group’s own scores and its own base rate. The groups here are the four combinations of race and sex. For group $g$, estimate $c_{1g}$, $c_{0g}$, and $\pi_g$ from the calibration rows in that group, and choose $t_g$. The thresholds are equal when the curves are equal. They move apart when the curves do. Recall in the two groups will generally differ at those thresholds. So will the NIJ false positive rate, the share of each group’s non-recidivists who are flagged. Those are the other constraints, and this procedure does not meet them ([R. Berk 2016](#ref-berk2016primer); [Corbett-Davies et al. 2017](#ref-corbett2017algorithmic)).

In conformal terms this is a Mondrian conformal predictor ([Vovk et al. 2003](#ref-vovk2003mondrian)). A model is fit once on everyone, and the calibration sample is split into cells. Here there are eight, the outcome class within each race and sex group. $c_{1g}(t)$ is the coverage of the arrested cell for group $g$, and $c_{0g}(t)$ the coverage of the non-arrested cell. R. Berk ([2026](#ref-berk2026unreliable)) uses the outcome classes alone as cells and checks racial groups after the fact. Putting race and sex into the cells is what makes the coverage hold within each group, rather than on average over groups that do not share a base rate. The finite-sample version of the coverage replaces the share $k / n$ of a cell above the cut with the conformal bounds $k / (n + 1)$ and $(k + 1) / (n + 1)$. On these data that changes no threshold for women, moves a handful of thresholds for men by a single step of the 0.005 grid, and moves the estimated rates by at most about one point (`scripts/04_mondrian.py` in the repository). The plug-in shares are used below. The NIJ false positive rate is the simplest case of all: it is the coverage of the non-arrested cell, so a threshold for it is one quantile of that cell’s scores.

A random forest can take its calibration sample from the fitting sample. Each tree is grown on a bootstrap draw, and the out-of-bag score for a person is the vote of the trees that did not use that person ([Wager, Hastie, and Efron 2014](#ref-wager2014confidence)). Those scores were not fit to the rows they score, which is the split a conformal threshold needs. They are not quite exchangeable with the scores of new people, though, since an out-of-bag score averages the roughly one third of trees that left a person out and a new person is scored by all of them. The finite-sample guarantee is exact for a holdout and approximate for the out-of-bag scores. Other models do not have that split. For those I hold out part of the training sample, fit on the rest, and estimate the curves on the holdout.

# The NIJ parole data

## Sample and models

The data are the NIJ Recidivism Forecasting Challenge full file: 25,835 people released from Georgia prisons to parole supervision from 2013 through 2015, with the challenge’s original training sample of 18,028 and test sample of 7,807 ([National Institute of Justice 2022](#ref-nij2022data), [2021](#ref-nij2021challenge)). The file contains only Black and White parolees. The outcome is an arrest in the first year after release, `Recidivism_Arrest_Year1`. The counts and arrest rates are in <a href="#tbl-samples" class="quarto-xref">Table 1</a>. The sex gap is about ten points. The race gap, within sex, is about two points. The test sample is within a point or two of the training rate in every row of that table.

The predictors are the round-1 fields, the information available at the start of supervision: age, gender, supervision level and risk score, education, prison offense and time served, gang membership, residence PUMA, and the prior arrest and conviction counts ([Wheeler 2021b](#ref-wheeler2021variance)). Counts that NIJ top-coded, such as “10 or more,” keep the leading number. Missing values are a separate code. Race is not a predictor. Gender is. The threshold is then chosen separately inside each race-by-sex group, using that group’s own base rate and its own score distribution. Fields that record what happened during supervision, such as drug tests, violations, and employment, are left out. Those belong to the later rounds of the challenge, and they are measured over the same window as the outcome.

Everything below uses the challenge’s own split. The training sample is 18,028 people. The test sample is 7,807. No threshold is chosen on the test sample.

The random forest is 500 trees, with depth 9, at least 90 rows required to split a node, and 8 features considered at each split (`scikit-learn`, seed 10) ([Pedregosa et al. 2011](#ref-pedregosa2011scikit)). Those are the settings a search over depth, split size, and features selected for this dataset ([Wheeler 2022](#ref-wheeler2022tune)). It is fit on the whole training sample. Every training row has an out-of-bag score, and those scores are the calibration sample the thresholds are read from.

CatBoost has no out-of-bag scores, so the conformal sample has to be held out of the training sample ([Prokhorenkova et al. 2018](#ref-prokhorenkova2018catboost)). That training sample is split once, stratified on race and the outcome, into 13,521 rows to fit the model and 4,507 rows to set the thresholds (25%, seed 10, stratified on race, sex, and the outcome). The model is 500 iterations, depth 6, learning rate 0.08, and the non-count fields are categories. The thresholds from those 4,507 rows are then applied to the NIJ test sample. I also fit the same specification on all 18,028 training rows. That second fit uses every training row, so it has nothing left to calibrate the conformal thresholds on. It is only a check on how much the holdout costs in accuracy, and it is not in the table below.

## Accuracy

| Model         | Group       | N     | Base rate | Brier | AUC   |
|:--------------|:------------|:------|:----------|:------|:------|
| Random forest | All         | 7,807 | 30.1%     | 0.189 | 0.700 |
| Random forest | Male        | 6,857 | 31.2%     | 0.193 | 0.696 |
| Random forest | Female      | 950   | 21.9%     | 0.157 | 0.706 |
| Random forest | Black men   | 4,195 | 32.2%     | 0.199 | 0.682 |
| Random forest | Black women | 339   | 23.0%     | 0.154 | 0.756 |
| Random forest | White men   | 2,662 | 29.7%     | 0.184 | 0.719 |
| Random forest | White women | 611   | 21.3%     | 0.159 | 0.676 |
| CatBoost      | All         | 7,807 | 30.1%     | 0.190 | 0.693 |
| CatBoost      | Male        | 6,857 | 31.2%     | 0.195 | 0.690 |
| CatBoost      | Female      | 950   | 21.9%     | 0.158 | 0.696 |
| CatBoost      | Black men   | 4,195 | 32.2%     | 0.200 | 0.682 |
| CatBoost      | Black women | 339   | 23.0%     | 0.152 | 0.758 |
| CatBoost      | White men   | 2,662 | 29.7%     | 0.187 | 0.703 |
| CatBoost      | White women | 611   | 21.3%     | 0.161 | 0.659 |

<a href="#tbl-accuracy" class="quarto-xref">Table 3</a> is the test-sample accuracy. Lower Brier scores are better. Year-1 leaderboards were separated by gender. Winning small-team male Brier scores sat between 0.1916 and 0.1922, and the female leaderboard was about 0.15 ([Wheeler 2021b](#ref-wheeler2021variance), [2021a](#ref-wheeler2021prelim)). The random forest scores 0.193 for men and 0.157 for women. CatBoost, fit on the training rows that remain after the holdout, scores 0.195 and 0.158. Overall AUCs are 0.700 and 0.693.

On a split of this size the Brier score moves by about 0.002 from one draw to the next, and the AUC by about 0.005, with the models moving together ([Wheeler 2021b](#ref-wheeler2021variance)). The places on the male leaderboard were decided in the fourth decimal. The male scores above are in that neighborhood. The female scores are a bit worse than 0.15. None of that is a different model. Many specifications land in the same place on these data ([Circo and Wheeler 2025](#ref-circo2025replication)), which is the useful fact for the threshold problem: the decision rule below does not depend on squeezing out another thousandth of a Brier score.

Fitting CatBoost on the entire training sample, instead of the 13,521 rows left after the holdout, changes the test Brier score from 0.190 to 0.189. That fit has no rows left over for the conformal thresholds, so it is not used anywhere else. The out-of-bag Brier score of the forest is 0.189, against 0.189 on the test sample.

## Does the calibration sample match the test sample?

<a href="#fig-check" class="quarto-xref">Figure 1</a> compares the conformal estimate with the NIJ test sample. Men and women are in separate panels, because they do not cover the same range. Each point is one threshold. The horizontal axis is the false discovery rate, or the recall, computed inside that group on the calibration sample. The vertical axis is the same rate on the test sample. A point on the diagonal is a threshold whose estimate transferred. A threshold is drawn only when it flags at least 30 people in that group on both samples. Blue is Black and orange is White.

![](paper_files/figure-commonmark/fig-check-output-1.png)

For men the points sit on the diagonal. Across thresholds that flag at least 30 people on both samples, the median absolute gap in the false discovery rate is under two percentage points for Black men and White men, in both models, and the gap in recall is about the same size. Women are noisier. Those points jump off the line because the groups are small. Their points do not extend down to a low false discovery rate. White women’s test rates in <a href="#fig-check" class="quarto-xref">Figure 1</a> stay above 60%. There are 611 White women and 339 Black women in the test sample, against several thousand men in each racial group.

## Thresholds on the test sample

<a href="#fig-curves" class="quarto-xref">Figure 2</a> is the test sample by itself: the false discovery rate on top, recall on the bottom, one line for each race and sex. Men are solid lines and women are dashed. The dotted line is a false discovery rate of 30%. A threshold is drawn when it flags at least 30 people in that group.

![](paper_files/figure-commonmark/fig-curves-output-1.png)

None of the four groups gets under the dotted line and stays there while flagging 30 people. For men the curves bottom out in the mid-30s, and recall at that end is under 10%. For women the curves stop higher. White women do not get below about 60%. The wiggles, especially on the White women line, are small samples. A threshold that flags a few dozen women changes its rate when a handful of outcomes go the other way. The lines for men are smoother because each point is hundreds of people.

<a href="#tbl-thresholds" class="quarto-xref">Table 4</a> is the attempt to hold the false discovery rate at 50%. The threshold is read off the calibration sample. If that sample cannot reach 50% with 50 people flagged, the row is the lowest rate it can reach, and Reached is no. N calib. and N test are the size of that race-by-sex group. Flagged is how many of the test-sample group fall above the threshold.

| Model         | Group       | N calib. | N test | Reached | Threshold | Calibration | Test  | Recall | NIJ FPR | Flagged |
|:--------------|:------------|:---------|:-------|:--------|:----------|:------------|:------|:-------|:--------|:--------|
| Random forest | Black men   | 9,570    | 4,195  | yes     | 0.410     | 49.7%       | 47.9% | 36.3%  | 15.8%   | 941     |
| Random forest | Black women | 743      | 339    | no      | 0.390     | 53.3%       | 35.0% | 16.7%  | 2.7%    | 20      |
| Random forest | White men   | 6,241    | 2,662  | yes     | 0.390     | 49.7%       | 47.5% | 47.8%  | 18.3%   | 720     |
| Random forest | White women | 1,474    | 611    | no      | 0.380     | 57.9%       | 69.0% | 13.8%  | 8.3%    | 58      |
| CatBoost      | Black men   | 2,392    | 4,195  | yes     | 0.420     | 49.4%       | 49.0% | 40.5%  | 18.5%   | 1,073   |
| CatBoost      | Black women | 186      | 339    | no      | 0.270     | 61.1%       | 56.7% | 57.7%  | 22.6%   | 104     |
| CatBoost      | White men   | 1,561    | 2,662  | yes     | 0.430     | 49.9%       | 47.9% | 41.6%  | 16.2%   | 632     |
| CatBoost      | White women | 368      | 611    | no      | 0.350     | 62.5%       | 65.4% | 21.5%  | 11.0%   | 81      |

For the random forest, Black men get a threshold of 0.410 and White men 0.390. The calibration rates are 49.7% and 49.7%, and the test rates are 47.9% and 47.5%. Recall on the test sample is 36.3% and 47.8%, with 941 and 720 people flagged. CatBoost is the same shape: thresholds 0.420 and 0.430, test rates 49.0% and 47.9%.

Women do not have a 50% solution. The lowest false discovery rate the forest’s out-of-bag scores can estimate, with 50 women flagged, is 53.3% for Black women and 57.9% for White women. On the test sample those cuts flag 20 and 58 people, and the rates are 35.0% and 69.0%. CatBoost’s holdout, which has only 186 Black women and 368 White women, bottoms out at 61.1% and 62.5%. The test rates at those cuts are 56.7% and 65.4%. A target of 30% is further out of reach. The scores do not put enough women, or enough men, far enough above the base rate.

The racial comparison that is stable is the one for men. Black and White men have similar base rates, and a common threshold already produces similar false discovery rates. Sex is the split that moves the curve. That is what the different baseline arrest rates show up as.

Equal false discovery rates do not give equal NIJ false positive rates. At the forest’s 50% thresholds, the NIJ rate on the test sample is 15.8% for Black men and 18.3% for White men, and 2.7% and 8.3% for Black and White women (<a href="#tbl-thresholds" class="quarto-xref">Table 4</a>). The NIJ rate divides by everyone in the group who was not arrested, most of whom are below the threshold, so it is much smaller than the false discovery rate. If the NIJ rate were the constraint, the threshold for each group would be a quantile of that group’s non-arrested scores, and the base rate would not enter.

What the procedure buys, relative to the challenge’s fairness score, is a rate you pick. A target of 55% still catches about half of the people who will be arrested. Setting every prediction below one half, so that both of the NIJ false positive rates are zero, catches none of them ([Circo and Wheeler 2025](#ref-circo2025replication)).

# Discussion

The thresholds above are fixed from a historical sample. They do not update as new people are scored and their outcomes come in. Chohlas-Wood et al. ([2026](#ref-chohlas2026learning)) learn a decision policy online, with the fairness preference stated as something the decisions should trade off as the data arrive. That is the right direction if the threshold has to move in real time. The calculation here is for a batch: estimate the curves once, pick the cuts, and use them until you refit.

A random forest is the convenient case, because the out-of-bag scores are already a calibration sample ([Wager, Hastie, and Efron 2014](#ref-wager2014confidence)). With the depth and split size from Wheeler ([2022](#ref-wheeler2022tune)), the test Brier score is 0.189, against 0.190 for the CatBoost model fit on the training rows that remain after the holdout. Anything without an out-of-bag score needs that holdout, taken from the training sample, before the NIJ test sample is touched. I used a quarter of the training sample. That was enough for targets of 55% and 60%, where each group has more than a thousand people flagged on the test set, and it cost about a thousandth of a Brier score. It was not enough for a 45% target in the Black CatBoost tail. How large the holdout should be, and whether several splits would be steadier than one, is a separate question, and this paper does not answer it.

There is a broader objection to using CatBoost here at all. For decisions with this much at stake, a model someone can read is preferable to a boosted tree, and simple models often predict recidivism about as well ([Rudin 2019](#ref-rudin2019stop); [Rudin, Wang, and Coker 2020](#ref-rudin2020secrecy)). The threshold calculation does not care. A logistic regression, or a short checklist of the sort that often matches a more complicated score, uses the same holdout and the same group-specific cuts. The forest and the boosted tree are illustrations, not a recommendation to deploy either one.

Two limits of the empirical piece are worth stating directly. First, exchangeability is doing the work. The calibration sample and the people the threshold will be applied to have to look alike, within each race-and-sex group, in the base rate and in the score distributions. A change in who is released, or in what gets recorded as an arrest, breaks that, and the test-sample check would be the way to see it. Second, equal false discovery rates are one constraint. For men on this file they are cheap, because Black and White men have similar curves. For women the score cannot reach the same rate at all. Where the curves do separate, equalizing the rate lowers recall in one group relative to the other ([Corbett-Davies et al. 2017](#ref-corbett2017algorithmic)). Someone who wanted a different constraint would build a different curve. The algebra in <a href="#tbl-counts" class="quarto-xref">Table 2</a> is the same either way.

# AI use disclosure

The code, analysis, and paper text were produced with Grok (xAI) under my direction. I specified the estimator from my earlier posts on conformal sets, the group-specific error-rate constraint, the NIJ recidivism data and the round-1 encoding, random forests with out-of-bag scores, CatBoost with one training holdout, the comparison to the challenge leaderboard, and the limitations in the discussion. The requirement that a threshold flag at least 50 people before it can be chosen was added because the raw grid followed the noisiest part of the score distribution. All numbers and figures are computed from the data and scripts in the repository. A later revision, made with Claude (Anthropic), added the Mondrian framing and the comparison in `scripts/04_mondrian.py`, and corrected the description of the NIJ fairness penalty: the challenge’s false positive rate is the share of people not arrested who are flagged, not the false discovery rate this paper sets.

# References

<div id="refs" class="references csl-bib-body hanging-indent" entry-spacing="0">

<div id="ref-berk2016primer" class="csl-entry">

Berk, Richard. 2016. “A Primer on Fairness in Criminal Justice Risk Assessments.” *The Criminologist* 41 (6): 6–9.

</div>

<div id="ref-berk2026unreliable" class="csl-entry">

———. 2026. “Criminal Justice Risk Assessments with Unreliable Class Assignments.” *arXiv Preprint arXiv:2609.22718*. <https://doi.org/10.48550/arXiv.2609.22718>.

</div>

<div id="ref-berk2024transport" class="csl-entry">

Berk, Richard A., Arun K. Kuchibhotla, and Eric Tchetgen Tchetgen. 2024. “Improving Fairness in Criminal Justice Algorithmic Risk Assessments Using Optimal Transport and Conformal Prediction Sets.” *Sociological Methods & Research* 53 (4): 1629–75. <https://doi.org/10.1177/00491241231155883>.

</div>

<div id="ref-berk2017convex" class="csl-entry">

Berk, Richard, Hoda Heidari, Shahin Jabbari, Matthew Joseph, Michael Kearns, Jamie Morgenstern, Seth Neel, and Aaron Roth. 2017. “A Convex Framework for Fair Regression.” *arXiv Preprint arXiv:1706.02409*.

</div>

<div id="ref-chohlas2026learning" class="csl-entry">

Chohlas-Wood, Alex, Madison Coots, Henry Zhu, Emma Brunskill, and Sharad Goel. 2026. “Learning to Be Fair: A Consequentialist Approach to Equitable Decision Making.” *Management Science* 72 (1): 456–73. <https://doi.org/10.1287/mnsc.2022.00345>.

</div>

<div id="ref-circo2025replication" class="csl-entry">

Circo, Giovanni M., and Andrew P. Wheeler. 2025. “An Open Source Replication of a Winning Recidivism Prediction Model.” *International Journal of Offender Therapy and Comparative Criminology* 69 (5): 438–53. <https://doi.org/10.1177/0306624X221133004>.

</div>

<div id="ref-corbett2017algorithmic" class="csl-entry">

Corbett-Davies, Sam, Emma Pierson, Avi Feller, Sharad Goel, and Aziz Huq. 2017. “Algorithmic Decision Making and the Cost of Fairness.” In *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 797–806. <https://doi.org/10.1145/3097983.3098095>.

</div>

<div id="ref-kleinberg2018algorithmic" class="csl-entry">

Kleinberg, Jon, Jens Ludwig, Sendhil Mullainathan, and Ashesh Rambachan. 2018. “Algorithmic Fairness.” *AEA Papers and Proceedings* 108: 22–27. <https://doi.org/10.1257/pandp.20181018>.

</div>

<div id="ref-kuchibhotla2023nested" class="csl-entry">

Kuchibhotla, Arun K., and Richard A. Berk. 2023. “Nested Conformal Prediction Sets for Classification with Applications to Probation Data.” *The Annals of Applied Statistics* 17 (1): 761–85. <https://doi.org/10.1214/22-AOAS1650>.

</div>

<div id="ref-mohler2021note" class="csl-entry">

Mohler, George, and Michael D. Porter. 2021. “A Note on the Multiplicative Fairness Score in the NIJ Recidivism Forecasting Challenge.” *Crime Science* 10: 17. <https://doi.org/10.1186/s40163-021-00152-x>.

</div>

<div id="ref-mohler2018penalized" class="csl-entry">

Mohler, George, Rajeev Raje, Matthew Valasik, Jeremy Carter, and P. Jeffrey Brantingham. 2018. “A Penalized Likelihood Method for Balancing Accuracy and Fairness in Predictive Policing.” In *2018 IEEE International Conference on Systems, Man, and Cybernetics*.

</div>

<div id="ref-nij2021challenge" class="csl-entry">

National Institute of Justice. 2021. “Recidivism Forecasting Challenge.” <https://nij.ojp.gov/funding/recidivism-forecasting-challenge>.

</div>

<div id="ref-nij2022data" class="csl-entry">

———. 2022. “NIJ’s Recidivism Challenge Full Dataset.” <https://data.ojp.usdoj.gov/Courts/NIJ-s-Recidivism-Challenge-Full-Dataset/ynf5-u8nk>.

</div>

<div id="ref-pedregosa2011scikit" class="csl-entry">

Pedregosa, Fabian, Gaël Varoquaux, Alexandre Gramfort, Vincent Michel, Bertrand Thirion, Olivier Grisel, Mathieu Blondel, et al. 2011. “Scikit-Learn: Machine Learning in Python.” *Journal of Machine Learning Research* 12: 2825–30.

</div>

<div id="ref-prokhorenkova2018catboost" class="csl-entry">

Prokhorenkova, Liudmila, Gleb Gusev, Aleksandr Vorobev, Anna Veronika Dorogush, and Andrey Gulin. 2018. “CatBoost: Unbiased Boosting with Categorical Features.” In *Advances in Neural Information Processing Systems*. Vol. 31.

</div>

<div id="ref-rudin2019stop" class="csl-entry">

Rudin, Cynthia. 2019. “Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead.” *Nature Machine Intelligence* 1 (5): 206–15. <https://doi.org/10.1038/s42256-019-0048-x>.

</div>

<div id="ref-rudin2020secrecy" class="csl-entry">

Rudin, Cynthia, Caroline Wang, and Beau Coker. 2020. “The Age of Secrecy and Unfairness in Recidivism Prediction.” *Harvard Data Science Review* 2 (1). <https://doi.org/10.1162/99608f92.6ed64b30>.

</div>

<div id="ref-sadinle2019least" class="csl-entry">

Sadinle, Mauricio, Jing Lei, and Larry Wasserman. 2019. “Least Ambiguous Set-Valued Classifiers with Bounded Error Levels.” *Journal of the American Statistical Association* 114 (525): 223–34. <https://doi.org/10.1080/01621459.2017.1395341>.

</div>

<div id="ref-vovk2003mondrian" class="csl-entry">

Vovk, Vladimir, David Lindsay, Ilia Nouretdinov, and Alex Gammerman. 2003. “Mondrian Confidence Machine.” On-line Compression Modelling Project Working Paper 4. Royal Holloway, University of London.

</div>

<div id="ref-wager2014confidence" class="csl-entry">

Wager, Stefan, Trevor Hastie, and Bradley Efron. 2014. “Confidence Intervals for Random Forests: The Jackknife and the Infinitesimal Jackknife.” *Journal of Machine Learning Research* 15: 1625–51.

</div>

<div id="ref-wheeler2020allocating" class="csl-entry">

Wheeler, Andrew P. 2020a. “Allocating Police Resources While Limiting Racial Inequality.” *Justice Quarterly* 37 (5): 842–68. <https://doi.org/10.1080/07418825.2019.1630471>.

</div>

<div id="ref-wheeler2020balancing" class="csl-entry">

———. 2020b. “Balancing False Positives.” <https://andrewpwheeler.com/2020/01/05/balancing-false-positives/>.

</div>

<div id="ref-wheeler2021prelim" class="csl-entry">

———. 2021a. “Prelim Results for the NIJ Recidivism Challenge.” <https://andrewpwheeler.com/2021/07/17/prelim-results-for-nij-recidivism-challenge/>.

</div>

<div id="ref-wheeler2021variance" class="csl-entry">

———. 2021b. “Variance of Leaderboard Metrics for Competitions.” <https://andrewpwheeler.com/2021/07/24/variance-of-leaderboard-metrics-for-competitions/>.

</div>

<div id="ref-wheeler2022tune" class="csl-entry">

———. 2022. “Hyperparameter Tuning for Random Forests.” <https://andrewpwheeler.com/2022/10/10/hyperparameter-tuning-for-random-forests/>.

</div>

<div id="ref-wheeler2024recall" class="csl-entry">

———. 2024a. “Conformal Sets and Setting Recall.” <https://andrewpwheeler.com/2024/06/07/conformal-sets-and-setting-recall/>.

</div>

<div id="ref-wheeler2024precision" class="csl-entry">

———. 2024b. “Conformal Sets Part 2, Estimating Precision.” <https://andrewpwheeler.com/2024/06/09/conformal-sets-part-2-estimating-precision/>.

</div>

<div id="ref-wheeler2019void" class="csl-entry">

Wheeler, Andrew P., Robert E. Worden, and Jasmine R. Silver. 2019. “The Accuracy of the Violent Offender Identification Directive Tool to Predict Future Gun Violence.” *Criminal Justice and Behavior* 46 (5): 770–88. <https://doi.org/10.1177/0093854818824378>.

</div>

</div>
