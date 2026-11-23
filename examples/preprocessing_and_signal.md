# Preprocessing and the signal left for the models

This note reviews every transformation applied to the three real datasets (WikiMaths, US airports, Bluesky) before the network autoregressions were fitted. For each step it explains why it was made, what it removed, and how it might have discarded or hidden the signal the models look for: **a node's activity responding to its neighbours' activity on the previous day**. The last section compares this with direct measurements of how much of the remaining variance is signal at all.

The notebooks are `examples/wikimaths.ipynb`, `examples/airports.ipynb` and `examples/bluesky.ipynb`.

## 1. Why preprocess at all

The models (AR ⊂ G ⊂ K ⊂ S ⊂ L, with κ-GNAR as K) assume:
- **stationary series** with constant means;
- **Gaussian noise**, independent across nodes and with **equal variance**;
- dependence **only on the previous day**, through each node's own value and the average (or κ-weighted sum) of its neighbours' values.

The raw data violate all of these: trends and growth, weekly cycles, extreme spikes, skewed distributions, and shocks that hit every node at once. The preprocessing was designed to remove these violations and isolate **node-specific, day-to-day deviations**, so that any remaining dependence between linked nodes could be attributed to the network rather than to shared causes.

The price is that the "variance explained" of the models is measured **relative to what is left after preprocessing**, not relative to the raw data. Every step that removes a predictable component lowers the share the models can explain, by construction.

## 2. The pipelines

| Step | WikiMaths | Airports | Bluesky |
|---|---|---|---|
| Raw signal | daily page visits | daily average departure delay of operated flights | daily number of original posts and replies |
| Nodes kept | largest component; 7 renamed / redirected pages dropped | ≥ 5 departures on ≥ 99% of days; thin days missing, filled later | ≥ 1 post on ≥ 90% of the last 180 days; probable automated accounts dropped |
| Spike handling | Hampel filter (0.10% of values) | none | none |
| Transformation | log(1 + visits) | asinh(delay / 10 min) | log(1 + count) |
| Day of week | per-page weekday means | per-airport weekday means | per-user weekday means |
| Slow movements | 91-day centred moving average | 91-day centred moving average | 91-day centred moving average |
| Shared component | cross-page mean subtracted (same weight for every page) | cross-airport mean, with a sensitivity λᵢ fitted per airport | cross-user mean, with a sensitivity λᵢ fitted per user |
| Network | undirected hyperlinks, binary | routes flown ≥ once a week, undirected, binary | follows in either direction, binary, one snapshot |
| Variance removed by preprocessing | about two thirds | about 30% | about 20% |

## 3. Step by step: what each step may have removed

### 3.1 Choice of the signal and of the time scale

This is the most consequential choice, and it is made before any "preprocessing" in the narrow sense.

- **Daily aggregation hides fast propagation.** In all three systems, influence travels faster than a day:
  - **Airports:** a late inbound aircraft delays its next departure within hours, and the effect travels along a plane's rotation through several airports in one day. Airlines build slack into their schedules overnight, so by design much of a day's delay does **not** carry over to the next morning. A one-day lag therefore sees only the small part of propagation that survives the night.
  - **Bluesky:** replies and reactions to the accounts one follows happen within minutes or hours.
  - **WikiMaths:** a reader following a link from one article to another does so in the same session.

  At a daily resolution, all of this ends up as **same-day co-movement** of linked nodes, which the lag-1 models cannot use. The residual diagnostics confirm it: linked nodes' residuals correlate on the same day in all three datasets (WikiMaths 0.046, airports 0.06, Bluesky 0.0085, against about 0 for unlinked pairs).

- **The airport signal leaves out the most severe disruptions.** The daily average uses **operated** flights only. On the worst days airlines cancel flights instead of delaying them, so a day with mass cancellations can show a moderate average delay. The signal is censored exactly when the network is under the most stress.

- **The Bluesky signal leaves out reposts.** A repost is arguably the most direct response to a followed account. Excluding reposts (by agreement, as in the original instructions) removes the most network-driven kind of activity.

- **Bluesky days are UTC days.** Users span the Americas, Europe and Japan, so a UTC day cuts through different users' evenings, blurring the timing of responses.

### 3.2 Node selection

- **Airports:** requiring at least 5 departures on 99% of days keeps 163 airports (96.5% of flights). Small airports with few flights are dropped, which removes the noisiest series but also the spokes whose delays are driven almost entirely by their hubs. The 0.12% of thin days are filled with 0 (the airport's expected value) after preprocessing, which slightly lowers variance and persistence around closures.
- **Bluesky:** keeping users active on at least 90% of days selects habitual, heavy users (median 9 posts a day). Their activity is likely driven by routine more than by what the accounts they follow did yesterday; occasional users, who might be "activated" by their network, are excluded because their series are mostly zeros. Dropping probable automated accounts (more than 100 posts a day, or the same count on 95% of days) is unlikely to remove network signal.
- **WikiMaths:** dropping 7 renamed pages removes measurement artefacts, not signal.

### 3.3 Spike filtering (WikiMaths only)

The Hampel filter replaced 0.10% of the values: single-day jumps of several times a page's usual traffic. Most are bot traffic, but **a genuine surge of interest that spreads to linked pages the next day looks exactly like a spike followed by smaller spikes on neighbours**. These rare, large events are where a network effect would be most visible, and the filter removes the largest of them on the page where they start. The filter works on the page-specific part (after removing the cross-page mean), so shared events were never touched.

### 3.4 Transformation (log, asinh)

The log and asinh transformations make the series closer to Gaussian, which the likelihood and the tests require. But they **compress large values**:
- **Airports:** asinh(delay / 10 min) turns a 200-minute day into about 3.7 and a 20-minute day into about 1.4. Delay propagation is strongest on bad days (when slack is exhausted), and those are the days most compressed.
- **WikiMaths and Bluesky:** log(1 + count) turns proportional changes into additive ones, which is reasonable for "interest", but a burst of activity spreading through the network is again compressed.

A linear model on the transformed scale can only capture **proportional** spillovers. If propagation is threshold-like (only large shocks spread), the transformation and the linearity together make it hard to see.

### 3.5 Day-of-week effects

Removing each node's weekday means removes a component that is **perfectly predictable**: a model with lag 7 would have explained it. It accounts for 2% (airports) to 6% (Bluesky) of the variance. This lowers the variance explained but removes no network signal, unless the network itself creates the weekly pattern (for example users posting on the days their friends post), which is unlikely to be the main driver.

### 3.6 Seasons and slow trends (91-day moving average)

The centred 91-day moving average removes each node's slow movements: seasons, growth, gradual decline. It was needed for stationarity (after it, ADF and KPSS agree on almost every node).

But it also removes:
- **Slow network dynamics.** Interest that diffuses over weeks (WikiMaths: related topics rising together over a term; Bluesky: activity growing as a user's community grows) is a low-frequency signal and is absorbed by the moving average. The models are left with the high-frequency part, where persistence is lower.
- **Some predictability at short lags.** Removing a smooth trend from a persistent series lowers its autocorrelation, so the AR coefficients and the share explained are smaller than on the raw series.
- **Future information is used.** The window is centred, so each day's value is adjusted with the next 45 days. This is fine for in-sample estimation, but it is not available to a real forecaster, and it can create small artificial negative correlations at short lags.
- **Edge effects.** Near the start and end of each series the average is one-sided. With Bluesky's 180 days, half of the window is affected by this.

### 3.7 The shared daily component

On each day, the cross-node average (after the previous steps) was removed: with equal weight for WikiMaths, and with a sensitivity λᵢ per node for the airports and Bluesky. This is the step most likely to remove genuine network signal, and also the step most needed to avoid false network effects.

- **Why it is needed.** Shocks that hit every node at once (a nationwide IT outage, the Christmas holidays, Bluesky opening to the public) create correlations between all nodes, linked or not. If such a shock lasts two days, "my neighbours were high yesterday and I am high today" holds for every pair of nodes, and a model would read a shared cause as a network effect.
- **What it may remove.**
  - **Fast, network-wide spreading.** If a disruption at a major hub spreads to most airports within the day, or a page linked from almost every other page (the WikiMaths hub "Mathematics", with 533 links) drives traffic to all of them, the result is indistinguishable from a shared shock and is removed.
  - **The network's average response.** Removing the cross-node mean removes the network's "global mode". For a well-connected graph, the dominant eigenvector of the adjacency matrix is close to uniform, so part of what a network autoregression would capture is exactly this mode.
  - **Overfitting with λᵢ.** Estimating one sensitivity per node from the same data removes a little more variance than the true shared component, including some idiosyncratic signal. For Bluesky, where the shared component is small (3% of the variance), the λᵢ are very noisy (many negative).
- **How much it removed:** 18% of the variance for the airports and 3% for Bluesky. For WikiMaths its share was not measured separately (all steps together removed about two thirds of the log variance), but it took the average correlation between pages to zero. For the airports it also **halved the persistence** (lag-1 autocorrelation from 0.27 to 0.15): about half of an airport's day-to-day persistence came from multi-day nationwide disruptions.

### 3.8 The network

- **Binary edges.** A route flown once a week counts as much as one flown fifty times a day; a mutual follow counts as much as a one-off follow of a celebrity. Propagation is proportional to traffic or attention, so binarisation dilutes the network signal over many weak links.
- **Undirected edges.** On Bluesky influence is directional (you see the posts of those you follow). The undirected graph mixes "the accounts I follow" with "my followers" (56% of follows were mutual). For WikiMaths, link directions were not available.
- **A static snapshot.** The Bluesky follower network was observed once, around March 2024; follows formed during the window are treated as always present, and unfollows are invisible.
- **The wrong network for the mechanism?** Following someone does not mean seeing their posts (algorithmic feeds, very large follow counts); Bluesky's reply and repost networks (not downloaded) would measure actual interaction.

## 4. Is what is left mostly noise?

To separate "noise" from "signal that cannot be predicted", the last section of each notebook measures two things on the same scale, the variance of the preprocessed series (the models' input).

**How much of it is signal at all (the ceiling for any model).** Each value is a noisy measurement, so we built two independent half-measurements of the same quantity: for the airports, the average delay of a random half of each airport-day's flights; for WikiMaths and Bluesky, a random half of each day's visits or posts (binomial thinning). Both halves went through exactly the same preprocessing as the full data (checked: applied to the full data, the same code reproduces the model input exactly). Their correlation, corrected to the full sample with the Spearman–Brown formula, is the share of variance that is signal. For the counts, bursts shared by the two halves count as signal, so the ceiling is, if anything, too high.

**How much of it is predictable from the past.** Every model was fitted on the first 80% of the days, with fixed parameters, and forecast each of the last 20% of the days one step ahead from the actual values up to the previous day. Scores are the out-of-sample share of variance explained (positive = better than each node's training mean). Besides the nested chain AR, G, K, S, L, the comparison includes per-node AR(1), AR(7), AR(14) and ARMA(1,1) without network, and the pretrained Chronos-2 model used zero-shot: univariate for every dataset, and with all nodes as one multivariate input for WikiMaths (1,061 pages) and the airports (163); Bluesky is too large for a joint input.

### Results

Shares of the variance of the preprocessed series (out of sample, last 20% of the days):

| | WikiMaths | Airports | Bluesky |
|---|---|---|---|
| **Signal (split-half ceiling)** | **68%** | **35%** | **75%** (upper bound) |
| Noise (1 − signal) | 32% | 65% | 25% (lower bound) |
| **Best model** | **16.8%** (Chronos-2 joint) | **2.9%** (Chronos-2 joint) | **7.2%** (per-node ARMA(1,1)) |
| Signal not predictable from the past (ceiling − best) | about 51 points | about 32 points | about 67 points |
| AR (no network) | 11.0% | 2.0% | 5.7% |
| G | 12.0% | 2.7% | 5.7% |
| κ-GNAR (K) | 12.2% | 2.6% | 5.8% |
| S | 12.5% | 2.7% | 5.2% |
| L (selected by the sequential test on the training days) | 14.2% | 2.4% | 5.8% |
| Per-node AR(1) / AR(14) | 13.3% / 13.7% | 1.8% / −0.5% | 6.3% / −0.8% |
| Per-node ARMA(1,1) | 15.3% | 1.7% | 7.2% |
| Chronos-2 univariate | 15.7% | 1.2% | 6.0% |
| Chronos-2, all nodes jointly | 16.8% | 2.9% | not feasible |

### What this says

- **The answer differs by dataset.**
  - **Airports: yes, what is left is mostly noise.** About two thirds of the preprocessed variance is sampling noise of the daily averages; the share of signal rises steeply with traffic (rank correlation 0.75 between an airport's signal share and its traffic).
  - **WikiMaths and Bluesky: no.** About two thirds to three quarters of the preprocessed variance is signal. Counting noise is a minor part.
- **In all three, the main reason for the low variance explained is signal that is not predictable from earlier days.** Even the best model, including a large pretrained one that sees every node, predicts only a fraction of the signal: about a quarter for WikiMaths, a tenth for the airports and Bluesky. That is consistent with the same-day co-movement of linked nodes found in the residuals: much of what happens in these systems happens within the day, or comes from outside the network.
- **The network's contribution is small but real where it exists.** It adds about one point for WikiMaths (in both κ-GNAR and Chronos-2), and for the airports every model that uses other airports beats every model that does not (Chronos-2 more than doubles its score when it sees the other airports). For Bluesky it adds nothing measurable.
- **κ-GNAR holds up well.** With three parameters it keeps its in-sample performance out of sample and comes within 0.3 points of the best model for the airports and within 1.5 points for Bluesky. What it misses, compared with the best models, is node-specific persistence and longer memory, not network information.
- **Flexible models overfit.** The per-node AR(14) loses its in-sample advantage entirely (negative out of sample for the airports and Bluesky), and the model selected by the likelihood-ratio tests, L, never forecasts best.

### How the preprocessing relates to these results

The ceiling is measured on the preprocessed series, so it cannot tell how much signal the preprocessing removed before the measurement. What the results do say:
- **Preprocessing did not turn the data into noise** for WikiMaths and Bluesky; for the airports, the noise is a property of the daily averages themselves (few flights per day at most airports), not of the preprocessing.
- **The removed components were largely the predictable ones:** day-of-week patterns, seasons and trends, and shared shocks that last several days (for the airports, half of the persistence). Keeping them would raise every model's variance explained, but mostly through each node's own history, not through the network.
- **The steps most likely to have removed network signal** are the time scale (daily aggregation turns fast propagation into same-day co-movement, which no model of the previous days can use) and the shared component (fast network-wide spreading looks like a shared shock). Both affect signal that would show up as *same-day* dependence, which is exactly what is missing from the predictable part.

## 5. Summary: possible ways forward

1. **Model same-day dependence instead of ignoring it.** A contemporaneous network term (spatial-autoregressive form, $X_t = \rho W X_t + \Phi X_{t-1} + \varepsilon_t$) or a network-structured noise covariance would use the same-day co-movement of linked nodes that the current models leave in the noise.
2. **Use a finer time scale where the data allow it.** The airport loader keeps individual flights, so 12-hour slices (as suggested earlier) or shorter windows are possible; Bluesky timestamps have minute resolution. Part of the same-day signal would then become a lagged, predictable effect.
3. **Model the shared component rather than removing it.** A model with a common factor plus network dynamics would show how much of the shared variation is itself network-driven, instead of assuming none of it is.
4. **Add node-specific persistence and longer memory to the network models.** The best non-network models win through per-node persistence and memory (ARMA(1,1), Chronos-2); a GNAR with node-specific α and more lags, or an ARMA-type noise, would combine them with the network term.
5. **Better signals and networks.** Include cancellations in the airport signal; include reposts for Bluesky (or study them separately); use weighted edges (flights per route, mutual follows) and, for Bluesky, the directed follower network or the reply and repost networks.
6. **Causal preprocessing for genuine forecasts.** One-sided trends and a shared component computed from the past only would turn the out-of-sample comparison into a real forecasting evaluation on the original scale.
