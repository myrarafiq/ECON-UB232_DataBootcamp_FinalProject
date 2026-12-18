# Beyond the Starting Grid

**Predicting Formula 1 race outcomes from pre-race information**

Data Bootcamp (ECON-UB 232), Fall 2026  
NYU Stern School of Business

**Team:** Myra Rafiq, Saudha Shaheen, Muhammad Abdullah

Analysis and code: [data_bootcamp_final_project.ipynb](data_bootcamp_final_project.ipynb)

---

Starting grid position is already a strong forecast of where a Formula 1 driver finishes. This project tests whether anything else known before the lights go out — qualifying, recent driver form, constructor form, age, experience, circuit history, and weather — improves on that rule.

On 50 held-out races from November 2023 through December 2025, it does not. The starting grid has the lowest mean absolute error of any model we fit (3.13 positions). A random forest is the best learning model: it explains more of the variation in finishing order (R² 0.50 versus 0.38) and is slightly better at naming the winner (60% versus 58%) and the podium (72% versus 71%). The gain is real and small. Qualifying and the grid are almost the same variable, so most of the signal a model can use is already sitting in the starting order.

## The question

Can pre-race information predict a driver's finishing order more accurately than their starting grid position alone?

The unit of analysis is one driver in one Grand Prix. The target is `positionOrder`, the recorded finishing order, including drivers who retired. A lower number is a better result. We only use information that exists before the race. Rolling form features are shifted by one race, so the race being predicted, and every race after it, never enter the features.

That restriction matters. A driver's season-long average would leak the outcome we are trying to forecast. A random split of driver-rows would put teammates from the same Grand Prix on both sides of the test, and those rows share weather, incidents, and safety cars. We split on the race, in time.

## Data

Race results, qualifying, drivers, constructors, and circuits come from [TracingInsights RaceData](https://huggingface.co/datasets/tracinginsights/RaceData), loaded from the project's GitHub CSV files. Weather comes from [Formula 1 Weather Info, 1950–2024](https://www.kaggle.com/datasets/mariyakostyrya/formula-1-weather-info-1950-2024) (temperature, precipitation, wind speed).

| | |
|---|---|
| Seasons | 2010–2025 |
| Modeling sample | 6,810 driver-races, 328 Grands Prix, 83 drivers |
| Dropped | 105 starts with a zero or missing grid (1.5%), including pit-lane starts |
| Training | 14 Mar 2010 – 12 Sep 2021 · 229 races · 4,873 rows |
| Validation | 26 Sep 2021 – 29 Oct 2023 · 49 races · 951 rows |
| Test | 5 Nov 2023 – 7 Dec 2025 · 50 races · 986 rows |

Historical features are built on the full results history, then the modeling window is cut to 2010–2025. A driver or team with fewer than five prior races still gets a shorter rolling average. Those gaps are filled with the training-set median only after the split, so validation and test medians never leak backward.

We dropped one candidate feature before the model comparison. A driver's historical finish at the same circuit was missing for 23% of training rows, and adding it moved validation MAE from 3.463 to 3.464. It did not earn its place.

## What the data show before any model

Finishing order tracks the start of the race, and several of the "extra" predictors are measuring the same thing.

- Qualifying position and starting grid correlate at **0.97**. Qualifying is the strongest linear associate of finishing order (0.64); grid is next (0.62).
- A driver's average finish over the previous five races and the constructor's average over the same window correlate at **0.91**.
- Driver age and career starts correlate at **0.87**, and neither is strongly tied to finishing order on its own.
- About half of driver-races gain positions relative to the grid (48.7%), 37.2% lose positions, and 14.2% finish where they started. The losses have a long tail. Retirements and incidents, not a steady shuffle of the order, are what make the grid rule fail.
- Circuits are not equally predictable. Among tracks with at least five races in the window, Sepang has the largest average absolute move from the grid (4.68 positions). Jeddah has the smallest (2.99).

## Models

Every model sees the same races and the same predictors: grid, qualifying, age, experience, previous-five-race driver finish, previous-five-race podium rate, previous-five-race constructor finish, and one-hot driver, constructor, and circuit. Numerical gaps are median-imputed and then standardized. The encoder is fit on training races only.

The baseline predicts that each driver finishes where they started. It is the benchmark, not a straw man. Hyperparameters were chosen on validation MAE and then frozen. The test races were not used for fitting or for that choice.

| Model | Choice | Validation MAE |
|---|---|---:|
| K-nearest neighbors | k = 30, from {5, 10, 20, 30} | 3.378 |
| Random forest | 100 trees, max depth 5, from {5, 10, 20, unlimited} | 3.452 |
| Gradient boosting | 100 trees, depth 3, learning rate 0.05, from {0.01, 0.05, 0.10} | 3.366 |
| Neural network | Two hidden layers (64, 32), MSE loss, Adam, early stopping | 3.422 at epoch 53 |

Deeper forests were worse on validation. The network's training and validation losses stayed close, and training stopped at epoch 73 after 20 epochs without an improvement in validation MAE. The weights from epoch 53 are the ones we score.

## Test results

Fifty races, 5 November 2023 to 7 December 2025. Winner accuracy is the share of races in which the driver ranked first by the model won. Podium accuracy is the average share of the actual top three who appear in the predicted top three.

| Model | MAE | RMSE | R² | Winner | Podium |
|---|---:|---:|---:|---:|---:|
| Starting grid | 3.135 | 4.538 | 0.378 | 58% | 70.7% |
| Linear regression | 3.452 | 4.351 | 0.428 | 50% | 56.7% |
| K-nearest neighbors | 3.332 | 4.239 | 0.457 | 32% | 58.7% |
| **Random forest** | **3.221** | **4.071** | **0.499** | **60%** | **72.0%** |
| Gradient boosting | 3.245 | 4.101 | 0.492 | 50% | 71.3% |
| Neural network | 3.415 | 4.520 | 0.383 | 22% | 56.7% |

The metrics disagree on purpose. MAE treats every position of error the same. RMSE punishes the large misses, which in this dataset are mostly retirements. The forest uses constructor form to pull some of those misses in, so RMSE and R² improve, but the typical car does not move enough to beat the grid on MAE.

The test window is also an easier window for the grid than the validation window was. Baseline MAE falls from 3.69 on validation to 3.13 on test. Linear regression beats the grid on validation MAE (3.37 versus 3.69) and loses on the test. A model chosen where the grid is weak gets scored where the grid is strong.

Random forest importance is concentrated. Qualifying position, grid, and the constructor's previous-five-race average account for almost all of it. Driver age, experience, podium rate, and the individual driver and circuit indicators add little once those three are in the model. K-nearest neighbors, asked to measure distance in a space full of one-hot driver and team columns, names the winner in only 32% of races. The network is worse still, at 22%.

Linear coefficients are a poor ranking of drivers. On the standardized scale, qualifying (+1.28) and grid (+0.81) have the expected sign, and the driver's own recent finish adds nothing (0.00). Age (+2.01) and experience (−1.58) point in opposite directions because they move together (correlation 0.87). The largest categorical coefficients belong to rare names — Nikita Mazepin, Virgin, Pietro Fittipaldi — and also to George Russell on the "worse finish" side and Pedro de la Rosa on the "better finish" side. We treat that chart as a diagnostic of the encoding, not as a ranking of talent.

## Weather

Temperature, precipitation, and wind speed were matched to all 305 Grands Prix from 2010 through 2024, with no unmatched races and no date conflicts. The weather file ends in 2024, so this experiment uses a shorter test set (27 races, 527 driver-rows, through 8 December 2024). Those errors are not comparable to the main test MAE above.

Races with recorded precipitation have a slightly higher grid error (3.90 positions) than dry races (3.69), about a 6% increase, and the two distributions overlap. Temperature and wind speed show no visible relationship with grid error.

| Model | Test MAE | RMSE | R² |
|---|---:|---:|---:|
| Starting grid | 2.973 | 4.297 | 0.442 |
| Random forest, no weather | 3.085 | 3.932 | 0.532 |
| Random forest, with weather | 3.080 | 3.905 | 0.539 |

Weather changes test MAE by 0.16%. The grid still wins on MAE. We also do not know whether these measurements were taken before the start, so this is a historical association, not a forecast that could have been issued on the grid.

## What we would do next

1. Separate retirement from pace. `positionOrder` places unclassified drivers at the back, so some of the error is a mechanical failure rather than a slow car. A retirement classifier, then a finish model on drivers who complete the race, would score the grid on the same terms.
2. Drop one of qualifying or grid, and one of driver form or constructor form. The correlations are 0.97 and 0.91.
3. Retune on a rolling race-by-race split. One 15% cut overstates how well a model chosen on 2021–2023 will travel into a more grid-determined era.
4. Treat the forest's two-point edge on winner accuracy as a hypothesis, not a result. Fifty races is a small sample for a gap that size.
5. Rebuild the five-race constructor average after a regulation reset. A rolling mean from the previous car is the wrong prior.

## Reproduce

```bash
# race tables load from GitHub inside the notebook
# weather requires a Kaggle API token: https://www.kaggle.com/docs/api
jupyter notebook data_bootcamp_final_project.ipynb
```

Packages: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `torch`, `kagglehub`.

Figures use the Formula 1 palette (red `#E10600`, carbon black, safety-car yellow, silver).
