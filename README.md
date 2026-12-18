# Beyond the Starting Grid

Predicting Formula 1 race outcomes from pre-race information

**Data Bootcamp (ECON-UB 232), Fall 2026**  
NYU Stern School of Business

**Team:** Myra Rafiq, Saudha Shaheen, Muhammad Abdullah

## Project Overview

Starting grid position is already a strong predictor of where a Formula 1 driver finishes. This project tests whether additional pre-race information — qualifying, recent driver and constructor performance, age, experience, and circuit history — improves on that baseline. A supplementary experiment investigates weather.

Across 50 held-out races from November 2023 through December 2025, no machine learning model achieves a lower mean absolute error (MAE) than the starting grid (3.13 positions).

Random Forest is the strongest machine learning model: it achieves a lower RMSE, explains a greater share of variation in finishing order (R² of 0.50 versus 0.38), and identifies the winner (60% versus 58%) and podium finishers (72.00% versus 70.67%) slightly more accurately. These race-level improvements are small and do not establish a stable advantage.

## Repository Structure

| Notebook                               | Contents                                                                                                                                  |
| -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| [01_EDA.ipynb](01_EDA.ipynb)           | Data sourcing, quality checks, cleaning, feature engineering, exploratory analysis, and weather exploration                               |
| [02_Modeling.ipynb](02_Modeling.ipynb) | Chronological splitting, feature selection, preprocessing, model training, evaluation, interpretation, weather experiment, and next steps |

Each notebook contains code, figures, and written analysis in Markdown. Both notebooks reconstruct their required datasets independently, so neither depends on the other's runtime.

## Research Question

Can pre-race information predict a driver's finishing order more accurately than their starting grid position alone?

The unit of analysis is one driver in one Grand Prix. The target is `positionOrder`, the recorded finishing order, including drivers who retired. A lower number represents a better result.

Historical performance features use earlier races only, excluding the race being predicted and subsequent races. We split by complete races in chronological order rather than randomly splitting individual driver observations, which would place drivers sharing the same race conditions in different datasets.

## Data

Race results, qualifying, drivers, constructors, races, and circuits come from [TracingInsights RaceData](https://huggingface.co/datasets/tracinginsights/RaceData), loaded from the project's [GitHub CSV files](https://github.com/TracingInsights/RaceData).

Weather comes from [Formula 1 Weather Info (1950–2024)](https://www.kaggle.com/datasets/mariyakostyrya/formula-1-weather-info-1950-2024).

| Item                  | Details                                                                   |
| --------------------- | ------------------------------------------------------------------------- |
| Seasons               | 2010–2025                                                                 |
| Modeling sample       | 6,810 driver-race observations, 328 Grands Prix, 83 drivers               |
| Excluded observations | 105 starts with a zero or missing grid (1.52%), including pit-lane starts |
| Training              | 14 Mar 2010 – 12 Sep 2021 · 229 races · 4,873 rows                        |
| Validation            | 26 Sep 2021 – 29 Oct 2023 · 49 races · 951 rows                           |
| Test                  | 5 Nov 2023 – 7 Dec 2025 · 50 races · 986 rows                             |

Historical features are built using the available results history before restricting the modeling window to 2010–2025. Drivers and constructors with fewer than five prior races receive shorter rolling averages. Missing numerical predictors are filled using training-set medians only.

We excluded the driver's historical average finish at the same circuit before the final model comparison. It was missing for 23.29% of training observations, and its inclusion increased validation MAE from 3.46264 to 3.46433 in the numerical-feature Random Forest comparison.

## Exploratory Data Analysis

The main findings from Notebook 1 are:

- Qualifying position and starting grid correlate at 0.97. Qualifying has the strongest linear association with finishing order (0.64), followed by grid (0.62).
- Recent driver and constructor average finishing orders correlate at 0.91.
- Driver age and career starts correlate at 0.87, and neither is strongly associated with finishing order on its own.
- Relative to the starting grid, 48.66% of driver-race observations gained positions, 37.17% lost positions, and 14.17% remained unchanged. Large losses may reflect retirements and incidents rather than ordinary changes in race position.
- Among circuits with at least five races in the study period, Sepang has the highest average absolute position change (4.68 positions), while Jeddah has the lowest (2.99).

These findings are descriptive associations, not causal relationships.

## Models and Methods

The final models use the following predictors:

- Starting grid position
- Qualifying position
- Driver age
- Driver experience
- Average driver finishing order over the previous five races
- Previous five-race podium rate
- Average constructor finishing order over the previous five races
- Driver, constructor, and circuit identities

Numerical predictors are median-imputed and standardized, and categorical predictors are one-hot encoded. Preprocessing is fitted on training observations only and applied to validation and test observations.

The starting-grid baseline predicts that each driver finishes where they started. Models are fitted on training data, hyperparameters are selected using validation MAE, and final performance is measured on the held-out test races.

| Model                  | Configuration                                                          | Validation MAE |
| ---------------------- | ---------------------------------------------------------------------- | -------------: |
| Starting grid baseline | Predict starting position                                              |          3.686 |
| Linear regression      | Standardized numerical and one-hot categorical predictors              |          3.370 |
| K-nearest neighbors    | k = 30, selected from 5, 10, 20, 30                                    |          3.378 |
| Random Forest          | 100 trees, depth 5, selected from 5, 10, 20, unlimited                 |          3.452 |
| Gradient Boosting      | 100 trees, depth 3, learning rate 0.05, selected from 0.01, 0.05, 0.10 |          3.366 |
| Neural Network         | Two hidden layers (64, 32), MSE loss, Adam, early stopping             |          3.422 |

The neural network was trained for a maximum of 100 epochs. Training stopped at epoch 73 after 20 epochs without improvement in validation MAE, and the weights from epoch 53 were restored for final evaluation.

## Test Results and Interpretation

The following results are based on the same 50 held-out races from 5 November 2023 to 7 December 2025.

| Model                  |        MAE |       RMSE |         R² | Winner accuracy | Podium accuracy |
| ---------------------- | ---------: | ---------: | ---------: | --------------: | --------------: |
| Starting grid baseline | **3.1349** |     4.5380 |     0.3777 |             58% |          70.67% |
| Linear regression      |     3.4515 |     4.3513 |     0.4279 |             50% |          56.67% |
| K-nearest neighbors    |     3.3319 |     4.2385 |     0.4571 |             32% |          58.67% |
| Random Forest          |     3.2208 | **4.0711** | **0.4992** |         **60%** |      **72.00%** |
| Gradient Boosting      |     3.2468 |     4.1041 |     0.4910 |             50% |          71.33% |
| Neural Network         |     3.4148 |     4.5196 |     0.3827 |             22% |          56.67% |

Winner accuracy measures the share of races in which the predicted winner actually won. Podium accuracy measures the average share of actual podium finishers appearing in the predicted top three.

The metrics reveal an important trade-off. MAE weights absolute errors linearly, while RMSE penalizes larger errors more heavily. Random Forest reduces RMSE and improves R², but its average absolute error is still higher than the starting-grid baseline.

The test window is also more predictable using the grid than the validation window: baseline MAE falls from 3.69 to 3.13. Linear regression outperforms the grid on validation MAE (3.37 versus 3.69), but not on test MAE.

Random Forest importance is concentrated in qualifying position, starting grid, and the constructor's previous-five-race average finish. The linear model's standardized coefficients also indicate positive associations with qualifying (+1.28) and grid (+0.81). Strong correlations and full one-hot encoding make individual driver and constructor coefficients unsuitable as rankings of driver ability.

Compared with the starting-grid baseline, Random Forest improves winner accuracy by 2 percentage points and podium accuracy by 1.33 percentage points on this test set. With only 50 races, these improvements should not be interpreted as evidence of a statistically significant advantage.

## Weather Extension

Temperature, precipitation, and wind speed were matched to all 305 Grands Prix from 2010 through 2024 without unmatched races or date conflicts. The weather dataset ends in 2024, so this experiment uses a shorter test set of 27 races and 527 driver-race observations, ending on 8 December 2024.

Races with recorded precipitation have a slightly higher average starting-grid MAE (3.90 positions) than races without precipitation (3.69), but their distributions overlap. Temperature and wind speed show no clear visual relationship with grid error.

The two Random Forest models share identical chronological splits and hyperparameters, with the three weather variables being the only difference in the predictor sets.

| Model                         |   Test MAE |       RMSE |         R² |
| ----------------------------- | ---------: | ---------: | ---------: |
| Starting grid baseline        | **2.9734** |     4.2966 |     0.4416 |
| Random Forest without weather |     3.0852 |     3.9315 |     0.5324 |
| Random Forest with weather    |     3.0801 | **3.9046** | **0.5388** |

Adding weather reduces Random Forest test MAE by only 0.16%. The starting grid remains the strongest baseline on MAE.

These results should not be directly compared with the main experiment's test metrics because the test periods differ.

The weather analysis is exploratory, and the timing of the weather measurements has not been verified. Thus, the results describe a historical association rather than establishing improvement in an operational pre-race forecast.

## Conclusion and Next Steps

The starting grid remains the strongest predictor by MAE in the main experiment. Random Forest is the best machine learning model across RMSE, R², winner accuracy, and podium accuracy. Weather adds only a marginal improvement in the separate Random Forest experiment.

Future work:

1. Separate retirement prediction from finishing-position prediction, comparing the baseline on equivalent observations.
2. Evaluate removing one of qualifying or grid, and one of recent driver or constructor form, to address highly correlated predictors.
3. Use rolling chronological validation to assess performance across changing racing eras.
4. Test whether the observed winner and podium accuracy improvements persist across more races.
5. Verify the availability of weather measurements before race start before using them for operational forecasts.
6. Rebuild historical constructor performance features following major regulation changes.

A further limitation is that excluding zero or missing starting grids omits some pit-lane and other nonstandard starts, which may introduce selection bias.

## Reproducing the Project

Use Python 3 and install the required packages:

```bash
pip install pandas numpy matplotlib seaborn "scikit-learn>=1.2" torch kagglehub notebook
```

Open [01_EDA.ipynb](01_EDA.ipynb) and [02_Modeling.ipynb](02_Modeling.ipynb) in Jupyter Notebook or Google Colab and run all cells.

Internet access is required to retrieve the datasets. The modeling notebook exports cleaned data and chronological splits to a local `data/` directory.
