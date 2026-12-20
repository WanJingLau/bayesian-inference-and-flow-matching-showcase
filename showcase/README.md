# COMP6010 Planning and Handling Uncertainty in Machine Learning

**Wan Jing Lau**  
Python · PyTorch · NumPy · SciPy · Jupyter

![A fixed noise sample gradually becomes a cat sketch through flow matching](outputs/c2_noise_to_drawing_trajectory.png)

Three experiments explore how to generate a drawing from noise, estimate a probability with limited samples and decide whether a system is ready for deployment.

| Experiment | Main finding |
| --- | --- |
| [Flow matching](#flow-matching) | At epoch 80, both 20 and 100 integration steps produced 12 recognisable cats from 16 seeds. |
| [Bayesian network](#bayesian-network) | Likelihood weighting had lower error on all three queries at 1,000 draws. Rejection sampling had lower error at 100,000. |
| [Bayesian decision](#bayesian-decision) | Despite 85 successes in 100 trials, the probability of exceeding the target success rate was only 78.83%. |

## Flow matching

**How does random noise become a cat?** A multiscale neural network learns how pixels should change at each point along a path from noise to a drawing. During generation, Euler integration applies these predicted changes repeatedly. The sequence above follows one sample from start to finish.

```mermaid
flowchart LR
    A[Random noise] --> B[Predict pixel changes]
    B --> C[Take one Euler step]
    C -->|More steps| B
    C -->|Finished| D[28 × 28 sketch]
```

The model trained from scratch on CPU using 4,000 cat drawings from [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset). Another 1,000 drawings were held out. Each grid uses seeds 0–15 in the same order, so the same position can be compared across settings.

| 20 epochs · 100 steps | 80 epochs · 100 steps | 80 epochs · 20 steps |
| :---: | :---: | :---: |
| ![Early checkpoint](outputs/c2_epoch20_steps100_grid.png) | ![Baseline checkpoint](outputs/c2_epoch80_steps100_grid.png) | ![Fewer integration steps](outputs/c2_epoch80_steps20_grid.png) |
| **11/16** recognisable cats | **12/16** recognisable cats | **12/16** recognisable cats |
| Mean score 1.625/2 | Mean score 1.750/2 | Mean score 1.750/2 |

The visual rubric assigns 0 to incoherent drawings, 1 to animal-like drawings and 2 to recognisable cats. At epoch 80, reducing the step count by 80% preserved the average score on these 16 seeds. A larger evaluation would be needed to establish whether that holds more broadly.

### Training and sample checks

| Training and validation loss | Generated sketches and nearest training examples |
| :---: | :---: |
| ![Loss over 80 epochs](outputs/c2_training_loss_curve.png) | <img src="outputs/c2_nearest_training_matches.png" alt="Nearest training matches for four generated samples" width="240"> |
| Final mean squared error was **0.3416** on training data and **0.3428** on held-out data. | The four comparisons help inspect visual similarity. They cannot rule out memorisation across the full dataset. |

[Training record](outputs/c2_training_record.json) · [Visual scores](outputs/c2_quality_summary.json)

## Bayesian network

**Which sampling method gets closer to the exact probability?** Exact enumeration provides a reference for three conditional queries. Each method was tested at three sample sizes using five independent seeds.

```mermaid
flowchart TD
    A[Bayesian network and evidence] --> B[Rejection sampling]
    A --> C[Likelihood weighting]
    B --> D[Keep draws that match the evidence]
    C --> E[Weight draws by evidence likelihood]
    D --> F[Compare estimates with exact probabilities]
    E --> F
```

For the third query, **P(F = 1 | S = 1, W = 1, H = 1) ≈ 0.168675**. Rejection sampling retained about 11% of draws. With a small sample budget, weighting reduced mean absolute error by about two-thirds.

| Draws per run | Rejection sampling MAE | Likelihood weighting MAE |
| ---: | ---: | ---: |
| 1,000 | 0.04590 | **0.01523** |
| 10,000 | 0.01249 | **0.00620** |
| 100,000 | **0.00207** | 0.00257 |

Bold values mark the lower mean absolute error across five runs. The ranking changed with the sample budget, so these results support choosing a method based on the available draws.

[Results for all three queries](outputs/Part_A_Section4_Comparison_Table.csv)

## Bayesian decision

**Are 85 successes in 100 attempts enough to deploy?** The rule requires at least a 95% posterior probability that the underlying success rate exceeds 80%.

```mermaid
flowchart LR
    A["Prior Beta(2, 3)"] --> B["85 successes, 15 failures"]
    B --> C["Posterior Beta(87, 18)"]
    C --> D["78.83% probability of exceeding 80%"]
    D --> E[Hold deployment]
```

| Cumulative trials | Successes | Observed success rate | Posterior mean |
| ---: | ---: | ---: | ---: |
| 10 | 6 | 60.00% | 53.33% |
| 30 | 22 | 73.33% | 68.57% |
| 100 | 85 | 85.00% | 82.86% |

The model predicts an **82.86%** chance of success on the next attempt. The deployment rule asks how confident we are that the underlying rate exceeds 80%. That probability is **78.83%**, below the required 95%. A Monte Carlo check with 100,000 draws gave 78.97%.

[Prior sensitivity](outputs/Part_B_Prior_Sensitivity.csv) · [Decision results](outputs/Part_B_Uncertainty_Results.csv)

## Explore the results

[overview.py](overview.py) summarises the three experiments using the saved [outputs](outputs/). It reads the visual scores, compares sampling errors and checks the deployment threshold. It uses only the Python standard library.

```bash
python overview.py
```

This showcase includes the results and analysis script. The training and inference implementations are kept private.
