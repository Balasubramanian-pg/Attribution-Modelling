# Pharma Attribution Modeling

Omnichannel attribution for HCP promotion (rep visits, email, webinars, samples, congress, paid digital) against first Rx (NBRx), benchmarked on a simulator with known incremental truth.

## Run
```
pip install -r requirements.txt
python run.py
```
Outputs: `results_counts.csv`, `results_share_pct.csv`, `attribution_comparison.png`.

## Files
- `simulate.py` – HCP-week simulator: latent potential, targeting bias (reps/samples go to high-potential HCPs), adstock, hazard-model NBRx, counterfactual ground truth (same random draws, one channel zeroed).
- `models.py` – first/last/linear/time-decay, Markov removal effect, Shapley, discrete-time hazard logit with counterfactual incrementality.
- `run.py` – runs all methods, compares share vs truth, MAE, chart.

## Pharma-specific points
- Unit is NPI-level HCP, not cookie. Journeys = touches in a 12-week lookback before NBRx.
- Rule-based/Markov/Shapley are correlational: targeting bias inflates rep/sample/last-touch credit.
- Hazard model controls for potential (decile proxy) and adstock → closest to incrementality; residual bias remains because the proxy is noisy.
- Gold standard on real data: holdout/geo tests or matched-HCP controls to calibrate the model.

## Real-data mapping
| Sim | Real source |
|---|---|
| rep_visit, sample | CRM (Veeva) calls, sample drops |
| email, webinar, paid_digital | Approved Email, event platform, DMP/NPI-matched impressions |
| congress | Event attendance |
| conversion | IQVIA/Symphony NBRx by NPI |
| decile_obs | Prior-period TRx / potential decile |

Scale-out: touch table → Delta; Markov counts and panel build in PySpark; hazard fit via Spark ML.

## Extensions
Real-data adapter (NPI join), HCP-segment heterogeneity, saturation curves, MMM at territory-week level, holdout calibration, Tableau dashboard on `results_*.csv`.
