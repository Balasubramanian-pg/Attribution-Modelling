# Pharma Attribution Modeling

## Enterprise Omnichannel Attribution for HCP Promotion

An enterprise-grade, journey-based attribution framework for measuring the contribution of omnichannel pharmaceutical promotion to HCP prescribing outcomes.

The framework evaluates promotional channels such as rep visits, approved emails, webinars, samples, congress participation, organic engagement and paid digital against first prescription (NBRx), with revenue as the primary business outcome.

It combines traditional multi-touch attribution, journey-based channel influence, revenue allocation and model-based counterfactual analysis to provide a more business-oriented view of promotional effectiveness.

---

## 1. Business Objectives

The framework is designed to answer five key commercial questions:

1. Which promotional channels contribute most to HCP conversion and revenue?
2. Which channels create demand versus capture existing prescribing intent?
3. How do different promotional channels interact across an HCP journey?
4. What is the estimated revenue contribution of each channel?
5. Which channels demonstrate potential incremental value, beyond observed attribution?

### Primary business KPIs

| KPI | Business interpretation |
|---|---|
| Attributed NBRx | NBRx allocated to promotional channels |
| Attributed Revenue | Revenue distributed across channel touchpoints |
| Revenue Contribution % | Channel share of attributed revenue |
| Predicted Incremental Revenue | Model-estimated revenue difference under channel-removal scenarios |
| Attributed ROAS | Attributed revenue divided by channel spend |
| Channel Influence | Contribution to the observed conversion journey |
| Journey Conversion Rate | Converting journeys / total journeys |

Note: Attributed revenue, predicted incremental revenue and experimentally established incremental revenue are different measurements and must be reported separately.

---

## 2. Architecture

The framework consists of five analytical layers.

### Layer 1: HCP Journey Construction

- NPI-level HCP identification.
- Omnichannel touchpoint consolidation.
- Journey sequencing and timestamp normalization.
- Conversion and revenue mapping.
- HCP segmentation and journey-level feature preparation.

### Layer 2: Attribution Models

- First-touch attribution.
- Last-touch attribution.
- Linear attribution.
- Time-decay attribution.
- Position-based attribution.
- Channel-role attribution.
- Markov removal-effect attribution.
- Shapley value attribution.

### Layer 3: Incrementality Analysis

- Discrete-time hazard models.
- Channel-removal counterfactuals.
- Customer propensity adjustment.
- Predicted incremental conversion and revenue analysis.

Observational counterfactuals are not equivalent to causal lift. Holdout experiments and defensible causal identification are required for causal claims.

### Layer 4: Business Value Measurement

- Attributed revenue.
- Revenue contribution by channel.
- Attributed ROAS.
- Channel-level conversion contribution.
- Customer and HCP segment performance.

### Layer 5: Commercial Decision Support

Future extensions:

- Channel saturation and diminishing returns.
- Territory-level budget optimization.
- Marginal ROI analysis.
- HCP cohort-level investment prioritization.
- Commercial dashboarding.

---

## 3. Installation and Execution

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the existing simulation and comparison workflow:

```bash
python run.py
```

The original simulation workflow produces:

- `results_counts.csv`
- `results_share_pct.csv`
- `attribution_comparison.png`

The enterprise attribution engine is available separately:

```python
from enterprise_attribution import (
    AttributionConfig,
    JourneyAttributionEngine
)
```

Configure and execute:

```python
config = AttributionConfig(
    channels=CHANNELS,
    revenue_col="revenue",
    channel_roles={
        "rep_visit": "nurture",
        "email": "nurture",
        "webinar": "discovery",
        "sample": "conversion_support",
        "congress": "awareness",
        "paid_digital": "creation"
    }
)

engine = JourneyAttributionEngine(config)

results = engine.attribute(
    touches,
    models=[
        "first",
        "last",
        "linear",
        "time_decay",
        "position",
        "role_aware",
        "markov",
        "shapley"
    ]
)

channel_attribution = results["channel_attribution"]
business_summary = results["business_summary"]
reconciliation = results["reconciliation"]
```

The revenue-aware engine requires a journey-level revenue field. If revenue is unavailable, conversion-count analysis should remain separate rather than being presented as actual revenue attribution.

---

## 4. Project Structure

```text
pharma-attribution/
│
├── simulate.py
│   └── HCP-week simulator and known incremental ground truth
│
├── models.py
│   └── Original attribution models
│
├── enterprise_attribution.py
│   └── Enterprise journey-based attribution engine
│
├── run.py
│   └── Simulation, model comparison and reporting
│
├── requirements.txt
│
├── results_counts.csv
├── results_share_pct.csv
└── attribution_comparison.png
```

### Module responsibilities

**simulate.py**

- HCP-week simulation.
- Latent prescribing potential.
- Targeting bias.
- Channel adstock.
- Hazard-based NBRx generation.
- Counterfactual ground truth using common random draws.

**models.py**

- First-touch, last-touch, linear and time-decay models.
- Markov removal-effect attribution.
- Exact Shapley attribution.
- Discrete-time hazard logistic regression.

**enterprise_attribution.py**

- Journey validation and normalization.
- Revenue-aware attribution.
- Position-based and role-aware attribution.
- Markov and Shapley revenue allocation.
- Predictive counterfactual analysis.
- Channel-level business reporting.
- Revenue reconciliation.

**run.py**

- Executes the original simulation.
- Runs attribution models.
- Compares estimates against known simulation truth.
- Calculates model performance metrics.
- Generates comparison visualizations.

The enterprise engine and original simulator are separate execution paths until explicitly integrated into `run.py`.

---

## 5. Attribution Methodology

| Model | Business purpose | Important limitation |
|---|---|---|
| First Touch | Measures initial channel exposure | Overvalues acquisition touchpoints |
| Last Touch | Measures conversion capture | Overvalues closing channels |
| Linear | Distributes credit equally | Assumes identical channel contribution |
| Time Decay | Prioritizes recent engagement | May undervalue early influence |
| Position Based | Rewards initiation and conversion | Depends on configurable weights |
| Role Aware | Differentiates awareness, discovery, nurturing and capture | Depends on business-defined channel roles |
| Markov | Measures journey transition dependency | Removal effect is not causal lift |
| Shapley | Allocates contribution across channel combinations | Depends on the chosen coalition value function |
| Hazard Logit | Models conversion probability over time | Observational estimates remain vulnerable to confounding |

### Pharmaceutical-specific interpretation

**Demand creation**

Channels such as congresses, paid digital and educational webinars can introduce or reinforce product awareness.

**Demand development**

Rep visits, approved emails and webinars can support clinical understanding and continued engagement.

**Demand capture**

Promotional interactions closer to prescribing may be associated with conversion, but proximity does not establish causality.

**Conversion support**

Samples and other promotional interventions may facilitate prescribing decisions and should be evaluated in the context of HCP eligibility, targeting and appropriate compliance requirements.

Channel roles should be configurable rather than hardcoded into the attribution algorithms.

---

## 6. Revenue Attribution and Business Reconciliation

The enterprise engine treats revenue as the primary outcome.

For a converting HCP journey:

\[
Revenue_{HCP} =
\sum_{c=1}^{C} AttributedRevenue_{HCP,c}
\]

Each attribution model distributes the journey's revenue across its observed channels.

Channel revenue contribution:

\[
RevenueShare_c =
\frac{AttributedRevenue_c}
{\sum_j AttributedRevenue_j}
\]

Attributed ROAS:

\[
ROAS_c =
\frac{AttributedRevenue_c}{ChannelSpend_c}
\]

Important distinction:

- Attributed revenue represents allocated observed business value.
- Predicted incremental revenue represents a model-based counterfactual estimate.
- Causal incremental revenue requires appropriate experimental or causal identification.

The framework includes reconciliation outputs to verify that allocated revenue agrees with observed converting-journey revenue.

---

## 7. Data Requirements

### Journey-level data

| Field | Description |
|---|---|
| hcp | Unique HCP identifier / NPI |
| ch | Promotional channel |
| converted | NBRx conversion indicator |
| week | Touchpoint timestamp |
| end | Journey end / conversion observation date |
| revenue | Revenue associated with the converting journey |

Additional recommended fields:

- Journey ID.
- Conversion event ID.
- Brand and product.
- Territory.
- HCP specialty.
- HCP potential decile.
- Channel campaign ID.
- Promotional frequency.
- Sample quantity.
- Previous prescribing history.
- Customer or HCP segment.

The current enterprise implementation assumes one journey per HCP. For repeat NBRx events, introduce a journey or conversion-event identifier and use it as the attribution unit.

Timestamps should be normalized to valid dates before entering the engine.

---

## 8. Real-World Pharmaceutical Data Mapping

| Simulation / Model Field | Potential Real-World Source |
|---|---|
| HCP / NPI | CRM master data |
| Rep visits | Veeva CRM call records |
| Samples | Sample management system |
| Approved email | Approved Email engagement |
| Webinar | Event and webinar platform |
| Congress | Congress attendance records |
| Paid digital | DMP / NPI-matched impressions |
| NBRx | IQVIA / Symphony prescription data |
| Revenue | Brand sales / prescription-linked revenue data |
| HCP potential | Prior-period TRx / prescribing decile |
| Territory | Commercial alignment master |

Data integration should account for identity resolution, timestamp alignment, duplicate touchpoints, consent and applicable pharmaceutical promotional compliance requirements.

---

## 9. Validation and Model Evaluation

The simulator provides a useful benchmark because the underlying incremental contribution is known.

Recommended validation dimensions:

| Metric | Purpose |
|---|---|
| MAE | Measures attribution error |
| Revenue reconciliation | Validates allocation completeness |
| Share deviation | Measures difference from benchmark channel shares |
| Conversion lift error | Compares predicted versus known incremental conversions |
| Revenue lift error | Compares predicted versus known incremental revenue |
| Segment stability | Evaluates consistency across HCP segments |
| Sensitivity analysis | Measures robustness to attribution assumptions |

For real-world implementation, recommended validation methods include:

- Randomized HCP holdout tests.
- Territory-level geo experiments.
- Matched-HCP control groups.
- Historical backtesting.
- Independent model calibration.

The simulator's known ground truth should be used to test whether attribution models recover the simulated contribution, not as evidence that the same models establish causality in production data.

---

## 10. Pharma-Specific Considerations

1. The attribution unit is the HCP/NPI rather than a browser cookie.
2. Journeys should use a defined lookback window, initially 12 weeks.
3. Rep visits and sample distribution are subject to targeting bias.
4. HCP prescribing potential must be accounted for when estimating promotional effectiveness.
5. Channel frequency and diminishing returns should be considered.
6. Multiple promotional channels can influence the same prescribing decision.
7. NBRx and revenue should be analyzed separately when prescription value varies.
8. Promotional data must be handled in accordance with applicable privacy, consent and compliance requirements.

A major analytical risk is confusing high promotional exposure with high promotional effectiveness. High-potential HCPs may receive more promotional activity and independently have a higher likelihood of prescribing.

---

## 11. Enterprise Extensions and Roadmap

| Phase | Enhancement | Expected business value |
|---|---|---|
| 1 | Journey ID and repeat-conversion support | Accurate multi-event attribution |
| 2 | HCP segmentation and heterogeneity | Segment-specific channel effectiveness |
| 3 | Channel frequency and saturation | Understand diminishing returns |
| 4 | Experiment-based calibration | Establish causal incremental impact |
| 5 | Revenue and margin integration | Measure commercial contribution |
| 6 | Territory-level MMM | Understand broader promotional effects |
| 7 | Budget optimization | Improve promotional investment allocation |
| 8 | Tableau / Power BI dashboard | Commercial performance monitoring |

### Scale-out architecture

For larger deployments:

- Store touchpoint data in Delta Lake.
- Perform NPI identity resolution and journey construction using PySpark.
- Aggregate Markov transition counts using distributed processing.
- Build HCP-level analytical panels.
- Fit predictive and causal models using appropriate distributed or scalable ML frameworks.
- Publish channel and territory summaries to Tableau or Power BI.

---

## 12. Strategic Direction

The long-term objective is to evolve from a traditional multi-touch attribution model into an enterprise commercial effectiveness platform.

The platform should bring together:

- HCP journey intelligence.
- Omnichannel attribution.
- Revenue contribution measurement.
- Incrementality and causal validation.
- Channel interaction analysis.
- Promotional saturation.
- Territory-level investment optimization.

**The ultimate business question is not simply which channel receives credit for an NBRx, but which promotional investments genuinely contribute to sustainable, incremental brand revenue.**
