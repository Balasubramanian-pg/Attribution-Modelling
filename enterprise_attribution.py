"""
Enterprise, journey-based marketing attribution.

Dependencies:
    numpy
    pandas
    scikit-learn (only required for predictive_incrementality)

Expected input:
    One row per customer touchpoint, with at least:
        hcp, ch, converted, week, end

For revenue attribution, also provide a customer/journey revenue column
(e.g. revenue). Revenue is allocated only across converted journeys.

Important:
    Markov removal effects, Shapley allocations, and model-based
    counterfactuals are attribution/diagnostic methods. They do not, by
    themselves, establish causal incrementality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import factorial
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd


@dataclass
class AttributionConfig:
    channels: Sequence[str]
    customer_col: str = "hcp"
    channel_col: str = "ch"
    converted_col: str = "converted"
    time_col: str = "week"
    journey_end_col: str = "end"
    revenue_col: Optional[str] = "revenue"

    # Revenue is deliberately not inferred from conversion counts.
    # Set this only when a documented business proxy is acceptable.
    fallback_conversion_value: Optional[float] = None

    half_life: float = 4.0
    first_touch_share: float = 0.40
    last_touch_share: float = 0.40

    # Example:
    # {"paid_search": "capture", "paid_social": "creation",
    #  "email": "nurture"}
    channel_roles: Mapping[str, str] = field(default_factory=dict)

    # Relative role importance by journey position.
    role_position_weights: Mapping[str, Mapping[str, float]] = field(
        default_factory=lambda: {
            "creation": {"early": 1.5, "middle": 1.0, "late": 0.7},
            "discovery": {"early": 1.4, "middle": 1.0, "late": 0.8},
            "awareness": {"early": 1.5, "middle": 1.0, "late": 0.7},
            "nurture": {"early": 0.9, "middle": 1.3, "late": 1.1},
            "trust": {"early": 1.0, "middle": 1.2, "late": 1.2},
            "capture": {"early": 0.7, "middle": 1.0, "late": 1.5},
        }
    )

    exact_shapley_max_channels: int = 16
    shapley_permutations: int = 5000
    random_state: int = 42


class AttributionError(ValueError):
    """Raised when journey data cannot support the requested analysis."""


class JourneyAttributionEngine:
    def __init__(self, config: AttributionConfig):
        self.config = config
        self.channels = list(config.channels)
        if not self.channels:
            raise AttributionError("At least one channel must be configured.")
        if len(set(self.channels)) != len(self.channels):
            raise AttributionError("Configured channels must be unique.")
        if config.half_life <= 0:
            raise AttributionError("half_life must be greater than zero.")
        if not 0 <= config.first_touch_share <= 1:
            raise AttributionError("first_touch_share must be between 0 and 1.")
        if not 0 <= config.last_touch_share <= 1:
            raise AttributionError("last_touch_share must be between 0 and 1.")
        if config.first_touch_share + config.last_touch_share > 1:
            raise AttributionError("First-touch plus last-touch share cannot exceed 1.")

        self._channel_to_id = {ch: i for i, ch in enumerate(self.channels)}

    # ------------------------------------------------------------------
    # 1. Data preparation and business outcome handling
    # ------------------------------------------------------------------

    def prepare(self, touches: pd.DataFrame) -> pd.DataFrame:
        c = self.config
        required = [
            c.customer_col, c.channel_col, c.converted_col,
            c.time_col, c.journey_end_col,
        ]
        missing = [col for col in required if col not in touches.columns]
        if missing:
            raise AttributionError(f"Missing required columns: {missing}")

        t = touches.copy()
        if t.empty:
            raise AttributionError("The touchpoint dataset is empty.")

        if t[required].isnull().any().any():
            bad = t[required].columns[t[required].isnull().any()].tolist()
            raise AttributionError(f"Null values in required columns: {bad}")

        unknown = sorted(set(t[c.channel_col].unique()) - set(self.channels))
        if unknown:
            raise AttributionError(
                f"Unconfigured channels found: {unknown}. "
                "Add them to AttributionConfig.channels or filter them explicitly."
            )

        # Normalize conversion flags without silently accepting arbitrary strings.
        if not pd.api.types.is_bool_dtype(t[c.converted_col]):
            mapping = {1: True, 0: False, "1": True, "0": False,
                       "true": True, "false": False,
                       "True": True, "False": False}
            converted = t[c.converted_col].map(mapping)
            if converted.isna().any():
                raise AttributionError(
                    f"{c.converted_col} must contain boolean or 0/1 values."
                )
            t[c.converted_col] = converted.astype(bool)

        t[c.time_col] = pd.to_datetime(t[c.time_col], errors="coerce")
        t[c.journey_end_col] = pd.to_datetime(t[c.journey_end_col], errors="coerce")
        if t[[c.time_col, c.journey_end_col]].isna().any().any():
            raise AttributionError("Journey timestamps must be parseable dates.")
        if (t[c.time_col] > t[c.journey_end_col]).any():
            raise AttributionError("A touchpoint occurs after its journey end.")

        t = t.sort_values(
            [c.customer_col, c.time_col, c.journey_end_col],
            kind="stable"
        ).reset_index(drop=True)

        # The supplied schema implies one journey per customer. Enforce a
        # consistent outcome and end date within each customer journey.
        grouped = t.groupby(c.customer_col, sort=False)
        conversion_counts = grouped[c.converted_col].nunique()
        if (conversion_counts > 1).any():
            ids = conversion_counts[conversion_counts > 1].index.tolist()[:5]
            raise AttributionError(
                "Conversion status varies within a customer journey. "
                f"Example customer IDs: {ids}"
            )

        end_counts = grouped[c.journey_end_col].nunique()
        if (end_counts > 1).any():
            ids = end_counts[end_counts > 1].index.tolist()[:5]
            raise AttributionError(
                "Journey end varies within a customer journey. "
                f"Example customer IDs: {ids}"
            )

        # Stable integer channel IDs make Markov and coalition calculations safe.
        t["_channel_id"] = t[c.channel_col].map(self._channel_to_id).astype(int)
        t["_touch_order"] = t.groupby(c.customer_col, sort=False).cumcount()
        t["_journey_size"] = t.groupby(c.customer_col)[c.channel_col].transform("size")

        # Revenue is a journey-level outcome. Repeated row-level values are
        # accepted only if they agree within the customer journey.
        if c.revenue_col and c.revenue_col in t.columns:
            t[c.revenue_col] = pd.to_numeric(t[c.revenue_col], errors="coerce")
            if t.loc[t[c.converted_col], c.revenue_col].isna().all():
                raise AttributionError(
                    "Revenue column exists but has no revenue values for converters."
                )
            rev_nunique = grouped[c.revenue_col].nunique(dropna=True)
            if (rev_nunique > 1).any():
                ids = rev_nunique[rev_nunique > 1].index.tolist()[:5]
                raise AttributionError(
                    "Revenue must be consistent within a journey. "
                    f"Conflicting customer IDs: {ids}"
                )
            journey_revenue = grouped[c.revenue_col].first()
            t["_journey_revenue"] = t[c.customer_col].map(journey_revenue).fillna(0.0)
        elif c.fallback_conversion_value is not None:
            if c.fallback_conversion_value < 0:
                raise AttributionError("fallback_conversion_value cannot be negative.")
            t["_journey_revenue"] = (
                t[c.converted_col].astype(float) * float(c.fallback_conversion_value)
            )
        else:
            # Retain conversion-count analysis, but mark revenue as unavailable.
            t["_journey_revenue"] = np.nan

        if t.loc[t[c.converted_col], "_journey_revenue"].notna().any():
            if (t.loc[t[c.converted_col], "_journey_revenue"] < 0).any():
                raise AttributionError("Converted journey revenue cannot be negative.")

        return t

    def _require_revenue(self, t: pd.DataFrame) -> None:
        if t.loc[t[self.config.converted_col], "_journey_revenue"].isna().any():
            raise AttributionError(
                "Revenue attribution requested, but journey revenue is unavailable. "
                "Supply the configured revenue column or explicitly configure "
                "fallback_conversion_value. Conversion counts are not revenue."
            )

    def _journeys(self, t: pd.DataFrame) -> pd.DataFrame:
        c = self.config
        rows = []
        for customer, g in t.groupby(c.customer_col, sort=False):
            g = g.sort_values(c.time_col, kind="stable")
            rows.append({
                c.customer_col: customer,
                "path": g["_channel_id"].tolist(),
                "path_channels": g[c.channel_col].tolist(),
                "converted": bool(g[c.converted_col].iat[0]),
                "revenue": float(g["_journey_revenue"].iat[0])
                    if pd.notna(g["_journey_revenue"].iat[0]) else np.nan,
                "journey_end": g[c.journey_end_col].iat[0],
                "touches": len(g),
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # 2. Shared allocation utilities
    # ------------------------------------------------------------------

    def _allocate(self, t: pd.DataFrame, row_weights: pd.Series) -> pd.Series:
        c = self.config
        work = t[[c.channel_col, c.customer_col, c.converted_col,
                  "_journey_revenue"]].copy()
        work["_weight"] = np.asarray(row_weights, dtype=float)
        work = work[work[c.converted_col]].copy()

        # Normalize within each converting customer journey. This guarantees
        # full allocation of each journey's outcome.
        totals = work.groupby(c.customer_col)["_weight"].transform("sum")
        work["_weight"] = np.divide(
            work["_weight"], totals,
            out=np.zeros(len(work), dtype=float),
            where=totals.to_numpy() > 0
        )
        work["_allocated"] = work["_weight"] * work["_journey_revenue"]
        return (
            work.groupby(c.channel_col)["_allocated"]
            .sum()
            .reindex(self.channels, fill_value=0.0)
            .astype(float)
        )

    def _touch_count_allocation(self, t: pd.DataFrame, row_weights: pd.Series) -> pd.Series:
        c = self.config
        work = t[[c.channel_col, c.customer_col, c.converted_col]].copy()
        work["_weight"] = np.asarray(row_weights, dtype=float)
        work = work[work[c.converted_col]].copy()
        totals = work.groupby(c.customer_col)["_weight"].transform("sum")
        work["_weight"] = np.divide(
            work["_weight"], totals,
            out=np.zeros(len(work), dtype=float),
            where=totals.to_numpy() > 0
        )
        return (
            work.groupby(c.channel_col)["_weight"]
            .sum().reindex(self.channels, fill_value=0.0).astype(float)
        )

    # ------------------------------------------------------------------
    # 3. Rule-based models
    # ------------------------------------------------------------------

    def rule_based(self, t: pd.DataFrame, kind: str) -> pd.Series:
        c = self.config
        converted = t[t[c.converted_col]].copy()
        if converted.empty:
            return pd.Series(0.0, index=self.channels, name=kind)

        g = converted.groupby(c.customer_col, sort=False)
        n = g[c.channel_col].transform("size")
        pos = g.cumcount()

        if kind == "first":
            w = (pos == 0).astype(float)
        elif kind == "last":
            w = (pos == n - 1).astype(float)
        elif kind == "linear":
            w = 1.0 / n
        elif kind == "time_decay":
            age = (
                converted[c.journey_end_col] - converted[c.time_col]
            ).dt.total_seconds() / 604800.0
            raw = np.power(0.5, age.clip(lower=0) / c.half_life)
            w = raw / raw.groupby(converted[c.customer_col]).transform("sum")
        elif kind == "position":
            first = c.first_touch_share
            last = c.last_touch_share
            middle = 1.0 - first - last
            w = np.where(
                n == 1, 1.0,
                np.where(
                    pos == 0, first,
                    np.where(pos == n - 1, last, middle / (n - 2).clip(lower=1))
                )
            )
        elif kind == "role_aware":
            role_weight = []
            for _, row in converted.iterrows():
                count = int(row["_journey_size"])
                p = int(row["_touch_order"])
                position = "early" if p == 0 else (
                    "late" if p == count - 1 else "middle"
                )
                role = c.channel_roles.get(row[c.channel_col], "unclassified")
                factor = c.role_position_weights.get(role, {}).get(position, 1.0)
                role_weight.append(float(factor))
            raw = pd.Series(role_weight, index=converted.index)
            w = raw / raw.groupby(converted[c.customer_col]).transform("sum")
        else:
            raise AttributionError(f"Unknown rule-based model: {kind}")

        return self._allocate(converted, pd.Series(w, index=converted.index)).rename(kind)

    # ------------------------------------------------------------------
    # 4. Markov removal-effect attribution
    # ------------------------------------------------------------------

    def markov(self, t: pd.DataFrame) -> pd.Series:
        """
        First-order Markov removal-effect allocation.

        Non-converters are included in transition estimation. Removing a
        channel redirects its outgoing probability mass to NULL. Effects are
        normalized to observed converted revenue for reporting. This is a
        journey-structure attribution model, not a causal experiment.
        """
        self._require_revenue(t)
        journeys = self._journeys(t)
        C = len(self.channels)
        START, CONV, NULL = C, C + 1, C + 2
        counts = np.zeros((C + 1, C + 3), dtype=float)

        for row in journeys.itertuples(index=False):
            path = row.path
            if not path:
                continue
            counts[START, path[0]] += 1
            for a, b in zip(path[:-1], path[1:]):
                if a != b:
                    counts[a, b] += 1
            counts[path[-1], CONV if row.converted else NULL] += 1

        row_totals = counts.sum(axis=1, keepdims=True)
        P = np.divide(counts, row_totals, out=np.zeros_like(counts),
                      where=row_totals > 0)

        def conversion_probability(matrix: np.ndarray) -> float:
            Q = matrix[:, :C + 1]
            R = matrix[:, CONV]
            try:
                values = np.linalg.solve(np.eye(C + 1) - Q, R)
                return float(values[START])
            except np.linalg.LinAlgError:
                return 0.0

        baseline = conversion_probability(P)
        if baseline <= 0:
            return pd.Series(0.0, index=self.channels, name="markov")

        effects = np.zeros(C, dtype=float)
        for channel_id in range(C):
            removed = P.copy()
            removed[:, NULL] += removed[:, channel_id]
            removed[:, channel_id] = 0.0
            effects[channel_id] = max(
                0.0, 1.0 - conversion_probability(removed) / baseline
            )

        total_effect = effects.sum()
        observed_revenue = float(
            journeys.loc[journeys.converted, "revenue"].sum()
        )
        if total_effect <= 0:
            allocation = np.zeros(C)
        else:
            allocation = effects / total_effect * observed_revenue

        return pd.Series(allocation, index=self.channels, name="markov")

    # ------------------------------------------------------------------
    # 5. Revenue-based Shapley attribution
    # ------------------------------------------------------------------

    def shapley(self, t: pd.DataFrame) -> pd.Series:
        """
        Shapley value for the coalition game:
            v(S) = revenue from converted journeys whose observed channel
                   set is entirely contained in S.

        This is a transparent journey-presence game. It does not claim that
        channel presence alone is a causal treatment.
        """
        self._require_revenue(t)
        journeys = self._journeys(t)
        C = len(self.channels)
        if C > self.config.exact_shapley_max_channels:
            return self._sampled_shapley(journeys)

        masks = []
        values = []
        for row in journeys.itertuples(index=False):
            if row.converted:
                mask = 0
                for channel_id in set(row.path):
                    mask |= 1 << channel_id
                masks.append(mask)
                values.append(float(row.revenue))

        masks = np.asarray(masks, dtype=np.int64)
        values = np.asarray(values, dtype=float)

        def value(coalition: int) -> float:
            if len(masks) == 0:
                return 0.0
            included = (masks & ~coalition) == 0
            return float(values[included].sum())

        phi = np.zeros(C, dtype=float)
        denominator = factorial(C)
        for channel_id in range(C):
            others = [j for j in range(C) if j != channel_id]
            for size in range(C):
                weight = (
                    factorial(size) * factorial(C - size - 1) / denominator
                )
                for subset in combinations(others, size):
                    coalition = sum(1 << j for j in subset)
                    phi[channel_id] += weight * (
                        value(coalition | (1 << channel_id)) - value(coalition)
                    )

        return pd.Series(phi, index=self.channels, name="shapley")

    def _sampled_shapley(self, journeys: pd.DataFrame) -> pd.Series:
        C = len(self.channels)
        rng = np.random.default_rng(self.config.random_state)
        n_perm = self.config.shapley_permutations
        masks, values = [], []
        for row in journeys.itertuples(index=False):
            if row.converted:
                mask = 0
                for channel_id in set(row.path):
                    mask |= 1 << channel_id
                masks.append(mask)
                values.append(float(row.revenue))
        masks = np.asarray(masks, dtype=np.int64)
        values = np.asarray(values, dtype=float)

        def value(coalition: int) -> float:
            if len(masks) == 0:
                return 0.0
            return float(values[(masks & ~coalition) == 0].sum())

        phi = np.zeros(C, dtype=float)
        for _ in range(n_perm):
            permutation = rng.permutation(C)
            coalition = 0
            previous = value(coalition)
            for channel_id in permutation:
                coalition |= 1 << int(channel_id)
                current = value(coalition)
                phi[channel_id] += current - previous
                previous = current
        phi /= max(n_perm, 1)
        return pd.Series(phi, index=self.channels, name="shapley_sampled")

    # ------------------------------------------------------------------
    # 6. Model-based counterfactual diagnostic
    # ------------------------------------------------------------------

    def predictive_incrementality(
        self,
        t: pd.DataFrame,
        customer_features: Optional[pd.DataFrame] = None,
    ) -> tuple[pd.Series, dict[str, Any]]:
        """
        Customer-level logistic model using journey channel-presence features.

        Returns predicted revenue difference when each channel's presence
        feature is zeroed. This is an observational model diagnostic, NOT a
        causal lift estimate. With journey-only data, confounding and
        selection bias cannot be ruled out.
        """
        self._require_revenue(t)
        try:
            from sklearn.linear_model import LogisticRegression
        except ImportError as exc:
            raise ImportError(
                "Install scikit-learn to use predictive_incrementality."
            ) from exc

        journeys = self._journeys(t)
        if journeys["converted"].nunique() < 2:
            raise AttributionError(
                "Predictive model requires both converting and non-converting journeys."
            )

        c = self.config
        X = np.zeros((len(journeys), len(self.channels)), dtype=float)
        for row_idx, path in enumerate(journeys["path"]):
            for channel_id in set(path):
                X[row_idx, channel_id] = 1.0

        feature_names = list(self.channels)
        if customer_features is not None:
            if c.customer_col not in customer_features.columns:
                raise AttributionError(
                    f"customer_features must contain {c.customer_col}."
                )
            extra = customer_features.set_index(c.customer_col)
            extra = extra.reindex(journeys[c.customer_col])
            extra = pd.get_dummies(extra, dummy_na=True, dtype=float)
            if extra.isna().any().any():
                raise AttributionError("Customer features contain unsupported missing values.")
            X = np.column_stack([X, extra.to_numpy(dtype=float)])
            feature_names.extend(extra.columns.astype(str).tolist())

        y = journeys["converted"].astype(int).to_numpy()
        model = LogisticRegression(
            C=1e3, solver="lbfgs", max_iter=1000,
            random_state=c.random_state
        )
        model.fit(X, y)

        baseline_probability = model.predict_proba(X)[:, 1]
        # Estimate expected revenue conditional on observed conversion.
        converters = journeys[journeys["converted"]]
        mean_revenue = float(converters["revenue"].mean()) if len(converters) else 0.0
        baseline_revenue = float((baseline_probability * mean_revenue).sum())

        incremental = {}
        for channel_id, channel in enumerate(self.channels):
            counterfactual = X.copy()
            counterfactual[:, channel_id] = 0.0
            probability_without = model.predict_proba(counterfactual)[:, 1]
            revenue_without = float((probability_without * mean_revenue).sum())
            incremental[channel] = baseline_revenue - revenue_without

        diagnostics = {
            "model": model,
            "feature_names": feature_names,
            "baseline_predicted_revenue": baseline_revenue,
            "mean_revenue_per_conversion": mean_revenue,
            "warning": (
                "Observational channel-removal estimates; not causal lift. "
                "Requires experimental or defensible causal design for causal claims."
            ),
        }
        return pd.Series(incremental, name="predicted_incremental_revenue"), diagnostics

    # ------------------------------------------------------------------
    # 7. Business reporting and reconciliation
    # ------------------------------------------------------------------

    def attribute(
        self,
        touches: pd.DataFrame,
        models: Sequence[str] = (
            "first", "last", "linear", "time_decay",
            "position", "role_aware", "markov", "shapley"
        ),
        spend: Optional[pd.Series | Mapping[str, float]] = None,
    ) -> dict[str, Any]:
        t = self.prepare(touches)
        self._require_revenue(t)

        outputs: dict[str, pd.Series] = {}
        for model_name in models:
            if model_name in {
                "first", "last", "linear", "time_decay", "position", "role_aware"
            }:
                outputs[model_name] = self.rule_based(t, model_name)
            elif model_name == "markov":
                outputs[model_name] = self.markov(t)
            elif model_name == "shapley":
                outputs[model_name] = self.shapley(t)
            else:
                raise AttributionError(f"Unsupported attribution model: {model_name}")

        attribution = pd.DataFrame(outputs).fillna(0.0)
        journey_table = self._journeys(t)
        total_revenue = float(
            journey_table.loc[journey_table["converted"], "revenue"].sum()
        )

        # Each model should reconcile to total converted revenue. Report the
        # difference rather than silently forcing model outputs to reconcile.
        reconciliation = pd.DataFrame({
            "attributed_revenue": attribution.sum(axis=0),
            "observed_converted_revenue": total_revenue,
        })
        reconciliation["difference"] = (
            reconciliation["attributed_revenue"]
            - reconciliation["observed_converted_revenue"]
        )

        business = pd.DataFrame(index=self.channels)
        business.index.name = "channel"
        business["role"] = [
            self.config.channel_roles.get(ch, "unclassified")
            for ch in self.channels
        ]
        business["touchpoints"] = (
            t.groupby(self.config.channel_col).size()
            .reindex(self.channels, fill_value=0)
        )
        business["unique_journeys"] = (
            t.groupby(self.config.channel_col)[self.config.customer_col]
            .nunique().reindex(self.channels, fill_value=0)
        )
        business["converting_journeys_touched"] = (
            t[t[self.config.converted_col]]
            .groupby(self.config.channel_col)[self.config.customer_col]
            .nunique().reindex(self.channels, fill_value=0)
        )

        # Choose a default headline allocation for the business table.
        headline = "shapley" if "shapley" in attribution else attribution.columns[0]
        business["attributed_revenue"] = attribution[headline]
        business["attribution_model"] = headline
        business["revenue_share"] = (
            business["attributed_revenue"] / total_revenue
            if total_revenue else 0.0
        )

        if spend is not None:
            spend_series = pd.Series(spend, dtype=float).reindex(self.channels)
            if spend_series.isna().any():
                missing = spend_series[spend_series.isna()].index.tolist()
                raise AttributionError(f"Spend missing for channels: {missing}")
            if (spend_series < 0).any():
                raise AttributionError("Spend cannot be negative.")
            business["spend"] = spend_series
            business["attributed_roas"] = np.divide(
                business["attributed_revenue"],
                business["spend"],
                out=np.full(len(business), np.nan),
                where=business["spend"].to_numpy() > 0
            )

        return {
            "channel_attribution": attribution,
            "business_summary": business.reset_index(),
            "reconciliation": reconciliation,
            "total_converted_revenue": total_revenue,
            "total_converting_journeys": int(
                t[self.config.converted_col].groupby(t[self.config.customer_col]).first().sum()
            ),
            "total_journeys": int(t[self.config.customer_col].nunique()),
            "prepared_touches": t,
            "model_notes": {
                "markov": "Removal-effect journey attribution; not causal lift.",
                "shapley": "Exact or sampled allocation under the configured coalition game.",
                "predictive_incrementality": (
                    "Observational counterfactual; not causal without identification assumptions."
                ),
                "revenue": "Uses journey-level revenue. No implicit conversion-count-to-revenue substitution.",
            },
        }


def example():
    """Small executable example; replace with actual journey data."""
    touches = pd.DataFrame([
        {"hcp": "A", "ch": "paid_social", "converted": True,
         "week": "2025-01-01", "end": "2025-01-10", "revenue": 1200},
        {"hcp": "A", "ch": "paid_search", "converted": True,
         "week": "2025-01-08", "end": "2025-01-10", "revenue": 1200},
        {"hcp": "B", "ch": "organic_search", "converted": True,
         "week": "2025-01-02", "end": "2025-01-12", "revenue": 800},
        {"hcp": "B", "ch": "email", "converted": True,
         "week": "2025-01-09", "end": "2025-01-12", "revenue": 800},
        {"hcp": "C", "ch": "paid_social", "converted": False,
         "week": "2025-01-03", "end": "2025-01-15", "revenue": 0},
        {"hcp": "C", "ch": "organic_search", "converted": False,
         "week": "2025-01-11", "end": "2025-01-15", "revenue": 0},
    ])

    config = AttributionConfig(
        channels=["paid_social", "paid_search", "organic_search", "email"],
        channel_roles={
            "paid_social": "creation",
            "paid_search": "capture",
            "organic_search": "discovery",
            "email": "nurture",
        },
        revenue_col="revenue",
    )
    engine = JourneyAttributionEngine(config)
    result = engine.attribute(touches)
    print(result["business_summary"].to_string(index=False))
    print("\nReconciliation:")
    print(result["reconciliation"])


if __name__ == "__main__":
    example()
