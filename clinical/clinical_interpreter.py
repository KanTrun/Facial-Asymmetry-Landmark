"""
Clinical interpretation for resting + voluntary facial asymmetry assessment.

The live UI keeps resting metrics frozen from the neutral phase, then combines
them with validated voluntary movement asymmetry so the headline score reflects
true unilateral weakness instead of neutral-only symmetry.
"""

from __future__ import annotations


class ClinicalInterpreter:
    """Generate a composite screening assessment from resting and voluntary data."""

    SEVERITY_ORDER = ["normal", "mild", "moderate", "severe"]
    MOVEMENT_NAMES = ("smile", "eye_closure", "frown")
    MOVEMENT_LABELS = {
        "smile": "Smile",
        "eye_closure": "Eye Closure",
        "frown": "Frown",
    }
    MOVEMENT_SCORING_PROFILES = {
        "smile": {
            "left_key": "left_activation",
            "right_key": "right_activation",
            "strength_offset": 0.040,
            "strength_weight": 0.482,
            "bonus_cap": 0.08,
        },
        "eye_closure": {
            "left_key": "left_closure_amount",
            "right_key": "right_closure_amount",
            "strength_offset": 0.050,
            "strength_weight": 0.30,
            "bonus_cap": 0.10,
        },
        "frown": {
            "left_key": "left_depression",
            "right_key": "right_depression",
            "strength_offset": 0.025,
            "strength_weight": 0.65,
            "bonus_cap": 0.08,
        },
    }
    SEVERITY_PAYLOADS = {
        "normal": {
            "severity": "Normal",
            "severity_vi": "Binh thuong",
            "recommendation": "No meaningful asymmetry detected.",
            "recommendation_vi": "Doi xung tot",
            "color": "#4CAF50",
        },
        "mild": {
            "severity": "Mild",
            "severity_vi": "Nhe",
            "recommendation": "Subtle asymmetry. Retest if symptoms persist.",
            "recommendation_vi": "Bat doi xung nhe",
            "color": "#8BC34A",
        },
        "moderate": {
            "severity": "Moderate",
            "severity_vi": "Trung binh",
            "recommendation": "Clear asymmetry. Formal clinical review is advised.",
            "recommendation_vi": "Nen danh gia them",
            "color": "#FFC107",
        },
        "severe": {
            "severity": "Severe",
            "severity_vi": "Nghiem trong",
            "recommendation": "Marked asymmetry. Urgent clinical review is advised.",
            "recommendation_vi": "Can chu y khan cap",
            "color": "#F44336",
        },
    }

    def interpret_assessment(self, resting_metrics, voluntary_metrics):
        """
        Combine all metrics for a composite clinical decision.

        Args:
            resting_metrics: dict from the neutral resting tracker.
            voluntary_metrics: dict with keys smile/eye_closure/frown,
                containing accepted voluntary movement asymmetry snapshots.

        Returns:
            dict with composite score, severity, recommendations, and details.
        """
        resting_sunnybrook = float(resting_metrics.get("sunnybrook_resting", 20.0))
        resting_score_100 = float(resting_metrics.get("total_score", 0.0))
        resting_severity = self._sunnybrook_to_severity(resting_sunnybrook)

        movement_scores = {}
        scored_voluntary_metrics = {}
        movement_severities = []
        worst_movement = None
        worst_metrics = None

        for movement_name in self.MOVEMENT_NAMES:
            movement_metrics = voluntary_metrics.get(movement_name)
            if not movement_metrics:
                continue

            scored_metrics = self._score_movement(movement_name, movement_metrics)
            effective_ratio = float(scored_metrics.get("effective_asymmetry_ratio", scored_metrics.get("asymmetry_ratio", 0.0)))
            severity = str(scored_metrics.get("severity", self.classify_severity(effective_ratio))).lower()
            movement_score = float(scored_metrics.get("score_100", self._ratio_to_score_100(effective_ratio)))

            movement_scores[movement_name] = float(movement_score)
            scored_voluntary_metrics[movement_name] = scored_metrics
            movement_severities.append(severity)

            if worst_metrics is None or self._is_worse_movement(
                candidate_metrics=scored_metrics,
                candidate_severity=severity,
                current_metrics=worst_metrics,
                current_severity=worst_metrics.get("severity", "normal"),
            ):
                worst_movement = movement_name
                worst_metrics = dict(scored_metrics)

        voluntary_score_100 = min(movement_scores.values(), default=100.0)
        voluntary_severity = self._worst_severity(movement_severities or ["normal"])
        overall_severity = self._worst_severity([resting_severity, voluntary_severity])
        overall_score_100 = min(resting_score_100, voluntary_score_100)
        assessment_mode = "resting_plus_voluntary" if movement_scores else "resting_only"

        affected_branches = self.detect_affected_branches(scored_voluntary_metrics)
        confidence = self._calculate_confidence(resting_metrics, voluntary_metrics)
        payload = self._severity_payload(overall_severity)
        details = self._generate_details(
            overall_severity=overall_severity,
            overall_score_100=overall_score_100,
            resting_score=resting_sunnybrook,
            resting_score_100=resting_score_100,
            voluntary_metrics=scored_voluntary_metrics,
            movement_scores=movement_scores,
            affected_branches=affected_branches,
            worst_movement=worst_movement,
            assessment_mode=assessment_mode,
        )

        return {
            "overall_severity": overall_severity,
            "overall_score_100": float(max(0.0, min(100.0, overall_score_100))),
            "resting_score_100": float(max(0.0, min(100.0, resting_score_100))),
            "voluntary_score_100": float(max(0.0, min(100.0, voluntary_score_100))),
            "movement_scores": movement_scores,
            "scored_voluntary_metrics": scored_voluntary_metrics,
            "worst_movement": worst_movement,
            "assessment_mode": assessment_mode,
            "recommendation": payload["recommendation"],
            "recommendation_vi": payload["recommendation_vi"],
            "severity": payload["severity"],
            "severity_vi": payload["severity_vi"],
            "color": payload["color"],
            "affected_branches": affected_branches,
            "confidence": confidence,
            "details": details,
        }

    def detect_affected_branches(self, voluntary_metrics):
        """Identify which cranial nerve VII branches show asymmetry."""
        affected = []

        eye_severity = voluntary_metrics.get("eye_closure", {}).get("severity", "normal")
        frown_severity = voluntary_metrics.get("frown", {}).get("severity", "normal")
        if eye_severity != "normal" or frown_severity != "normal":
            affected.append("Temporal (upper face)")

        smile_severity = voluntary_metrics.get("smile", {}).get("severity", "normal")
        if smile_severity != "normal":
            affected.append("Zygomatic/Buccal (smile)")

        if not affected:
            affected.append("None (symmetric)")

        return affected

    def classify_severity(self, asymmetry_ratio):
        """Map pose-compensated voluntary asymmetry ratio to severity."""
        if asymmetry_ratio < 0.05:
            return "normal"
        if asymmetry_ratio < 0.10:
            return "mild"
        if asymmetry_ratio < 0.20:
            return "moderate"
        return "severe"

    def _sunnybrook_to_severity(self, sunnybrook_score):
        """Convert Sunnybrook resting score to severity level."""
        if sunnybrook_score >= 15:
            return "normal"
        if sunnybrook_score >= 10:
            return "mild"
        if sunnybrook_score >= 5:
            return "moderate"
        return "severe"

    def _worst_severity(self, severities):
        """Return the worst severity from a list."""
        severity_indices = [self.SEVERITY_ORDER.index(str(severity).lower()) for severity in severities]
        return self.SEVERITY_ORDER[max(severity_indices)]

    def _severity_payload(self, severity):
        return dict(self.SEVERITY_PAYLOADS.get(severity, self.SEVERITY_PAYLOADS["severe"]))

    def _ratio_to_score_100(self, asymmetry_ratio):
        """
        Convert voluntary asymmetry ratio into a 0-100 subscore.

        The ranges are intentionally stricter than the old resting-only headline
        so obvious unilateral actions do not remain near-perfect.
        """
        ratio = max(0.0, float(asymmetry_ratio))
        if ratio < 0.05:
            return 100.0 - ((ratio / 0.05) * 5.0)
        if ratio < 0.10:
            return 95.0 - (((ratio - 0.05) / 0.05) * 40.0)
        if ratio < 0.20:
            return 55.0 - (((ratio - 0.10) / 0.10) * 40.0)
        severe_penalty = min((ratio - 0.20) / 0.15, 1.0)
        return max(0.0, 15.0 - (15.0 * severe_penalty))

    def score_movement_metrics(self, movement_name, movement_metrics):
        """Expose calibrated movement scoring so runtime snapshot ranking stays consistent."""
        if not movement_metrics:
            return {}
        return self._score_movement(movement_name, movement_metrics)

    def _score_movement(self, movement_name, movement_metrics):
        """Apply a stronger penalty when one side moves much harder than the other."""
        effective_ratio, strength_bonus = self._effective_movement_ratio(movement_name, movement_metrics)
        scored_metrics = dict(movement_metrics)
        scored_metrics["effective_asymmetry_ratio"] = float(effective_ratio)
        scored_metrics["strength_bonus"] = float(strength_bonus)
        scored_metrics["score_100"] = float(self._ratio_to_score_100(effective_ratio))
        scored_metrics["severity"] = self.classify_severity(effective_ratio)
        return scored_metrics

    def _effective_movement_ratio(self, movement_name, movement_metrics):
        """
        Increase penalty only when asymmetry is backed by real unilateral effort.

        This keeps frontal pose immunity intact because symmetric or weak motion
        does not receive the extra penalty.
        """
        base_ratio = max(0.0, float(movement_metrics.get("asymmetry_ratio", 0.0)))
        profile = self.MOVEMENT_SCORING_PROFILES.get(movement_name)
        if not profile or base_ratio <= 1e-6:
            return base_ratio, 0.0

        left_strength = max(0.0, float(movement_metrics.get(profile["left_key"], 0.0)))
        right_strength = max(0.0, float(movement_metrics.get(profile["right_key"], 0.0)))
        dominant_strength = max(left_strength, right_strength)
        if dominant_strength <= 1e-6:
            return base_ratio, 0.0

        unilateral_fraction = min(1.0, base_ratio / dominant_strength)
        strength_bonus = max(0.0, dominant_strength - profile["strength_offset"])
        strength_bonus *= profile["strength_weight"] * unilateral_fraction
        strength_bonus = min(profile["bonus_cap"], strength_bonus)
        return base_ratio + strength_bonus, strength_bonus

    def _is_worse_movement(self, candidate_metrics, candidate_severity, current_metrics, current_severity):
        """Pick the movement snapshot that best represents peak asymmetry."""
        candidate_rank = self.SEVERITY_ORDER.index(str(candidate_severity).lower())
        current_rank = self.SEVERITY_ORDER.index(str(current_severity).lower())
        if candidate_rank != current_rank:
            return candidate_rank > current_rank

        candidate_ratio = float(
            candidate_metrics.get("effective_asymmetry_ratio", candidate_metrics.get("asymmetry_ratio", 0.0))
        )
        current_ratio = float(
            current_metrics.get("effective_asymmetry_ratio", current_metrics.get("asymmetry_ratio", 0.0))
        )
        if abs(candidate_ratio - current_ratio) > 1e-6:
            return candidate_ratio > current_ratio

        return float(candidate_metrics.get("pose_stability", 0.0)) >= float(
            current_metrics.get("pose_stability", 0.0)
        )

    def _calculate_confidence(self, resting_metrics, voluntary_metrics):
        """
        Calculate confidence in assessment (0-1).

        High confidence when:
        - All guided movements were captured
        - Findings are not near decision thresholds
        """
        confidence = 1.0
        movements_assessed = sum(movement in voluntary_metrics for movement in self.MOVEMENT_NAMES)
        if movements_assessed < len(self.MOVEMENT_NAMES):
            confidence -= 0.2 * (len(self.MOVEMENT_NAMES) - movements_assessed)

        for movement_name in self.MOVEMENT_NAMES:
            if movement_name not in voluntary_metrics:
                continue
            ratio = float(voluntary_metrics[movement_name].get("asymmetry_ratio", 0.0))
            if abs(ratio - 0.05) < 0.02 or abs(ratio - 0.10) < 0.02 or abs(ratio - 0.20) < 0.02:
                confidence -= 0.1

        resting_confidence = float(resting_metrics.get("confidence_critical", 1.0))
        confidence = min(confidence, max(0.5, resting_confidence))
        return max(0.5, min(1.0, confidence))

    def _generate_details(
        self,
        overall_severity,
        overall_score_100,
        resting_score,
        resting_score_100,
        voluntary_metrics,
        movement_scores,
        affected_branches,
        worst_movement,
        assessment_mode,
    ):
        """Generate a concise text explanation of the composite assessment."""
        details = [
            f"Overall Assessment: {overall_severity.upper()}",
            f"Composite Score: {overall_score_100:.1f}/100 ({assessment_mode})",
            f"Resting Symmetry: {resting_score:.1f}/20 | resting score {resting_score_100:.1f}/100",
        ]

        for movement_name in self.MOVEMENT_NAMES:
            if movement_name not in voluntary_metrics:
                continue
            movement = voluntary_metrics[movement_name]
            movement_label = self.MOVEMENT_LABELS[movement_name]
            movement_score = movement_scores.get(movement_name, 100.0)
            effective_ratio = float(movement.get("effective_asymmetry_ratio", movement.get("asymmetry_ratio", 0.0)))
            details.append(
                (
                    f"{movement_label}: {movement.get('severity', 'normal')} "
                    f"(asymmetry {movement.get('asymmetry_ratio', 0.0):.3f}, "
                    f"effective {effective_ratio:.3f}, "
                    f"score {movement_score:.1f}/100, affected side {movement.get('affected_side', 'symmetric')})"
                )
            )

        if worst_movement is not None:
            details.append(f"Worst movement: {self.MOVEMENT_LABELS.get(worst_movement, worst_movement)}")

        details.append(f"Affected Nerve Branches: {', '.join(affected_branches)}")
        return "\n".join(details)
