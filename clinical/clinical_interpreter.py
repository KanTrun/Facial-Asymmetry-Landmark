"""
Clinical interpretation for voluntary movement asymmetry assessment.

Combines resting symmetry and voluntary movement metrics to generate
clinical recommendations for stroke/CN VII palsy screening.
"""


class ClinicalInterpreter:
    """
    Generate clinical recommendations from asymmetry metrics.

    Combines resting symmetry scores with voluntary movement asymmetry
    to provide screening recommendations (normal/monitor/refer/urgent).
    """

    def interpret_assessment(self, resting_metrics, voluntary_metrics):
        """
        Combine all metrics for clinical decision.

        Args:
            resting_metrics: dict from AsymmetryAnalyzer.compute_all_metrics()
            voluntary_metrics: dict with keys smile/eye_closure/frown,
                              each containing voluntary movement analysis results

        Returns:
            dict:
                - overall_severity: normal/mild/moderate/severe
                - recommendation: str (clinical action)
                - affected_branches: list of CN VII branches
                - confidence: float 0-1
                - details: str (explanation)
        """
        # Extract severity levels
        resting_sunnybrook = resting_metrics.get('sunnybrook_resting', 20)

        smile_severity = voluntary_metrics.get('smile', {}).get('severity', 'normal')
        eye_severity = voluntary_metrics.get('eye_closure', {}).get('severity', 'normal')
        frown_severity = voluntary_metrics.get('frown', {}).get('severity', 'normal')

        # Determine overall severity (worst of all assessments)
        severities = [
            self._sunnybrook_to_severity(resting_sunnybrook),
            smile_severity,
            eye_severity,
            frown_severity
        ]

        overall_severity = self._worst_severity(severities)

        # Detect affected nerve branches
        affected_branches = self.detect_affected_branches(voluntary_metrics)

        # Generate recommendation
        recommendation = self._generate_recommendation(overall_severity)

        # Calculate confidence
        confidence = self._calculate_confidence(resting_metrics, voluntary_metrics)

        # Generate detailed explanation
        details = self._generate_details(overall_severity, resting_sunnybrook,
                                        voluntary_metrics, affected_branches)

        return {
            'overall_severity': overall_severity,
            'recommendation': recommendation,
            'affected_branches': affected_branches,
            'confidence': confidence,
            'details': details
        }

    def detect_affected_branches(self, voluntary_metrics):
        """
        Identify which cranial nerve VII branches show asymmetry.

        CN VII branches:
        - Temporal: Eye closure, frown (upper face)
        - Zygomatic: Smile (upper cheek)
        - Buccal: Smile (mouth)
        - Mandibular: Lower lip (not assessed)
        - Cervical: Platysma (not assessed)

        Args:
            voluntary_metrics: dict with smile/eye_closure/frown results

        Returns:
            list of str: affected branch names
        """
        affected = []

        # Temporal branch: eye closure and frown
        eye_severity = voluntary_metrics.get('eye_closure', {}).get('severity', 'normal')
        frown_severity = voluntary_metrics.get('frown', {}).get('severity', 'normal')

        if eye_severity != 'normal' or frown_severity != 'normal':
            affected.append('Temporal (upper face)')

        # Zygomatic/Buccal branches: smile
        smile_severity = voluntary_metrics.get('smile', {}).get('severity', 'normal')
        if smile_severity != 'normal':
            affected.append('Zygomatic/Buccal (smile)')

        if not affected:
            affected.append('None (symmetric)')

        return affected

    def _sunnybrook_to_severity(self, sunnybrook_score):
        """Convert Sunnybrook resting score to severity level."""
        if sunnybrook_score >= 15:
            return 'normal'
        elif sunnybrook_score >= 10:
            return 'mild'
        elif sunnybrook_score >= 5:
            return 'moderate'
        else:
            return 'severe'

    def _worst_severity(self, severities):
        """Return worst severity from list."""
        severity_order = ['normal', 'mild', 'moderate', 'severe']
        severity_indices = [severity_order.index(s) for s in severities]
        worst_index = max(severity_indices)
        return severity_order[worst_index]

    def _generate_recommendation(self, severity):
        """Generate clinical recommendation based on severity."""
        recommendations = {
            'normal': 'No action needed. Symmetry within normal limits.',
            'mild': 'Monitor for changes. Consider retest in 2 weeks if symptoms persist.',
            'moderate': 'Refer to neurologist within 1 week for comprehensive evaluation.',
            'severe': 'Urgent referral recommended within 24 hours. Consider emergency evaluation if acute onset.'
        }
        return recommendations.get(severity, 'Consult healthcare provider.')

    def _calculate_confidence(self, resting_metrics, voluntary_metrics):
        """
        Calculate confidence in assessment (0-1).

        High confidence when:
        - All movements detected
        - Consistent findings across resting and voluntary
        - Clear asymmetry pattern (not borderline)
        """
        confidence = 1.0

        # Check if voluntary metrics available
        movements_assessed = sum([
            'smile' in voluntary_metrics,
            'eye_closure' in voluntary_metrics,
            'frown' in voluntary_metrics
        ])

        if movements_assessed < 3:
            confidence -= 0.2 * (3 - movements_assessed)

        # Check for borderline findings (asymmetry near threshold)
        for movement in ['smile', 'eye_closure', 'frown']:
            if movement in voluntary_metrics:
                ratio = voluntary_metrics[movement].get('asymmetry_ratio', 0)
                # If within ±0.02 of threshold (0.05, 0.10, 0.20), reduce confidence
                if abs(ratio - 0.05) < 0.02 or abs(ratio - 0.10) < 0.02 or abs(ratio - 0.20) < 0.02:
                    confidence -= 0.1

        return max(0.5, min(1.0, confidence))  # Clamp to [0.5, 1.0]

    def _generate_details(self, overall_severity, resting_score, voluntary_metrics, affected_branches):
        """Generate detailed explanation of assessment."""
        details = f"Overall Assessment: {overall_severity.upper()}\n\n"

        details += f"Resting Symmetry: {resting_score:.1f}/20 ({self._sunnybrook_to_severity(resting_score)})\n"

        if 'smile' in voluntary_metrics:
            smile = voluntary_metrics['smile']
            details += f"Smile: {smile['severity']} (asymmetry {smile['asymmetry_ratio']:.3f})\n"
            details += f"  Affected side: {smile['affected_side']}\n"

        if 'eye_closure' in voluntary_metrics:
            eye = voluntary_metrics['eye_closure']
            details += f"Eye Closure: {eye['severity']} (asymmetry {eye['asymmetry_ratio']:.3f})\n"
            details += f"  Affected side: {eye['affected_side']}\n"

        if 'frown' in voluntary_metrics:
            frown = voluntary_metrics['frown']
            details += f"Frown: {frown['severity']} (asymmetry {frown['asymmetry_ratio']:.3f})\n"
            details += f"  Affected side: {frown['affected_side']}\n"

        details += f"\nAffected Nerve Branches: {', '.join(affected_branches)}"

        return details
