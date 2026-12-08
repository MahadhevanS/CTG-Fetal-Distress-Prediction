"""
Multi-sensor fetal monitoring pipeline (initial version, branch
claude/multisensor-fhr-pipeline).

  sensors -> separation (maternal reference) -> quality-driven channel
          selection -> FIGO features + model -> uncertainty-gated alert

Separate from the locked Phase 12.1 pH-outcome pipeline: nothing here
modifies src/preprocessing, src/models or src/figo_state. The FIGO rule
engine is reused as-is.
"""
