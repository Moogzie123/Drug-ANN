# Blocking Unknowns

Status labels: verified, probable, conflicting, stale, missing, unknown.

| Unknown | Status | Classification | Current evidence | Next handling |
|---|---|---|---|---|
| Missing matched no-bridge checkpoint | missing | blocks historical artifact verification | Cell `4f587563` expects `checkpoints/hgt_sde_no_prior_matched_fullconfig_best.pt`; backup export cell `4f70f013` does not include it. | Search external Colab/Drive/runtime artifacts if available; otherwise mark unrecovered. |
| Missing matched no-bridge raw JSON | missing | blocks historical artifact verification | Cell `4f587563` writes `results/hgt_sde_no_prior_matched_fullconfig_cold_start.json`; backup archive does not contain it. | Search external artifacts; do not substitute original unmatched no-prior JSON. |
| Missing full-result JSON writer | unknown | blocks historical artifact verification | `results/hgt_sde_full_cold_start.json` exists in backup, but cell `e11aa190` has no final test block or JSON writer and ends interrupted. | Locate omitted cell/history or document as unresolved. |
| Unknown model seeds | unknown | blocks exact metric regeneration | Split cell uses seed `42`; exact model initialization/training seeds for full, matched no-bridge, and HGT-only are not verified. | Use null in manifests; require deterministic seeds for rerun. |
| Unknown original RNG states | unknown | blocks exact metric regeneration | Candidate sampling and stochastic evaluation use RNG without saved states. | Use repeated evaluation seeds for historical distribution audit. |
| Unknown evaluation candidate sets | unknown | blocks exact metric regeneration | Candidate negatives are sampled independently in each evaluation and not saved. | Create fixed shared candidate set in corrected benchmark. |
| Unknown Brownian paths | unknown | blocks exact metric regeneration | SDE trajectories are stochastic and Brownian paths are not persisted. | Add deterministic Brownian seeds/paths in corrected rerun. |
| Unknown internal solver step count | unknown | does not block next step | Notebook calls `torchsde.sdeint(..., method='euler')` without `dt`; package version is not pinned and local `torchsde` is unavailable. | Document requested states separately from internal solver steps. |
| Possible ECE discrepancy between 0.0196 and 0.0198 | unknown | blocks exact metric regeneration | Original unmatched no-prior archived JSON reports ECE `0.0198`; submitted matched no-bridge notebook output in cell `4f587563` reports ECE `0.0196`; paper/supplement may report no-bridge ECE `0.0198`. | Preserve exact artifact values; do not collapse the original unmatched and submitted matched no-bridge runs. The paper value may derive from the older run, but that is unresolved inference. |

## Does not block documentation

These unknowns do not block the documentation-only recovery commit. They block stronger claims such as "independently reproduced," "exact historical rerun," or "fully verified submitted matched no-bridge artifact."
