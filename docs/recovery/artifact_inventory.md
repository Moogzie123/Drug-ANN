# Artifact Inventory

Status labels: verified, probable, conflicting, stale, missing, unknown.

## Recovery branch artifacts

| Artifact | Path | SHA-256 | Size bytes | Associated experiment | Status | Public repo? |
|---|---:|---:|---:|---|---|---|
| Submitted paper | `research_archive/neurips_submission_2026.pdf` | `b559025c823274f2a029872b0227a29658c58010b5fadbbdbf37ab40f0a35c73` | 1200363 | Submitted manuscript | verified | no |
| Clean supplement | `research_archive/supplementary_material_clean.zip` | `db1719397140abf5b738c57337537fc311c9e3613702b411bb6ccf8b250823d5` | 2687 | Submitted supplement | verified | no |
| Submitted results manifest | `research_archive/submitted_results.yaml` | `7040b4113c941854a5f6c0d2a5af2f0372dc3917c27f78456462ee73fcb24882` | 649 | Submitted metrics | verified | maybe, sanitized |
| Complete notebook | `research_archive/final_colab_notebook.ipynb` | `6201f7af81fbd4a94ca0763f18f41924030b5c8e1de803eebcb6a054f90a348e` | 185475 | All recovered notebook lineages | verified | no |
| Preserved experiment archive | `research_archive/hgt_sde_full_backup.zip` | `5dcd3dd0b44b0aa8dbfe71af12ee1c249dda7fe0a9805b7b73996dbc094dd534` | 67782523 | Historical checkpoints, splits, outputs | verified | no |
| Root notebook | `Untitled1.ipynb` | `ba4c2b14f83d88621711050390c14e6c8ef924f4a2ad628d0f6651e229de0783` | 185980 | Earlier notebook lineage | stale | no |
| Packaged checkpoint | `checkpoints/best.pt` | `6192005b945801127efe40a279005fc80c5edf8e2ea59ec81fe612732e1c4488` | 2844498 | Packaged src scaffold | stale | no |
| Packaged checkpoint | `checkpoints/latest.pt` | `6192005b945801127efe40a279005fc80c5edf8e2ea59ec81fe612732e1c4488` | 2844498 | Packaged src scaffold | stale | no |
| Packaged source scaffold | `src/hgtsde/` | see git tree | unknown | Early scaffold | stale | yes, after rewrite/correction |

## Backup archive members

These files are members of `research_archive/hgt_sde_full_backup.zip`. They were checksummed in place without extracting large artifacts into tracked paths.

Paths formatted as `archive.zip:member/path` are virtual archive-member identifiers. They require extraction or a custom archive verifier and cannot be passed directly to standard `sha256sum`/`shasum` as filesystem paths.

| Member | SHA-256 | Size bytes | Associated experiment | Status | Public repo? |
|---|---:|---:|---|---|---|
| `results/final_results_table.json` | `0578a5c402f5cbccdb36ff2081a6499a6ed9a9354a80832a72b25a172db95643` | 534 | Historical final table, older no-prior | conflicting | no |
| `results/hgt_sde_full_cold_start.json` | `425310a343eabfb5852bd096b707a9eb6189c129b8b340af2cb09bfbabb1c8c6` | 134 | Full HGT-SDE | verified | no |
| `results/hgt_only_cold_start.json` | `04ff36ce4693d098fcb08d6e0550156f4ee98667e943e1f08fe6d13dd6fada3a` | 77 | HGT-only | verified | no |
| `results/hgt_sde_no_prior_cold_start.json` | `4e481c82e34f1dfd142ee533bcf467380a37e3508b95f03e84b2d270c60cd766` | 94 | Original unmatched no-prior | conflicting | no |
| `results/final_results_table_verified.csv` | `b9830d96ad2a39a1a5c89846803e8262ac0644093bcdeb1dcc1a68e9d96f0800` | 157 | Historical table | conflicting | no |
| `results/final_results_table.csv` | `f52120c9cf5700943d92101ae432d720cc7d419da16fc5564c0a803de1c42f1a` | 223 | Historical table | conflicting | no |
| `results/final_results_table.md` | `53bade00bcc6044a255833d395661cb12cb91be490b86df37499f90484499bcd` | 499 | Historical table | conflicting | no |
| `results/final_results_table_verified.md` | `bb08c0358277c3a5b3ab1c1f2e6e3ccbca85e9f078c139b3c7037ef9b7acc7c3` | 344 | Historical table | conflicting | no |
| `results/final_results_table.tex` | `0e31265dc6e74b0c8162c27d428e374eeaa93a078f2a2367f6c0e1bc2bc908f4` | 396 | Historical table | conflicting | no |
| `results/hgt_sde_best.pt` | `58db543a61ee882848bc688d22472c1dddbb0b24f82a821f266e34e3d7f534ca` | 14908419 | Full HGT-SDE | verified | no |
| `results/hgt_only_best.pt` | `22eae8c73dc08a31748f4759ed26fb2ecef37a4178234fe995aaa505c03bf5e9` | 13717146 | HGT-only | verified | no |
| `checkpoints/latest.pt` | `6192005b945801127efe40a279005fc80c5edf8e2ea59ec81fe612732e1c4488` | 2844498 | Packaged scaffold | stale | no |
| `checkpoints/hgt_sde_no_prior_best.pt` | `65ae88b7c460e502ab56e9574760aa68113649288cf3f25167adb69ff748674d` | 14909058 | Original unmatched no-prior | conflicting | no |
| `checkpoints/best.pt` | `6192005b945801127efe40a279005fc80c5edf8e2ea59ec81fe612732e1c4488` | 2844498 | Packaged scaffold | stale | no |
| `data/splits/train_edges.pt` | `cf51f0181b3e8903d575ddf8b8f9d5ae35f9a834fcaf97fe0a08342f43d82c8d` | 14085 | Split tensors | verified | maybe, regenerated |
| `data/splits/val_edges.pt` | `dc556e298532005e0ea646eb9bee693d33898c3ff6db4e3eb517299e07082402` | 4727 | Split tensors | verified | maybe, regenerated |
| `data/splits/treatment_edges.pt` | `ddfcbfd2200d37b66fa50ee687c53c3d86d4a7ab52f82fbc20af87c53a125bc1` | 19937 | Supervision labels | verified | maybe, regenerated |
| `data/splits/test_edges.pt` | `3985494ad3eb052e068990b270bcfe66c446cea1890ed5eae2338267778e9055` | 4286 | Split tensors | verified | maybe, regenerated |
| `data/processed/hetionet_hgt_graph.pt` | `2d7bd1f7017b54473329723bda29b3a495faf8b7eb8777996747964b86447e1d` | 13642144 | Treatment-edge-excluded graph | verified | maybe, regenerated |
| `data/processed/hetionet_heterodata.pt` | `aa1c2bc918728d7f21ce80da893a8cf71c820e59dc1b938abb00425088afcc8f` | 13684229 | Original graph | verified | maybe, regenerated |

## Missing submitted artifacts

| Artifact | Expected path | Associated experiment | Status | Public repo? |
|---|---|---|---|---|
| Matched no-bridge checkpoint | `checkpoints/hgt_sde_no_prior_matched_fullconfig_best.pt` | Submitted matched no-bridge | missing | no |
| Matched no-bridge raw JSON | `results/hgt_sde_no_prior_matched_fullconfig_cold_start.json` | Submitted matched no-bridge | missing | no |
