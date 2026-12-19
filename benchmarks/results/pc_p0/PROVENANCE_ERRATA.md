# PC-P0 script provenance errata

The two result files record the SHA-256 of `benchmarks/gmres_basis_growth_gpu.py` in
`/provenance/script_sha256`. The table gives the SHA-256 of
`benchmarks/pc_p0_krylov_flags.py` at each recorded runner commit.

| Result file | Runner commit | Recorded SHA-256 | Correct runner SHA-256 |
| --- | --- | --- | --- |
| [pilot.json](pilot/pilot.json) | `ed7120d` | `dd0a4500127e9729007fb27a04910b9e6b093cab11286c491433c514cf906989` | `d94312f579a141f603961cacce42fa6c1e6f4f84facb60950df966b7723c6755` |
| [attribution.json](attribution/attribution.json) | `6cbc061` | `dd0a4500127e9729007fb27a04910b9e6b093cab11286c491433c514cf906989` | `72e0e5032c6a859a354385510e2805f1542efb48f91c35bdcfd33b8efa4799d5` |

The runner now records its own hash in `script_sha256` and the WP3 script hash in
`helper_script_sha256`. The archived JSON files remain byte-for-byte unchanged.
