# Lesson 0 brief: Install KATO and Say Hello

**Video title (working):** Install KATO and Say Hello | Beyond the Next Token: KATO Series

Every value below comes from the executed run in [`run.json`](run.json): KATO 8.1.0 (`ghcr.io/sevakavakians/kato:8.1.0`, index digest `sha256:226a5abe70ea8ed38bea671a59598d3672f51727a1a43df26ea7ef315e9f4351`), started by KATO's installer, `recall_threshold` 0.1.

| | |
| --- | --- |
| **Learning objective** | Install KATO with its installer, start it, teach it two words, and see it predict the second from the first. |
| **The one concept** | A pattern's name is the SHA-1 of what was learned, so the same events give the same name on every machine. |
| **Prerequisites** | Docker with `docker compose`; Python 3.10 or later. No KATO experience. |
| **Dataset** | None: two words. |
| **The example** | Section 3 of `kato_tutorial.ipynb` (the repository's earlier tour), with two changes: the run starts from an empty knowledge base (`clear_all` on the node `hello_world`), so the pattern's frequency is 1; and the last step observes only `hello`, so the prediction has `world` as its future. |
| **Metrics** | None. This is not a classifier lesson. |
| **Both read-outs** | With one pattern learned, the top prediction and the vote over the whole ensemble give the same next event, `world`, with probability 1.0. |
| **Edit segment** | None. |
| **Aha moment** | The name `PTRN|7d0678ba6305341ce0d25133ab086208656a562f`, hashed in the notebook from `[['hello'], ['world']]`, equals the name KATO returns. KATO 8.1.0 computes it in `kato/representations/pattern.py`. |

## Measured

- **Install, on a clean machine** (Ubuntu 24.04 in OrbStack on an Intel Mac, no Docker images present, over a home connection, 2026-12-07): `install.sh` 0.756 s, "KATO v8.1.0 installed to ./kato"; `./kato-manager.sh start` 1 min 30.2 s to "✓ KATO service is healthy", downloads included; about 800 MiB of memory for the five containers just after start. Downloads: 760 MB on `linux/amd64`, 716 MB on `linux/arm64`, summed from the registry manifests of the five images it pulled.
- **The notebook:** 12 calls to KATO; fingerprint `d2b5c758ac78842317d47640e3065ea33e8a7112d6ceacf3031972c86a4cb4b3` on two runs on `linux/amd64`, and the same on `linux/arm64` (under emulation), where every value in KATO's answers was identical, `potential` 14.793040490088712 included.
- **Lesson 1 on this KATO:** its notebook, unchanged, on KATO 8.1.0 started by the installer, printed "This matches the published run of this lesson exactly" (fingerprint `f577d3887c85…`, 11,930 calls). Lesson 1 stays pinned to 7.2.1.
- **Ports:** KATO's API on `0.0.0.0:8000` and `[::]:8000`, the dashboard on `0.0.0.0:3001` and `[::]:3001`; ClickHouse, Redis and Qdrant on 127.0.0.1 only.
