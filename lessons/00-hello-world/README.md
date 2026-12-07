# Install KATO and Hello World

**The setup tutorial of *Beyond the Next Token: KATO Series*.** Install KATO, start it, teach it two words, and watch it predict the second from the first. Every later lesson talks to the KATO you start here.

## What you need

- Docker with the `docker compose` command. KATO's images are built for Intel and AMD processors (`linux/amd64`) and for ARM processors such as Apple Silicon (`linux/arm64`), from KATO 8.1.0 on.
- `bash`, `curl` and `tar`: the installer and `kato-manager.sh` are bash scripts.
- Python 3.10 or later, for the notebook.
- About 760 MB of downloads the first time (716 MB on ARM), and about 3 GB of disk.

## 1. Install

```bash
curl -fsSL https://raw.githubusercontent.com/sevakavakians/kato/main/install.sh | bash
```

The installer asks GitHub for KATO's latest release, downloads its deployment bundle (32 KB) and unpacks it into a new folder, `kato`. It prints:

```
KATO v8.1.0 installed to ./kato
```

To install somewhere else, add `-s -- --dir <path>` after `bash`.

## 2. Start

```bash
cd kato
./kato-manager.sh start
```

The first start downloads five images (KATO, ClickHouse, Redis, Qdrant and KATO's dashboard), starts them, and ends with:

```
✓ KATO service is healthy
Access KATO at: http://localhost:8000
API Documentation: http://localhost:8000/docs
```

On a clean machine with nothing downloaded yet (Ubuntu 24.04 in OrbStack, on an Intel Mac, over a home connection) the installer took under a second and `./kato-manager.sh start` took 1 minute 30 seconds, downloads included. The five containers then used about 800 MiB of memory.

- **The dashboard** is at `http://localhost:3001`.
- **On a shared network:** KATO's API (port 8000) and the dashboard (port 3001) listen on every network interface, so other machines on the same network can reach them. KATO's API asks for no credentials. The three stores listen on this machine only.
- `./kato-manager.sh stop` stops and removes the containers and keeps what KATO learned, which lives in Docker volumes. `./kato-manager.sh status` shows what is running. `./kato-manager.sh help` lists the rest.
- **Port 8000 is taken?** Something else is already answering there, perhaps a KATO you started earlier, or this repository's own `docker compose` stack. Stop that one first.

## 3. Say hello

From a copy of this repository:

```bash
git clone https://github.com/sevakavakians/kato-tutorials.git
cd kato-tutorials
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyterlab && pip install --no-deps -e .
python -m kato_tutorials.doctor --wait 120    # prints "Ready." when KATO answers
jupyter lab lessons/00-hello-world/lesson.ipynb
```

The doctor also prints a note that this repository's `docker-compose.yml` pins an older KATO than the one answering. For this notebook that is expected: it uses the KATO you just installed.

Choose *Run All*. The notebook observes `hello`, then `world`, learns the two as one pattern, and observes `hello` again. KATO answers with the pattern it learned and `world` as what comes next. The pattern's name is `PTRN|7d0678ba6305341ce0d25133ab086208656a562f` on every machine, and the notebook shows why: it is the SHA-1 hash of the pattern's events.

## The recorded run

[`run.json`](run.json) records what the notebook did and what KATO answered. It was made on KATO 8.1.0, the image `ghcr.io/sevakavakians/kato:8.1.0` (index digest `sha256:226a5abe70ea8ed38bea671a59598d3672f51727a1a43df26ea7ef315e9f4351`), started by `install.sh` and `./kato-manager.sh start`. Its fingerprint, `d2b5c758ac78…`, came out the same on the `linux/amd64` image and on the `linux/arm64` image (run under emulation), and every value in KATO's answers was identical between the two.

**Next: [Lesson 1, *Your First Traceable Prediction*](../01-first-traceable-prediction/lesson.ipynb).**
