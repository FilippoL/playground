# Playground (Pommerman) with pixel-based deep RL agents

Fork of [MultiAgentLearning/playground](https://github.com/MultiAgentLearning/playground). Playground hosts Pommerman, a clone of Bomberman built for multi-agent AI research, with Free For All, Team and Team Radio variants.

## What this fork adds

A university-era experiment from January 2020 by Olusanmi Hundogan, Bjorn Bruns and Filippo Maria Libardi, not maintained:

- deep Q-learning agents trained from rendered pixels, with a dueling network and prioritised experience replay (`DeepRL/`)
- training and play entry points, `run.py` and `play_pommerman.py`
- match statistics (`stats/`)
- changes to the environment, forward model and graphics under `pommerman/`

## Run

Not verified. The code uses TensorFlow 2 Keras; `DeepRL/requirements.txt` is a Windows environment snapshot (`env.yml` is the alternative).

```bash
python play_pommerman.py   # watch simple and random agents play
python run.py              # train
```

## Upstream

Upstream documentation is in [docs/](docs/README.md), with [CONTRIBUTING](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md). Pommerman was created by Cinjon Resnick, Denny Britz, David Ha, Jakob Foerster, Wes Eldridge and contributors. To cite it, use [docs/pommerman.bib](docs/pommerman.bib).

Licensed under Apache-2.0, see [LICENSE](LICENSE).
