# Third-party code

This repository includes or adapts code from the projects below. Copyright
remains with the original authors; consult each project for its licence terms.
The list is based on source comments and code structure and may be incomplete.

| Files | Origin |
|---|---|
| `guided_diffusion/` | [openai/guided-diffusion](https://github.com/openai/guided-diffusion), building on [hojonathanho/diffusion](https://github.com/hojonathanho/diffusion); `logger.py` from [openai/baselines](https://github.com/openai/baselines) |
| `main.py`, `runners/`, `functions/`, `datasets/`, `models/diffusion.py`, `models/ema.py` | [ermongroup/ddim](https://github.com/ermongroup/ddim) |
| `MD.py` (sampling loop), `utils/` | [yuanzhi-zhu/DiffPIR](https://github.com/yuanzhi-zhu/DiffPIR), with utilities from [cszn](https://github.com/cszn), [xinntao/BasicSR](https://github.com/xinntao/BasicSR), [assafshocher/resizer](https://github.com/assafshocher/resizer) and [DPS2022/diffusion-posterior-sampling](https://github.com/DPS2022/diffusion-posterior-sampling) |
| `physics/radon/` | [matteo-ronchetti/torch-radon](https://github.com/matteo-ronchetti/torch-radon) |
| `physics/tomo_fbp.py` | FBP routine for [Tomosipo](https://github.com/ahendriksen/tomosipo) |
