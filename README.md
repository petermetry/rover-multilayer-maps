# Which sensors does a terrain map need?

A rover map with four layers (hazards, slip, energy, science value) is built from simulated camera, stereo depth, thermal and wheel-odometry data. Paths are planned on it with 21 different priorities and scored on the true ground.

![The survey drive fills the map](figures/survey.gif)

![Map layers](figures/layers.png)

## Results

Mean of 40 simulated worlds:

| sensors | ground type correct | hazards found | slip error at 11 deg | extra cost of the plan |
|---|---:|---:|---:|---:|
| camera | 87.1 % | none | 0.120 | 72 % |
| depth | 70.5 % | 59.6 % | 0.155 | 14 % |
| camera, depth | 87.1 % | 59.6 % | 0.120 | 16 % |
| camera, depth, thermal | 97.6 % | 59.6 % | 0.080 | 14 % |
| all four, with odometry | 97.6 % | 59.6 % | 0.042 | 15 % |

Every sensor improves the layer it was added for. The plans, however, only improve with depth. In this terrain (median slope 8 deg) hazards decide where the rover can go, and a better slip estimate hardly changes the path.

![Sensors and plans](figures/sensors.png)

What each sensor adds: colours of the three ground types overlap, their day-night temperature swings do not, and odometry shows that the slip model is wrong by a constant factor.

![What each sensor sees](figures/sensing.png)

Details in [`report/report.pdf`](report/report.pdf).

## Run it

```bash
pip install -r requirements.txt      # a C compiler is needed for the ray caster
cd src
python run.py       # 40 worlds; about 5 min
python figures.py
python explain.py   # sensing.png
python animate.py   # survey.gif; needs ffmpeg
```

| file | purpose |
|---|---|
| `src/world.py` | ground types, sensors and survey drive |
| `src/mapping.py` | sensor fusion, map layers, multi-objective planning |
| `src/lunar.py`, `src/render.c` | procedural terrain and ray casting |

## Limits

Three ground types with known properties, a perfectly known rover position, and thermal data without the effect of slope and shadow. Planning happens once and not again during the drive.

The topic is one of the open challenges listed in the SPRING Lab lecture of the course Space Robotic Systems, Sapienza University of Rome.
