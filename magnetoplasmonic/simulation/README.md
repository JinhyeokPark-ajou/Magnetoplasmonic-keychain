# Simulation

This subsystem (`magnetoplasmonic/simulation/`, backed by `magpylib`) turns an
eight-magnet configuration into magnetic-field maps, plasmonic color
patterns, and plasmonic tag images, and generates the synthetic training data
used by the decoder. Commands below are run from the repository root; see the
[top-level README](../../README.md) for installation and general notes on
where output lands.

## Simulation of magnetic field, plasmonic color pattern and plasmonic tag

`scripts/simulate.py` generates the magnetic-field map,
plasmonic color patterns, and masked plasmonic tags for a user-defined
eight-character magnetic configuration. The available orientation codes are `I`, `O`,
`L`, `R`, `N`, and `B`.

The templates define the 60-pixel hexagonal array and the circular boundary of
the plasmonic tag. They are resolved relative to the cloned repository, so the
simulation works from any working directory.

Run the simulation with an eight-character magnetic configuration:

```bash
python scripts/simulate.py --key IIORORIL
```

The magnetic-field image and circular plasmonic color patterns are calculated
at `z = 1.2` by default. Plasmonic tags are calculated independently on the
high-resolution mask grid at `z = 0.5`.

For a dual-polarizer plasmonic tag, select the output-polarizer angle using
`--dual-output-angle`:

```bash
python scripts/simulate.py \
  --key IIORORIL \
  --dual-output-angle 60
```

Available dual-polarizer libraries correspond to output-polarizer angles of
`0`, `30`, `60`, `90`, `120`, and `150` degrees. Circular plasmonic color
patterns use the original fixed experimental color libraries, whereas the
selected angle determines the color library used for the dual-polarizer
plasmonic tag.

Results are saved under `outputs/<KEY>/` and include:

```text
magnetic_field.png
plasmonic_color_pattern_single_output_polarizer_0deg.png
plasmonic_color_pattern_single_output_polarizer_90deg.png
plasmonic_color_pattern_dual_polarizer.png
plasmonic_tag_single_output_polarizer_0deg.png
plasmonic_tag_single_output_polarizer_90deg.png
plasmonic_tag_dual_output_polarizer_<ANGLE>deg.png
simulation_config.json
simulation_data.npz
```

`simulation_config.json` records the simulation settings and selected color
libraries. `simulation_data.npz` stores the calculated magnetic-field and
color-mapping arrays.

## Synthetic training-data generation

Training data is synthetic: `magpylib` simulates each eight-magnet configuration and renders the corresponding plasmonic color pattern.

```bash
python scripts/generate_data.py
```

By default this generates 500,000 images (`Config.TOTAL_TARGET_COUNT` in
`scripts/generate_data.py`); change that value to generate a different amount.

Images are written to `data/` as `{orientations}_{variant}.png`, where
`variant` is a random hex suffix, for example `NINNBOOL_12cf192e.png`.

This is also the data-generation step that the [decoder's training
docs](../decoder/README.md#training) depend on.
