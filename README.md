# Fingertip binocular marker sensing

Runnable code for the hollow dual-camera fingertip: marker detection, stereo matching, triangulation, indentation, and a live force readout. It does not include the dexterous-hand controller.

The live newton readout in `preview_force_poly.py` uses the saved polynomial fit in `force_calibration_poly.npz` (one flat punch, 79 mm²). The force reported in the paper is different: `reference_force.py` evaluates the intercept-free power law at a fixed reference area of 79 mm². That value is a reference-area-equivalent force, not the true contact force, and the pixel coverage ratio must not be substituted for the area.

## Setup

```bash
pip install -r requirements.txt
python detect_cameras.py
```

Set `LEFT_CAMERA_INDEX` and `RIGHT_CAMERA_INDEX` in `config.py` from that listing. `CAMERA_MODE` is `"dual"` for two USB cameras.

## Use a camera

Depth only, in millimetres. With no contact, press `r` to store the reference frame. `q` quits.

```bash
python preview_force.py
```

Newton readout from the saved polynomial:

```bash
python preview_force_poly.py
```

`stereo_calibration.npz` is the air calibration already stored with this package. Recalibrate on your own cameras before trusting the scale:

```bash
python capture_calibration_images.py
python calibrate_stereo.py
```

The board is 9 by 6 inner corners, 20 mm squares (`config.py`).

## Recalibrate force

`capture_force_calib.py` stores stereo frames at known loads. `calibrate_force.py` fits the polynomial. Both expect the folder layout already used by this sensor.

## What is not in this folder

Raw calibration images, refraction / ray-tracing experiments, contact-preview utilities, and figure scripts. Dense optical-flow fusion and the grasping stop are not in this package.
