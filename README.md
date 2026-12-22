# RAFF: Conquering Cross-Device Variability in Fine-Grained Android App Fingerprinting

RAFF records how a user interacts with an Android app and replays those actions across devices to collect labeled traffic. At recognition time, it compares traffic segments with learned device prototypes and combines their predictions to identify the device that generated the traffic.

This release covers **passive user activity tracing**, **replay-based sample collection**, and **device identification**. The downstream app fingerprinting models shown in Fig. 2 are outside this release.

## Architecture

[![RAFF records UI interactions, replays them across Android devices, and uses device identification to guide activity recognition.](assets/architecture.png)](assets/architecture.png)

*Fig. 2. The architecture of RAFF.*

## Repository structure

### [`traffic_collection/`](traffic_collection/)

| Passive user activity tracing | Purpose |
| --- | --- |
| [`match_operation_v2.py`](traffic_collection/match_operation_v2.py) | Aligns touch events with UI widgets and saves activity traces. |
| [`wig.py`](traffic_collection/wig.py) | Builds the widget interaction graph (WIG) and finds paths to activity starting points. |
| [`get_app_info.py`](traffic_collection/get_app_info.py) | Extracts widget attributes, positions, and paths from UI hierarchies. |
| [`operate_devices.py`](traffic_collection/operate_devices.py) | Reads device parameters and captures screen and widget images. |

| Replay-based sample collection | Purpose |
| --- | --- |
| [`test_playback.py`](traffic_collection/test_playback.py) | Starts batch replay from recorded JSON traces. |
| [`experiment_wig.py`](traffic_collection/experiment_wig.py) | Runs repeated replays with optional mutations and saves capture logs. |
| [`replay_wig.py`](traffic_collection/replay_wig.py) | Navigates to the starting widget, performs the activity, and captures network traffic. |
| [`similar_controls.py`](traffic_collection/similar_controls.py) | Groups similar widgets to find alternative replay targets. |
| [`spark_api.py`](traffic_collection/spark_api.py) | Queries Spark for alternative input text when model-based mutation is enabled. |

### [`device_identification/`](device_identification/)

| Device identification | Purpose |
| --- | --- |
| [`parse_raw_data_segment.py`](device_identification/parse_raw_data_segment.py) | Converts packet captures into one-second sequences of signed packet lengths. |
| [`generate_task_profile.py`](device_identification/generate_task_profile.py) | Lists the app, activity, and device combinations present in the samples. |
| [`recognize_device_prototype_segment_1.py`](device_identification/recognize_device_prototype_segment_1.py) | Trains the multi-prototype classifier and reports per-device F1 scores and confusion matrices for different segment counts. |
| [`raff_fallback_train.py`](device_identification/raff_fallback_train.py) | Holds out one device and evaluates similarity-based rejection before majority voting. |
| [`raff_fallback_merge_names.py`](device_identification/raff_fallback_merge_names.py) | Combines five held-out-device runs and reports macro-F1 for global and per-fold thresholds. |

## Getting started

### Environment and dependencies

Use a Python 3.10 or 3.11 virtual environment. From the repository root, install the Python dependencies listed in [`requirements.txt`](requirements.txt).

```sh
python -m pip install -r requirements.txt
```

- **Tracing and replay** use Windows-style ADB commands. Install Android Platform Tools, make `adb` available on your PATH, and use Python with Tk support. The target device needs USB debugging, the target app, and root access to run `tcpdump`. For OCR, check the Tesseract executable path in the collection scripts.
- **Device identification** uses POSIX-style paths for device labels. Run the preprocessing scripts on Linux, macOS, or WSL. No connected device is needed for previously collected samples.

### 1. Record and replay an activity

In `match_operation_v2.py`, set `device_name` to the serial shown by `adb devices`, set `app_name` to the Android package name, and choose a numeric `sequence_index` and `user`. From the repository root, run the following commands.

```sh
cd traffic_collection
adb devices
mkdir recorded_path
python match_operation_v2.py
```

Enter `s` to start, perform the activity, then enter `q` to save the trace in `recorded_path/` and the graph in `wig/`. Set the replay device and app in `test_playback.py`, then run it from the same directory.

```sh
python test_playback.py
```

Replay writes matching captures and logs under `data_plus/train_data/` or `data_plus/test_data/` for recordings tagged `user3`. The default input-list mode reads `input/<app_name>.txt`. Only model-based text mutation requires Spark credentials.

### 2. Identify devices

From `device_identification/`, point `my_data_path` in `parse_raw_data_segment.py` to a directory containing paired `pcap_data/` and `txt_data/` trees. Keep the device ID immediately below each tree root and use matching file stems such as `<app>_<activity>_<tag>`. The parser expects Ethernet PCAPs with IPv4/TCP traffic for direction inference. Check the link type of captures made with `tcpdump -i any` before parsing.

Set the device lists in the training and aggregation scripts to match the data. Each device needs at least as many test segments as the largest configured group size.

```sh
python parse_raw_data_segment.py
python generate_task_profile.py
```

Add `app,activity,device` as the first line of the generated `task_profile_segment.txt` so the CSV readers retain the first data row. Then run the known-device evaluation.

```sh
python recognize_device_prototype_segment_1.py
```

For the **leave-one-device-out evaluation**, set the final `my_device_index_list` assignment in `raff_fallback_train.py` to `[0, 1, 2, 3, 4]` and use `../cross_result/fallback/` as `output_folder` in both scripts.

```sh
python raff_fallback_train.py
python raff_fallback_merge_names.py
```

## Dataset availability

The datasets are being prepared for public release upon paper acceptance.
