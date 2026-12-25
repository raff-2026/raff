# RAFF: Conquering Cross-Device Variability in Fine-Grained Android App Fingerprinting

RAFF records how a user interacts with an Android app and replays those actions across devices to collect labeled traffic. At recognition time, it compares traffic segments with learned device prototypes and combines their predictions to identify the device that generated the traffic.

This release covers **passive user activity tracing**, **replay-based sample collection**, and **device identification**. The downstream app fingerprinting models shown in Fig. 1 are outside this release.

## Architecture

[![RAFF records UI interactions, replays them across Android devices, and uses device identification to guide activity recognition.](assets/architecture.png)](assets/architecture.png)

*Fig. 1. The architecture of RAFF.*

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

Use Python 3.10 or 3.11 and install dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

**Tracing and replay** (Windows)  
Use ADB, Tk, Tesseract, and a rooted Android device with USB debugging and `tcpdump`. In `traffic_collection/`, configure the device and app, create `recorded_path/`, then run `match_operation_v2.py` (`s` to start, `q` to save) followed by `test_playback.py`.

**Device identification** (Linux, macOS, or WSL)  
In `device_identification/`, set the data path and device lists for paired `pcap_data/` and `txt_data/` files.

1. Run `parse_raw_data_segment.py` and `generate_task_profile.py` in order.
2. Prepend `app,activity,device` to `task_profile_segment.txt`, then run `recognize_device_prototype_segment_1.py`.
3. For leave-one-device-out evaluation, set the final `my_device_index_list` to `[0, 1, 2, 3, 4]` in `raff_fallback_train.py`. Run it before `raff_fallback_merge_names.py`, using `../cross_result/fallback/` as `output_folder` in both scripts.

## Dataset availability

The datasets are being prepared for public release upon paper acceptance.
