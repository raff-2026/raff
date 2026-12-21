# RAFF

## `traffic_collection/`

### Passive User Activity Tracing

- `operate_devices.py` connects to Android devices and captures screen and widget images.
- `get_app_info.py` extracts widget attributes, positions, and paths from Android UI hierarchies.
- `match_operation_v2.py` matches input events to widgets and saves the resulting activity traces as JSON.
- `wig.py` builds widget interaction graphs (WIGs) from recorded actions and extracts replay paths.

### Replay-Based Sample Collection

- `replay_wig.py` replays a WIG path on an Android device and captures network traffic as a PCAP file.
- `experiment_wig.py` runs repeated WIG replays with optional mutations and saves traffic captures and logs.
- `similar_controls.py` groups similar UI widgets to identify alternative replay targets.
- `spark_api.py` sends prompts to the Spark API and returns the generated text.
- `test_playback.py` replays recorded JSON actions and logs each traffic capture.

## `device_identification/`

- `parse_raw_data_segment.py` splits packet captures into one-second sequences of signed packet lengths.
- `generate_task_profile.py` lists the unique app, activity, and device combinations in the samples.
- `recognize_device_prototype_segment_1.py` trains the multi-prototype classifier and computes device F1 scores and confusion matrices for different segment counts.
- `raff_fallback_train.py` trains on four known devices and evaluates similarity-based rejection of a held-out device.
- `raff_fallback_merge_names.py` combines five leave-one-device-out runs and reports macro-F1 scores for global and per-fold thresholds.
