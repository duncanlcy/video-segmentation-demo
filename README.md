# Grey video segmentation

A Streamlit demo of a computer-vision assignment that masks a video to grey pixels, then checks the result with YOLO.

The notebook keeps pixels inside this HSV range:

| Channel | Lower | Upper |
| --- | ---: | ---: |
| Hue | 0 | 179 |
| Saturation | 0 | 45 |
| Value | 50 | 200 |

Low saturation is what selects grey pavement, vehicles, and buildings. Saturated color is dropped. YOLO11n (`conf=0.25`, `iou=0.75`) then detects objects on the masked frames. COCO class 74, `clock`, is excluded.

On the saved videos, labels flicker within a few frames: a highway object switches between nothing, train, and cow, and an intersection object switches between bus, tv, and no detection.

## Run the demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first time you press **Run YOLO on the masked frame**, Ultralytics downloads `yolo11n.pt` (about 6 MB).

The sidebar sliders start at the notebook thresholds. The sample frames are eight downscaled frames from each result video. The original AVI files are about 140 MB and 170 MB, so they are not in this repo. You can also upload your own frame.

## Samples

- `samples/car_highway/` from `segmented_vide0_CarHighway.avi` (225 frames, 24 fps)
- `samples/people_intersection/` from `segmented_video_PeopleIntersection.avi` (184 frames, 24 fps)
