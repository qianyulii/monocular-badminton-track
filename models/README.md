# TrackNetV3 Checkpoint

`TrackNet_best.pt` is the tracking checkpoint distributed by the official
[TrackNetV3 project](https://github.com/qaz812345/TrackNetV3).

The manual editor loads it only when the user selects `CALCULATE`. The local
wrapper currently uses the direct heatmap detections and does not run the
separate InpaintNet checkpoint.

The upstream implementation is licensed under the MIT License. See
`TRACKNETV3_LICENSE.txt` and retain that notice when redistributing the model
integration.
