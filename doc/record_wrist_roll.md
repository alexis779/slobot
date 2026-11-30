## Wrist roll sweep

Place the arm in the `center` preset with `Wrist_Roll` at +π/2, so the moving jaw lies along +X. The wrist then rolls through its full joint range and returns to that pose. The tool center is not held in place, and the camera axis is not pinned to one spot on the table. Near the low end of the roll the shoulder pitch changes by up to 0.25 rad, so the fixed jaw does not cover the table.

Green spheres mark every sampled table point that stays inside the camera image, and clear of both jaws, for the whole roll. The yellow sphere is one of those points. The blue outline is the part of the table inside the image at the current angle.

The sim video is the fixed side camera, through the pause and the roll. The viewer stays open after the recording.

```
uv run python scripts/record_wrist_roll_mobile.py
```

The sim recording is written to `~/.slobot/wrist_roll_center_fixed.mp4`.

The clips below are the earlier mobile-camera sweep, where only `Wrist_Roll` moved.

### Real arm and camera

`--feetech` commands the follower arm from the sim joint position on every step. `--video-id` is the V4L2 device index, so `2` records `/dev/video2` for the same sweep.

```
uv run python scripts/record_wrist_roll_mobile.py --feetech --video-id 2
```

| real                                                                                                           | sim                                                                                                            |
| -------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| <video controls src="https://github.com/user-attachments/assets/943f79a6-8c7c-48d8-8f12-d8b2f2c923b4"></video> | <video controls src="https://github.com/user-attachments/assets/3306c2ae-d92a-48fb-9baa-d5fc1387b0c3"></video> |

| Camera | File |
| --- | --- |
| Sim fixed camera | `~/.slobot/wrist_roll_center_fixed.mp4` |
| `/dev/video2` | `~/.slobot/wrist_roll_center_real.mp4` |

`--video-id` is required with `--feetech`. After the sweep, the real arm moves to the `rest` preset and torque is turned off.
