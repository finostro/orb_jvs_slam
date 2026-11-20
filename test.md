# Test: per-octave stereo noise (`stereoSigmaOctaveScale`)

Stereo measurement sigma at ORB octave `o` becomes `sigma * scale^o` (`scale: 1` = old behaviour).
Compare `scale` 1.0 / 1.1 / 1.2 on V201 and V203. Lower ATE is better.

## Needs

- ROS 2 lyrical (with its GTSAM 4.3), OpenCV, Eigen3, Sophus, fmt, yaml-cpp, glog, Boost, OpenMP.
- EuRoC `V2_01_easy` and `V2_03_difficult` (ASL format), plus `EuRoC_TimeStamps/` (`V201.txt`, `V203.txt`, from ORB-SLAM3 `Examples/Stereo/EuRoC_TimeStamps`), all in one folder.
- ≥16 GB free RAM per run (V201 peaks ~12 GB). Run one at a time; it uses all cores.
- Python 3 with numpy.

## Build

```bash
mkdir -p ~/jvs_ws/src && cd ~/jvs_ws/src
git clone -b feature/speedups <repo-url> orb_jvs_slam
cd ~/jvs_ws && source /opt/ros/lyrical/setup.bash
colcon build --packages-select hglmbslam
```

## Run

Set the first three variables, then paste. `cfg/test_octave.yaml` is the template (COLAMD ordering, no end-of-sequence global window, seed 1, 2700 iterations).

```bash
EUROC=/path/to/euroc_dataset
RESULTS=~/octave_results
WS=~/jvs_ws
source /opt/ros/lyrical/setup.bash && source $WS/install/setup.bash
mkdir -p $RESULTS && cd $RESULTS
for SCALE in 1.0 1.1 1.2; do
  for S in V201:V2_01_easy V203:V2_03_difficult; do
    SEQ=${S%%:*}; DIR=${S#*:}; NAME=${SEQ}_oct${SCALE}
    sed -e "s#RESULTS#$RESULTS#; s#EUROC#$EUROC#g; s#NAME#$NAME#; s#SEQDIR#$DIR#; s#SEQ#$SEQ#; s#SCALE#$SCALE#" \
      $WS/src/orb_jvs_slam/cfg/test_octave.yaml > $NAME.yaml
    # the run writes a file per new best hypothesis; keep the disk from filling
    ( while sleep 30; do find $NAME/video -type f -mmin +1 -delete 2>/dev/null
        ls $NAME 2>/dev/null | grep '^best__' | sort -t_ -k3 -n | head -n -3 | sed "s#^#$NAME/#" | xargs -r rm -f; done ) &
    CL=$!
    /usr/bin/time -o $NAME.time -f '%e s, %M KB peak' ros2 run hglmbslam vglmbslam6d -c $RESULTS/$NAME.yaml > $NAME.log 2>&1
    kill $CL
  done
done
```

If the machine has less than ~20 GB RAM, cap each run so an OOM kills only the run:
replace `/usr/bin/time` with `systemd-run --user --scope -p MemoryMax=16G /usr/bin/time`.

Time on a Ryzen 7 2700X (16 threads): V201 ~70 min, V203 ~30 min per run, ~5 h for all six.

## Evaluate

```bash
cd $RESULTS
for n in V201_oct1.0 V201_oct1.1 V201_oct1.2; do echo -n "$n "; cat $n.time | tr '\n' ' '
  python3 $WS/src/orb_jvs_slam/scripts/ate.py $n $EUROC/V2_01_easy/mav0/state_groundtruth_estimate0/data.csv; done
for n in V203_oct1.0 V203_oct1.1 V203_oct1.2; do echo -n "$n "; cat $n.time | tr '\n' ' '
  python3 $WS/src/orb_jvs_slam/scripts/ate.py $n $EUROC/V2_03_difficult/mav0/state_groundtruth_estimate0/data.csv; done
```

Send back the printed lines. `cover` is the last frame reached (V201 has 2280 frames; V203 usually stalls before
the end). A run is repeatable on one machine/binary, but numbers differ across machines, so only compare runs
from the same PC. Reference on the original PC, scale 1.0: V201 19.3 mm.
