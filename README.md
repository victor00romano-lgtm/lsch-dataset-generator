# LSCh Dataset Generator

C++20 pipeline that turns a Chilean Sign Language (LSCh) video into a 2D pose animation, as a first building block for sign language data. It currently outputs an animated video, not a labeled dataset.

![Animation generated from an LSCh video](docs/demo.gif)

## Pipeline
1. decode -> [queue] -> body and face -> [queue] -> hands (one thread per stage, order preserved)
2. gap interpolation and smoothing
3. rendering -> [queue] -> encoding

Frames come from a preallocated pool and inference buffers are reused.

## Implementation notes

**Bounded queues.** Stages are connected by a small queue built on `std::mutex` and `std::condition_variable_any`. When a queue is full the producer waits (`push_wait`), so no frame of a file is lost and memory use stays bounded. A stage closes its output queue when it finishes, which shuts the pipeline down in order.

**RAII frame pool.** Frames are allocated once. `FramePool::acquire()` returns a `std::unique_ptr` with a custom deleter that gives the buffer back to the pool instead of freeing it, so a buffer is returned on every path, including exceptions. The pool is declared before the queues, so it is destroyed after them.

**Threads.** Each stage runs in a `std::jthread` and is joined explicitly, because the `jthread` destructor requests a stop before joining.

**Arrays.** `kFace` is a fixed table of 107 MediaPipe face mesh indices, in the order the renderer draws them. The two hands use `std::array` of size 2 (0 = signer's left).

**Post-processing.** After inference, short gaps are filled by linear interpolation and jitter is reduced with a triangular moving average. It runs offline, so it can look at past and future frames without adding lag.

**Timing.** `Busy` is a scoped timer: it reads `std::chrono::steady_clock` before the work and its destructor adds the elapsed time. Each counter is written by a single thread and read after that thread is joined, so it needs no lock. Peak memory comes from `getrusage`.

## Performance
22-second clip, 540 frames at 360x640, CPU only, on a 2 vCPU Intel Xeon @ 2.10 GHz cloud VM with 7.8 GB of RAM (Ubuntu 24.04, ONNX Runtime 1.20.1, OpenCV 4.6).

| Stage | ms/frame | FPS |
|---|---:|---:|
| Decode | 0.4 | 2537 |
| Body and face | 73.3 | 14 |
| Hands | 43.6 | 23 |
| Drawing | 2.3 | 439 |
| Encoding | 4.1 | 244 |
| **End to end** | 80.1 | 12 |

Peak memory (RSS): 242 MB.

Stage numbers count only time spent working, not waiting on queues. Stages overlap in threads, so end to end is faster than their sum; it includes model loading. This is one of three runs, which ranged from 12 to 14 FPS end to end. Body and face inference is the bottleneck.

To measure on your machine, add `--bench` to the run command.

## Build (Linux or WSL)
    sudo apt install build-essential cmake curl libopencv-dev libopencv-contrib-dev fonts-dejavu-core
    bash scripts/build.sh

## Run
    ./lsch_generator video.mp4 --saida animation.mp4

Works best with one person, facing the camera, centered, from the waist up. Use only videos you have the right to use.

## License
The code is under the [MIT License](LICENSE). The models keep their own license.

## Models
`models/*.onnx` are MediaPipe models (Google, Apache-2.0) converted to ONNX.

## Limitations
The animation has not been validated as LSCh. That requires review by a native Deaf signer.
