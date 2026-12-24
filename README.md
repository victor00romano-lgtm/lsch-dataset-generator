# LSCh Dataset Generator

C++20 pipeline that turns a Chilean Sign Language (LSCh) video into a 2D pose animation, as a first building block for sign language data. It currently outputs an animated video, not a labeled dataset.

![Animation generated from an LSCh video](docs/demo.gif)

## Pipeline
1. decode -> [queue] -> body and face -> [queue] -> hands (one thread per stage, order preserved)
2. gap interpolation and smoothing
3. rendering -> [queue] -> encoding

Frames come from a preallocated pool and inference buffers are reused.

## Build (Linux or WSL)
    sudo apt install build-essential cmake curl libopencv-dev libopencv-contrib-dev fonts-dejavu-core
    bash scripts/build.sh

## Run
    ./lsch_generator video.mp4 --saida animation.mp4

Works best with one person, facing the camera, centered, from the waist up. Use only videos you have the right to use.

## Models
`models/*.onnx` are MediaPipe models (Google, Apache-2.0) converted to ONNX.

## Limitations
The animation has not been validated as LSCh. That requires review by a native Deaf signer.
