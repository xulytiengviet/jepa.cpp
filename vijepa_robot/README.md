# ViJEPA-Robot v0.1 — Vietnamese language-conditioned ternary JEPA

Research prototype by Long Ngo; additive module, upstream jepa.cpp unchanged. Six budget profiles share one state/action/goal architecture. This is NOT a production robot controller or pretrained model zoo. All motion is simulated; no GPIO, serial or motor output is implemented.

| Profile | Max trainable parameters | Target | Ideal 2-bit payload ceiling |
|---|---:|---|---:|
| micro | 100000 | ESP32-S3 | 25 KB |
| tiny | 500000 | ESP32-S3 + PSRAM | 125 KB |
| nano | 2000000 | ESP32-S3 PSRAM / Pi Zero | 500 KB |
| small | 10000000 | Pi Zero 2 W / Pi 4 | 2.5 MB |
| edge | 18000000 | Pi 4 / Pi 5 | 4.5 MB |
| base | 110000000 | PC CPU / experimental Pi 5 | 27.5 MB |

Actual model counts come from model.py; row padding, per-row scales and float biases add bytes. Profiles are budgets, not throughput guarantees. Only state-vector synthetic training is supplied; a real image/robot dataset and calibration are required. No claim of WER, real-time control or collapse prevention.

## Run (from repository root)

    cd vijepa_robot
    python bootstrap.py
    node commands.cjs --fixtures > commands.json
    python -m pip install -r requirements.txt
    python model.py profiles
    python model.py train --profile micro --steps 200 --out micro.pt
    python model.py plan --checkpoint micro.pt --command "tiến lên"
    python model.py export --checkpoint micro.pt --out micro_weights.h
    python -m unittest discover -s tests
    cc -std=c99 -Wall -Wextra -Werror native/core.c native/test.c -lm -o core-test
    ./core-test

For browser voice demo: run python -m http.server 8000 in this directory and open http://localhost:8000. ELINA's BrowserSpeech uses the browser speech service, potentially online; consent required. Only final text is previewed; click simulate explicitly. No actuator access. For offline ASR, use ELINA's documented VibeASR adapter and pass its transcript to commands.cjs. Unknown/ambiguous commands stop; exact original CQN is retained alongside CVNSS and BaTrit. Do not decode an ambiguous CVSS to control motion.

## Integration
- bootstrap.py checks out exact upstream commits locally. No third-party code copied into this repo. Preserve each upstream license (TritCore has its own restrictions; do not redistribute it under MIT).
- commands.cjs calls original CVNSS4.0 and BaTrit; no accent-stripping or invented converter.
- Native core implements a scalar, allocation-free 2-bit reference compatible with TritCore's TC_TRIT encoding (0=-1,1=0,2=+1,3=invalid). Optional C++ parity test calls actual tc_dot from pinned TritCore. Not a GGUF format.
- model.py trains shared state encoder, action-conditioned latent predictor, language-conditioned goal encoder, reconstruction head; target detached with variance regularizer and state reconstruction. Synthetic states are 2D coordinates and boundary distances; not images. Goal matching is supervised; no general language understanding.
- jepa_bridge.py invokes upstream jepa-embed and jepa-worldmodel with an explicit GGUF and image. Push-T checkpoint action space is NOT interchangeable with robot motion. LeWM 18M / V-JEPA 2.1 110M are separate upstream reference models, not the trained profiles here.
- export writes C header with row-wise absmean ternary weights, FP32 row scales and bias. Native functions match float-model topology; quantization parity/accuracy must be measured before deployment. Large headers are intended for hosts, not MCU flash.
- Native safety API validates finite inputs, sensor freshness, obstacle clearance and watchdog before allowing a simulated action. Physical integration requires hardware E-stop, verified sensor/actuator drivers, independent controller and safety review.

## Next acceptance gates
Train on real synchronized Vietnamese command / observation / action / next-observation episodes; split by speaker, room and robot; compare Q8/FP32 vs ternary, latent variance/effective rank, goal success, collision rate, P95 latency, peak SRAM/PSRAM, and end-to-end ASR. ESP-IDF and ARM builds and real hardware measurements are pending. Use read-only simulation until these gates pass.
