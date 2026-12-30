## What changes

## How it was checked

- [ ] `uvx ruff check --select F dendrite gates` is clean
- [ ] `python -m dendrite.memguard --selftest` passes (Linux)
- [ ] For a change to fork, extend or serve: the final line of its gate run, the GPU and the kev checkpoint
- [ ] For a speed claim: the benchmark rows and the hardware
